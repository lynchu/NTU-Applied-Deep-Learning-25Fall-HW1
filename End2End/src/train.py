import os, re
import argparse
from datetime import datetime
from typing import Optional

import numpy as np
from transformers import (
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from datasets import Dataset

from utils import get_logger, seed_everything, compute_em
from dataset_utils import (
    get_tokenizer,
    build_hf_dataset_from_processed,
    prepare_train_features,
    prepare_validation_features,
    postprocess_qa_predictions_fast,
)
from transformers.modeling_outputs import QuestionAnsweringModelOutput
import torch
import torch.nn as nn

logger = get_logger("train_uie")

class UIEWrapper(nn.Module):
    """
    Wrap a torch-saved UIE model that returns (start_prob, end_prob)
    to make it Trainer-compatible.
    Expect the checkpoint directory contains a 'pytorch_model.bin' as per the community card.
    """
    def __init__(self, uie_dir: str):
        super().__init__()
        mdl = torch.load(os.path.join(uie_dir, "pytorch_model.bin"), map_location="cpu")
        # mdl should be nn.Module
        self.inner = mdl

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        start_positions=None,
        end_positions=None,
        **kwargs
    ):
        start_prob, end_prob = self.inner(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask
        )  # [B, L], [B, L]
        start_logits = start_prob
        end_logits = end_prob

        loss = None
        if start_positions is not None and end_positions is not None:
            # standard CE over token positions
            loss_fn = nn.CrossEntropyLoss()
            loss = (loss_fn(start_logits, start_positions) + loss_fn(end_logits, end_positions)) / 2.0

        return QuestionAnsweringModelOutput(
            loss=loss,
            start_logits=start_logits,
            end_logits=end_logits
        )

def latest_checkpoint_path(base_dir: str):
    if not os.path.isdir(base_dir):
        return None
    ckpts = [d for d in os.listdir(base_dir) if re.match(r"^checkpoint-\d+$", d)]
    if not ckpts:
        return None
    ckpts.sort(key=lambda d: int(d.split("-")[-1]))
    return os.path.join(base_dir, ckpts[-1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, help="")
    ap.add_argument("--train_processed", type=str, required=True)
    ap.add_argument("--valid_processed", type=str, required=True)
    ap.add_argument("--output_dir", type=str, default="ckpts/")
    ap.add_argument("--seed", type=int, default=42)

    # HPs
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--train_bs", type=int, default=8)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--logging_steps", type=int, default=50)
    ap.add_argument("--resume_from", type=str, default=None,
                help="Existing run dir containing checkpoint-*; resume from its latest checkpoint.")
    args = ap.parse_args()

    seed_everything(args.seed)

    # timestamped output
    start_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.resume_from:
        run_dir = args.resume_from if os.path.isdir(args.resume_from) else args.output_dir
    else:
        run_dir = os.path.join(args.output_dir, f"{args.model_name}_{start_stamp}")
    os.makedirs(run_dir, exist_ok=True)

    # tokenizer
    tok_name = args.model_name 
    tokenizer = get_tokenizer(tok_name)

    # model (either ERNIE QA head or UIE wrapper)
    logger.info(f"Loading QA model: {args.model_name}")
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_name)

    # datasets
    train_examples = build_hf_dataset_from_processed(args.train_processed)
    valid_examples = build_hf_dataset_from_processed(args.valid_processed)

    train_feats = train_examples.map(
        lambda b: prepare_train_features(b, tokenizer, args.max_length, args.doc_stride),
        batched=True, remove_columns=train_examples.column_names, desc="Tokenizing train"
    )
    valid_feats = valid_examples.map(
        lambda b: prepare_validation_features(b, tokenizer, args.max_length, args.doc_stride),
        batched=True, remove_columns=valid_examples.column_names, desc="Tokenizing valid"
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    training_args = TrainingArguments(
        output_dir=run_dir,
        eval_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_bs,
        per_device_eval_batch_size=args.eval_bs,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        fp16=args.fp16,
        save_strategy="epoch",
        logging_steps=args.logging_steps,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_feats,
        eval_dataset=valid_feats,
        processing_class=tokenizer,
        data_collator=collator,
    )

    logger.info("Start training ...")
    resume_ckpt = latest_checkpoint_path(run_dir if args.resume_from else run_dir)
    logger.info(f"Resuming from checkpoint: {resume_ckpt}" if resume_ckpt else "No checkpoint found; starting fresh.")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    logger.info("Final eval (span EM)...")
    raw_preds = trainer.predict(valid_feats)
    s, e = raw_preds.predictions
    pred_text = postprocess_qa_predictions_fast(valid_examples, valid_feats, (s, e))

    gold_text = {i: ans["text"][0] for i, ans in zip(valid_examples["id"], valid_examples["answers"])}
    metrics = compute_em(pred_text, gold_text)
    logger.info(f"Validation: EM={metrics['exact_match']:.2f}")

    trainer.save_model(run_dir)
    tokenizer.save_pretrained(run_dir)
    logger.info(f"Saved to {run_dir}")

if __name__ == "__main__":
    main()
