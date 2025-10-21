# src/evaluate_qa.py
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_float32_matmul_precision("high")

import numpy as np
import os
import argparse
import logging
import time
from datetime import datetime

from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering
from transformers import Trainer, TrainingArguments, DefaultDataCollator, DataCollatorWithPadding

from Span_Selection.src.dataset_utils import (
    get_tokenizer,
    build_hf_dataset_from_processed,
    prepare_validation_features,
    postprocess_qa_predictions,
    compute_em,  
)
from utils import get_logger, write_csv

logger = get_logger("evaluate_qa")

def _pad_to_width(arr: np.ndarray, width: int, pad_value: float = -100.0) -> np.ndarray:
    if arr.shape[1] == width:
        return arr
    pad = ((0, 0), (0, width - arr.shape[1]))
    return np.pad(arr, pad, mode="constant", constant_values=pad_value)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True, help="path to saved model dir")
    ap.add_argument("--model_name", type=str, required=True, help="model name")
    ap.add_argument("--valid_processed", type=str, required=True)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--eval_bs", type=int, default=16)
    ap.add_argument("--output_dir", type=str, default="evals", help="Where to write the timing log txt")
    args = ap.parse_args()

    # ---- timing: start ----
    start_dt = datetime.now()
    start_stamp = start_dt.strftime("%Y%m%d_%H%M%S")
    t0 = time.perf_counter()

    # Create timestamped eval directory (required)
    out_dir = os.path.join(args.output_dir, f"{args.model_name}_{start_stamp}")
    os.makedirs(out_dir, exist_ok=True)

    # Add file handler so logs also go to outputs/evals_{stamp}/log.txt
    fh = logging.FileHandler(os.path.join(out_dir, "log.txt"), encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(fh)
    logger.info(f"Evaluation start: {start_dt.isoformat(timespec='seconds')}")

    # Accelerator
    accelerator = Accelerator(mixed_precision="fp16")

    # Load tokenizer/model (local dir or model name both ok)
    tokenizer = get_tokenizer(args.model_dir)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_dir)
    model.eval()

    # Load processed validation examples (id, question, context, answers)
    valid_examples = build_hf_dataset_from_processed(args.valid_processed)

    # Tokenize into sliding-window features (no labels), keep offsets & example_id
    valid_features = valid_examples.map(
        lambda batch: prepare_validation_features(
            batch, tokenizer, max_length=args.max_length, doc_stride=args.doc_stride
        ),
        batched=True,
        remove_columns=valid_examples.column_names,
        desc="Tokenizing valid",
    )
    logger.info(f"Tokenization done. Examples: {len(valid_examples)}  Features(windows): {len(valid_features)}")

    # Build DataLoader for model inputs (drop example_id/offsets for the model forward)
    features_for_model = valid_features.remove_columns(["example_id", "offset_mapping"])
    # Pad to multiples of 8 → tensor cores (faster on NVIDIA)
    # collator = DefaultDataCollator()
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    loader = DataLoader(features_for_model, batch_size=args.eval_bs, shuffle=False, collate_fn=collator)
    logger.info(f"Eval batch size: {args.eval_bs}  Num batches: {len(loader)}")

    # Prepare with accelerator (device placement, DDP/GPU, amp)
    model, loader = accelerator.prepare(model, loader)

    all_start, all_end = [], []

    # Speed knobs at eval time (safe to bump for speed)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = True  # allow best algo search (eval is deterministic enough)

    # Inference
    logger.info("Starting prediction (forward passes)...")
    for i, batch in enumerate(loader):
        with torch.no_grad():
            outputs = model(**batch)
            s = outputs.start_logits
            e = outputs.end_logits
            # Gather across processes if distributed
            s = accelerator.gather_for_metrics(s).float().cpu().numpy()
            e = accelerator.gather_for_metrics(e).float().cpu().numpy()
            all_start.append(s)
            all_end.append(e)
        if (i + 1) % 50 == 0:
            logger.info(f"  Predicted {i+1}/{len(loader)} batches...")

    logger.info("Prediction finished. Concatenating logits...")
    max_len = max(x.shape[1] for x in all_start)

    # Right-pad and concatenate
    start_logits = np.concatenate([_pad_to_width(x, max_len) for x in all_start], axis=0)
    end_logits   = np.concatenate([_pad_to_width(x, max_len) for x in all_end],   axis=0)
    logger.info(f"Concatenation done. start_logits shape: {start_logits.shape}, end_logits shape: {end_logits.shape}")

    # Postprocess to texts (vectorized)
    logger.info("Starting post-processing (span decoding)...")
    pred_text = postprocess_qa_predictions(
        examples=valid_examples,
        features=valid_features,
        raw_predictions=(start_logits, end_logits),
    )
    logger.info("Post-processing finished.")

    # Compute EM
    gold_text = {ex_id: ans["text"][0] for ex_id, ans in zip(valid_examples["id"], valid_examples["answers"])}
    em_dict = compute_em(pred_text, gold_text)
    em_value = float(em_dict.get("exact_match", 0.0))
    logger.info(f"Validation: EM={em_value:.2f}")

    # Write predictions CSV under timestamped folder
    pred_csv_path = os.path.join(out_dir, "prediction.csv")
    rows = [{"id": i, "pred": pred_text.get(i, ""), "gold": gold_text.get(i, "")} for i in valid_examples["id"]]
    write_csv(rows, pred_csv_path, fieldnames=["id", "pred", "gold"])
    logger.info(f"Wrote predictions CSV: {pred_csv_path}")

     # ---- timing: end & report ----
    elapsed_s = time.perf_counter() - t0
    end_dt = datetime.now()
    logger.info(f"Evaluation end:   {end_dt.isoformat(timespec='seconds')}")
    logger.info(f"Total eval time:  {elapsed_s/60.0:.2f} minutes")

    report_path = os.path.join(out_dir, f"log.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(
            "Span Selection Evaluation Report\n"
            "================================\n"
            f"Start time:         {start_dt.isoformat(timespec='seconds')}\n"
            f"End time:           {end_dt.isoformat(timespec='seconds')}\n"
            f"Elapsed (seconds):  {elapsed_s:.2f}\n"
            f"Elapsed (minutes):  {elapsed_s/60.0:.2f}\n"
            "\n"
            f"Model dir:          {args.model_dir}\n"
            f"Valid file:         {args.valid_processed}\n"
            f"Examples:           {len(valid_examples)}\n"
            f"Features (windows): {len(valid_features)}\n"
            f"Batch size:         {args.eval_bs}\n"
            f"AMP:                {args.amp}\n"
            f"max_length:         {args.max_length}\n"
            f"doc_stride:         {args.doc_stride}\n"
            "\n"
            f"Exact Match (EM):   {em_value:.2f}\n"
        )
    logger.info(f"Saved timing/EM report: {report_path}")
    logger.info("Evaluation COMPLETE.")

if __name__ == "__main__":
    main()

    