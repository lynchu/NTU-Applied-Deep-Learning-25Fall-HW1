import os
import argparse
from datetime import datetime
import numpy as np
from transformers import AutoModelForQuestionAnswering, DataCollatorWithPadding, TrainingArguments, Trainer
from dataset_utils import (
    get_tokenizer, build_hf_dataset_from_processed,
    prepare_validation_features, postprocess_qa_predictions, infer_evidence_index
)
from utils import get_logger, compute_em

logger = get_logger("eval_e2e")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--model_name", type=str, required=True)
    ap.add_argument("--valid_processed", required=True)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--eval_bs", type=int, default=16)
    args = ap.parse_args()

    start_dt = datetime.now()
    start_stamp = start_dt.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join("./evals", f"{args.model_name}_{start_stamp}")

    tokenizer = get_tokenizer(args.model_dir)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_dir)

    valid_examples = build_hf_dataset_from_processed(args.valid_processed)
    valid_feats = valid_examples.map(
        lambda b: prepare_validation_features(b, tokenizer, args.max_length, args.doc_stride),
        batched=True, 
        remove_columns=valid_examples.column_names, 
        desc="Tokenizing valid"
    )

    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir=out_dir, per_device_eval_batch_size=args.eval_bs, report_to="none"),
        eval_dataset=valid_feats,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8),
    )
    raw = trainer.predict(valid_feats)
    s, e = raw.predictions
    pred_text = postprocess_qa_predictions(valid_examples, valid_feats, (s, e))

    # EM/F1
    gold_text = {i: ans["text"][0] for i, ans in zip(valid_examples["id"], valid_examples["answers"])}
    m = compute_em(pred_text, gold_text)
    logger.info(f"Answer: EM={m['exact_match']:.2f}  F1={m['f1']:.2f}")

    # Evidence paragraph accuracy
    # We need predicted start positions → recompute best span start char per example
    exid2idx = {k: i for i, k in enumerate(valid_examples["id"])}
    feats_per_ex = {}
    for i, ex_id in enumerate(valid_feats["example_id"]):
        feats_per_ex.setdefault(ex_id, []).append(i)

    start_logits, end_logits = s, e
    evidence_hits, total = 0, 0
    for ex_id, fidxs in feats_per_ex.items():
        context = valid_examples[exid2idx[ex_id]]["context"]
        bounds = valid_examples[exid2idx[ex_id]].get("paragraph_bounds", None)
        if not bounds:
            continue
        best = (-1e9, None)  # (score, start_char)
        for fi in fidxs:
            s_logits = start_logits[fi]
            e_logits = end_logits[fi]
            offsets = valid_feats["offset_mapping"][fi]
            s_idx = int(np.argmax(s_logits))
            e_idx = int(np.argmax(e_logits))
            if s_idx > e_idx:  # quick fix: choose e_idx >= s_idx
                s_idx, e_idx = min(s_idx, e_idx), max(s_idx, e_idx)
            if offsets[s_idx] is None or offsets[e_idx] is None:
                continue
            st_char, en_char = offsets[s_idx][0], offsets[e_idx][1]
            sc = s_logits[s_idx] + e_logits[e_idx]
            if sc > best[0]:
                best = (sc, st_char)
        if best[1] is not None:
            pred_para = infer_evidence_index(best[1], bounds)
            gold_para = valid_examples[exid2idx[ex_id]].get("relevant", -1)
            if pred_para == gold_para:
                evidence_hits += 1
            total += 1

    if total > 0:
        logger.info(f"Evidence paragraph accuracy: {evidence_hits/total*100.0:.2f}%  ({evidence_hits}/{total})")
    else:
        logger.info("No paragraph boundary info to compute evidence accuracy.")

if __name__ == "__main__":
    main()
