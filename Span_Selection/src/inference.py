# src/inference.py

import argparse
import os
import time
import logging
from datetime import datetime
from typing import List, Dict, Any

import numpy as np
import torch
import pandas as pd
from accelerate import Accelerator
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, DefaultDataCollator, DataCollatorWithPadding
from datasets import Dataset

from Span_Selection.src.dataset_utils import (
    get_tokenizer,
    prepare_validation_features,
    postprocess_qa_predictions,  
)
from utils import get_logger, read_json, write_csv

logger = get_logger("inference_qa")


def _pad_to_width(arr: np.ndarray, width: int, pad_value: float = -100.0) -> np.ndarray:
    if arr.shape[1] == width:
        return arr
    pad = ((0, 0), (0, width - arr.shape[1]))
    return np.pad(arr, pad, mode="constant", constant_values=pad_value)


def _build_chosen_examples(
    test_json_path: str,
    context_json_path: str,
    mc_pred_csv_path: str,
) -> List[Dict[str, Any]]:
    """
    Build ONE (question, chosen_paragraph) example per question using MC predictions.

    Returns a list of dicts with fields: {id, question, context}
    where id is the question id (NOT the pair id).
    """
    tests = read_json(test_json_path)      # [{id, question, paragraphs: [pid0..pid3]}, ...]
    contexts = read_json(context_json_path)  # list/array, indexable by paragraph id
    mc_df = pd.read_csv(mc_pred_csv_path)    # columns: id, relevant (0..3)
    id2idx = {r["id"]: r["relevant"] for _, r in mc_df.iterrows()}

    examples = []
    missing = 0
    for ex in tests:
        qid = ex["id"]
        q = ex["question"]
        par_ids = ex["paragraphs"]  # list of 4 pids

        if qid not in id2idx or id2idx[qid] not in range(len(par_ids)):
            # fallback: pick the first paragraph if MC missing (shouldn't happen)
            chosen_pid = par_ids[0]
            missing += 1
        else:
            chosen_pid = par_ids[id2idx[qid]]

        ctx = contexts[chosen_pid]
        examples.append({
            "id": qid,         # keep original qid; features' example_id will be qid
            "question": q,
            "context": ctx,
        })

    if missing > 0:
        logger.warning(f"[QA] {missing} questions missing MC prediction; fell back to paragraph 0.")
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True, help="path to saved QA model dir (or model name)")
    ap.add_argument("--test_json", type=str, required=True, help="path to test.json")
    ap.add_argument("--contexts", type=str, required=True, help="path to context.json")
    ap.add_argument("--mc_pred_csv", type=str, required=True, help="MC output CSV with columns: id,relevant")
    ap.add_argument("--out_dir", type=str, default="outputs", help="Parent directory for timestamped outputs")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--eval_bs", type=int, default=16)
    args = ap.parse_args()

    # ---- timing/start + file logging ----
    start_dt = datetime.now()
    start_stamp = start_dt.strftime("%Y%m%d_%H%M%S")
    t0 = time.perf_counter()

    test_out_dir = os.path.join(args.out_dir, f"test_qa_{start_stamp}")
    os.makedirs(test_out_dir, exist_ok=True)

    fh = logging.FileHandler(os.path.join(test_out_dir, "log.txt"), encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(fh)

    logger.info(f"[QA] Test inference start: {start_dt.isoformat(timespec='seconds')}")
    logger.info(f"[QA] Using MC predictions from: {args.mc_pred_csv}")

    # ---- Accelerator ----
    mixed_precision = "fp16" 
    accelerator = Accelerator(mixed_precision=mixed_precision)

    # ---- Model/tokenizer ----
    tokenizer = get_tokenizer(args.model_dir)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_dir)
    model.eval()
    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = True

    # ---- Build ONE chosen example per question using MC prediction ----
    chosen_examples = _build_chosen_examples(args.test_json, args.contexts, args.mc_pred_csv)
    qa_ds = Dataset.from_list(chosen_examples)  # fields: id, question, context
    logger.info(f"[QA] Questions: {len(qa_ds)} (one chosen paragraph per question)")

    # ---- Tokenize with sliding windows; keep example_id & offsets ----
    logger.info("[QA] Tokenizing chosen (question, paragraph) pairs...")
    test_features = qa_ds.map(
        lambda batch: prepare_validation_features(
            batch, tokenizer, max_length=args.max_length, doc_stride=args.doc_stride
        ),
        batched=True,
        remove_columns=qa_ds.column_names,
        desc="Tokenizing QA chosen pairs",
    )
    logger.info(f"[QA] Tokenization done. Features(windows): {len(test_features)}")

    # ---- DataLoader (dynamic padding) ----
    features_for_model = test_features.remove_columns(["example_id", "offset_mapping"])
    # collator = DefaultDataCollator()
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    loader = DataLoader(features_for_model, batch_size=args.eval_bs, shuffle=False, collate_fn=collator)
    logger.info(f"[QA] Eval batch size: {args.eval_bs} | Num batches: {len(loader)}")

    # ---- Prepare with accelerator ----
    model, loader = accelerator.prepare(model, loader)

    # ---- Forward passes (same as evaluate_qa) ----
    all_start, all_end = [], []
    logger.info("[QA] Starting prediction (forward passes)...")
    for i, batch in enumerate(loader):
        with torch.no_grad():
            out = model(**batch)
            s = out.start_logits
            e = out.end_logits
            s = accelerator.gather_for_metrics(s).float().cpu().numpy()
            e = accelerator.gather_for_metrics(e).float().cpu().numpy()
            all_start.append(s)
            all_end.append(e)
        if (i + 1) % 50 == 0:
            logger.info(f"  Predicted {i+1}/{len(loader)} batches...")

    if not all_start:
        logger.error("[QA] No batches were processed. Check your features/loader.")
        return

    logger.info("[QA] Prediction finished. Concatenating logits...")
    max_len = max(x.shape[1] for x in all_start)
    start_logits = np.concatenate([_pad_to_width(x, max_len) for x in all_start], axis=0)
    end_logits   = np.concatenate([_pad_to_width(x, max_len) for x in all_end],   axis=0)
    logger.info(f"[QA] Concatenation done. start_logits shape: {start_logits.shape}, end_logits shape: {end_logits.shape}")

    # ---- Vectorized post-processing → id -> text ----
    logger.info("[QA] Starting post-processing (span decoding)...")
    pred_text = postprocess_qa_predictions(
        examples=qa_ds,
        features=test_features,
        raw_predictions=(start_logits, end_logits),
    )
    logger.info("[QA] Post-processing finished.")

    # ---- Write submission (id, answer) and report ----
    submission_path = os.path.join(test_out_dir, "prediction.csv")
    rows = [{"id": qid, "answer": pred_text.get(qid, "")} for qid in qa_ds["id"]]
    write_csv(rows, submission_path, fieldnames=["id", "answer"])
    logger.info(f"[QA] Wrote submission with {len(rows)} rows -> {submission_path}")

    # timing / footer
    elapsed_s = time.perf_counter() - t0
    end_dt = datetime.now()
    logger.info(f"[QA] Test end:        {end_dt.isoformat(timespec='seconds')}")
    logger.info(f"[QA] Total test time: {elapsed_s/60.0:.2f} minutes")

    report_txt = os.path.join(test_out_dir, "log.txt")
    with open(report_txt, "a", encoding="utf-8") as f:
        f.write(
            "\n"
            "Span Selection Test Inference Report (Chosen Paragraphs)\n"
            "=======================================================\n"
            f"Start time:         {start_dt.isoformat(timespec='seconds')}\n"
            f"End time:           {end_dt.isoformat(timespec='seconds')}\n"
            f"Elapsed (seconds):  {elapsed_s:.2f}\n"
            f"Elapsed (minutes):  {elapsed_s/60.0:.2f}\n"
            "\n"
            f"Model dir:          {args.model_dir}\n"
            f"Test file:          {args.test_json}\n"
            f"Contexts file:      {args.contexts}\n"
            f"MC preds (csv):     {args.mc_pred_csv}\n"
            f"Questions:          {len(qa_ds)}\n"
            f"Features (windows): {len(test_features)}\n"
            f"Batch size:         {args.eval_bs}\n"
            f"max_length:         {args.max_length}\n"
            f"doc_stride:         {args.doc_stride}\n"
            f"Submission:         {submission_path}\n"
        )
    logger.info(f"[QA] Saved test report: {report_txt}")
    logger.info("[QA] Inference COMPLETE.")


if __name__ == "__main__":
    main()
