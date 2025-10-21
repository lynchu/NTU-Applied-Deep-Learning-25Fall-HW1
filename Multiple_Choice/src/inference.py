# src/inference_mc.py
import argparse, os, time, logging
from datetime import datetime
from collections import defaultdict

import pandas as pd
import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    DefaultDataCollator,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
)

from dataset_utils import (
    get_mc_tokenizer,
    build_hf_dataset_from_list,
    prepare_mc_eval_features,
)
from utils import get_logger, read_json

logger = get_logger("inference_mc")

def _aggregate(scores, pooling="max", temperature=1.0):
    """
    Aggregate chunk-level logits for a paragraph into a single score.
    pooling ∈ {"max","mean","lse"}; temperature scales logits before pooling.
    """
    arr = np.array(scores, dtype=np.float32) / max(temperature, 1e-6)
    if arr.size == 0:
        return -1e30
    if pooling == "max":
        return float(arr.max())
    if pooling == "mean":
        return float(arr.mean())
    # lse: log-sum-exp
    m = arr.max()
    return float(m + np.log(np.exp(arr - m).sum()))

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--test_pairs", type=str, required=True)
    ap.add_argument("--raw_test_json", type=str, required=True)
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--eval_bs", type=int, default=64)
    ap.add_argument("--pooling", type=str, default="max", choices=["max", "mean", "lse"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out_dir", type=str, default="outputs",
                    help="Base output dir. Artifacts go to <out_dir>/test_{stamp}/")
    args = ap.parse_args()

    # --- timestamped folder + file logging (same style as evaluate_mc) ---
    start_dt = datetime.now()
    start_stamp = start_dt.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.out_dir, f"test_mc_{start_stamp}")
    os.makedirs(out_dir, exist_ok=True)

    fh = logging.FileHandler(os.path.join(out_dir, "log.txt"), encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(fh)

    t0 = time.perf_counter()
    logger.info(f"[MC] Inference start: {start_dt.isoformat(timespec='seconds')}")
    logger.info(f"Saving artifacts under: {out_dir}")

    # --- model & tokenizer ---
    tokenizer = get_mc_tokenizer(args.model_dir)
    # collator = DefaultDataCollator()
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.eval()
    torch.backends.cudnn.benchmark = True

    # --- load test set and the paragraph orders per question ---
    test_raw = read_json(args.raw_test_json)  # [{id, question, paragraphs:[p0..p3]}, ...]
    qid_to_pid_order = {ex["id"]: ex["paragraphs"] for ex in test_raw}
    num_questions = len(test_raw)

    # --- build features for test pairs ---
    ds_raw = build_hf_dataset_from_list(args.test_pairs)
    ds = ds_raw.map(
        lambda b: prepare_mc_eval_features(b, tokenizer, args.max_length, args.doc_stride),
        batched=True,
        remove_columns=ds_raw.column_names,
        desc="Tokenizing MC test",
        num_proc=4,
    )
    num_features = len(ds)
    logger.info(f"Questions: {num_questions} | Windows(features): {num_features}")

    # --- run forward passes with Trainer for speed/AMP/dataloader niceties ---
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=out_dir,
            per_device_eval_batch_size=args.eval_bs,
            do_eval=True,
            report_to="none",
            dataloader_num_workers=4,
            dataloader_pin_memory=True,
            dataloader_persistent_workers=True,
            fp16=True,                    # safe eval speedup
            eval_accumulation_steps=64,   # reduce host mem
        ),
        eval_dataset=ds,
        tokenizer=tokenizer,
        data_collator=collator,
    )

    preds = trainer.predict(ds)
    logits = preds.predictions  # [num_features, 2] or [num_features]
    pos = logits[:, 1] if logits.ndim == 2 and logits.shape[1] == 2 else logits.squeeze(-1)

    # --- group chunk logits by (qid, pid) ---
    grouped = defaultdict(list)
    for i in range(len(ds)):
        qid, pid = ds[i]["qid"], ds[i]["pid"]
        grouped[(qid, pid)].append(float(pos[i]))

    # --- choose best paragraph per question; map to index 0..3 ---
    rows = []
    for qid, pid_list in qid_to_pid_order.items():
        best_pid, best_score = None, -1e30
        for pid in pid_list:
            score = _aggregate(grouped.get((qid, pid), []), args.pooling, args.temperature)
            if score > best_score:
                best_score, best_pid = score, pid
        pred_index = pid_list.index(best_pid) if best_pid in pid_list else -1
        rows.append({"id": qid, "relevant": pred_index})

    # --- write submission CSV under the timestamped folder ---
    pred_csv_path = os.path.join(out_dir, "prediction.csv")
    pd.DataFrame(rows).to_csv(pred_csv_path, index=False, encoding="utf-8")
    logger.info(f"[MC] wrote test predictions -> {pred_csv_path} | pool={args.pooling}, T={args.temperature}")

    # --- summary footer, same style as evaluate_mc ---
    elapsed_min = (time.perf_counter() - t0) / 60.0
    with open(os.path.join(out_dir, "log.txt"), "a", encoding="utf-8") as f:
        f.write(
            "\n=== SUMMARY ===\n"
            f"Model dir:     {args.model_dir}\n"
            f"Pairs file:    {args.test_pairs}\n"
            f"Raw test json: {args.raw_test_json}\n"
            f"Questions:     {num_questions}\n"
            f"Features:      {num_features}\n"
            f"pooling:       {args.pooling}\n"
            f"temperature:   {args.temperature}\n"
            f"max_length:    {args.max_length}\n"
            f"doc_stride:    {args.doc_stride}\n"
            f"batch_size:    {args.eval_bs}\n"
            f"Elapsed (min): {elapsed_min:.2f}\n"
        )

    end_dt = datetime.now()
    logger.info(f"[MC] Inference COMPLETE. End: {end_dt.isoformat(timespec='seconds')}  Elapsed {elapsed_min:.2f} min.")

if __name__ == "__main__":
    main()
