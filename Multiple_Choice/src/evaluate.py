# src/evaluate_mc.py
import argparse, os, time, logging
from datetime import datetime
from collections import defaultdict
import numpy as np, torch
from transformers import (
    AutoModelForSequenceClassification, 
    DefaultDataCollator,
    DataCollatorWithPadding,
    TrainingArguments, 
    Trainer
)
from dataset_utils import (
    get_mc_tokenizer, build_hf_dataset_from_list, prepare_mc_eval_features
)
from utils import get_logger, read_json, write_csv

logger = get_logger("evaluate_mc")

def _aggregate(scores_for_qid, pooling="max", temperature=1.0):
    """
    Aggregate chunk-level positive logits into one paragraph score.
    pooling ∈ {"max","mean","lse"}; temperature scales logits before pooling.
    """
    arr = np.array(scores_for_qid, dtype=np.float32) / max(temperature, 1e-6)
    if arr.size == 0:
        return -1e30
    if pooling == "max":
        return float(arr.max())
    if pooling == "mean":
        return float(arr.mean())
    # "lse": log-sum-exp (stabilized)
    m = arr.max()
    return float(m + np.log(np.exp(arr - m).sum()))

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--model_name", type=str, required=True, help="model name")
    ap.add_argument("--valid_pairs", type=str, required=True)  # can be valid pairs (has label) or true test pairs
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--eval_bs", type=int, default=64)
    # Post-proc & housekeeping
    ap.add_argument("--pooling", type=str, default="max", choices=["max","mean","lse"])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--output_dir", type=str, default="evals", help="Base output dir. Results go to outputs/evals_{stamp}/")
    args = ap.parse_args()

    # Create timestamped eval folder & attach file logging
    start_dt = datetime.now()
    start_stamp = start_dt.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(args.output_dir, f"{args.model_name}_{start_stamp}")

    os.makedirs(out_dir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(out_dir, "log.txt"), encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(fh)

    t0 = time.perf_counter()
    logger.info(f"[MC] Eval start: {start_dt.isoformat(timespec='seconds')}")
    logger.info(f"Saving artifacts under: {out_dir}")

    tokenizer = get_mc_tokenizer(args.model_dir)
    # data_collator = DefaultDataCollator()
    data_collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    model.eval()
    torch.backends.cudnn.benchmark = True

    raw_pairs = read_json(args.valid_pairs)
    # If this file has labels (valid split), we can compute accuracy
    qid_to_gold_pid = {r["qid"]: r["pid"] for r in raw_pairs if r.get("label", 0) == 1}
    has_gold = len(qid_to_gold_pid) > 0
    logger.info(f"Has gold labels: {has_gold}")

    ds_raw = build_hf_dataset_from_list(args.valid_pairs)
    ds = ds_raw.map(
        lambda b: prepare_mc_eval_features(b, tokenizer, args.max_length, args.doc_stride),
        batched=True, remove_columns=ds_raw.column_names, desc="Tokenizing MC eval", num_proc=4
    )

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
            fp16=True,
            eval_accumulation_steps=64
        ),
        eval_dataset=ds, tokenizer=tokenizer, data_collator=data_collator
    )
    preds = trainer.predict(ds)
    logits = preds.predictions
    pos = logits[:, 1] if logits.shape[1] == 2 else logits.squeeze(-1)

    # Group chunk logits by (qid, pid)
    grouped = defaultdict(list)
    for i in range(len(ds)):
        qid, pid = ds[i]["qid"], ds[i]["pid"]
        grouped[(qid, pid)].append(float(pos[i]))

    # Paragraph scores
    para_scores = {k: _aggregate(v, pooling=args.pooling, temperature=args.temperature) for k, v in grouped.items()}

    # Make per-question decision & build prediction rows
    pred_rows = []     # always: qid, pred_pid, score
    eval_rows = []     # only if gold: add gold_pid and correctness
    correct, total = 0, 0
    qids_seen = set([qid for (qid, _) in grouped.keys()])
    for qid in qids_seen:
        # collect up to 4 candidates for this question
        cand = [(pid, para_scores.get((qid, pid), -1e30)) for (_, pid) in grouped.keys() if _ == qid]
        if not cand:
            continue
        pred_pid, pred_score = max(cand, key=lambda x: x[1])
        pred_rows.append({"qid": qid, "pred_pid": pred_pid, "score": f"{pred_score:.6f}"})
        if has_gold:
            gold_pid = qid_to_gold_pid.get(qid, None)
            ok = int(gold_pid is not None and pred_pid == gold_pid)
            if gold_pid is not None:
                total += 1; correct += ok
                eval_rows.append({
                    "qid": qid,
                    "pred_pid": pred_pid,
                    "gold_pid": gold_pid,
                    "score": f"{pred_score:.6f}",
                    "correct": ok
                })

    # Write prediction CSV under timestamped folder
    pred_csv_path = os.path.join(out_dir, "prediction.csv")
    if has_gold:
        # include eval columns when gold is present
        write_csv(eval_rows, pred_csv_path, fieldnames=["qid","pred_pid","gold_pid","score","correct"])
    else:
        write_csv(pred_rows, pred_csv_path, fieldnames=["qid","pred_pid","score"])
    logger.info(f"[MC] wrote predictions -> {pred_csv_path}")

    # Accuracy if available
    if has_gold and total > 0:
        acc = correct / total
        logger.info(f"[MC] 4-way accuracy: {acc:.4f}  ({correct}/{total}) | pool={args.pooling}, T={args.temperature}")
    else:
        acc = None
        logger.info(f"[MC] (no gold) pool={args.pooling}, T={args.temperature}")

    # Append compact summary to log.txt
    elapsed_min = (time.perf_counter() - t0) / 60.0
    with open(os.path.join(out_dir, "log.txt"), "a", encoding="utf-8") as f:
        f.write("\n=== SUMMARY ===\n"
            f"Model dir:     {args.model_dir}\n"
            f"Pairs file:    {args.valid_pairs}\n"
            f"Has gold:      {has_gold}\n"
            f"pooling:       {args.pooling}\n"
            f"temperature:   {args.temperature}\n"
            f"max_length:    {args.max_length}\n"
            f"doc_stride:    {args.doc_stride}\n"
            f"batch_size:    {args.eval_bs}\n")
        if acc is not None:
            f.write(f"Accuracy:      {acc:.4f}\n")
        f.write(f"Elapsed (min): {elapsed_min:.2f}\n")

    logger.info(f"[MC] Eval COMPLETE. Elapsed {elapsed_min:.2f} min. Logs at {os.path.join(out_dir,'log.txt')}")

if __name__ == "__main__":
    main()
