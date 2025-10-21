import argparse
import numpy as np
from transformers import AutoModelForQuestionAnswering, DataCollatorWithPadding, TrainingArguments, Trainer
from datasets import Dataset
from utils import read_json, write_csv, get_logger
from dataset_utils import (
    get_tokenizer, prepare_validation_features, postprocess_qa_predictions_fast, infer_evidence_index
)

logger = get_logger("infer_uie")

def concat_with_bounds(paragraphs):
    parts, bounds, cur = [], [], 0
    for idx, p in enumerate(paragraphs):
        s = f"[P{idx}] " + p.strip()
        parts.append(s)
        bounds.append((cur, cur+len(s)))
        cur += len(s) + 1
    text = "\n".join(parts)
    # recompute precise bounds (like in preprocess)
    recon, cur = [], 0
    for idx, p in enumerate(paragraphs):
        s = f"[P{idx}] " + p.strip()
        recon.append((cur, cur+len(s)))
        cur += len(s)
        if idx < len(paragraphs)-1:
            cur += 1
    return text, recon

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--contexts", required=True, help="context.json")
    ap.add_argument("--test_json", required=True, help="test.json")
    ap.add_argument("--out_csv", type=str, default="outputs_e2e/submission.csv")
    ap.add_argument("--debug_csv", type=str, default="outputs_e2e/submission_with_evidence.csv")
    ap.add_argument("--max_length", type=int, default=512)
    ap.add_argument("--doc_stride", type=int, default=128)
    ap.add_argument("--eval_bs", type=int, default=16)
    args = ap.parse_args()

    tokenizer = get_tokenizer(args.model_dir)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model_dir)

    contexts = read_json(args.contexts)
    tests = read_json(args.test_json)

    records = []
    for ex in tests:
        qid = ex["id"]
        q = ex["question"]
        para_ids = ex["paragraphs"]
        paras = [contexts[i] for i in para_ids]
        concat, bounds = concat_with_bounds(paras)
        records.append({"id": qid, "question": q, "context": concat, "paragraph_bounds": bounds})

    ds = Dataset.from_list(records)
    feats = ds.map(
        lambda b: prepare_validation_features(b, tokenizer, args.max_length, args.doc_stride),
        batched=True, remove_columns=ds.column_names, desc="Tokenizing test (E2E)"
    )

    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="outputs_e2e/inf_tmp", per_device_eval_batch_size=args.eval_bs, report_to="none"),
        eval_dataset=feats,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8),
    )
    raw = trainer.predict(feats)
    s, e = raw.predictions
    pred_text = postprocess_qa_predictions_fast(ds, feats, (s, e))

    # evidence (optional): find best start char
    exid2idx = {k: i for i, k in enumerate(ds["id"])}
    feats_per_ex = {}
    for i, ex_id in enumerate(feats["example_id"]):
        feats_per_ex.setdefault(ex_id, []).append(i)

    evidence = {}
    for ex_id, fidxs in feats_per_ex.items():
        best = (-1e9, None)
        for fi in fidxs:
            s_logits, e_logits = s[fi], e[fi]
            offsets = feats["offset_mapping"][fi]
            s_idx = int(np.argmax(s_logits)); e_idx = int(np.argmax(e_logits))
            if s_idx > e_idx:
                s_idx, e_idx = min(s_idx, e_idx), max(s_idx, e_idx)
            if offsets[s_idx] is None or offsets[e_idx] is None:
                continue
            st_char = offsets[s_idx][0]
            score = s_logits[s_idx] + e_logits[e_idx]
            if score > best[0]:
                best = (score, st_char)
        if best[1] is not None:
            bounds = records[exid2idx[ex_id]]["paragraph_bounds"]
            evidence[ex_id] = infer_evidence_index(best[1], bounds)
        else:
            evidence[ex_id] = -1

    # write outputs
    rows = [{"id": r["id"], "answer": pred_text.get(r["id"], "")} for r in records]
    write_csv(rows, args.out_csv, fieldnames=["id", "answer"])
    logger.info(f"Wrote submission: {args.out_csv}")

    rows_dbg = [{"id": r["id"], "answer": pred_text.get(r["id"], ""), "evidence_idx": evidence.get(r["id"], -1)} for r in records]
    write_csv(rows_dbg, args.debug_csv, fieldnames=["id", "answer", "evidence_idx"])
    logger.info(f"Wrote submission+evidence: {args.debug_csv}")

if __name__ == "__main__":
    main()
