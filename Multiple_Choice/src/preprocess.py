# src/preprocess_mc.py
import argparse
from typing import Dict, Any, List, Union
from utils import get_logger, read_json, write_json

logger = get_logger("preprocess_mc")

def _ctx_get(contexts: Union[Dict[str, str], Dict[int, str]], pid: int) -> str:
    return contexts[pid]

def build_mc_pairs(split_path: str, context_path: str) -> List[Dict[str, Any]]:
    raw = read_json(split_path)
    contexts = read_json(context_path)
    out = []
    for ex in raw:
        qid, q, rel = ex["id"], ex["question"], int(ex["relevant"])
        for pid in ex["paragraphs"]:
            out.append({
                "pair_id": f"{qid}_{pid}",
                "qid": qid, 
                "pid": pid,
                "question": q,
                "paragraph": _ctx_get(contexts, pid),
                "label": 1 if pid == rel else 0,
            })
    return out

def build_mc_pairs_test(test_path: str, context_path: str) -> List[Dict[str, Any]]:
    raw = read_json(test_path)
    contexts = read_json(context_path)
    out = []
    for ex in raw:
        qid, q = ex["id"], ex["question"]
        for pid in ex["paragraphs"]:
            out.append({
                "pair_id": f"{qid}_{pid}",
                "qid": qid, "pid": pid,
                "question": q,
                "paragraph": _ctx_get(contexts, pid),
            })
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=str)
    ap.add_argument("--valid", type=str)
    ap.add_argument("--test",  type=str)
    ap.add_argument("--contexts", type=str, required=True)
    ap.add_argument("--out_train", type=str)
    ap.add_argument("--out_valid", type=str)
    ap.add_argument("--out_test",  type=str)
    args = ap.parse_args()

    if args.train and args.out_train:
        tr = build_mc_pairs(args.train, args.contexts)
        write_json(tr, args.out_train)
        logger.info(f"Wrote {len(tr)} train pairs -> {args.out_train}")

    if args.valid and args.out_valid:
        va = build_mc_pairs(args.valid, args.contexts)
        write_json(va, args.out_valid)
        logger.info(f"Wrote {len(va)} valid pairs -> {args.out_valid}")

    if args.test and args.out_test:
        te = build_mc_pairs_test(args.test, args.contexts)
        write_json(te, args.out_test)
        logger.info(f"Wrote {len(te)} test pairs -> {args.out_test}")

if __name__ == "__main__":
    main()
