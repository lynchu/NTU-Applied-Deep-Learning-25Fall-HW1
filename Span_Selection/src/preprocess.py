# src/preprocess.py

import argparse
from typing import Dict, Any, List
from utils import get_logger, read_json, write_json

logger = get_logger("preprocess")


def build_processed(split_path: str, context_path: str) -> List[Dict[str, Any]]:
    """
    From raw split (train/valid) + context.json => list of examples:
      {
        "id": str,
        "question": str,
        "context": str,
        "answers": {"text":[str], "answer_start":[int]}
      }
    """
    raw = read_json(split_path)   # list of dicts
    contexts = read_json(context_path)  # list, index = paragraph ID

    out = []
    for ex in raw:
        qid = ex["id"]
        question = ex["question"]
        relevant = ex["relevant"]  # int paragraph id
        ctx = contexts[relevant]

        ans = ex["answer"]
        ans_text = ans["text"]
        ans_start = ans["start"]

        out.append({
            "id": qid,
            "question": question,
            "context": ctx,
            "answers": {"text": [ans_text], "answer_start": [ans_start]},
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=str, required=True, help="path to train.json")
    ap.add_argument("--valid", type=str, required=True, help="path to valid.json")
    ap.add_argument("--contexts", type=str, required=True, help="path to context.json")
    ap.add_argument("--out_train", type=str, required=True, help="output processed train")
    ap.add_argument("--out_valid", type=str, required=True, help="output processed valid")
    args = ap.parse_args()

    logger.info("Building processed train...")
    train_proc = build_processed(args.train, args.contexts)
    write_json(train_proc, args.out_train)
    logger.info(f"Wrote {len(train_proc)} train examples => {args.out_train}")

    logger.info("Building processed valid...")
    valid_proc = build_processed(args.valid, args.contexts)
    write_json(valid_proc, args.out_valid)
    logger.info(f"Wrote {len(valid_proc)} valid examples => {args.out_valid}")


if __name__ == "__main__":
    main()
