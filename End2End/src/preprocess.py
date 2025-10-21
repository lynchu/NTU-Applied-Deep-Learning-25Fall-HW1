import argparse
from typing import List, Dict, Any, Tuple
from utils import read_json, write_json, get_logger

logger = get_logger("preprocess_uie")

def concat_paragraphs(paragraphs: List[str]) -> Tuple[str, List[Tuple[int,int]]]:
    """
    Return (concat_text, boundaries)
    boundaries: list of (start_char, end_char) for each paragraph span in concat_text.
    """
    parts = []
    bounds = []
    cur = 0
    for idx, p in enumerate(paragraphs):
        header = f"[P{idx}] "
        s = header + p.strip()
        parts.append(s)
        start = cur
        end = cur + len(s)
        bounds.append((start, end))
        cur = end + 1
    concat = ("\n").join(parts)
    # adjust bounds to include the newline except last
    # simpler: recompute by scanning
    recon = []
    cur = 0
    for idx, p in enumerate(paragraphs):
        s = f"[P{idx}] " + p.strip()
        recon.append((cur, cur+len(s)))
        cur += len(s)
        if idx < len(paragraphs)-1:
            cur += 1  # newline
    return concat, recon

def build_processed_split(contexts_path: str, split_json_path: str, out_path: str):
    contexts = read_json(contexts_path)  # list of strings
    data = read_json(split_json_path)    # list of {id, question, paragraphs, ...}

    out = []
    for ex in data:
        qid = ex["id"]
        q = ex["question"]
        para_ids = ex["paragraphs"]  # 4 ids
        paras = [contexts[i] for i in para_ids]
        concat, bounds = concat_paragraphs(paras)

        item = {
            "id": qid,
            "question": q,
            "context": concat,
            "paragraph_bounds": bounds,   # [(s,e), ...] in concat
        }

        # labels if available
        if "relevant" in ex and "answer" in ex:
            rel_field = ex["relevant"]
            rel_idx = para_ids.index(rel_field)
            gold_para = paras[rel_idx]
            local_start = int(ex["answer"]["start"])
            gold_text = ex["answer"]["text"]
            # Map local start (within gold_para) to absolute start in concat
            abs_start = bounds[rel_idx][0] + len(f"[P{rel_idx}] ") + local_start
            item["answers"] = {"text": [gold_text], "answer_start": [abs_start]}
            item["relevant"] = rel_idx

        out.append(item)

    write_json(out, out_path)
    logger.info(f"Wrote {len(out)} processed items -> {out_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--contexts", required=True, help="path to context.json")
    ap.add_argument("--input_json", required=True, help="train.json or valid.json")
    ap.add_argument("--out_json", required=True, help="where to save processed json")
    args = ap.parse_args()
    build_processed_split(args.contexts, args.input_json, args.out_json)

if __name__ == "__main__":
    main()
