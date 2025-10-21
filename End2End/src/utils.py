import os, json, csv, random
import logging
import numpy as np
import torch

def get_logger(name="uie"):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(levelname)s] %(name)s: %(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def write_csv(rows, path, fieldnames):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

# --- text normalization + metrics (char level) ---
def normalize_text(s: str) -> str:
    return "".join(str(s).strip())

def exact_match(pred: str, gold: str) -> float:
    return float(normalize_text(pred) == normalize_text(gold))

def char_level_f1(pred: str, gold: str) -> float:
    p = list(normalize_text(pred))
    g = list(normalize_text(gold))
    if len(p) == 0 and len(g) == 0:
        return 1.0
    if len(p) == 0 or len(g) == 0:
        return 0.0
    overlap = 0
    used = [False]*len(g)
    for ch in p:
        for i, gh in enumerate(g):
            if not used[i] and ch == gh:
                used[i] = True
                overlap += 1
                break
    prec = overlap / max(1, len(p))
    rec  = overlap / max(1, len(g))
    if prec + rec == 0:
        return 0.0
    return 2*prec*rec/(prec+rec)

def compute_em(pred_dict, gold_dict):
    ems = []
    for k, g in gold_dict.items():
        p = pred_dict.get(k, "")
        ems.append(exact_match(p, g))
    return {"exact_match": float(np.mean(ems) * 100.0)}
