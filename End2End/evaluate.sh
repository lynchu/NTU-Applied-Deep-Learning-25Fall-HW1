#!/usr/bin/env bash
set -e

MODEL_DIR=./ckpts/hfl/chinese-roberta-wwm-ext_20250927_175829/checkpoint-74490
VALID=./dataset/valid_processed.json

python3 src/evaluate.py \
  --model_dir "$MODEL_DIR" \
  --model_name nghuyong/ernie-3.0-base-zh \
  --valid_processed "$VALID" \
  --eval_bs 16
