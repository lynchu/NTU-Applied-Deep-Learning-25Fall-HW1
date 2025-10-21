#!/usr/bin/env bash
set -e

PROC=./dataset
OUT=./ckpts

python3 src/train.py \
  --model_name hfl/chinese-roberta-wwm-ext \
  --train_processed "$PROC/train_processed.json" \
  --valid_processed "$PROC/valid_processed.json" \
  --output_dir "$OUT" \
  --epochs 6 \
  --train_bs 8 \
  --eval_bs 16 \
  --fp16 \
  --logging_steps 50 \
  --resume_from ./ckpts/hfl/chinese-roberta-wwm-ext_20250927_175829
