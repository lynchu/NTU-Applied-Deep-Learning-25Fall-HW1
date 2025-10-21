#!/usr/bin/env bash
set -e

MODEL_DIR=./ckpts/uie_e2e_20250923_161846/checkpoint-37194
CONTEXT=../Dataset/context.json
TEST=../Dataset/test.json

python3 src/inference.py \
  --model_dir "$MODEL_DIR" \
  --contexts "$CONTEXT" \
  --test_json "$TEST" \
  --out_csv ./outputs/submission.csv \
  --debug_csv ./outputs/submission_with_evidence.csv \
  --eval_bs 16
