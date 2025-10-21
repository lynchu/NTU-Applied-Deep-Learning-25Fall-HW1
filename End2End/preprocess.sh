#!/usr/bin/env bash
set -e

CONTEXT=../Dataset/context.json
TRAIN=../Dataset/train.json
VALID=../Dataset/valid.json
OUTDIR=./processed_e2e

mkdir -p "$OUTDIR"

python3 src/preprocess.py \
  --contexts "$CONTEXT" \
  --input_json "$TRAIN" \
  --out_json "$OUTDIR/train_processed.json"

python3 src/preprocess.py \
  --contexts "$CONTEXT" \
  --input_json "$VALID" \
  --out_json "$OUTDIR/valid_processed.json"
