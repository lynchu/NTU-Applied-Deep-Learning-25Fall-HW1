#!/usr/bin/env bash
# Two-phase Chinese QA inference pipeline (MC -> QA)
# Usage (as per TA):
#   bash ./run.sh /path/to/context.json /path/to/test.json /path/to/pred/prediction.csv
#
# Arguments:
#   $1 : path to context.json
#   $2 : path to test.json
#   $3 : path to output CSV (TA may call it prediction.csv)
#
# Command: bash ./run.sh ./dataset/context.json ./dataset/test.json ./outputs/prediction.csv

set -Eeuo pipefail

# set -x

if [ $# -ne 3 ]; then
  echo "[ERROR] Usage: bash ./run.sh /path/to/context.json /path/to/test.json /path/to/pred/prediction.csv"
  exit 1
fi

CTX_JSON="$(readlink -f "$1")"
TEST_JSON="$(readlink -f "$2")"
OUT_PRED="$3"

# MC_MODEL_DIR="Multiple_Choice/ckpts/IDEA-CCNL/Erlangshen-UniMC-DeBERTa-v2-330M-Chinese_20250920_111138/checkpoint-39813"
MC_MODEL_DIR="${MC_MODEL_DIR:-checkpoints/mc}"
# QA_MODEL_DIR="Span_Selection/ckpts/hfl/chinese-electra-180g-large-discriminator_20250921_105844/checkpoint-20757"
QA_MODEL_DIR="${QA_MODEL_DIR:-checkpoints/qa}"

if [ ! -d "$MC_MODEL_DIR" ]; then
  echo "[ERROR] MC model directory not found: $MC_MODEL_DIR"
  exit 2
fi
if [ ! -d "$QA_MODEL_DIR" ]; then
  echo "[ERROR] QA model directory not found: $QA_MODEL_DIR"
  exit 3
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
WORKDIR="run_${STAMP}"
mkdir -p "$WORKDIR"

echo "[INFO] === Phase 1: Build MC test pairs ==="
python3 Multiple_Choice/src/preprocess_mc.py \
  --test "$TEST_JSON" \
  --contexts "$CTX_JSON" \
  --out_test "$WORKDIR/mc_test_pairs.json"

echo "[INFO] === Phase 1: Inference (MC) ==="
python3 Multiple_Choice/src/inference_mc.py \
  --model_dir "$MC_MODEL_DIR" \
  --test_pairs "$WORKDIR/mc_test_pairs.json" \
  --raw_test_json "$TEST_JSON" \
  --out_dir "$WORKDIR"

# Find MC prediction.csv
MC_TEST_DIR="$(ls -dt "$WORKDIR"/test_mc_* 2>/dev/null | head -n 1 || true)"
if [ -z "${MC_TEST_DIR}" ] || [ ! -f "${MC_TEST_DIR}/prediction.csv" ]; then
  echo "[ERROR] MC prediction CSV not found."
  exit 4
fi
MC_PRED_CSV="${MC_TEST_DIR}/prediction.csv"
echo "[INFO] MC predictions: $MC_PRED_CSV"

echo "[INFO] === Phase 2: Inference (QA, consuming MC output) ==="
python3 Span_Selection/src/inference_qa.py \
  --model_dir "$QA_MODEL_DIR" \
  --test_json "$TEST_JSON" \
  --contexts "$CTX_JSON" \
  --mc_pred_csv "$MC_PRED_CSV" \
  --out_dir "$WORKDIR"

# Find QA prediction.csv
QA_TEST_DIR="$(ls -dt "$WORKDIR"/test_qa_* 2>/dev/null | head -n 1 || true)"
if [ -z "${QA_TEST_DIR}" ] || [ ! -f "${QA_TEST_DIR}/prediction.csv" ]; then
  echo "[ERROR] QA prediction CSV not found."
  exit 5
fi
QA_PRE_CSV="${QA_TEST_DIR}/prediction.csv"
echo "[INFO] QA prediction: $QA_PRE_CSV"

OUT_DIR="${OUT_PRED%/*}"
[ "$OUT_DIR" = "$OUT_PRED" ] && OUT_DIR="."
mkdir -p "$OUT_DIR"

# Copy results
cp -f "$QA_PRE_CSV" "$OUT_PRED"

# Also save a sibling submission.csv for safety
SUB_SIBLING="$(dirname "$OUT_PRED")/prediction.csv"
cp -f "$QA_PRE_CSV" "$SUB_SIBLING"

echo "[INFO] Wrote final outputs:"
echo "  - ${OUT_PRED}"
echo "  - ${SUB_SIBLING}"
echo "[INFO] DONE."
