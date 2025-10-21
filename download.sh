#!/usr/bin/env bash
# Download dataset.zip (contains context.json + test.json) and trained MC/QA checkpoints from Google Drive.
# Usage:
#   bash ./download.sh
#
# Provide either full Drive share URLs or FILE_ID strings below.

set -Eeuo pipefail

### ---- USER: PUT YOUR LINKS/IDs HERE ----
DATASET_ZIP_URL="https://drive.google.com/drive/folders/1i4a3aa6-w2o8yorFzK9Pcdl98rpMnSHE?usp=sharing"  
MC_ZIP_URL="https://drive.google.com/file/d/1oNe2VpmRvAZUpe7O5ERt8qC40tNKxbcz/view?usp=sharing"
QA_ZIP_URL="https://drive.google.com/file/d/192-z6fa9AHixnnHJVL6oNNgS2Z5uMX9y/view?usp=sharing"
### --------------------------------------

DATA_DIR="dataset"
CKPT_ROOT="checkpoints"
MC_DIR="$CKPT_ROOT/mc"
QA_DIR="$CKPT_ROOT/qa"

# --- Dependencies ---
need() { command -v "$1" >/dev/null 2>&1 || { echo "[ERROR] '$1' not found. Please install it."; exit 1; }; }
need gdown
need unzip

mkdir -p "$DATA_DIR" "$MC_DIR" "$QA_DIR"

TMP_DIR="$(mktemp -d)"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

echo "[INFO] Downloading dataset.zip (context.json + test.json)..."
gdown -q -O "$TMP_DIR/dataset.zip" "$DATASET_ZIP_URL"

echo "[INFO] Extracting dataset.zip..."
unzip -oq "$TMP_DIR/dataset.zip" -d "$TMP_DIR/dataset_unzip"

# Helper: copy a file from an arbitrary nested dir if present
copy_one() {
  local name="$1"
  local found
  found="$(find "$TMP_DIR/dataset_unzip" -type f -iname "$name" -print -quit || true)"
  if [[ -n "$found" ]]; then
    cp -f "$found" "$DATA_DIR/$name"
    echo "  - placed $DATA_DIR/$name"
  else
    echo "[WARN] '$name' not found inside dataset.zip."
  fi
}

copy_one "context.json"
copy_one "test.json"

# Sanity check
missing=0
[[ -f "$DATA_DIR/context.json" ]] || { echo "[ERROR] context.json missing after extraction."; missing=1; }
[[ -f "$DATA_DIR/test.json" ]]    || { echo "[ERROR] test.json missing after extraction.";    missing=1; }
if [[ $missing -ne 0 ]]; then
  echo "[HINT] Ensure dataset.zip contains these files (optionally inside a subfolder)."
  exit 1
fi

echo "[INFO] Downloading MC/QA checkpoint zips..."
gdown -q -O "$TMP_DIR/mc.zip" "$MC_ZIP_URL"
gdown -q -O "$TMP_DIR/qa.zip" "$QA_ZIP_URL"

echo "[INFO] Extracting MC checkpoint..."
unzip -oq "$TMP_DIR/mc.zip" -d "$MC_DIR"
echo "[INFO] Extracting QA checkpoint..."
unzip -oq "$TMP_DIR/qa.zip" -d "$QA_DIR"

# If the unzip created a single nested dir, flatten it (move its contents up one level)
flatten_dir() {
  local d="$1"
  # count first-level entries excluding . and ..
  mapfile -t entries < <(find "$d" -mindepth 1 -maxdepth 1 -printf '%P\n')
  if [[ ${#entries[@]} -eq 1 && -d "$d/${entries[0]}" ]]; then
    local inner="$d/${entries[0]}"
    shopt -s dotglob nullglob
    mv -f "$inner"/* "$d"/
    rmdir "$inner" || true
    shopt -u dotglob nullglob
    echo "  - Flattened nested directory in '$d'"
  fi
}

flatten_dir "$MC_DIR"
flatten_dir "$QA_DIR"

# Optional sanity checks for HF-style checkpoints
check_hf_dir() {
  local d="$1"
  local ok=0
  [[ -f "$d/config.json" ]] && ok=1 || echo "[WARN] '$d' missing config.json"
  if ! ls "$d"/pytorch_model*.bin >/dev/null 2>&1 && ! ls "$d"/model.safetensors >/dev/null 2>&1; then
    echo "[WARN] '$d' missing model weights (pytorch_model*.bin or model.safetensors)"
  else
    ok=1
  fi
  if [[ ! -f "$d/tokenizer.json" && ! -f "$d/vocab.txt" && ! -f "$d/spiece.model" ]]; then
    echo "[WARN] '$d' missing tokenizer files (tokenizer.json/vocab.txt/spiece.model)"
  fi
  [[ $ok -eq 1 ]] || echo "[HINT] Verify the checkpoint root; you may need to unzip into a deeper folder."
}

echo "[INFO] Verifying checkpoints..."
check_hf_dir "$MC_DIR"
check_hf_dir "$QA_DIR"

echo "[INFO] All artifacts ready:"
echo "  - Dataset: $DATA_DIR/{context.json,test.json}"
echo "  - MC ckpt: $MC_DIR"
echo "  - QA ckpt: $QA_DIR"

echo "[INFO] Next step:"
echo "  bash ./run.sh ./dataset/context.json ./dataset/test.json ./outputs/prediction.csv"

