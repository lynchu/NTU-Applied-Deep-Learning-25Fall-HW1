#!/bin/bash
python3 ./src/preprocess.py \
  --train ../Dataset/train.json \
  --valid ../Dataset/valid.json \
  --contexts ../Dataset/context.json \
  --out_train ../Dataset/train_processed.json \
  --out_valid ../Dataset/valid_processed.json