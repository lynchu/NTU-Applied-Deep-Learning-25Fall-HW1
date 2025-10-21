python3 ./src/inference.py \
  --model_dir ./ckpts/hfl/chinese-electra-180g-large-discriminator_20250921_105844/checkpoint-20757 \
  --test_json ../Dataset/test.json \
  --contexts ../Dataset/context.json \
  --out_csv outputs/submission.csv