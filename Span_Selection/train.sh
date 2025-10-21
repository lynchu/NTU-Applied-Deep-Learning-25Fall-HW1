python3 ./src/train_qa.py \
  --model_name  hfl/chinese-electra-180g-large-discriminator \
  --train_processed dataset/train_processed.json \
  --valid_processed dataset/valid_processed.json \
  --output_dir ckpts/ \
  --epochs 3 --train_bs 2 --grad_accum 2 --eval_bs 16 --fp16 