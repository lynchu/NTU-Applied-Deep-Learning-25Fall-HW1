CUDA_VISIBLE_DEVICES='0' python3 ./src/evaluate_qa.py \
  --model_dir ./ckpts/hfl/chinese-electra-180g-large-discriminator_20250921_105844/checkpoint-20757 \
  --valid_processed ./dataset/valid_processed.json \
  --output_dir evals/ \