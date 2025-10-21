python3 src/evaluate_mc.py \
  --model_dir ckpts/IDEA-CCNL/Erlangshen-UniMC-DeBERTa-v2-330M-Chinese_20250922_183341/checkpoint-132705 \
  --model_name Erlangshen-UniMC-DeBERTa-v2-330M-Chinese \
  --valid_pairs dataset/valid_mc_pairs.json \
  --output_dir evals/ \