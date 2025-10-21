python3 src/train_mc.py \
  --model_name IDEA-CCNL/Erlangshen-UniMC-DeBERTa-v2-330M-Chinese \
  --train_pairs dataset/train_mc_pairs.json \
  --valid_pairs dataset/valid_mc_pairs.json \
  --output_dir ckpts/ \
  --epochs 3 --train_bs 4 --grad_accum 2 --eval_bs 8 --fp16 --lr 2e-5 \
  --resume_from ./ckpts/IDEA-CCNL/Erlangshen-UniMC-DeBERTa-v2-330M-Chinese_20250920_111138 \
  --from_scratch