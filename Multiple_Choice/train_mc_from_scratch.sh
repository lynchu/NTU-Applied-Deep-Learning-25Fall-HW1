python3 src/train_mc.py \
  --model_name IDEA-CCNL/Erlangshen-UniMC-DeBERTa-v2-330M-Chinese \
  --from_scratch \
  --train_pairs dataset/train_mc_pairs.json \
  --valid_pairs dataset/valid_mc_pairs.json \
  --output_dir ckpts \
  --epochs 5 --train_bs 2 --grad_accum 2 --eval_bs 16 \
  --lr 5e-4 --warmup_ratio 0.06 --fp16 \
  --resume_from ckpts/IDEA-CCNL/Erlangshen-UniMC-DeBERTa-v2-330M-Chinese_20250922_183341



