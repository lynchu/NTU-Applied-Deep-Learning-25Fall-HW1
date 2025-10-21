python -m src.preprocess_mc \
  --train ../Dataset/train.json \
  --valid ../Dataset/valid.json \
  --test  ../Dataset/test.json \
  --contexts ../Dataset/context.json \
  --out_train data/train_mc_pairs.json \
  --out_valid data/valid_mc_pairs.json \
  --out_test  data/test_mc_pairs.json