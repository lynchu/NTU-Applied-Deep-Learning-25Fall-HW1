python -m src.inference_mc \
  --model_dir outputs/mc_checkpoints \
  --test_pairs data/test_mc_pairs.json \
  --raw_test_json data/test.json \
  --out_csv outputs/mc_test_predictions.csv