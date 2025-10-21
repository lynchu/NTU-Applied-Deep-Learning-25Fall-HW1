# Chinese Extractive Question Answering (Two-Stage Pipeline)

## Project Abstract
This assignment implements a **two-stage Chinese extractive QA pipeline**:

1. **Paragraph Selection (Multiple Choice)**  
   Each question is paired with four candidate paragraphs. The model predicts which one contains the answer, framed as a 4-way classification task.  
   - **Models tested**: `bert-base-chinese` (baseline), `IDEA-CCNL/Erlangshen-UniMC-DeBERTa-v2-330M-Chinese`  
   - **Result**: The DeBERTa-v2 model achieved much higher accuracy than BERT, thanks to disentangled attention and relative positional encoding.

2. **Span Selection (Extractive QA)**  
   Once the correct paragraph is chosen, the model predicts the start and end token indices of the answer span.  
   - **Models tested**: `hfl/chinese-electra-180g-large-discriminator`, `hfl/chinese-macbert-large`  
   - **Result**: ELECTRA achieved the best EM score, benefiting from its replaced-token detection pretraining. MacBERT also performed competitively with whole-word masking.

**Best Pipeline:**  
- **MC**: UniMC-DeBERTa-v2-330M  
- **QA**: Chinese-ELECTRA-180g-large  
- **Leaderboard**: This combination reached a **0.80467 public score** on Kaggle.

---

## Project Structure

```text
.
├── Checkpoints/                 # Downloaded model weights (via download.sh)
│   ├── mc/                      # Paragraph selection model checkpoint
│   └── qa/                      # Span extraction model checkpoint
│
├── Dataset/                     # Provided from TA
│   ├── context.json
│   ├── train.json
│   ├── test.json
│   └── valid.json
│
├── End2End/                     # End-to-end QA baseline implementation
│   ├── src/
│   │   ├── preprocess.py        # Preprocess raw JSON into model-ready format
│   │   ├── dataset_utils.py     # Tokenization, feature conversion
│   │   ├── utils.py             # Logging, IO helpers
│   │   ├── train.py             # Training script
│   │   ├── evaluate.py          # Validation/evaluation loop
│   │   └── inference.py         # Test-time inference
│   ├── preprocess.sh
│   ├── train.sh
│   ├── evaluate.sh
│   └── inference.sh
│
├── Multiple_Choice/              # Paragraph selection phase
│   ├── src/                      (same structure as End2End)
│   │   ├── preprocess.py          
│   │   ├── dataset_utils.py       
│   │   ├── utils.py               
│   │   ├── train.py              
│   │   ├── evaluate.py            
│   │   └── inference.py           
│   ├── preprocess.sh
│   ├── train.sh
│   ├── train_mc_from_scratch.sh  # for Q3
│   ├── evaluate.sh
│   └── inference.sh
│
├── Span_Selection/               # Span selection phase
│   └── src/                      (same structure as End2End)
│
├── run.sh                        # End-to-end pipeline script (MC -> QA inference)
├── download.sh                   # Script to download checkpoints from Google Drive
└── README.md                     # Documentation
```

## How to Recreate the Assignment Results

### 1. Download checkpoints

First, download pretrained model checkpoints (MC + QA) from Google Drive with `download.sh` into the `Checkpoints/` folder:

```bash
bash ./download.sh
```

### 2. Run the full pipeline

Use `run.sh` to run inference on the provided dataset (context.json and test.json):

```bash
bash ./run.sh ./Dataset/context.json ./Dataset/test.json ./outputs/prediction.csv
```

Input:
context.json : paragraph ID → text
test.json : list of {id, question, paragraphs[]}

Output:
./outputs/prediction.csv : final CSV with id,answer

**Reminder: You MUST place files following the above project structure.** 

### 3. Expected runtime

The script completes inference well within 2 hours on a GPU. During execution, logs and intermediate predictions are saved under timestamped folders (run_{timestamp}/). The final **prediction.csv** file for submission is always stored under the outputs/ directory.

After running `bash run.sh ...`, you should see an output directory structure similar to the following:

```text
.
├── outputs/                 
│   └── prediction.csv                      # Final prediction file for submission, same as prediction.csv under test_qa_{qa_timestamp}/
│
├── run_{test_timestamp}/                   # Timestamped folder for this run
│   ├── test_mc_{mc_timestamp}/             # Paragraph selection (MC) test results
│   │   ├── log.txt                         # Log of MC inference (accuracy, timing, etc.)
│   │   └── prediction.csv                  # MC model predictions (selected paragraphs)
│   │
│   ├── test_qa_{qa_timestamp}/             # Span selection (QA) test results
│   │   ├── log.txt                         # Log of QA inference (EM, timing, etc.)
│   │   └── prediction.csv                  # QA model predictions (answer spans)
│   │
│   └── mc_test_pairs.json                  # Intermediate file: reformatted test pairs for MC

```

### Notes

To override model checkpoint locations, set environment variables:
```bash
MC_MODEL_DIR=/path/to/mc QA_MODEL_DIR=/path/to/qa \
bash ./run.sh context.json test.json outputs/prediction.csv
```

All preprocessing, training, and evaluation scripts under `Multiple_Choice/src` and `Span_Selection/src` follow the Hugging Face training loop pattern for reproducibility.
