# src/dataset_utils_mc.py

import json
from typing import Dict, List
from datasets import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

def get_mc_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)

def build_hf_dataset_from_list(path: str) -> Dataset:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Dataset.from_list(data)

def prepare_mc_train_features(examples: Dict[str, List],
                              tokenizer: PreTrainedTokenizerBase,
                              max_length: int = 512,
                              doc_stride: int = 128,
                              pad_on_right: bool = True) -> Dict[str, List]:
    tok = tokenizer(
        examples["question" if pad_on_right else "paragraph"],
        examples["paragraph" if pad_on_right else "question"],
        truncation="only_second" if pad_on_right else "only_first",
        max_length=max_length, 
        stride=doc_stride,
        return_overflowing_tokens=True, 
        padding=False,
    )
    sample_map = tok.pop("overflow_to_sample_mapping")
    if "label" in examples:
        tok["labels"] = [int(examples["label"][i]) for i in sample_map]
    tok["pair_id"] = [examples["pair_id"][i] for i in sample_map]
    return tok

def prepare_mc_eval_features(examples: Dict[str, List],
                             tokenizer: PreTrainedTokenizerBase,
                             max_length: int = 512,
                             doc_stride: int = 128,
                             pad_on_right: bool = True) -> Dict[str, List]:
    tok = tokenizer(
        examples["question" if pad_on_right else "paragraph"],
        examples["paragraph" if pad_on_right else "question"],
        truncation="only_second" if pad_on_right else "only_first",
        max_length=max_length, 
        stride=doc_stride,
        return_overflowing_tokens=True, 
        padding=False,
    )
    sample_map = tok.pop("overflow_to_sample_mapping")
    tok["pair_id"] = [examples["pair_id"][i] for i in sample_map]
    tok["qid"]     = [examples["qid"][i] for i in sample_map]
    tok["pid"]     = [examples["pid"][i] for i in sample_map]
    if "label" in examples:
        tok["labels"] = [int(examples["label"][i]) for i in sample_map]
    return tok
