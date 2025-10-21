from typing import Dict, List, Tuple
import numpy as np
from collections import defaultdict
from datasets import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

# --- public API ---

def get_tokenizer(model_name_or_path: str) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)

def build_hf_dataset_from_processed(path: str) -> Dataset:
    import json
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Dataset.from_list(data)

def prepare_train_features(
    examples: Dict[str, List],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
    doc_stride: int = 128,
    pad_on_right: bool = True
) -> Dict[str, List]:
    tokenized = tokenizer(
        examples["question" if pad_on_right else "context"],
        examples["context" if pad_on_right else "question"],
        truncation="only_second" if pad_on_right else "only_first",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )
    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offsets = tokenized.pop("offset_mapping")

    start_positions = []
    end_positions = []
    for i, offset in enumerate(offsets):
        input_ids = tokenized["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)
        sequence_ids = tokenized.sequence_ids(i)
        sample_index = sample_mapping[i]
        answers = examples["answers"][sample_index]
        if len(answers["answer_start"]) == 0:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue
        start_char = answers["answer_start"][0]
        end_char = start_char + len(answers["text"][0])

        # find context span in this feature
        idx_start = 0
        while sequence_ids[idx_start] != (1 if pad_on_right else 0):
            idx_start += 1
        idx_end = len(input_ids) - 1
        while sequence_ids[idx_end] != (1 if pad_on_right else 0):
            idx_end -= 1

        if not (offset[idx_start][0] <= start_char and offset[idx_end][1] >= end_char):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        # move to exact token start/end
        token_start = idx_start
        while token_start <= idx_end and offset[token_start][0] <= start_char:
            token_start += 1
        token_start -= 1

        token_end = idx_end
        while token_end >= idx_start and offset[token_end][1] >= end_char:
            token_end -= 1
        token_end += 1

        start_positions.append(token_start)
        end_positions.append(token_end)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions
    return tokenized

def prepare_validation_features(
    examples: Dict[str, List],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 512,
    doc_stride: int = 128,
    pad_on_right: bool = True
) -> Dict[str, List]:
    
    tokenized = tokenizer(
        examples["question" if pad_on_right else "context"],
        examples["context" if pad_on_right else "question"],
        truncation="only_second" if pad_on_right else "only_first",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",  
    )
    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    tokenized["example_id"] = []
    
    for i in range(len(tokenized["input_ids"])):
        sample_index = sample_mapping[i]
        tokenized["example_id"].append(examples["id"][sample_index])
        sequence_ids = tokenized.sequence_ids(i)
        omap = tokenized["offset_mapping"][i]
        tokenized["offset_mapping"][i] = [
            (o if sequence_ids[k] == (1 if pad_on_right else 0) else None)
            for k, o in enumerate(omap)
        ]
    return tokenized

def postprocess_qa_predictions(
    examples: Dataset,
    features: Dataset,
    raw_predictions: Tuple[np.ndarray, np.ndarray],
    n_best_size: int = 20,
    max_answer_length: int = 30,
) -> Dict[str, str]:
    """
    Convert start/end logits to final text answers per example id.
    """
    all_start_logits, all_end_logits = raw_predictions
    example_id_to_index = {k: i for i, k in enumerate(examples["id"])} # store feature indices per example
    features_per_example = defaultdict(list) # store features per example
    for i, ex_id in enumerate(features["example_id"]):
        features_per_example[ex_id].append(i)

    predictions = {}

    for ex_id, feature_indices in features_per_example.items():
        context = examples[example_id_to_index[ex_id]]["context"] 

        # gather best candidates
        prelim = []
        for fi in feature_indices:
            start_logits = all_start_logits[fi]
            end_logits = all_end_logits[fi]
            offset_mapping = features["offset_mapping"][fi]

            start_indexes = np.argsort(start_logits)[-n_best_size:][::-1]
            end_indexes = np.argsort(end_logits)[-n_best_size:][::-1]

            for s in start_indexes:
                for e in end_indexes:
                    if s > e:
                        continue
                    length = e - s + 1
                    if length > max_answer_length:
                        continue
                    if offset_mapping[s] is None or offset_mapping[e] is None:
                        continue
                    start_char, end_char = offset_mapping[s][0], offset_mapping[e][1]
                    if start_char is None or end_char is None:
                        continue
                    text = context[start_char:end_char]
                    score = start_logits[s] + end_logits[e]
                    prelim.append((score, text))

        if len(prelim) == 0:
            # fallback empty string
            predictions[ex_id] = ""
        else:
            # pick highest score
            best_text = sorted(prelim, key=lambda x: x[0], reverse=True)[0][1]
            predictions[ex_id] = best_text

    return predictions

def postprocess_qa_predictions_fast(
    examples: Dataset,
    features: Dataset,
    raw_predictions: Tuple[np.ndarray, np.ndarray],
    n_best_size: int = 20,
    max_answer_length: int = 30,
):
    all_start, all_end = raw_predictions
    exid2idx = {k: i for i, k in enumerate(examples["id"])}
    feats_per_ex = defaultdict(list)
    for i, ex_id in enumerate(features["example_id"]):
        feats_per_ex[ex_id].append(i)

    preds = {}
    
    for ex_id, fidxs in feats_per_ex.items():
        context = examples[exid2idx[ex_id]]["context"]
        best_text = ""
        best_score = -1e9
        for fi in fidxs:
            s_logits = all_start[fi]
            e_logits = all_end[fi]
            offsets = features["offset_mapping"][fi]
            start_idx = np.argsort(s_logits)[-n_best_size:][::-1]
            end_idx = np.argsort(e_logits)[-n_best_size:][::-1]
            for s in start_idx:
                for e in end_idx:
                    if s > e:
                        continue
                    length = e - s + 1
                    if length > max_answer_length:
                        continue
                    if (offsets[s] is None) or (offsets[e] is None):
                        continue
                    sc = s_logits[s] + e_logits[e]
                    st, en = offsets[s][0], offsets[e][1]
                    if st is None or en is None:
                        continue
                    text = context[st:en]
                    if sc > best_score:
                        best_score = sc
                        best_text = text
        preds[ex_id] = best_text
    return preds

def infer_evidence_index(pred_span_start: int, boundaries: List[Tuple[int,int]]) -> int:
    """
    Given absolute start char of predicted span and paragraph boundaries,
    return paragraph index (0..3). If not inside any, return -1.
    """
    for i, (s,e) in enumerate(boundaries):
        if pred_span_start >= s and pred_span_start < e:
            return i
    return -1
