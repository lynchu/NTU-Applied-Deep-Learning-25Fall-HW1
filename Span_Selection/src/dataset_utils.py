# src/dataset_utils.py

from typing import Dict, List, Any, Tuple
from collections import defaultdict
import numpy as np
from datasets import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase
#　An abstract base class in Hugging Face that defines the interface for all tokenizers.
import torch

from utils import normalize_text, exact_match


# ---------- Public API ----------

def get_tokenizer(model_name: str) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(model_name, use_fast=True)


def build_hf_dataset_from_processed(path: str) -> Dataset:
    """
    Expect a JSON list where each item has:
      - id (str)
      - question (str)
      - context (str)
      - answers: {"text": [str], "answer_start": [int]}
    """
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
    """
    Map raw examples to tokenized features with start/end positions.
    """
    # Tokenize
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
    offset_mapping = tokenized.pop("offset_mapping")
    # Each feature is just a sequence of tokens.
    # overflow_to_sample_mapping(feature<->example):[num_features], for each feature (chunk) index, tells which original example it came from.
    # offset_mapping(feature<->token spans):[num_features][num_tokens][2], list of per-token character spans per feature.

    start_positions = []
    end_positions = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][i] # [CLS] at the start for default
        cls_index = input_ids.index(tokenizer.cls_token_id)

        # Identify sequence ids to know which offsets are "context".
        # ach token whether it belongs to the first sequence (question), second (context), or special tokens (None). 
        sequence_ids = tokenized.sequence_ids(i)
        # Get original example index
        sample_index = sample_mapping[i]
        answers = examples["answers"][sample_index]
        # In this dataset, each example has exactly one answer
        answer_starts = answers["answer_start"]
        answer_texts = answers["text"]
        if len(answer_starts) == 0:
            # No answer: point to CLS
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        start_char = answer_starts[0]
        end_char = start_char + len(answer_texts[0])

        # Find the start and end token indices of the "context" in this feature
        idx_start = 0
        while sequence_ids[idx_start] != (1 if pad_on_right else 0):
            idx_start += 1
        idx_end = len(input_ids) - 1
        while sequence_ids[idx_end] != (1 if pad_on_right else 0):
            idx_end -= 1

        # Check the answer is inside the context
        # If the answer is not fully inside the chunk, label CLS
        if not (offsets[idx_start][0] <= start_char and offsets[idx_end][1] >= end_char):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue
        
        # Align answer characters → token indices
        # Move the start token index to the right spot(answer start_char)
        token_start_index = idx_start
        while token_start_index <= idx_end and offsets[token_start_index][0] <= start_char:
            token_start_index += 1
        token_start_index -= 1

        # Move the end token index to the right spot(answer end_char)
        token_end_index = idx_end
        while token_end_index >= idx_start and offsets[token_end_index][1] >= end_char:
            token_end_index -= 1
        token_end_index += 1

        start_positions.append(token_start_index)
        end_positions.append(token_end_index)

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
    """
    Tokenize validation/test examples; keep offset_mapping and example ids
    for later postprocessing.
    """
    tokenized = tokenizer(
        examples["question" if pad_on_right else "context"],
        examples["context" if pad_on_right else "question"],
        truncation="only_second" if pad_on_right else "only_first",
        max_length=max_length,
        stride=doc_stride,
        return_overflowing_tokens=True, # One input example can produce multiple features.
        return_offsets_mapping=True,
        padding="max_length", # high computational cost
        # validation/test tokenization use dynamic padding via DataCollatorWithPadding.
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    tokenized["example_id"] = []

    for i in range(len(tokenized["input_ids"])):
        sample_index = sample_mapping[i]
        tokenized["example_id"].append(examples["id"][sample_index])

        # For question tokens, set offsets to None so we ignore them
        sequence_ids = tokenized.sequence_ids(i)
        offset = tokenized["offset_mapping"][i]
        tokenized["offset_mapping"][i] = [
            (o if sequence_ids[k] == (1 if pad_on_right else 0) else None)
            for k, o in enumerate(offset)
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
) -> Dict[str, str]:
    """
    Vectorized version: converts start/end logits to final text answers per example id.
    ~ drop-in replacement for postprocess_qa_predictions with the same signature.
    """
    all_start_logits, all_end_logits = raw_predictions  # shapes: [num_features, L], [num_features, L]

    # Map example_id -> example row index
    example_id_to_index = {ex_id: i for i, ex_id in enumerate(examples["id"])}

    # Group features per example_id
    features_per_example = defaultdict(list)
    for fi, ex_id in enumerate(features["example_id"]):
        features_per_example[ex_id].append(fi)

    pred = {}

    for ex_id, feat_idxs in features_per_example.items():
        ctx = examples[example_id_to_index[ex_id]]["context"]

        best_text = ""
        best_score = -1e30

        for fi in feat_idxs:
            start_logits = all_start_logits[fi]  # [L]
            end_logits   = all_end_logits[fi]    # [L]
            offsets      = features["offset_mapping"][fi]  # list[(start,end) or None]

            # Indices where token belongs to context (offset is not None)
            valid_idx = np.array([i for i, off in enumerate(offsets) if off is not None], dtype=np.int32)
            if valid_idx.size == 0:
                continue

            # Top-k among valid indices
            # (we take top-k from the filtered arrays; k is min(n_best_size, valid_len))
            k = min(n_best_size, valid_idx.size)
            v_start_logits = start_logits[valid_idx]
            v_end_logits   = end_logits[valid_idx]

            # argsort on valid view, then map back to original token index
            topk_s_local = np.argsort(v_start_logits)[-k:][::-1]
            topk_e_local = np.argsort(v_end_logits)[-k:][::-1]
            topk_s = valid_idx[topk_s_local]  # token indices in original feature
            topk_e = valid_idx[topk_e_local]

            # Build all candidate pairs with broadcasting
            S, E = np.meshgrid(topk_s, topk_e, indexing="ij")  # [k,k] each
            # Mask: start<=end and length within limit and both offsets non-None
            length = E - S + 1
            mask = (S <= E) & (length <= max_answer_length)

            if not np.any(mask):
                continue

            # Score = start_logits + end_logits (broadcast)
            scores = (start_logits[S] + end_logits[E])
            scores = np.where(mask, scores, -1e30)

            # Find best pair (s,e)
            flat_idx = np.argmax(scores)
            si, ei = np.unravel_index(flat_idx, scores.shape)
            s_tok = S[si, ei]
            e_tok = E[si, ei]
            if scores[si, ei] <= -1e29:
                continue

            s_char, e_char = offsets[s_tok][0], offsets[e_tok][1]
            if s_char is None or e_char is None or e_char <= s_char:
                continue

            text = ctx[s_char:e_char]
            score = scores[si, ei]
            if score > best_score:
                best_score = score
                best_text = text

        pred[ex_id] = best_text

    return pred

def compute_em(pred_dict: Dict[str, str], gold_dict: Dict[str, str]) -> Dict[str, float]:
    ems = []
    for k, gold in gold_dict.items():
        pred = pred_dict.get(k, "")
        ems.append(exact_match(pred, gold))
        print(k)
        
    return {
        "exact_match": float(np.mean(ems)) * 100.0
    }
