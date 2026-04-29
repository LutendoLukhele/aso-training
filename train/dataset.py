#!/usr/bin/env python3
"""
train/dataset.py
Shared dataset loaders for intent classification and NER token classification.

Exports:
  load_intent_dataset(train_path, val_path, test_path, model_dir, tokenizer_name)
    -> (DatasetDict, tokenizer, label2id, id2label)

  load_ner_dataset(train_path, val_path, test_path, model_dir, tokenizer_name)
    -> (DatasetDict, tokenizer, label2id, id2label)

Both functions:
  - Build label2id / id2label from the TRAINING split only.
  - Save *_label2id.json and *_id2label.json to model_dir.
  - Return a HuggingFace DatasetDict with "train", "validation", "test" splits.
"""

import json
import os
from pathlib import Path

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

# ── helpers ─────────────────────────────────────────────────────────────────

def _load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _save_label_maps(label2id: dict, id2label: dict, model_dir: str, prefix: str) -> None:
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(model_dir, f"{prefix}_label2id.json"), "w") as f:
        json.dump(label2id, f, indent=2)
    with open(os.path.join(model_dir, f"{prefix}_id2label.json"), "w") as f:
        json.dump(id2label, f, indent=2)


# ── Intent dataset ───────────────────────────────────────────────────────────

def load_intent_dataset(
    train_path: str,
    val_path: str,
    test_path: str,
    model_dir: str,
    tokenizer_name: str = "distilbert-base-uncased",
    max_length: int = 128,
) -> tuple:
    """
    Returns (DatasetDict, tokenizer, label2id, id2label).
    Each example has: input_ids, attention_mask, labels (int).
    """
    train_rows = _load_jsonl(train_path)
    val_rows   = _load_jsonl(val_path)
    test_rows  = _load_jsonl(test_path)

    # Build label map from TRAIN only
    all_labels = sorted(set(r["intent_label"] for r in train_rows))
    label2id = {l: i for i, l in enumerate(all_labels)}
    id2label = {i: l for l, i in label2id.items()}
    _save_label_maps(label2id, id2label, model_dir, "intent")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def _encode(rows: list[dict]) -> Dataset:
        texts  = [r["text"] for r in rows]
        labels = [label2id.get(r["intent_label"], 0) for r in rows]

        enc = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
        enc["labels"] = labels
        return Dataset.from_dict(enc)

    dataset = DatasetDict({
        "train":      _encode(train_rows),
        "validation": _encode(val_rows),
        "test":       _encode(test_rows),
    })
    return dataset, tokenizer, label2id, id2label


# ── NER dataset ──────────────────────────────────────────────────────────────

def _align_labels_with_tokens(
    tokens: list[str],
    ner_labels: list[str],
    tokenizer,
    label2id: dict,
    max_length: int,
) -> dict:
    """
    Tokenise a pre-tokenised sentence and align BIO labels to WordPiece subwords.
    - First subword of a word keeps the original label.
    - Subsequent subwords get -100 (ignored in loss).
    - Special tokens ([CLS], [SEP], padding) get -100.
    """
    enc = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        padding="max_length",
        max_length=max_length,
    )

    word_ids = enc.word_ids()
    aligned = []
    prev_word_id = None

    for word_id in word_ids:
        if word_id is None:
            aligned.append(-100)
        elif word_id != prev_word_id:
            # First subword of this word → real label
            raw_tag = ner_labels[word_id] if word_id < len(ner_labels) else "O"
            aligned.append(label2id.get(raw_tag, label2id.get("O", 0)))
        else:
            # Continuation subword → ignore
            aligned.append(-100)
        prev_word_id = word_id

    enc["labels"] = aligned
    return enc


def load_ner_dataset(
    train_path: str,
    val_path: str,
    test_path: str,
    model_dir: str,
    tokenizer_name: str = "distilbert-base-uncased",
    max_length: int = 128,
) -> tuple:
    """
    Returns (DatasetDict, tokenizer, label2id, id2label).
    Each example has: input_ids, attention_mask, labels (list[int], -100 for ignored).
    """
    train_rows = _load_jsonl(train_path)
    val_rows   = _load_jsonl(val_path)
    test_rows  = _load_jsonl(test_path)

    # Build NER label map from TRAIN only (always include "O" at 0)
    all_tags: set[str] = set()
    for r in train_rows:
        all_tags.update(r.get("ner_labels", []))
    all_tags.discard("O")
    sorted_tags = ["O"] + sorted(all_tags)
    label2id = {t: i for i, t in enumerate(sorted_tags)}
    id2label = {i: t for t, i in label2id.items()}
    _save_label_maps(label2id, id2label, model_dir, "ner")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def _encode(rows: list[dict]) -> Dataset:
        all_input_ids, all_attention_mask, all_labels = [], [], []

        for r in rows:
            tokens     = r.get("tokens", r["text"].split())
            ner_labels = r.get("ner_labels", ["O"] * len(tokens))
            enc = _align_labels_with_tokens(tokens, ner_labels, tokenizer, label2id, max_length)
            all_input_ids.append(enc["input_ids"])
            all_attention_mask.append(enc["attention_mask"])
            all_labels.append(enc["labels"])

        return Dataset.from_dict({
            "input_ids":      all_input_ids,
            "attention_mask": all_attention_mask,
            "labels":         all_labels,
        })

    dataset = DatasetDict({
        "train":      _encode(train_rows),
        "validation": _encode(val_rows),
        "test":       _encode(test_rows),
    })
    return dataset, tokenizer, label2id, id2label
