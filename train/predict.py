#!/usr/bin/env python3
"""
train/predict.py
Run ONNX inference for both intent (M1) and NER (M2) models on a JSONL file.
Writes predictions alongside original fields and saves a low_confidence.jsonl.

Usage:
  python3 train/predict.py <input.jsonl> <output.jsonl> [options]

Options:
  --intent-dir   DIR    (default: models/intent_classifier)
  --ner-dir      DIR    (default: models/ner_extractor)
  --conf-thresh  FLOAT  confidence threshold for flagging (default: 0.85)
  --low-conf     PATH   low-confidence output (default: data/low_confidence.jsonl)
  --batch        N      batch size (default: 32)
"""

import argparse
import json
import os
import sys
from typing import Optional

import numpy as np

try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False
    print("WARNING: onnxruntime not installed — cannot run ONNX inference", file=sys.stderr)

from transformers import AutoTokenizer


# ── helpers ──────────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_label_map(model_dir: str, prefix: str) -> dict:
    """Load id2label dict (keys are int-as-strings from JSON → convert to int)."""
    path = os.path.join(model_dir, f"{prefix}_id2label.json")
    with open(path) as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ── Intent inference ─────────────────────────────────────────────────────────

def run_intent_inference(
    rows: list[dict],
    model_dir: str,
    tokenizer,
    id2label: dict,
    batch_size: int = 32,
) -> list[dict]:
    """
    Returns a list of dicts with keys: predicted_intent_label, intent_confidence.
    """
    if not HAS_ORT:
        return [{"predicted_intent_label": "", "intent_confidence": 0.0}] * len(rows)

    session = ort.InferenceSession(
        os.path.join(model_dir, "model.onnx"),
        providers=["CPUExecutionProvider"],
    )

    results = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        texts = [r["text"] for r in batch]

        enc = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="np",
        )
        logits = session.run(
            ["logits"],
            {"input_ids": enc["input_ids"].astype(np.int64),
             "attention_mask": enc["attention_mask"].astype(np.int64)},
        )[0]
        probs = softmax(logits)
        pred_ids = np.argmax(probs, axis=-1)
        confidences = probs[np.arange(len(batch)), pred_ids]

        for pred_id, conf in zip(pred_ids, confidences):
            results.append({
                "predicted_intent_label": id2label[int(pred_id)],
                "intent_confidence": round(float(conf), 4),
            })

    return results


# ── NER inference ────────────────────────────────────────────────────────────

def run_ner_inference(
    rows: list[dict],
    model_dir: str,
    tokenizer,
    id2label: dict,
    batch_size: int = 32,
) -> list[dict]:
    """
    Returns a list of dicts with keys: predicted_ner_labels, ner_confidence.
    predicted_ner_labels is aligned back to word-level (one tag per word token).
    """
    if not HAS_ORT:
        return [{"predicted_ner_labels": ["O"] * len(r.get("tokens", r["text"].split())),
                 "ner_confidence": 0.0} for r in rows]

    session = ort.InferenceSession(
        os.path.join(model_dir, "model.onnx"),
        providers=["CPUExecutionProvider"],
    )

    results = []
    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        batch_tokens = [r.get("tokens", r["text"].split()) for r in batch]

        enc = tokenizer(
            batch_tokens,
            is_split_into_words=True,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="np",
        )
        logits = session.run(
            ["logits"],
            {"input_ids": enc["input_ids"].astype(np.int64),
             "attention_mask": enc["attention_mask"].astype(np.int64)},
        )[0]                                     # (batch, seq, num_labels)

        probs     = softmax(logits)              # (batch, seq, num_labels)
        pred_ids  = np.argmax(probs, axis=-1)    # (batch, seq)

        for b_idx, tokens in enumerate(batch_tokens):
            word_ids = enc.word_ids(batch_index=b_idx)
            word_tags: dict[int, str] = {}
            word_confs: dict[int, float] = {}

            for pos, word_id in enumerate(word_ids):
                if word_id is None:
                    continue
                if word_id in word_tags:
                    # Keep only the first subword prediction per word
                    continue
                tag  = id2label[int(pred_ids[b_idx, pos])]
                conf = float(probs[b_idx, pos, pred_ids[b_idx, pos]])
                word_tags[word_id]  = tag
                word_confs[word_id] = conf

            predicted_labels = [word_tags.get(w, "O") for w in range(len(tokens))]
            avg_conf = float(np.mean([word_confs.get(w, 0.0) for w in range(len(tokens))])) if tokens else 0.0

            results.append({
                "predicted_ner_labels": predicted_labels,
                "ner_confidence": round(avg_conf, 4),
            })

    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("input",  help="Input JSONL file")
    p.add_argument("output", help="Output JSONL file with predictions added")
    p.add_argument("--intent-dir",   default="models/intent_classifier")
    p.add_argument("--ner-dir",      default="models/ner_extractor")
    p.add_argument("--conf-thresh",  type=float, default=0.85)
    p.add_argument("--low-conf",     default="data/low_confidence.jsonl")
    p.add_argument("--batch",        type=int,   default=32)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    rows = load_jsonl(args.input)
    print(f"Loaded {len(rows)} rows from {args.input}")

    intent_id2label = load_label_map(args.intent_dir, "intent")
    ner_id2label    = load_label_map(args.ner_dir,    "ner")

    intent_tokenizer = AutoTokenizer.from_pretrained(args.intent_dir)
    ner_tokenizer    = AutoTokenizer.from_pretrained(args.ner_dir)

    print("Running intent inference…")
    intent_preds = run_intent_inference(rows, args.intent_dir, intent_tokenizer, intent_id2label, args.batch)

    print("Running NER inference…")
    ner_preds = run_ner_inference(rows, args.ner_dir, ner_tokenizer, ner_id2label, args.batch)

    low_conf: list[dict] = []
    out_rows: list[dict] = []

    for row, ip, np_ in zip(rows, intent_preds, ner_preds):
        merged = {**row, **ip, **np_}
        out_rows.append(merged)

        # Flag for regen: low confidence or prediction mismatch on gold fields
        gold_intent = row.get("intent_label", "")
        gold_ner    = row.get("ner_labels", [])
        pred_intent = ip["predicted_intent_label"]
        pred_ner    = np_["predicted_ner_labels"]
        conf_intent = ip["intent_confidence"]
        conf_ner    = np_["ner_confidence"]

        is_intent_wrong   = gold_intent and pred_intent != gold_intent
        is_intent_low     = conf_intent < args.conf_thresh
        is_ner_wrong      = bool(gold_ner) and pred_ner != gold_ner
        is_ner_low        = conf_ner < args.conf_thresh

        if is_intent_wrong or is_intent_low or is_ner_wrong or is_ner_low:
            low_conf.append(merged)

    with open(args.output, "w") as f:
        for row in out_rows:
            f.write(json.dumps(row) + "\n")
    print(f"Predictions written → {args.output}")

    os.makedirs(os.path.dirname(args.low_conf) or ".", exist_ok=True)
    with open(args.low_conf, "w") as f:
        for row in low_conf:
            f.write(json.dumps(row) + "\n")
    print(f"Low-confidence rows → {args.low_conf}  ({len(low_conf)}/{len(rows)} flagged, thresh={args.conf_thresh})")


if __name__ == "__main__":
    main()
