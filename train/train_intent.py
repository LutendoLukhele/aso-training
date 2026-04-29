#!/usr/bin/env python3
"""
train/train_intent.py
Fine-tune DistilBERT or MobileBERT on ASO intent classification.
Saves best checkpoint + ONNX export to models/intent_classifier/.

Usage:
  python3 train/train_intent.py [options]

Options:
  --model   distilbert-base-uncased | google/mobilebert-uncased  (default: distilbert)
  --epochs  N      (default: 5)
  --batch   N      (default: 32)
  --lr      FLOAT  (default: 2e-5)
  --output  DIR    (default: models/intent_classifier)
  --data    DIR    (default: data)
  --sample  N      if set, only use N examples per split (smoke-test mode)
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed,
)

# project root on path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from train.dataset import load_intent_dataset

# ── Model aliases ────────────────────────────────────────────────────────────
MODEL_ALIASES = {
    "distilbert": "distilbert-base-uncased",
    "mobilebert": "google/mobilebert-uncased",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model",   default="distilbert",
                   help="Model key (distilbert|mobilebert) or full HF model name")
    p.add_argument("--epochs",  type=int,   default=5)
    p.add_argument("--batch",   type=int,   default=32)
    p.add_argument("--lr",      type=float, default=2e-5)
    p.add_argument("--output",  default="models/intent_classifier")
    p.add_argument("--data",    default="data")
    p.add_argument("--sample",  type=int,   default=None,
                   help="Limit examples per split for smoke-test")
    p.add_argument("--seed",    type=int,   default=42)
    return p.parse_args()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc   = accuracy_score(labels, preds)
    macro = f1_score(labels, preds, average="macro",    zero_division=0)
    wt    = f1_score(labels, preds, average="weighted", zero_division=0)
    return {"accuracy": acc, "macro_f1": macro, "weighted_f1": wt}


def export_onnx(model, tokenizer, output_dir: str, num_labels: int) -> None:
    """Export the fine-tuned model to ONNX."""
    print("\nExporting to ONNX…")
    model.eval()
    dummy = tokenizer(
        "hello world",
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128,
    )
    onnx_path = os.path.join(output_dir, "model.onnx")
    torch.onnx.export(
        model,
        (dummy["input_ids"], dummy["attention_mask"]),
        onnx_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids":      {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits":         {0: "batch"},
        },
        opset_version=14,
    )
    print(f"ONNX saved → {onnx_path}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    model_name = MODEL_ALIASES.get(args.model, args.model)
    print(f"Model:  {model_name}")
    print(f"Output: {args.output}")

    train_path = os.path.join(args.data, "train.jsonl")
    val_path   = os.path.join(args.data, "val.jsonl")
    test_path  = os.path.join(args.data, "test.jsonl")

    dataset, tokenizer, label2id, id2label = load_intent_dataset(
        train_path, val_path, test_path,
        model_dir=args.output,
        tokenizer_name=model_name,
    )

    if args.sample:
        for split in dataset:
            dataset[split] = dataset[split].select(range(min(args.sample, len(dataset[split]))))

    num_labels = len(label2id)
    print(f"Labels: {num_labels}  |  train={len(dataset['train'])}  val={len(dataset['validation'])}")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    use_fp16 = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=args.output,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=64,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=use_fp16,
        logging_steps=100,
        report_to="none",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    # Eval on test split
    print("\n=== Test set evaluation ===")
    results = trainer.evaluate(dataset["test"])
    for k, v in results.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Save the best model + tokenizer to output dir
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)

    # Save training metadata
    meta = {"model": model_name, "num_labels": num_labels, "test_results": results}
    with open(os.path.join(args.output, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ONNX export
    export_onnx(model, tokenizer, args.output, num_labels)
    print(f"\nDone.  Checkpoint + ONNX → {args.output}/")


if __name__ == "__main__":
    main()
