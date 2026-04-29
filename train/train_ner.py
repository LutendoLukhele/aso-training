#!/usr/bin/env python3
"""
train/train_ner.py
Fine-tune DistilBERT or MobileBERT on ASO NER token classification.
Saves best checkpoint + ONNX export to models/ner_extractor/.

Usage:
  python3 train/train_ner.py [options]

Options:
  --model   distilbert-base-uncased | google/mobilebert-uncased  (default: distilbert)
  --epochs  N      (default: 5)
  --batch   N      (default: 32)
  --lr      FLOAT  (default: 2e-5)
  --output  DIR    (default: models/ner_extractor)
  --data    DIR    (default: data)
  --sample  N      smoke-test mode
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from transformers import (
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorForTokenClassification,
    set_seed,
)

try:
    from seqeval.metrics import classification_report as seq_report
    from seqeval.metrics import f1_score as seq_f1
    HAS_SEQEVAL = True
except ImportError:
    HAS_SEQEVAL = False

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from train.dataset import load_ner_dataset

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
    p.add_argument("--output",  default="models/ner_extractor")
    p.add_argument("--data",    default="data")
    p.add_argument("--sample",  type=int,   default=None)
    p.add_argument("--seed",    type=int,   default=42)
    return p.parse_args()


def make_compute_metrics(id2label: dict):
    """Returns a compute_metrics fn closed over the id2label map."""

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)          # (batch, seq)

        true_seqs, pred_seqs = [], []
        for pred_row, label_row in zip(preds, labels):
            true_tags, pred_tags = [], []
            for p_id, l_id in zip(pred_row, label_row):
                if l_id == -100:
                    continue
                true_tags.append(id2label[int(l_id)])
                pred_tags.append(id2label[int(p_id)])
            true_seqs.append(true_tags)
            pred_seqs.append(pred_tags)

        if HAS_SEQEVAL:
            f1 = seq_f1(true_seqs, pred_seqs, zero_division=0)
            return {"seqeval_f1": f1}

        # Fallback: token-level F1 (ignores O tags)
        flat_true = [t for seq in true_seqs for t in seq if t != "O"]
        flat_pred = [p for seq, pred in zip(true_seqs, pred_seqs) for p, t in zip(pred, seq) if t != "O"]
        if not flat_true:
            return {"token_f1": 0.0}
        tp = sum(p == t for p, t in zip(flat_pred, flat_true))
        f1 = tp / len(flat_true)
        return {"token_f1": round(f1, 4)}

    return compute_metrics


def export_onnx(model, tokenizer, output_dir: str) -> None:
    print("\nExporting to ONNX…")
    model.eval()
    dummy = tokenizer(
        ["hello", "world"],
        is_split_into_words=True,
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

    dataset, tokenizer, label2id, id2label = load_ner_dataset(
        train_path, val_path, test_path,
        model_dir=args.output,
        tokenizer_name=model_name,
    )

    if args.sample:
        for split in dataset:
            dataset[split] = dataset[split].select(range(min(args.sample, len(dataset[split]))))

    num_labels = len(label2id)
    print(f"NER tags: {num_labels}  |  train={len(dataset['train'])}  val={len(dataset['validation'])}")

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    # MobileBERT has different classifier head naming; HF handles this automatically via ignore_mismatched_sizes
    if "mobilebert" in model_name.lower():
        model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            id2label=id2label,
            label2id=label2id,
            ignore_mismatched_sizes=True,
        )

    data_collator = DataCollatorForTokenClassification(tokenizer)

    use_fp16 = torch.cuda.is_available()
    metric_name = "seqeval_f1" if HAS_SEQEVAL else "token_f1"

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
        metric_for_best_model=metric_name,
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
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=make_compute_metrics(id2label),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()

    print("\n=== Test set evaluation ===")
    results = trainer.evaluate(dataset["test"])
    for k, v in results.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Seqeval full report from test set predictions
    if HAS_SEQEVAL:
        raw_preds = trainer.predict(dataset["test"])
        preds = np.argmax(raw_preds.predictions, axis=-1)
        labels = raw_preds.label_ids

        true_seqs, pred_seqs = [], []
        for pred_row, label_row in zip(preds, labels):
            true_tags, pred_tags = [], []
            for p_id, l_id in zip(pred_row, label_row):
                if l_id == -100:
                    continue
                true_tags.append(id2label[int(l_id)])
                pred_tags.append(id2label[int(p_id)])
            true_seqs.append(true_tags)
            pred_seqs.append(pred_tags)

        print("\n=== seqeval classification report ===")
        print(seq_report(true_seqs, pred_seqs, zero_division=0))

    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)

    meta = {"model": model_name, "num_labels": num_labels, "test_results": results}
    with open(os.path.join(args.output, "train_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    export_onnx(model, tokenizer, args.output)
    print(f"\nDone.  Checkpoint + ONNX → {args.output}/")


if __name__ == "__main__":
    main()
