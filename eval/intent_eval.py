#!/usr/bin/env python3
"""
intent_eval.py
Evaluate intent classification model on test split.
Produces: accuracy, macro/weighted F1, per-label F1, confusion matrix.
"""

import json
import sys
import os
from collections import Counter
from pathlib import Path

# Optional imports — gracefully degrade
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        classification_report,
        confusion_matrix,
    )
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def load_jsonl(path: str) -> list[dict]:
    pairs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def manual_metrics(gold: list[str], pred: list[str]) -> dict:
    """Fallback when sklearn is not installed."""
    labels = sorted(set(gold) | set(pred))
    correct = sum(g == p for g, p in zip(gold, pred))
    accuracy = correct / len(gold) if gold else 0.0

    per_label = {}
    for label in labels:
        tp = sum(1 for g, p in zip(gold, pred) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold, pred) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold, pred) if g == label and p != label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        support = sum(1 for g in gold if g == label)
        per_label[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    macro_f1 = sum(v["f1"] for v in per_label.values()) / len(per_label) if per_label else 0.0
    total = len(gold)
    weighted_f1 = sum(v["f1"] * v["support"] / total for v in per_label.values()) if total else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_label": per_label,
    }


def evaluate_predictions(gold_path: str, pred_path: str | None = None):
    """
    Two modes:
      1. gold_path only — data has both 'intent' and 'predicted_intent' fields
      2. gold_path + pred_path — separate files, matched by line index
    """
    gold_data = load_jsonl(gold_path)

    if pred_path:
        pred_data = load_jsonl(pred_path)
        if len(gold_data) != len(pred_data):
            print(f"ERROR: Gold ({len(gold_data)}) and pred ({len(pred_data)}) line count mismatch")
            sys.exit(1)
        gold_labels = [d["intent_label"] for d in gold_data]
        pred_labels = [d.get("predicted_intent_label", d.get("intent_label", "")) for d in pred_data]
    else:
        gold_labels = [d["intent_label"] for d in gold_data]
        pred_labels = [d["predicted_intent_label"] for d in gold_data]

    print(f"Evaluating {len(gold_labels)} predictions\n")

    if HAS_SKLEARN:
        labels = sorted(set(gold_labels) | set(pred_labels))
        acc = accuracy_score(gold_labels, pred_labels)
        macro = f1_score(gold_labels, pred_labels, average="macro", zero_division=0)
        weighted = f1_score(gold_labels, pred_labels, average="weighted", zero_division=0)

        print(f"Accuracy:    {acc:.4f}")
        print(f"Macro F1:    {macro:.4f}")
        print(f"Weighted F1: {weighted:.4f}")
        print()
        print(classification_report(gold_labels, pred_labels, zero_division=0))

        # Save confusion matrix if numpy available
        if HAS_NUMPY:
            cm = confusion_matrix(gold_labels, pred_labels, labels=labels)
            out_path = os.path.join(os.path.dirname(gold_path) or ".", "confusion_matrix.json")
            with open(out_path, "w") as f:
                json.dump({"labels": labels, "matrix": cm.tolist()}, f, indent=2)
            print(f"Confusion matrix saved to {out_path}")
    else:
        print("(sklearn not installed — using manual metrics)")
        results = manual_metrics(gold_labels, pred_labels)
        print(f"Accuracy:    {results['accuracy']:.4f}")
        print(f"Macro F1:    {results['macro_f1']:.4f}")
        print(f"Weighted F1: {results['weighted_f1']:.4f}")
        print()
        print(f"{'Label':<40} {'P':>6} {'R':>6} {'F1':>6} {'#':>5}")
        print("-" * 65)
        for label, m in sorted(results["per_label"].items()):
            print(f"{label:<40} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {m['support']:>5}")

    # Error analysis: most confused pairs
    print("\n--- Top Confusions ---")
    confusions: Counter = Counter()
    for g, p in zip(gold_labels, pred_labels):
        if g != p:
            confusions[(g, p)] += 1

    for (g, p), count in confusions.most_common(15):
        print(f"  {g} → {p}: {count}")

    if not confusions:
        print("  (no errors)")


def main():
    if len(sys.argv) < 2:
        print("Usage: python intent_eval.py <gold.jsonl> [pred.jsonl]")
        print("  If single file: expects both 'intent_label' and 'predicted_intent_label' fields")
        print("  If two files: matched by line index")
        sys.exit(1)

    gold_path = sys.argv[1]
    pred_path = sys.argv[2] if len(sys.argv) > 2 else None
    evaluate_predictions(gold_path, pred_path)


if __name__ == "__main__":
    main()
