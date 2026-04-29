#!/usr/bin/env python3
"""
ner_eval.py
Evaluate NER extraction model on test split.
Produces: span-level F1 (strict + partial), per-entity-type metrics, error examples.
"""

import json
import sys
import os
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: str) -> list[dict]:
    pairs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


# ── BIO → span extraction ───────────────────────────────────────────
def bio_to_spans(tokens: list[str], tags: list[str]) -> list[tuple[str, int, int, str]]:
    """
    Convert BIO tags to entity spans.
    Returns: list of (entity_type, start_idx, end_idx, text)
    """
    spans = []
    current_type = None
    current_start = -1

    for i, tag in enumerate(tags):
        if tag.startswith("B-"):
            # Close previous span
            if current_type is not None:
                text = " ".join(tokens[current_start:i])
                spans.append((current_type, current_start, i - 1, text))
            current_type = tag[2:]
            current_start = i
        elif tag.startswith("I-"):
            entity_type = tag[2:]
            if current_type != entity_type:
                # Type mismatch — close and start new
                if current_type is not None:
                    text = " ".join(tokens[current_start:i])
                    spans.append((current_type, current_start, i - 1, text))
                current_type = entity_type
                current_start = i
        else:  # O tag
            if current_type is not None:
                text = " ".join(tokens[current_start:i])
                spans.append((current_type, current_start, i - 1, text))
                current_type = None
                current_start = -1

    # Close final span
    if current_type is not None:
        text = " ".join(tokens[current_start:len(tags)])
        spans.append((current_type, current_start, len(tags) - 1, text))

    return spans


# ── Span matching ────────────────────────────────────────────────────
def strict_match(gold_spans, pred_spans) -> tuple[int, int, int]:
    """Exact match: same type + same boundaries."""
    gold_set = {(s[0], s[1], s[2]) for s in gold_spans}
    pred_set = {(s[0], s[1], s[2]) for s in pred_spans}
    tp = len(gold_set & pred_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    return tp, fp, fn


def type_match(gold_spans, pred_spans) -> tuple[int, int, int]:
    """Match if same type and any overlap in boundaries."""
    tp = 0
    matched_pred = set()

    for g in gold_spans:
        g_type, g_start, g_end = g[0], g[1], g[2]
        for j, p in enumerate(pred_spans):
            if j in matched_pred:
                continue
            p_type, p_start, p_end = p[0], p[1], p[2]
            if g_type == p_type and p_start <= g_end and p_end >= g_start:
                tp += 1
                matched_pred.add(j)
                break

    fp = len(pred_spans) - len(matched_pred)
    fn = len(gold_spans) - tp
    return tp, fp, fn


# ── Compute F1 ───────────────────────────────────────────────────────
def compute_f1(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


# ── Main evaluation ─────────────────────────────────────────────────
def evaluate_ner(gold_path: str, pred_path: str | None = None):
    gold_data = load_jsonl(gold_path)

    if pred_path:
        pred_data = load_jsonl(pred_path)
        if len(gold_data) != len(pred_data):
            print(f"ERROR: Gold ({len(gold_data)}) and pred ({len(pred_data)}) line count mismatch")
            sys.exit(1)
    else:
        pred_data = gold_data  # expects both bio_tags and predicted_bio_tags

    # Accumulators
    total_strict = {"tp": 0, "fp": 0, "fn": 0}
    total_partial = {"tp": 0, "fp": 0, "fn": 0}
    per_type_strict: dict[str, dict] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    error_examples: list[dict] = []

    pairs_with_tags = 0

    for i, gold_item in enumerate(gold_data):
        gold_tags = gold_item.get("ner_labels")
        if not gold_tags:
            continue

        tokens = gold_item["text"].split()
        if len(tokens) != len(gold_tags):
            continue  # skip misaligned

        pred_item = pred_data[i]
        pred_tags = pred_item.get("predicted_ner_labels", pred_item.get("ner_labels", []))
        if not pred_tags or len(pred_tags) != len(tokens):
            continue

        pairs_with_tags += 1

        gold_spans = bio_to_spans(tokens, gold_tags)
        pred_spans = bio_to_spans(tokens, pred_tags)

        # Strict
        tp, fp, fn = strict_match(gold_spans, pred_spans)
        total_strict["tp"] += tp
        total_strict["fp"] += fp
        total_strict["fn"] += fn

        # Per-type strict
        all_types = set(s[0] for s in gold_spans) | set(s[0] for s in pred_spans)
        for entity_type in all_types:
            g_typed = [s for s in gold_spans if s[0] == entity_type]
            p_typed = [s for s in pred_spans if s[0] == entity_type]
            tp_t, fp_t, fn_t = strict_match(g_typed, p_typed)
            per_type_strict[entity_type]["tp"] += tp_t
            per_type_strict[entity_type]["fp"] += fp_t
            per_type_strict[entity_type]["fn"] += fn_t

        # Partial
        tp_p, fp_p, fn_p = type_match(gold_spans, pred_spans)
        total_partial["tp"] += tp_p
        total_partial["fp"] += fp_p
        total_partial["fn"] += fn_p

        # Collect errors
        if gold_tags != pred_tags and len(error_examples) < 20:
            error_examples.append({
                "text": gold_item["text"][:100],
                "gold_spans": [(s[0], s[3]) for s in gold_spans],
                "pred_spans": [(s[0], s[3]) for s in pred_spans],
            })

    # ── Report ─────────────────────────────────────────────────────
    print(f"=== NER Evaluation ===")
    print(f"Pairs with BIO tags: {pairs_with_tags}\n")

    strict_metrics = compute_f1(**total_strict)
    partial_metrics = compute_f1(**total_partial)

    print(f"Strict span F1:  P={strict_metrics['precision']:.4f}  R={strict_metrics['recall']:.4f}  F1={strict_metrics['f1']:.4f}")
    print(f"Partial span F1: P={partial_metrics['precision']:.4f}  R={partial_metrics['recall']:.4f}  F1={partial_metrics['f1']:.4f}")

    print(f"\n{'Entity Type':<25} {'P':>6} {'R':>6} {'F1':>6} {'TP':>5} {'FP':>5} {'FN':>5}")
    print("-" * 65)

    for entity_type in sorted(per_type_strict.keys()):
        counts = per_type_strict[entity_type]
        m = compute_f1(counts["tp"], counts["fp"], counts["fn"])
        print(f"{entity_type:<25} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {counts['tp']:>5} {counts['fp']:>5} {counts['fn']:>5}")

    if error_examples:
        print(f"\n--- Error Examples (first {len(error_examples)}) ---")
        for ex in error_examples[:10]:
            print(f"\n  \"{ex['text']}\"")
            print(f"  Gold: {ex['gold_spans']}")
            print(f"  Pred: {ex['pred_spans']}")

    # Save results
    results = {
        "pairs_evaluated": pairs_with_tags,
        "strict": strict_metrics,
        "partial": partial_metrics,
        "per_type": {
            t: compute_f1(c["tp"], c["fp"], c["fn"])
            for t, c in per_type_strict.items()
        },
    }
    out_path = os.path.join(os.path.dirname(gold_path) or ".", "ner_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_path}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python ner_eval.py <gold.jsonl> [pred.jsonl]")
        print("  If single file: expects both 'ner_labels' and 'predicted_ner_labels' fields")
        print("  If two files: matched by line index")
        sys.exit(1)

    gold_path = sys.argv[1]
    pred_path = sys.argv[2] if len(sys.argv) > 2 else None
    evaluate_ner(gold_path, pred_path)


if __name__ == "__main__":
    main()
