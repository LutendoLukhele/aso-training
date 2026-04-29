#!/usr/bin/env python3
"""
train/regen.py
Analyse low_confidence.jsonl, produce a weakness report, and trigger
gen_targeted.py for labels that breach the error-count threshold.

Usage:
  python3 train/regen.py [options]

Options:
  --low-conf     PATH   (default: data/low_confidence.jsonl)
  --report       PATH   (default: data/weakness_report.json)
  --threshold    N      min errors before triggering regen (default: 5)
  --n-pairs      N      pairs to generate per weak label (default: 50)
  --conf-thresh  FLOAT  passed through to gen_targeted.py (default: 0.85)
  --dry-run             print report but do not call gen_targeted
"""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_weakness_report(rows: list[dict]) -> dict:
    """
    For each flagged row compute per-label error counts and top confusion pairs.
    Returns a dict keyed by intent_label with stats.
    """
    error_counts: Counter = Counter()
    confusion_pairs: dict[str, Counter] = defaultdict(Counter)
    ner_error_counts: Counter = Counter()

    for row in rows:
        gold_intent = row.get("intent_label", "")
        pred_intent = row.get("predicted_intent_label", "")
        gold_ner    = row.get("ner_labels", [])
        pred_ner    = row.get("predicted_ner_labels", [])

        if gold_intent and pred_intent and pred_intent != gold_intent:
            error_counts[gold_intent] += 1
            confusion_pairs[gold_intent][pred_intent] += 1

        if gold_ner and pred_ner and gold_ner != pred_ner:
            ner_error_counts[gold_intent] += 1

        # Also count low-confidence rows even if prediction is nominally correct
        if gold_intent and not pred_intent:
            error_counts[gold_intent] += 1

    report: dict = {}
    all_labels = set(error_counts.keys()) | set(ner_error_counts.keys())
    for label in sorted(all_labels):
        report[label] = {
            "intent_errors": error_counts.get(label, 0),
            "ner_errors":    ner_error_counts.get(label, 0),
            "top_confusions": [
                {"predicted": p, "count": c}
                for p, c in confusion_pairs[label].most_common(5)
            ],
        }

    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--low-conf",    default="data/low_confidence.jsonl")
    p.add_argument("--report",      default="data/weakness_report.json")
    p.add_argument("--threshold",   type=int,   default=5,
                   help="Min error count before triggering regen")
    p.add_argument("--n-pairs",     type=int,   default=50,
                   help="Synthetic pairs to generate per weak label")
    p.add_argument("--conf-thresh", type=float, default=0.85)
    p.add_argument("--dry-run",     action="store_true",
                   help="Print report but do not call gen_targeted.py")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    rows = load_jsonl(args.low_conf)
    if not rows:
        print(f"No rows in {args.low_conf} — nothing to do.")
        return

    print(f"Loaded {len(rows)} flagged rows from {args.low_conf}")
    report = build_weakness_report(rows)

    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Weakness report saved → {args.report}")

    # Identify labels to regen
    weak_labels = [
        label for label, stats in report.items()
        if stats["intent_errors"] + stats["ner_errors"] >= args.threshold
    ]

    if not weak_labels:
        print(f"No labels exceed threshold={args.threshold} — no regen triggered.")
        return

    print(f"\nWeak labels ({len(weak_labels)}) triggering regen (threshold ≥ {args.threshold}):")
    for lbl in sorted(weak_labels):
        stats = report[lbl]
        print(f"  {lbl}: intent_errors={stats['intent_errors']} ner_errors={stats['ner_errors']}")

    if args.dry_run:
        print("\n[dry-run] Would call gen_targeted.py for each label above.")
        return

    # Trigger gen_targeted.py for each weak label
    gen_script = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts", "gen_targeted.py")
    generated_files: list[str] = []

    for label in sorted(weak_labels):
        cmd = [
            sys.executable, gen_script,
            "--label", label,
            "--n",     str(args.n_pairs),
        ]
        print(f"\nGenerating {args.n_pairs} pairs for: {label}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  ERROR: {result.stderr.strip()}", file=sys.stderr)
        else:
            print(f"  {result.stdout.strip()}")
            # Extract the output file path from stdout  (gen_targeted prints "Written N pairs to PATH")
            for line in result.stdout.splitlines():
                if "Written" in line and "pairs to" in line:
                    parts = line.split("pairs to")
                    if len(parts) == 2:
                        generated_files.append(parts[1].strip())

    if generated_files:
        print(f"\nGenerated files ({len(generated_files)}):")
        for f in generated_files:
            print(f"  {f}")
        print("\nNext steps:")
        print("  1. Review generated files in data/")
        print("  2. Run: npm run combine && npm run validate")
        print("  3. Re-train: python3 train/train_intent.py && python3 train/train_ner.py")
    else:
        print("No files were generated (all gen_targeted calls may have failed).")


if __name__ == "__main__":
    main()
