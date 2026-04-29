#!/usr/bin/env python3
"""
train/run_cycle.py
Orchestrates the full recursive training cycle:
  1. Combine splits (npm run combine)
  2. Validate BIO alignment (npm run validate)
  3. Train intent model
  4. Train NER model
  5. Run predictions on test split
  6. Evaluate intent + NER
  7. Regen targeted synthetics for weak labels
  8. Ingest new synthetics (npm run combine again)
  9. Repeat up to --max-cycles

Usage:
  python3 train/run_cycle.py [options]

Options:
  --max-cycles   N       Maximum training cycles (default: 3)
  --model        KEY     distilbert | mobilebert (default: distilbert)
  --epochs       N       Training epochs per cycle (default: 5)
  --batch        N       Batch size (default: 32)
  --lr           FLOAT   Learning rate (default: 2e-5)
  --conf-thresh  FLOAT   Low-confidence threshold (default: 0.85)
  --regen-thresh N       Min errors to trigger regen per label (default: 5)
  --regen-pairs  N       Pairs to generate per weak label (default: 50)
  --data         DIR     Data directory (default: data)
  --intent-dir   DIR     Intent model directory (default: models/intent_classifier)
  --ner-dir      DIR     NER model directory (default: models/ner_extractor)
  --results      PATH    Cycle results JSON (default: data/cycle_results.json)
  --dry-run              Trace the pipeline but skip actual training
  --skip-combine         Skip combine/validate steps (data already combined)
  --skip-regen           Skip regen step (pure training loop)
"""

import argparse
import json
import os
import subprocess
import sys
import time


# ── subprocess helpers ───────────────────────────────────────────────────────

def run_cmd(cmd: list[str], label: str, dry_run: bool = False) -> bool:
    """Run a command, stream stdout/stderr, return True on success."""
    print(f"\n{'='*60}")
    print(f"  STEP: {label}")
    print(f"  CMD:  {' '.join(cmd)}")
    print(f"{'='*60}")

    if dry_run:
        print("  [dry-run] skipped")
        return True

    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        print(f"\n  ERROR: '{label}' exited with code {result.returncode}", file=sys.stderr)
        return False
    return True


def run_npm(script: str, dry_run: bool = False) -> bool:
    return run_cmd(["npm", "run", script], script, dry_run)


def run_python(args_list: list[str], label: str, dry_run: bool = False) -> bool:
    return run_cmd([sys.executable] + args_list, label, dry_run)


# ── Result tracking ──────────────────────────────────────────────────────────

def load_results(path: str) -> list[dict]:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


def save_results(path: str, results: list[dict]) -> None:
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


def read_eval_metrics(data_dir: str) -> dict:
    """Read the latest eval results from saved JSON files."""
    metrics: dict = {}

    ner_path = os.path.join(data_dir, "ner_results.json")
    if os.path.exists(ner_path):
        with open(ner_path) as f:
            ner = json.load(f)
        metrics["ner_strict_f1"]  = ner.get("strict",  {}).get("f1",  None)
        metrics["ner_partial_f1"] = ner.get("partial", {}).get("f1",  None)

    # intent eval writes to stdout only; we parse the predictions file for a quick check
    pred_path = os.path.join(data_dir, "test_predictions.jsonl")
    if os.path.exists(pred_path):
        correct, total = 0, 0
        with open(pred_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                gold = d.get("intent_label", "")
                pred = d.get("predicted_intent_label", "")
                if gold:
                    total += 1
                    if gold == pred:
                        correct += 1
        if total > 0:
            metrics["intent_accuracy"] = round(correct / total, 4)

    low_conf_path = os.path.join(data_dir, "low_confidence.jsonl")
    if os.path.exists(low_conf_path):
        with open(low_conf_path) as fh:
            metrics["low_confidence_count"] = sum(1 for l in fh if l.strip())

    return metrics


# ── Cycle orchestration ──────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--max-cycles",   type=int,   default=3)
    p.add_argument("--model",        default="distilbert",
                   help="distilbert | mobilebert")
    p.add_argument("--epochs",       type=int,   default=5)
    p.add_argument("--batch",        type=int,   default=32)
    p.add_argument("--lr",           type=float, default=2e-5)
    p.add_argument("--conf-thresh",  type=float, default=0.85)
    p.add_argument("--regen-thresh", type=int,   default=5)
    p.add_argument("--regen-pairs",  type=int,   default=50)
    p.add_argument("--data",         default="data")
    p.add_argument("--intent-dir",   default="models/intent_classifier")
    p.add_argument("--ner-dir",      default="models/ner_extractor")
    p.add_argument("--results",      default="data/cycle_results.json")
    p.add_argument("--dry-run",      action="store_true")
    p.add_argument("--skip-combine", action="store_true",
                   help="Skip combine+validate (data already prepared)")
    p.add_argument("--skip-regen",   action="store_true",
                   help="Run training loop only, skip regen")
    return p.parse_args()


def main() -> None:
    args  = parse_args()
    dr    = args.dry_run
    train_intent_script = os.path.join("train", "train_intent.py")
    train_ner_script    = os.path.join("train", "train_ner.py")
    predict_script      = os.path.join("train", "predict.py")
    regen_script        = os.path.join("train", "regen.py")

    all_results = load_results(args.results)

    for cycle in range(1, args.max_cycles + 1):
        cycle_start = time.time()
        print(f"\n{'#'*60}")
        print(f"  CYCLE {cycle} / {args.max_cycles}")
        print(f"{'#'*60}")

        cycle_record: dict = {
            "cycle":    cycle,
            "started":  time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model":    args.model,
            "success":  False,
        }

        # ── Step 1: Combine + validate ────────────────────────────────────
        if not args.skip_combine:
            if not run_npm("combine", dr):
                cycle_record["error"] = "combine failed"
                all_results.append(cycle_record)
                save_results(args.results, all_results)
                sys.exit(1)
            if not run_npm("validate", dr):
                cycle_record["error"] = "validate failed"
                all_results.append(cycle_record)
                save_results(args.results, all_results)
                sys.exit(1)
        else:
            print("\n[skip-combine] Skipping combine + validate")

        # ── Step 2: Train intent model ────────────────────────────────────
        ok = run_python([
            train_intent_script,
            "--model",  args.model,
            "--epochs", str(args.epochs),
            "--batch",  str(args.batch),
            "--lr",     str(args.lr),
            "--output", args.intent_dir,
            "--data",   args.data,
        ], "train_intent", dr)
        if not ok:
            cycle_record["error"] = "train_intent failed"
            all_results.append(cycle_record)
            save_results(args.results, all_results)
            sys.exit(1)

        # ── Step 3: Train NER model ───────────────────────────────────────
        ok = run_python([
            train_ner_script,
            "--model",  args.model,
            "--epochs", str(args.epochs),
            "--batch",  str(args.batch),
            "--lr",     str(args.lr),
            "--output", args.ner_dir,
            "--data",   args.data,
        ], "train_ner", dr)
        if not ok:
            cycle_record["error"] = "train_ner failed"
            all_results.append(cycle_record)
            save_results(args.results, all_results)
            sys.exit(1)

        # ── Step 4: Predict on test split ─────────────────────────────────
        test_input  = os.path.join(args.data, "test.jsonl")
        test_output = os.path.join(args.data, "test_predictions.jsonl")
        ok = run_python([
            predict_script,
            test_input, test_output,
            "--intent-dir",  args.intent_dir,
            "--ner-dir",     args.ner_dir,
            "--conf-thresh", str(args.conf_thresh),
            "--low-conf",    os.path.join(args.data, "low_confidence.jsonl"),
        ], "predict", dr)
        if not ok:
            cycle_record["error"] = "predict failed"
            all_results.append(cycle_record)
            save_results(args.results, all_results)
            sys.exit(1)

        # ── Step 5: Evaluate ─────────────────────────────────────────────
        run_python(["eval/intent_eval.py", test_input, test_output], "eval_intent", dr)
        run_python(["eval/ner_eval.py",    test_input, test_output], "eval_ner",    dr)

        # Capture metrics for the results log
        cycle_record["metrics"] = read_eval_metrics(args.data) if not dr else {}

        # ── Step 6: Regen ─────────────────────────────────────────────────
        if not args.skip_regen:
            ok = run_python([
                regen_script,
                "--low-conf",    os.path.join(args.data, "low_confidence.jsonl"),
                "--threshold",   str(args.regen_thresh),
                "--n-pairs",     str(args.regen_pairs),
                "--conf-thresh", str(args.conf_thresh),
            ], "regen", dr)
            if not ok:
                print("  WARNING: regen step failed — continuing anyway", file=sys.stderr)
        else:
            print("\n[skip-regen] Skipping regen")

        elapsed = round(time.time() - cycle_start, 1)
        cycle_record["success"]  = True
        cycle_record["elapsed_s"] = elapsed
        all_results.append(cycle_record)
        save_results(args.results, all_results)

        print(f"\n  Cycle {cycle} complete in {elapsed}s")
        print(f"  Metrics: {cycle_record.get('metrics', {})}")

    print(f"\n{'='*60}")
    print(f"  All {args.max_cycles} cycle(s) complete.")
    print(f"  Results log → {args.results}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
