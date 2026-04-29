#!/usr/bin/env python3
"""
scripts/gen_targeted.py
Generate targeted synthetic training pairs for a specific intent label.
Samples slot values from config/ner-slot-vocab.json and uses template
patterns derived from existing training data for that label.

Usage:
  python3 scripts/gen_targeted.py --label <intent_label> --n <count> [options]

Options:
  --label   LABEL   Intent label to generate pairs for (required)
  --n       N       Number of pairs to generate (default: 50)
  --data    DIR     Directory containing train.jsonl (default: data)
  --config  DIR     Directory containing ner-slot-vocab.json (default: config)
  --output  PATH    Output JSONL path (default: data/regen_<label>_<ts>.jsonl)
"""

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def bio(tokens: list[str], phrase: str, tag: str) -> list[str]:
    """Mark a phrase in a token list with BIO tags."""
    labels = ["O"] * len(tokens)
    phrase_toks = phrase.split()
    for i in range(len(tokens) - len(phrase_toks) + 1):
        if tokens[i:i + len(phrase_toks)] == phrase_toks:
            labels[i] = f"B-{tag}"
            for j in range(1, len(phrase_toks)):
                labels[i + j] = f"I-{tag}"
    return labels


def merge_bio(labels_list: list[list[str]]) -> list[str]:
    """Merge multiple BIO label lists by taking the non-O tag at each position."""
    if not labels_list:
        return []
    merged = labels_list[0][:]
    for other in labels_list[1:]:
        for i, tag in enumerate(other):
            if tag != "O":
                merged[i] = tag
    return merged


def pair(
    text: str, label: str, ner_labels: list[str],
    resolved_params: dict, param_schema: dict,
    plan_template: str, steps: list,
    phase: str = "regen",
) -> dict:
    toks = text.split()
    if len(toks) != len(ner_labels):
        raise ValueError(
            f"Token/tag mismatch: {text!r}\n  toks={toks}\n  tags={ner_labels}"
        )
    return {
        "text":            text,
        "tokens":          toks,
        "ner_labels":      ner_labels,
        "intent_label":    label,
        "resolved_params": resolved_params,
        "param_schema":    param_schema,
        "plan_template":   plan_template,
        "steps":           steps,
        "phase":           phase,
        "axis":            "regen_targeted",
    }


# ── Vocab loading ────────────────────────────────────────────────────────────

def load_vocab(config_dir: str) -> dict[str, list[str]]:
    """Returns {TAG: [values...]} from ner-slot-vocab.json."""
    path = os.path.join(config_dir, "ner-slot-vocab.json")
    with open(path) as f:
        raw = json.load(f)
    return {tag: data["values"] for tag, data in raw["tags"].items()}


# ── Template builder using existing data ────────────────────────────────────

def extract_templates(rows: list[dict], label: str) -> list[dict]:
    """
    Extract sentence structure templates from existing pairs for this label.
    Returns a list of template dicts: {text_template, slots: [(position, tag)]}
    by replacing known slot spans with {TAG} placeholders.
    """
    templates = []
    for row in rows:
        if row.get("intent_label") != label:
            continue
        tokens    = row.get("tokens", row["text"].split())
        ner_tags  = row.get("ner_labels", ["O"] * len(tokens))

        # Build template by replacing BIO spans with {TAG} placeholders
        tpl_tokens: list[str] = []
        slot_tags:  list[str] = []   # which TAG appears at each template slot
        i = 0
        while i < len(tokens):
            tag = ner_tags[i]
            if tag.startswith("B-"):
                entity_type = tag[2:]
                tpl_tokens.append(f"{{{entity_type}}}")
                slot_tags.append(entity_type)
                i += 1
                while i < len(tokens) and ner_tags[i].startswith("I-"):
                    i += 1
            else:
                tpl_tokens.append(tokens[i])
                i += 1

        templates.append({
            "template":  " ".join(tpl_tokens),
            "slot_tags": slot_tags,
            "original":  row,
        })

    return templates


def fill_template(template_str: str, vocab: dict[str, list[str]]) -> tuple[str, dict[str, str]]:
    """
    Replace {TAG} placeholders in a template string with random values from vocab.
    Returns (filled_text, {TAG: sampled_value}).
    """
    slots_used: dict[str, str] = {}
    result = template_str

    # Find all slot placeholders and fill uniquely
    import re
    placeholders = re.findall(r"\{([A-Z_]+)\}", template_str)

    for ph in placeholders:
        values = vocab.get(ph, [])
        if not values:
            continue
        value = random.choice(values)
        slots_used[ph] = value
        result = result.replace(f"{{{ph}}}", value, 1)

    return result, slots_used


def build_pair_from_filled(
    text: str,
    slots_used: dict[str, str],
    label: str,
    original: dict,
) -> dict:
    """Build a training pair from a filled template."""
    tokens = text.split()
    bio_lists: list[list[str]] = [["O"] * len(tokens)]

    for tag, value in slots_used.items():
        labels = bio(tokens, value, tag)
        bio_lists.append(labels)

    ner_labels = merge_bio(bio_lists)

    # Minimal resolved_params + param_schema derived from source pair structure
    resolved_params: dict = {tag: value for tag, value in slots_used.items()}
    param_schema: dict    = original.get("param_schema", {})
    plan_template: str    = original.get("plan_template", label)
    steps: list           = original.get("steps", [])

    try:
        return pair(text, label, ner_labels, resolved_params, param_schema, plan_template, steps)
    except ValueError:
        return None


# ── Main ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--label",   required=True, help="Intent label to target")
    p.add_argument("--n",       type=int, default=50,  help="Number of pairs to generate")
    p.add_argument("--data",    default="data",   help="Data directory")
    p.add_argument("--config",  default="config", help="Config directory")
    p.add_argument("--output",  default=None,
                   help="Output JSONL path (default: data/regen_<label>_<ts>.jsonl)")
    p.add_argument("--seed",    type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    train_path = os.path.join(args.data, "train.jsonl")
    if not os.path.exists(train_path):
        print(f"ERROR: {train_path} not found", file=sys.stderr)
        sys.exit(1)

    train_rows = load_jsonl(train_path)
    label_rows = [r for r in train_rows if r.get("intent_label") == args.label]

    if not label_rows:
        print(f"ERROR: No existing pairs found for label '{args.label}'", file=sys.stderr)
        sys.exit(1)

    vocab     = load_vocab(args.config)
    templates = extract_templates(train_rows, args.label)

    if not templates:
        print(f"ERROR: No templates could be extracted for '{args.label}'", file=sys.stderr)
        sys.exit(1)

    # Determine output path
    if args.output is None:
        safe_label = args.label.replace("__", "").replace("/", "_").lower()
        ts = int(time.time())
        args.output = os.path.join(args.data, f"regen_{safe_label}_{ts}.jsonl")

    generated: list[dict] = []
    attempts  = 0
    max_attempts = args.n * 10

    while len(generated) < args.n and attempts < max_attempts:
        attempts += 1
        tpl = random.choice(templates)

        filled_text, slots_used = fill_template(tpl["template"], vocab)
        if "{" in filled_text:
            # Unfilled placeholder (no vocab entry) — skip
            continue

        p = build_pair_from_filled(filled_text, slots_used, args.label, tpl["original"])
        if p is None:
            continue

        # Deduplicate by text
        if any(prev["text"] == filled_text for prev in generated):
            continue

        generated.append(p)

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    with open(args.output, "w") as f:
        for row in generated:
            f.write(json.dumps(row) + "\n")

    print(f"Written {len(generated)} pairs to {args.output}")


if __name__ == "__main__":
    main()
