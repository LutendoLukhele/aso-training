#!/usr/bin/env python3
"""Quality audit for the combined training corpus."""
import json, random, re
from collections import Counter

pairs = [json.loads(l) for l in open("data/combined.jsonl")]
print(f"Total pairs: {len(pairs)}\n")

# ── 1. Label floor ──────────────────────────────────────────────────
label_counts = Counter(p["intent_label"] for p in pairs)
floor_labels = [(l, n) for l, n in label_counts.items() if n < 80]
if floor_labels:
    print("WARN  Labels below 80 pairs:")
    for l, n in sorted(floor_labels, key=lambda x: x[1]):
        print(f"    {n:3d}  {l}")
else:
    print(f"OK    All {len(label_counts)} labels at or above 80 pairs")

# ── 2. First-word distribution ──────────────────────────────────────
first_words = Counter(p["text"].split()[0].lower() for p in pairs)
total = len(pairs)
print("\nFirst-word distribution (top 15):")
for w, n in first_words.most_common(15):
    print(f"  {n:5d}  {n/total*100:5.1f}%  {w}")
top1_pct = first_words.most_common(1)[0][1] / total * 100
print(f"\n  Top word concentration: {top1_pct:.1f}%  (target < 20%)")

# ── 3. Phase2 sample ────────────────────────────────────────────────
phase2 = [p for p in pairs if p.get("phase") == "phase2_paraphrased"]
random.seed(42)
sample = random.sample(phase2, min(20, len(phase2)))
print(f"\nPhase2 sample 20/{len(phase2)}:")
for p in sample:
    label = p["intent_label"][:26]
    axis = p.get("axis", "?")[:7]
    text = p["text"][:88]
    print(f"  {label:26s} {axis:7s}  {text}")

# ── 4. Grammar checks ───────────────────────────────────────────────
bad_patterns = [
    (r"\bcompose to\b", "compose to"),
    (r"\bwrite to to\b", "write to to"),
    (r"\bcreate to\b", "create to"),
    (r"\bbuild to\b", "build to"),
    (r"\bnavigate to to\b", "navigate to to"),
    (r"\bopen to\b", "open to"),
    (r"\blaunch to\b", "launch to"),
    (r"\bdraft to\b", "draft to"),
]
total_bad = 0
for regex, desc in bad_patterns:
    hits = [p["text"] for p in phase2 if re.search(regex, p["text"], re.I)]
    if hits:
        print(f"\nWARN  '{desc}' pattern ({len(hits)} hits):")
        for h in hits[:4]:
            print(f"    {h}")
        total_bad += len(hits)

if total_bad == 0:
    print("\nOK    No suspicious grammar patterns found in phase2")
else:
    print(f"\nWARN  {total_bad} total suspicious patterns")

# ── 5. Phase2 axis distribution ─────────────────────────────────────
axis_counts = Counter(p.get("axis", "none") for p in phase2)
print("\nPhase2 axis distribution:")
for ax, n in sorted(axis_counts.items()):
    print(f"  {n:5d}  {ax}")
