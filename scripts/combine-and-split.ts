#!/usr/bin/env npx tsx
/**
 * combine-and-split.ts
 * Merges all phase JSONL files → deduplicates → shuffles → splits train/val/test (80/10/10).
 */

import { readFileSync, writeFileSync, existsSync, readdirSync } from "fs";
import { join } from "path";

const DATA_DIR = join(__dirname, "..", "data");

interface TrainingPair {
  text: string;
  intent_label: string;
  ner_labels?: string[];
  source?: string;
  [key: string]: unknown;
}

// ── Collect all JSONL files from data/ ──────────────────────────────
function collectPairs(): TrainingPair[] {
  if (!existsSync(DATA_DIR)) {
    console.error(`Data directory not found: ${DATA_DIR}`);
    process.exit(1);
  }

  const files = readdirSync(DATA_DIR)
    .filter((f) => f.endsWith(".jsonl") && !f.startsWith("train") && !f.startsWith("val") && !f.startsWith("test") && !f.startsWith("combined") && !f.includes("_raw"))
    .sort();

  if (files.length === 0) {
    console.error("No phase JSONL files found in data/");
    process.exit(1);
  }

  const pairs: TrainingPair[] = [];

  for (const file of files) {
    const path = join(DATA_DIR, file);
    const lines = readFileSync(path, "utf-8").split("\n").filter(Boolean);
    let count = 0;
    for (const line of lines) {
      try {
        const obj = JSON.parse(line) as TrainingPair;
        obj.source = obj.source || file.replace(".jsonl", "");
        pairs.push(obj);
        count++;
      } catch {
        console.warn(`Skipping malformed line in ${file}`);
      }
    }
    console.log(`  ${file}: ${count} pairs`);
  }

  return pairs;
}

// ── Deduplicate by (text, intent) ───────────────────────────────────
function deduplicate(pairs: TrainingPair[]): TrainingPair[] {
  const seen = new Set<string>();
  const unique: TrainingPair[] = [];

  for (const p of pairs) {
    const key = `${p.text.toLowerCase().trim()}|||${p.intent_label}`;
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(p);
    }
  }

  return unique;
}

// ── Fisher-Yates shuffle ────────────────────────────────────────────
function shuffle<T>(arr: T[]): T[] {
  const a = [...arr];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// ── Stratified split: maintain label proportions ────────────────────
function stratifiedSplit(
  pairs: TrainingPair[],
  trainRatio = 0.8,
  valRatio = 0.1
): { train: TrainingPair[]; val: TrainingPair[]; test: TrainingPair[] } {
  // Group by intent
  const byIntent = new Map<string, TrainingPair[]>();
  for (const p of pairs) {
    const list = byIntent.get(p.intent_label) || [];
    list.push(p);
    byIntent.set(p.intent_label, list);
  }

  const train: TrainingPair[] = [];
  const val: TrainingPair[] = [];
  const test: TrainingPair[] = [];

  for (const [intent, items] of byIntent) {
    const shuffled = shuffle(items);
    const nTrain = Math.max(1, Math.round(shuffled.length * trainRatio));
    const nVal = Math.max(
      shuffled.length > 2 ? 1 : 0,
      Math.round(shuffled.length * valRatio)
    );

    train.push(...shuffled.slice(0, nTrain));
    val.push(...shuffled.slice(nTrain, nTrain + nVal));
    test.push(...shuffled.slice(nTrain + nVal));

    if (shuffled.length < 3) {
      console.warn(`  ⚠ Intent "${intent}" has only ${shuffled.length} pairs — may be underrepresented`);
    }
  }

  return {
    train: shuffle(train),
    val: shuffle(val),
    test: shuffle(test),
  };
}

// ── Write JSONL ─────────────────────────────────────────────────────
function writeJsonl(path: string, pairs: TrainingPair[]): void {
  const content = pairs.map((p) => JSON.stringify(p)).join("\n") + "\n";
  writeFileSync(path, content);
}

// ── Label distribution report ───────────────────────────────────────
function printDistribution(name: string, pairs: TrainingPair[]): void {
  const dist = new Map<string, number>();
  for (const p of pairs) {
    dist.set(p.intent_label, (dist.get(p.intent_label) || 0) + 1);
  }
  const sorted = [...dist.entries()].sort((a, b) => b[1] - a[1]);
  console.log(`\n${name} distribution (${pairs.length} total, ${sorted.length} labels):`);
  for (const [label, count] of sorted.slice(0, 15)) {
    const pct = ((count / pairs.length) * 100).toFixed(1);
    console.log(`  ${label}: ${count} (${pct}%)`);
  }
  if (sorted.length > 15) {
    console.log(`  ... and ${sorted.length - 15} more labels`);
  }
}

// ── Main ────────────────────────────────────────────────────────────
function main(): void {
  console.log("=== Combine & Split Pipeline ===\n");
  console.log("Collecting phase files...");

  const raw = collectPairs();
  console.log(`\nTotal raw pairs: ${raw.length}`);

  const unique = deduplicate(raw);
  const removed = raw.length - unique.length;
  console.log(`After dedup: ${unique.length} (removed ${removed} duplicates)`);

  console.log("\nSplitting 80/10/10 (stratified by intent)...");
  const { train, val, test } = stratifiedSplit(unique);

  console.log(`  Train: ${train.length}`);
  console.log(`  Val:   ${val.length}`);
  console.log(`  Test:  ${test.length}`);

  // Write combined + splits
  writeJsonl(join(DATA_DIR, "combined.jsonl"), unique);
  writeJsonl(join(DATA_DIR, "train.jsonl"), train);
  writeJsonl(join(DATA_DIR, "val.jsonl"), val);
  writeJsonl(join(DATA_DIR, "test.jsonl"), test);

  console.log("\nFiles written:");
  console.log("  data/combined.jsonl");
  console.log("  data/train.jsonl");
  console.log("  data/val.jsonl");
  console.log("  data/test.jsonl");

  printDistribution("Train", train);
  printDistribution("Val", val);
  printDistribution("Test", test);

  // Quick coverage check
  const allLabels = new Set(unique.map((p) => p.intent_label));
  const trainLabels = new Set(train.map((p) => p.intent_label));
  const valLabels = new Set(val.map((p) => p.intent_label));
  const testLabels = new Set(test.map((p) => p.intent_label));

  const missingTrain = [...allLabels].filter((l) => !trainLabels.has(l));
  const missingVal = [...allLabels].filter((l) => !valLabels.has(l));
  const missingTest = [...allLabels].filter((l) => !testLabels.has(l));

  if (missingTrain.length) console.warn(`\n⚠ Labels missing from train: ${missingTrain.join(", ")}`);
  if (missingVal.length) console.warn(`⚠ Labels missing from val: ${missingVal.join(", ")}`);
  if (missingTest.length) console.warn(`⚠ Labels missing from test: ${missingTest.join(", ")}`);

  if (!missingTrain.length && !missingVal.length && !missingTest.length) {
    console.log("\n✓ All labels represented in all splits");
  }

  console.log("\n=== Done ===");
}

main();
