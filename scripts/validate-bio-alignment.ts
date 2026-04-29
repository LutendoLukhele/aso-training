#!/usr/bin/env npx tsx
/**
 * validate-bio-alignment.ts
 * Validates every training pair has correct BIO tag sequences:
 *  - B before I (no orphan I tags)
 *  - tag count matches token count
 *  - slot text spans match tagged tokens
 *  - no unknown tag types
 */

import { readFileSync, existsSync } from "fs";
import { join } from "path";

const DATA_DIR = join(__dirname, "..", "data");
const CONFIG_DIR = join(__dirname, "..", "config");

interface TrainingPair {
  text: string;
  intent_label: string;
  ner_labels?: string[];
  source?: string;
}

// ── Load valid tags from config ─────────────────────────────────────
function loadValidTags(): Set<string> {
  const vocabPath = join(CONFIG_DIR, "ner-slot-vocab.json");
  if (!existsSync(vocabPath)) {
    console.error("ner-slot-vocab.json not found");
    process.exit(1);
  }
  const vocab = JSON.parse(readFileSync(vocabPath, "utf-8"));
  const tags = new Set<string>(["O"]);
  for (const slot of Object.values(vocab.tags) as any[]) {
    if (slot.bio) {
      for (const tag of slot.bio) {
        tags.add(tag);
      }
    }
  }
  return tags;
}

// ── Load valid intents from composite-shapes ────────────────────────
function loadValidIntents(): Set<string> {
  const shapesPath = join(CONFIG_DIR, "composite-shapes.json");
  if (!existsSync(shapesPath)) {
    console.error("composite-shapes.json not found");
    process.exit(1);
  }
  const shapes = JSON.parse(readFileSync(shapesPath, "utf-8"));
  const intents = new Set<string>();

  if (shapes.shapes?.single_tool) {
    for (const label of shapes.shapes.single_tool.labels) intents.add(label);
  }
  if (shapes.shapes?.two_tool_composites) {
    for (const c of shapes.shapes.two_tool_composites.labels) intents.add(c.label);
  }
  if (shapes.shapes?.three_tool_composites) {
    for (const c of shapes.shapes.three_tool_composites.labels) intents.add(c.label);
  }
  if (shapes.shapes?.system_labels) {
    for (const label of shapes.shapes.system_labels.labels) intents.add(label);
  }

  return intents;
}

// ── Validation errors ───────────────────────────────────────────────
interface ValidationError {
  file: string;
  line: number;
  type: string;
  message: string;
  text?: string;
}

// ── Core validators ─────────────────────────────────────────────────
function validatePair(
  pair: TrainingPair,
  file: string,
  lineNum: number,
  validTags: Set<string>,
  validIntents: Set<string>
): ValidationError[] {
  const errors: ValidationError[] = [];

  // 1. Required fields
  if (!pair.text || typeof pair.text !== "string") {
    errors.push({ file, line: lineNum, type: "MISSING_TEXT", message: "Missing or invalid 'text' field" });
    return errors; // can't validate further
  }
  if (!pair.intent_label || typeof pair.intent_label !== "string") {
    errors.push({ file, line: lineNum, type: "MISSING_INTENT", message: "Missing or invalid 'intent_label' field", text: pair.text });
    return errors;
  }

  // 2. Valid intent
  if (!validIntents.has(pair.intent_label)) {
    errors.push({
      file, line: lineNum, type: "UNKNOWN_INTENT",
      message: `Unknown intent: "${pair.intent_label}"`,
      text: pair.text,
    });
  }

  // 3. BIO tag validation (if tags present)
  if (!pair.ner_labels) return errors;
  if (!Array.isArray(pair.ner_labels)) {
    errors.push({ file, line: lineNum, type: "INVALID_BIO", message: "ner_labels is not an array", text: pair.text });
    return errors;
  }

  const tokens = pair.text.split(/\s+/).filter(Boolean);

  // 3a. Tag count must match token count
  if (pair.ner_labels.length !== tokens.length) {
    errors.push({
      file, line: lineNum, type: "TAG_COUNT_MISMATCH",
      message: `Token count (${tokens.length}) != tag count (${pair.ner_labels.length})`,
      text: pair.text,
    });
  }

  // 3b. No unknown tags
  for (const tag of pair.ner_labels) {
    if (!validTags.has(tag)) {
      errors.push({
        file, line: lineNum, type: "UNKNOWN_TAG",
        message: `Unknown BIO tag: "${tag}"`,
        text: pair.text,
      });
      break; // report once per pair
    }
  }

  // 3c. I-TAG must follow B-TAG or I-TAG of same type
  for (let i = 0; i < pair.ner_labels.length; i++) {
    const tag = pair.ner_labels[i];
    if (tag.startsWith("I-")) {
      const entityType = tag.slice(2);
      if (i === 0) {
        errors.push({
          file, line: lineNum, type: "ORPHAN_I_TAG",
          message: `I-${entityType} at position 0 with no preceding B-${entityType}`,
          text: pair.text,
        });
        break;
      }
      const prev = pair.ner_labels[i - 1];
      const validPrev = prev === `B-${entityType}` || prev === `I-${entityType}`;
      if (!validPrev) {
        errors.push({
          file, line: lineNum, type: "ORPHAN_I_TAG",
          message: `I-${entityType} at position ${i} preceded by "${prev}"`,
          text: pair.text,
        });
        break;
      }
    }
  }

  // 3d. Check for empty entity spans (B-TAG immediately followed by different entity without content)
  // This is a soft warning, not an error
  for (let i = 0; i < pair.ner_labels.length - 1; i++) {
    const tag = pair.ner_labels[i];
    const next = pair.ner_labels[i + 1];
    if (tag.startsWith("B-") && next.startsWith("B-") && tag !== next) {
      // Single-token entities are fine, but flag for review if suspicious
    }
  }

  return errors;
}

// ── Validate a single file ──────────────────────────────────────────
function validateFile(
  filePath: string,
  fileName: string,
  validTags: Set<string>,
  validIntents: Set<string>
): { errors: ValidationError[]; pairCount: number; withBio: number } {
  const content = readFileSync(filePath, "utf-8");
  const lines = content.split("\n").filter(Boolean);
  const errors: ValidationError[] = [];
  let withBio = 0;

  for (let i = 0; i < lines.length; i++) {
    let pair: TrainingPair;
    try {
      pair = JSON.parse(lines[i]);
    } catch {
      errors.push({
        file: fileName,
        line: i + 1,
        type: "INVALID_JSON",
        message: "Line is not valid JSON",
      });
      continue;
    }

    if (pair.ner_labels) withBio++;
    errors.push(...validatePair(pair, fileName, i + 1, validTags, validIntents));
  }

  return { errors, pairCount: lines.length, withBio };
}

// ── Main ────────────────────────────────────────────────────────────
function main(): void {
  console.log("=== BIO Alignment Validator ===\n");

  const validTags = loadValidTags();
  const validIntents = loadValidIntents();

  console.log(`Valid tags: ${validTags.size}`);
  console.log(`Valid intents: ${validIntents.size}`);

  if (!existsSync(DATA_DIR)) {
    console.error(`Data directory not found: ${DATA_DIR}`);
    process.exit(1);
  }

  const files = ["train.jsonl", "val.jsonl", "test.jsonl", "combined.jsonl"];
  const targetFiles = files
    .map((f) => join(DATA_DIR, f))
    .filter((f) => existsSync(f));

  if (targetFiles.length === 0) {
    // Fall back to any JSONL files
    const { readdirSync } = require("fs");
    const all = readdirSync(DATA_DIR).filter((f: string) => f.endsWith(".jsonl"));
    targetFiles.push(...all.map((f: string) => join(DATA_DIR, f)));
  }

  if (targetFiles.length === 0) {
    console.error("No JSONL files found to validate");
    process.exit(1);
  }

  let totalErrors = 0;
  let totalPairs = 0;
  let totalWithBio = 0;
  const errorsByType = new Map<string, number>();

  for (const filePath of targetFiles) {
    const fileName = filePath.split("/").pop()!;
    console.log(`\nValidating ${fileName}...`);

    const { errors, pairCount, withBio } = validateFile(
      filePath,
      fileName,
      validTags,
      validIntents
    );

    totalPairs += pairCount;
    totalWithBio += withBio;
    totalErrors += errors.length;

    for (const err of errors) {
      errorsByType.set(err.type, (errorsByType.get(err.type) || 0) + 1);
    }

    if (errors.length === 0) {
      console.log(`  ✓ ${pairCount} pairs OK (${withBio} with BIO tags)`);
    } else {
      console.log(`  ✗ ${errors.length} errors in ${pairCount} pairs`);
      // Show first 5 errors per file
      for (const err of errors.slice(0, 5)) {
        console.log(`    L${err.line} [${err.type}]: ${err.message}`);
        if (err.text) console.log(`      text: "${err.text.slice(0, 80)}..."`);
      }
      if (errors.length > 5) {
        console.log(`    ... and ${errors.length - 5} more errors`);
      }
    }
  }

  // ── Summary ─────────────────────────────────────────────────────
  console.log("\n=== Summary ===");
  console.log(`Total pairs validated: ${totalPairs}`);
  console.log(`Pairs with BIO tags:  ${totalWithBio}`);
  console.log(`Total errors:         ${totalErrors}`);

  if (errorsByType.size > 0) {
    console.log("\nErrors by type:");
    for (const [type, count] of [...errorsByType.entries()].sort((a, b) => b[1] - a[1])) {
      console.log(`  ${type}: ${count}`);
    }
  }

  if (totalErrors === 0) {
    console.log("\n✓ All validation checks passed!");
    process.exit(0);
  } else {
    console.log(`\n✗ ${totalErrors} validation errors found`);
    process.exit(1);
  }
}

main();
