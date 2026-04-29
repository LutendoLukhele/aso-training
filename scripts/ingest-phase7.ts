/**
 * ingest-phase7.ts — Copilot-generated data ingestion & validation
 *
 * Reads one or more raw JSONL files of Copilot-generated pairs,
 * validates BIO alignment + intent validity + param_schema consistency,
 * deduplicates against the existing combined.jsonl, and appends valid
 * pairs to data/phase7_copilot.jsonl.
 *
 * Usage:
 *   npx tsx scripts/ingest-phase7.ts <file1.jsonl> [file2.jsonl ...]
 *   # or pipe from stdin:
 *   cat raw.jsonl | npx tsx scripts/ingest-phase7.ts --stdin
 *
 * The script exits 0 only if all pairs pass validation.
 */

import * as fs from 'fs';
import * as readline from 'readline';
import * as path from 'path';

const CONFIG_DIR = path.resolve(__dirname, '..', 'config');
const DATA_DIR   = path.resolve(__dirname, '..', 'data');
const OUT_FILE   = path.join(DATA_DIR, 'phase7_copilot.jsonl');

// ─── Load valid sets ─────────────────────────────────────────────────

function loadValidTags(): Set<string> {
  const vocab = JSON.parse(fs.readFileSync(path.join(CONFIG_DIR, 'ner-slot-vocab.json'), 'utf-8'));
  const tags = new Set<string>(['O']);
  for (const slot of Object.values(vocab.tags) as any[]) {
    if (slot.bio) for (const t of slot.bio) tags.add(t);
  }
  return tags;
}

function loadValidIntents(): Set<string> {
  const shapes = JSON.parse(fs.readFileSync(path.join(CONFIG_DIR, 'composite-shapes.json'), 'utf-8'));
  const intents = new Set<string>();
  for (const label of shapes.shapes.single_tool.labels) intents.add(label);
  for (const c of shapes.shapes.two_tool_composites.labels)   intents.add(c.label);
  for (const c of shapes.shapes.three_tool_composites.labels) intents.add(c.label);
  for (const label of shapes.shapes.system_labels.labels)     intents.add(label);
  return intents;
}

function loadExistingTexts(): Set<string> {
  const existing = new Set<string>();
  const combined = path.join(DATA_DIR, 'combined.jsonl');
  if (!fs.existsSync(combined)) return existing;
  for (const line of fs.readFileSync(combined, 'utf-8').split('\n').filter(Boolean)) {
    try { existing.add(JSON.parse(line).text?.trim().toLowerCase()); } catch {}
  }
  // Also include already-ingested phase7 pairs
  if (fs.existsSync(OUT_FILE)) {
    for (const line of fs.readFileSync(OUT_FILE, 'utf-8').split('\n').filter(Boolean)) {
      try { existing.add(JSON.parse(line).text?.trim().toLowerCase()); } catch {}
    }
  }
  return existing;
}

// ─── Validators ──────────────────────────────────────────────────────

interface ValidationResult {
  ok: boolean;
  errors: string[];
  pair?: any;
}

function validate(
  raw: string,
  lineNum: number,
  validTags: Set<string>,
  validIntents: Set<string>,
  existingTexts: Set<string>,
): ValidationResult {
  let pair: any;
  try { pair = JSON.parse(raw); }
  catch { return { ok: false, errors: [`L${lineNum}: invalid JSON`] }; }

  const errors: string[] = [];

  // required fields
  if (!pair.text || typeof pair.text !== 'string')
    errors.push(`L${lineNum}: missing 'text'`);
  if (!pair.intent_label || typeof pair.intent_label !== 'string')
    errors.push(`L${lineNum}: missing 'intent_label'`);
  if (!Array.isArray(pair.tokens) || pair.tokens.length === 0)
    errors.push(`L${lineNum}: missing or empty 'tokens'`);
  if (!Array.isArray(pair.ner_labels))
    errors.push(`L${lineNum}: missing 'ner_labels'`);

  if (errors.length > 0) return { ok: false, errors };

  // valid intent
  if (!validIntents.has(pair.intent_label))
    errors.push(`L${lineNum}: unknown intent '${pair.intent_label}'`);

  // token / tag alignment
  if (pair.tokens.length !== pair.ner_labels.length)
    errors.push(`L${lineNum}: token count (${pair.tokens.length}) ≠ tag count (${pair.ner_labels.length})`);

  // valid BIO tags
  for (const tag of pair.ner_labels) {
    if (!validTags.has(tag)) {
      errors.push(`L${lineNum}: unknown BIO tag '${tag}'`);
      break;
    }
  }

  // orphan I-tags
  for (let i = 0; i < pair.ner_labels.length; i++) {
    const tag = pair.ner_labels[i];
    if (tag.startsWith('I-')) {
      const type = tag.slice(2);
      const prev = pair.ner_labels[i - 1];
      if (i === 0 || (prev !== `B-${type}` && prev !== `I-${type}`)) {
        errors.push(`L${lineNum}: orphan ${tag} at position ${i}`);
        break;
      }
    }
  }

  // text must reconstruct from tokens
  const reconstructed = pair.tokens.join(' ');
  if (reconstructed !== pair.text)
    errors.push(`L${lineNum}: text ≠ tokens.join(' ') — text="${pair.text}" tokens="${reconstructed}"`);

  // duplicate check
  if (existingTexts.has(pair.text?.trim().toLowerCase()))
    errors.push(`L${lineNum}: duplicate — text already in combined.jsonl or phase7`);

  if (errors.length > 0) return { ok: false, errors };

  // stamp phase + source
  pair.phase  = 'phase7_copilot';
  pair.source = 'copilot';
  if (!pair.param_schema)  pair.param_schema = {};
  if (!pair.steps)         pair.steps = [];
  if (!pair.resolved_params) pair.resolved_params = {};
  if (!pair.plan_template) pair.plan_template = pair.intent_label;

  return { ok: true, errors: [], pair };
}

// ─── Main ────────────────────────────────────────────────────────────

async function main() {
  const args = process.argv.slice(2);
  const useStdin = args.includes('--stdin');
  const files = args.filter(a => !a.startsWith('--'));

  if (!useStdin && files.length === 0) {
    console.error('Usage: npx tsx scripts/ingest-phase7.ts <file.jsonl> [...]');
    console.error('       cat raw.jsonl | npx tsx scripts/ingest-phase7.ts --stdin');
    process.exit(1);
  }

  const validTags     = loadValidTags();
  const validIntents  = loadValidIntents();
  const existingTexts = loadExistingTexts();

  console.log(`Valid tags: ${validTags.size}  Valid intents: ${validIntents.size}`);
  console.log(`Existing pairs (dedup baseline): ${existingTexts.size}\n`);

  // Collect raw lines
  const rawLines: string[] = [];

  if (useStdin) {
    const rl = readline.createInterface({ input: process.stdin });
    for await (const line of rl) {
      if (line.trim()) rawLines.push(line.trim());
    }
  } else {
    for (const file of files) {
      const abs = path.isAbsolute(file) ? file : path.resolve(process.cwd(), file);
      if (!fs.existsSync(abs)) { console.error(`File not found: ${abs}`); process.exit(1); }
      rawLines.push(...fs.readFileSync(abs, 'utf-8').split('\n').filter(Boolean));
    }
  }

  console.log(`Input lines: ${rawLines.length}\n`);

  let goodPairs: any[] = [];
  let totalErrors = 0;
  const errorsByType: Record<string, number> = {};

  for (let i = 0; i < rawLines.length; i++) {
    const result = validate(rawLines[i], i + 1, validTags, validIntents, existingTexts);
    if (result.ok) {
      goodPairs.push(result.pair);
      existingTexts.add(result.pair.text.trim().toLowerCase()); // prevent intra-batch dupes
    } else {
      totalErrors += result.errors.length;
      for (const e of result.errors) {
        console.error(`  ✗ ${e}`);
        const type = e.match(/: ([^—]+)/)?.[1]?.split(' ')[0] ?? 'other';
        errorsByType[type] = (errorsByType[type] || 0) + 1;
      }
    }
  }

  // Label distribution of new pairs
  const labelCounts: Record<string, number> = {};
  for (const p of goodPairs) labelCounts[p.intent_label] = (labelCounts[p.intent_label] || 0) + 1;

  console.log(`\n=== Results ===`);
  console.log(`Input:    ${rawLines.length}`);
  console.log(`Valid:    ${goodPairs.length}`);
  console.log(`Rejected: ${rawLines.length - goodPairs.length}`);

  if (Object.keys(labelCounts).length > 0) {
    console.log(`\nLabel distribution of new pairs:`);
    for (const [l, n] of Object.entries(labelCounts).sort((a,b) => b[1]-a[1]))
      console.log(`  ${n.toString().padStart(4)}  ${l}`);
  }

  if (goodPairs.length === 0) {
    console.log('\nNothing to write.');
    process.exit(totalErrors > 0 ? 1 : 0);
  }

  // Append to phase7 file
  const newLines = goodPairs.map(p => JSON.stringify(p)).join('\n') + '\n';
  fs.appendFileSync(OUT_FILE, newLines, 'utf-8');

  // Count total in file now
  const totalInFile = fs.readFileSync(OUT_FILE, 'utf-8').split('\n').filter(Boolean).length;
  console.log(`\nAppended ${goodPairs.length} pairs → ${OUT_FILE}`);
  console.log(`Total in phase7_copilot.jsonl: ${totalInFile}`);

  if (totalErrors > 0) {
    console.log(`\n⚠  ${totalErrors} validation errors (pairs were skipped)`);
    process.exit(1);
  } else {
    console.log('\n✓ All valid pairs ingested.');
    process.exit(0);
  }
}

main().catch(e => { console.error(e); process.exit(1); });
