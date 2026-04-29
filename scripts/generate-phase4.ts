/**
 * generate-phase4.ts — Complex filter expressions
 *
 * Generates natural language → multi-condition CRM queries.
 * "leads with revenue over 1M closed after June in technology"
 * → multiple FILTER_FIELD + FILTER_OP + FILTER_VAL spans.
 *
 * Output: data/phase4_complex_filters.jsonl
 * Target: ~4,000 pairs
 *
 * Usage: npx tsx scripts/generate-phase4.ts
 */

import * as fs from 'fs';
import * as path from 'path';
import { buildSteps, buildParamSchema } from './lib/orchestration';

interface TrainingPair {
  text: string;
  intent_label: string;
  tokens: string[];
  ner_labels: string[];
  resolved_params: Record<string, any>;
  param_schema: Record<string, { tool: string; arg: string; normalize: boolean }>;
  plan_template: string;
  steps: any[];
  phase: string;
}

interface SlotVocab {
  tags: Record<string, { bio: string[]; values: string[] }>;
}

function loadConfig<T>(filename: string): T {
  const filePath = path.resolve(__dirname, '..', 'config', filename);
  return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
}

function pickRandom<T>(arr: T[]): T {
  return arr[Math.floor(Math.random() * arr.length)];
}

function tokenize(text: string): string[] {
  return text.split(/\s+/).filter(Boolean);
}

// ─── Filter combinations ────────────────────────────────────────────

interface FilterCombo {
  template: string;  // uses {ENTITY_TYPE}, {F1_FIELD}, {F1_OP}, {F1_VAL}, {F2_FIELD}, etc.
  numFilters: number;
  slots: string[];
}

const SINGLE_FILTER_TEMPLATES: FilterCombo[] = [
  { template: '{ENTITY_TYPE} with {F1_FIELD} {F1_OP} {F1_VAL}', numFilters: 1, slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL'] },
  { template: 'show {ENTITY_TYPE} where {F1_FIELD} is {F1_OP} {F1_VAL}', numFilters: 1, slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL'] },
  { template: 'get {ENTITY_TYPE} {F1_FIELD} {F1_OP} {F1_VAL}', numFilters: 1, slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL'] },
  { template: 'find all {ENTITY_TYPE} with {F1_FIELD} {F1_OP} {F1_VAL}', numFilters: 1, slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL'] },
];

const DUAL_FILTER_TEMPLATES: FilterCombo[] = [
  { template: '{ENTITY_TYPE} with {F1_FIELD} {F1_OP} {F1_VAL} and {F2_FIELD} {F2_OP} {F2_VAL}', numFilters: 2, slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL'] },
  { template: 'show {ENTITY_TYPE} where {F1_FIELD} is {F1_OP} {F1_VAL} and {F2_FIELD} is {F2_OP} {F2_VAL}', numFilters: 2, slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL'] },
  { template: 'get {ENTITY_TYPE} with {F1_FIELD} {F1_OP} {F1_VAL} {F2_FIELD} {F2_OP} {F2_VAL}', numFilters: 2, slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL'] },
];

const TRIPLE_FILTER_TEMPLATES: FilterCombo[] = [
  { template: '{ENTITY_TYPE} with {F1_FIELD} {F1_OP} {F1_VAL} {F2_FIELD} {F2_OP} {F2_VAL} from {DATE}', numFilters: 3, slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL', 'DATE'] },
  { template: 'show me {DATE} {ENTITY_TYPE} with {F1_FIELD} {F1_OP} {F1_VAL} and {F2_FIELD} {F2_OP} {F2_VAL}', numFilters: 3, slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL', 'DATE'] },
];

function expandFilterTemplate(combo: FilterCombo, vocab: SlotVocab): TrainingPair {
  const entityType = pickRandom(vocab.tags.ENTITY_TYPE.values);
  const date = pickRandom(vocab.tags.DATE.values);
  const filters: Array<{ field: string; op: string; val: string }> = [];

  // Pick distinct filter fields
  const allFields = [...vocab.tags.FILTER_FIELD.values];
  for (let i = 0; i < combo.numFilters && i < 2; i++) {
    const fieldIdx = Math.floor(Math.random() * allFields.length);
    const field = allFields.splice(fieldIdx, 1)[0];
    filters.push({
      field,
      op: pickRandom(vocab.tags.FILTER_OP.values),
      val: pickRandom(vocab.tags.FILTER_VAL.values),
    });
  }

  // Expand template
  let text = combo.template;
  text = text.replace('{ENTITY_TYPE}', entityType);
  text = text.replace('{DATE}', date);
  if (filters[0]) {
    text = text.replace('{F1_FIELD}', filters[0].field);
    text = text.replace('{F1_OP}', filters[0].op);
    text = text.replace('{F1_VAL}', filters[0].val);
  }
  if (filters[1]) {
    text = text.replace('{F2_FIELD}', filters[1].field);
    text = text.replace('{F2_OP}', filters[1].op);
    text = text.replace('{F2_VAL}', filters[1].val);
  }

  // Tokenize and assign BIO labels by searching for slot values
  const tokens = tokenize(text);
  const nerLabels = tokens.map(() => 'O');

  // Simple slot value tagger (positional match)
  function tagSlotValue(value: string, tag: string) {
    const valTokens = tokenize(value);
    for (let i = 0; i <= tokens.length - valTokens.length; i++) {
      if (nerLabels[i] !== 'O') continue;
      const match = valTokens.every((vt, j) => tokens[i + j] === vt);
      if (match) {
        nerLabels[i] = `B-${tag}`;
        for (let j = 1; j < valTokens.length; j++) {
          nerLabels[i + j] = `I-${tag}`;
        }
        break;
      }
    }
  }

  tagSlotValue(entityType, 'ENTITY_TYPE');
  if (text.includes(date)) tagSlotValue(date, 'DATE');
  for (const f of filters) {
    tagSlotValue(f.field, 'FILTER_FIELD');
    tagSlotValue(f.op, 'FILTER_OP');
    tagSlotValue(f.val, 'FILTER_VAL');
  }

  return {
    text,
    intent_label: 'fetch_entity',
    tokens,
    ner_labels: nerLabels,
    resolved_params: {
      ENTITY_TYPE: { raw: entityType, source: 'template' },
      ...(text.includes(date) ? { DATE: { raw: date, source: 'template' } } : {}),
      FILTER_FIELD: filters[0] ? { raw: filters[0].field, source: 'template' } : undefined,
      FILTER_OP:    filters[0] ? { raw: filters[0].op,    source: 'template' } : undefined,
      FILTER_VAL:   filters[0] ? { raw: filters[0].val,   source: 'template' } : undefined,
    },
    param_schema: buildParamSchema(['fetch_entity'], {
      ENTITY_TYPE: { raw: entityType },
      ...(text.includes(date) ? { DATE: { raw: date } } : {}),
      ...(filters[0] ? { FILTER_FIELD: { raw: filters[0].field }, FILTER_OP: { raw: filters[0].op }, FILTER_VAL: { raw: filters[0].val } } : {}),
    }),
    plan_template: 'fetch_entity',
    steps: buildSteps(['fetch_entity'], {
      ENTITY_TYPE: { raw: entityType },
      ...(text.includes(date) ? { DATE: { raw: date } } : {}),
      ...(filters[0] ? { FILTER_FIELD: { raw: filters[0].field }, FILTER_OP: { raw: filters[0].op }, FILTER_VAL: { raw: filters[0].val } } : {}),
    }),
    phase: 'phase4_complex_filters',
  };
}

// ─── Main ───────────────────────────────────────────────────────────

function main() {
  console.log('ASO Phase 4 — Complex Filter Expression Generation');
  console.log('===================================================\n');

  const vocab = loadConfig<SlotVocab>('ner-slot-vocab.json');
  const pairs: TrainingPair[] = [];

  const SINGLE_COUNT = 1500;
  const DUAL_COUNT = 1800;
  const TRIPLE_COUNT = 700;

  // Single-filter
  for (let i = 0; i < SINGLE_COUNT; i++) {
    pairs.push(expandFilterTemplate(pickRandom(SINGLE_FILTER_TEMPLATES), vocab));
  }
  console.log(`Single-filter: ${SINGLE_COUNT}`);

  // Dual-filter
  for (let i = 0; i < DUAL_COUNT; i++) {
    pairs.push(expandFilterTemplate(pickRandom(DUAL_FILTER_TEMPLATES), vocab));
  }
  console.log(`Dual-filter: ${DUAL_COUNT}`);

  // Triple-filter (field + field + date)
  for (let i = 0; i < TRIPLE_COUNT; i++) {
    pairs.push(expandFilterTemplate(pickRandom(TRIPLE_FILTER_TEMPLATES), vocab));
  }
  console.log(`Triple-filter: ${TRIPLE_COUNT}`);

  // Shuffle + write
  pairs.sort(() => Math.random() - 0.5);
  const outPath = path.resolve(__dirname, '..', 'data', 'phase4_complex_filters.jsonl');
  fs.writeFileSync(outPath, pairs.map(p => JSON.stringify(p)).join('\n') + '\n', 'utf-8');

  console.log(`\nTotal: ${pairs.length} pairs`);
  console.log(`Written to: ${outPath}`);
  console.log('Done. Phase 4 complete ✓');
}

main();
