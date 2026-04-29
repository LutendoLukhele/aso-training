/**
 * generate-phase2.ts — LLM paraphrase with axis control
 *
 * Takes Phase 1 templates and produces 4 register variants each
 * using Groq API (free tier). Bracket-preserving paraphrase keeps
 * NER alignment intact.
 *
 * Input:  data/phase1_templates.jsonl
 * Output: data/phase2_paraphrased.jsonl
 * Cost:   ~2 hrs on Groq free tier
 * BIO alignment: Good (bracket preservation)
 *
 * Usage: GROQ_API_KEY=... npx tsx scripts/generate-phase2.ts
 */

import * as fs from 'fs';
import * as path from 'path';

// ─── Types ──────────────────────────────────────────────────────────

interface TrainingPair {
  text: string;
  intent_label: string;
  tokens: string[];
  ner_labels: string[];
  resolved_params: Record<string, any>;
  plan_template: string;
  steps: Array<{ tool: string; source: string; provider: string }>;
  phase: string;
  axis?: string;
  source_pair_idx?: number;
}

const AXES = ['formal', 'casual', 'terse', 'verbose'] as const;

const AXIS_PROMPTS: Record<typeof AXES[number], string> = {
  formal: 'Rephrase in professional/formal tone. Keep it polished and business-appropriate.',
  casual: 'Rephrase in casual conversational tone. Like talking to a coworker.',
  terse: 'Rephrase as short as possible. Minimal words, telegram style.',
  verbose: 'Rephrase with more detail and natural elaboration. Like someone thinking out loud.',
};

const SYSTEM_PROMPT = `You are a training data paraphraser for an AI assistant. You MUST follow these rules exactly:

1. Rephrase the user utterance according to the given tone/register axis.
2. PRESERVE all bracketed slot values exactly: [DATE:Q3] must appear as [DATE:Q3] in your output.
3. Do NOT add new information or slot values.
4. Do NOT remove any bracketed slot values.
5. Return ONLY the rephrased sentence. No explanations, no quotes.
6. Keep the same intent — the user is still trying to do the same action.`;

// ─── Enhanced local paraphraser ─────────────────────────────────────────────

function isBracketToken(tok: string): boolean {
  return /^\[[A-Z_]+:[^\]]+\]$/.test(tok);
}

/** FNV-1a hash for deterministic seed from string. */
function hashString(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h >>> 0);
}

function pick<T>(arr: T[], seed: number): T {
  return arr[seed % arr.length];
}

type Rewriter = (core: string) => string;

const FORMAL_REWRITERS: Rewriter[] = [
  c => `Please ${c}`,
  c => `Kindly ${c}`,
  c => `Could you please ${c}`,
  c => `I would like you to ${c}`,
  c => `Would you be able to ${c}`,
  c => `I would appreciate it if you could ${c}`,
  c => `Please go ahead and ${c}`,
  c => `I need you to ${c}`,
  c => `At your earliest convenience, please ${c}`,
  c => `I am requesting that you ${c}`,
];

const CASUAL_REWRITERS: Rewriter[] = [
  c => `hey ${c}`,
  c => `can you ${c}`,
  c => `mind ${c}`,
  c => `could you just ${c}`,
  c => `can you go ahead and ${c}`,
  c => `hey can you ${c}`,
  c => `do me a favour and ${c}`,
  c => `yo, ${c}`,
  c => `help me ${c}`,
  c => `need you to ${c}`,
];

const VERBOSE_REWRITERS: Rewriter[] = [
  c => `When you get a moment, could you ${c} so I can keep things moving`,
  c => `I need a bit more detail here, so please ${c} when possible`,
  c => `Could you ${c} and include any relevant context you have`,
  c => `As a follow-up, please ${c} so we can proceed with the next steps`,
  c => `I'd like to review this, so could you ${c} and make sure it's up to date`,
  c => `Before our next meeting, please ${c} so I have everything I need`,
  c => `Just a heads up — I need you to ${c} at some point today`,
  c => `If you have a chance, it would be helpful if you could ${c}`,
  c => `I wanted to check in — could you ${c} when you get a minute`,
  c => `For context, I'm going to need you to ${c} fairly soon`,
];

// Multi-token phrase → synonym table (sorted longest-first at build time).
// Each tuple: [pattern, replacements].
// Replacements that change the valency (e.g. "send" → "compose") must include
// any required preposition so downstream text stays grammatical.
const PHRASE_SWAPS: Array<[RegExp, string[]]> = (([
  ['show me the',  ['show me the', 'display the', 'pull up the', 'bring up the', 'list the']],
  ['show me',      ['show me', 'display', 'pull up', 'give me', 'list']],
  ['pull up',      ['pull up', 'open', 'bring up', 'load', 'display']],
  ['browse to',    ['browse to', 'navigate to', 'open', 'go to', 'visit']],
  ['navigate to',  ['navigate to', 'open', 'go to', 'load', 'visit']],
  ['go to',        ['go to', 'navigate to', 'open', 'visit', 'load']],
  ['look up',      ['look up', 'find', 'search for', 'locate', 'query']],
  ['find me',      ['find me', 'locate', 'grab', 'retrieve']],
  ['search for',   ['search for', 'look up', 'find', 'query', 'hunt for']],
  ['search',       ['search', 'look through', 'scan for', 'query', 'hunt for']],
  ['pull',         ['pull', 'fetch', 'get', 'retrieve', 'grab', 'load']],
  ['fetch',        ['fetch', 'pull', 'get', 'retrieve', 'grab', 'load']],
  ['retrieve',     ['retrieve', 'fetch', 'pull', 'get', 'grab', 'load']],
  ['get',          ['get', 'fetch', 'pull', 'retrieve', 'grab', 'load']],
  // send/post keep their preposition intact — only swap the leading verb
  ['send',         ['send', 'dispatch', 'fire off', 'push', 'shoot']],
  ['post',         ['post', 'send', 'drop', 'push', 'share']],
  ['dispatch',     ['dispatch', 'send', 'fire off', 'push']],
  ['create',       ['create', 'set up', 'spin up', 'make', 'add', 'build']],
  ['set up',       ['set up', 'create', 'spin up', 'add', 'build']],
  ['update',       ['update', 'revise', 'modify', 'edit', 'amend', 'change']],
  ['edit',         ['edit', 'update', 'modify', 'revise', 'change', 'amend']],
  ['modify',       ['modify', 'edit', 'update', 'revise', 'change']],
  ['find',         ['find', 'locate', 'look up', 'grab', 'track down']],
  ['read',         ['read', 'review', 'scan', 'open', 'check', 'look at']],
  ['review',       ['review', 'read', 'scan', 'check', 'look over']],
  ['open',         ['open', 'launch', 'load', 'access', 'pull up']],
  ['save',         ['save', 'store', 'export', 'keep', 'archive']],
  ['generate',     ['generate', 'draft', 'produce', 'create', 'write up', 'put together']],
  ['draft',        ['draft', 'generate', 'write', 'prepare', 'create', 'put together']],
  ['remind',       ['remind', 'nudge', 'ping', 'alert']],
  ['write to',     ['write to', 'message', 'ping', 'drop a line to']],
  ['message',      ['message', 'notify', 'ping', 'chat with']],
  ['notify',       ['notify', 'ping', 'message', 'alert']],
  ['add',          ['add', 'create', 'register', 'set up', 'insert', 'log']],
  ['schedule',     ['schedule', 'book', 'set up', 'plan', 'arrange']],
  ['book',         ['book', 'schedule', 'set up', 'arrange', 'plan']],
  ['highlight',    ['highlight', 'flag', 'mark', 'tag', 'annotate']],
  ['pin',          ['pin', 'bookmark', 'mark', 'flag']],
  ['move',         ['move', 'reschedule', 'shift', 'change', 'push']],
  ['visit',        ['visit', 'open', 'navigate to', 'load']],
  ['load',         ['load', 'open', 'pull up', 'navigate to', 'bring up']],
  ['take',         ['take', 'export', 'pull', 'generate', 'produce']],
  ['export',       ['export', 'save', 'generate', 'produce', 'output']],
  ['make',         ['make', 'create', 'generate', 'build', 'produce', 'draft']],
  ['write',        ['write', 'draft', 'put together']],
  ['note',         ['note', 'jot down', 'record', 'log', 'save']],
] as Array<[string, string[]]>)
  .sort((a, b) => b[0].length - a[0].length)
  .map(([phrase, opts]) => [
    new RegExp(`\\b${phrase.replace(/\s+/g, '\\s+')}\\b`, 'i'),
    opts,
  ] as [RegExp, string[]]));

/**
 * Apply up to 2 phrase substitutions within a plain-text segment.
 * Cannot touch anything inside a bracket token.
 */
function swapPhrasesInSegment(segment: string, seed: number): string {
  let result = segment;
  let swapCount = 0;
  for (const [regex, options] of PHRASE_SWAPS) {
    if (swapCount >= 2) break;
    const match = result.match(regex);
    if (match) {
      const repl = options[seed % options.length];
      if (repl.toLowerCase() !== match[0].toLowerCase()) {
        result = result.replace(regex, repl);
        swapCount++;
        seed = Math.abs((seed * 31 + 7) >>> 0);
      }
    }
  }
  return result;
}

/**
 * Split bracketedText on bracket tokens, swap phrases only in plain segments.
 */
function applyInSentenceSwaps(bracketedText: string, seed: number): string {
  const BRACKET_RE = /(\[[A-Z_]+:[^\]]+\])/;
  const parts = bracketedText.split(BRACKET_RE);
  const result = parts.map((part, idx) =>
    BRACKET_RE.test(part) ? part : swapPhrasesInSegment(part, seed + idx * 13)
  );
  return result.join('').replace(/\s+/g, ' ').trim();
}

const TERSE_STOP = new Set([
  'the', 'a', 'an', 'to', 'for', 'in', 'on', 'at', 'of', 'with', 'please',
  'me', 'my', 'that', 'this', 'all', 'any', 'from', 'by', 'into', 'about',
  'now', 'just', 'up', 'okay', 'ok', 'quickly', 'go', 'ahead', 'and',
]);

function localParaphrase(pair: TrainingPair, bracketedText: string, axis: typeof AXES[number]): string {
  const seed = hashString(`${pair.intent_label}|${axis}|${bracketedText}`);

  // Apply in-sentence lexical variety first (bracket-safe)
  const swapped = applyInSentenceSwaps(bracketedText, seed);
  const tokens = swapped.split(/\s+/).filter(Boolean);

  if (axis === 'terse') {
    const kept = tokens.filter((tok, idx) => {
      if (isBracketToken(tok)) return true;
      if (idx === 0) return true; // always keep first token (main verb)
      return !TERSE_STOP.has(tok.toLowerCase());
    });
    return kept.join(' ').replace(/\s+/g, ' ').trim();
  }

  const core = tokens.join(' ').replace(/\s+/g, ' ').trim();

  if (axis === 'formal') {
    return pick(FORMAL_REWRITERS, seed)(core);
  }

  if (axis === 'casual') {
    return pick(CASUAL_REWRITERS, seed + 3)(core);
  }

  // verbose
  return pick(VERBOSE_REWRITERS, seed + 7)(core);
}

// ─── Bracket encoding ───────────────────────────────────────────────

/**
 * Replace slot values in text with bracket placeholders to preserve NER alignment.
 * "pull the Q3 leads" → "pull the [DATE:Q3] [ENTITY_TYPE:leads]"
 */
function encodeBrackets(pair: TrainingPair): { bracketedText: string; slots: Array<{ tag: string; value: string }> } {
  const slots: Array<{ tag: string; value: string }> = [];
  let bracketedTokens: string[] = [];

  let i = 0;
  while (i < pair.tokens.length) {
    const label = pair.ner_labels[i];
    if (label.startsWith('B-')) {
      const tagName = label.slice(2);
      const valueTokens = [pair.tokens[i]];
      let j = i + 1;
      while (j < pair.ner_labels.length && pair.ner_labels[j] === `I-${tagName}`) {
        valueTokens.push(pair.tokens[j]);
        j++;
      }
      const value = valueTokens.join(' ');
      slots.push({ tag: tagName, value });
      bracketedTokens.push(`[${tagName}:${value}]`);
      i = j;
    } else {
      bracketedTokens.push(pair.tokens[i]);
      i++;
    }
  }

  return { bracketedText: bracketedTokens.join(' '), slots };
}

/**
 * Decode bracket placeholders back to tokens + BIO labels.
 */
function decodeBrackets(paraphrasedText: string): { tokens: string[]; nerLabels: string[] } {
  const tokens: string[] = [];
  const nerLabels: string[] = [];

  const regex = /\[([A-Z_]+):([^\]]+)\]/g;
  let lastIndex = 0;

  let match: RegExpExecArray | null;
  while ((match = regex.exec(paraphrasedText)) !== null) {
    // Plain text before bracket
    const before = paraphrasedText.slice(lastIndex, match.index).trim();
    if (before) {
      for (const tok of before.split(/\s+/).filter(Boolean)) {
        tokens.push(tok);
        nerLabels.push('O');
      }
    }

    // Bracketed slot
    const tagName = match[1];
    const value = match[2];
    const valueTokens = value.split(/\s+/).filter(Boolean);
    for (let i = 0; i < valueTokens.length; i++) {
      tokens.push(valueTokens[i]);
      nerLabels.push(i === 0 ? `B-${tagName}` : `I-${tagName}`);
    }

    lastIndex = regex.lastIndex;
  }

  // Trailing text
  const trailing = paraphrasedText.slice(lastIndex).trim();
  if (trailing) {
    for (const tok of trailing.split(/\s+/).filter(Boolean)) {
      tokens.push(tok);
      nerLabels.push('O');
    }
  }

  return { tokens, nerLabels };
}

// ─── Groq API call ──────────────────────────────────────────────────

async function callGroq(bracketedText: string, axis: typeof AXES[number]): Promise<string> {
  const apiKey = process.env.GROQ_API_KEY;
  if (!apiKey) throw new Error('GROQ_API_KEY environment variable required');

  const response = await fetch('https://api.groq.com/openai/v1/chat/completions', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'Authorization': `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model: 'llama-3.1-8b-instant',
      messages: [
        { role: 'system', content: SYSTEM_PROMPT },
        { role: 'user', content: `${AXIS_PROMPTS[axis]}\n\nOriginal: ${bracketedText}` },
      ],
      temperature: 0.7,
      max_tokens: 256,
    }),
  });

  if (!response.ok) {
    const errText = await response.text();
    throw new Error(`Groq API error ${response.status}: ${errText}`);
  }

  const data = await response.json() as any;
  return data.choices?.[0]?.message?.content?.trim() || '';
}

// ─── Rate limiter ───────────────────────────────────────────────────

async function sleep(ms: number) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

// ─── Main ───────────────────────────────────────────────────────────

async function main() {
  console.log('ASO Phase 2 — LLM Paraphrase with Axis Control');
  console.log('================================================\n');

  const inputPath = path.resolve(__dirname, '..', 'data', 'phase1_templates.jsonl');
  if (!fs.existsSync(inputPath)) {
    console.error(`Error: ${inputPath} not found. Run generate-phase1.ts first.`);
    process.exit(1);
  }

  const lines = fs.readFileSync(inputPath, 'utf-8').trim().split('\n');
  const sourcePairs: TrainingPair[] = lines.map(l => JSON.parse(l));
  const usingLocalParaphraser = !process.env.GROQ_API_KEY;

  console.log(`Loaded ${sourcePairs.length} source pairs from Phase 1`);

  // Filter out OOS (no slots to preserve)
  const withSlots = sourcePairs.filter(p => p.ner_labels.some(l => l !== 'O'));
  const noSlots = sourcePairs.filter(p => p.ner_labels.every(l => l === 'O'));

  console.log(`  ${withSlots.length} pairs with NER slots → will paraphrase`);
  console.log(`  ${noSlots.length} pairs without slots → skip paraphrase\n`);

  // Stratified sampling: cap per-label to prevent dominant labels (like fetch_entity)
  // from drowning out minority labels. Cap at MAX_PER_LABEL source pairs/label.
  const MAX_PER_LABEL = 80;
  const byLabel: Record<string, TrainingPair[]> = {};
  for (const p of withSlots) {
    if (!byLabel[p.intent_label]) byLabel[p.intent_label] = [];
    byLabel[p.intent_label].push(p);
  }
  const sampled: TrainingPair[] = [];
  for (const label of Object.keys(byLabel)) {
    const group = byLabel[label].sort(() => Math.random() - 0.5);
    sampled.push(...group.slice(0, MAX_PER_LABEL));
  }
  sampled.sort(() => Math.random() - 0.5);

  const labelCount = Object.keys(byLabel).length;
  console.log(`Stratified sample: ${sampled.length} pairs (cap ${MAX_PER_LABEL}/label × ${labelCount} labels)`);
  console.log(`Estimated output: ~${sampled.length * AXES.length} pairs (before bracket-validation filtering)`);

  console.log(`Starting paraphrase...\n`);

  const outputPairs: TrainingPair[] = [];
  let errors = 0;

  for (let i = 0; i < sampled.length; i++) {
    const pair = sampled[i];
    const { bracketedText, slots } = encodeBrackets(pair);

    for (const axis of AXES) {
      try {
        const paraphrased = usingLocalParaphraser
          ? localParaphrase(pair, bracketedText, axis)
          : await callGroq(bracketedText, axis);

        // Validate brackets preserved
        const allBracketsPresent = slots.every(s =>
          paraphrased.includes(`[${s.tag}:${s.value}]`)
        );

        if (!allBracketsPresent) {
          errors++;
          continue; // skip malformed paraphrase
        }

        const { tokens, nerLabels } = decodeBrackets(paraphrased);

        outputPairs.push({
          ...pair,
          text: tokens.join(' '),
          tokens,
          ner_labels: nerLabels,
          phase: 'phase2_paraphrased',
          axis,
          source_pair_idx: i,
        });
      } catch (err: any) {
        errors++;
        if (err.message?.includes('429')) {
          console.log('  Rate limited, sleeping 60s...');
          await sleep(60000);
        }
      }

      // Only rate-limit when using Groq API.
      if (!usingLocalParaphraser) {
        // Stay under 30 RPM (Groq free tier) → 2500ms = ~24 RPM.
        await sleep(2500);
      }
    }

    if ((i + 1) % 100 === 0) {
      console.log(`  Processed ${i + 1}/${sampled.length} (${outputPairs.length} pairs, ${errors} errors)`);
    }
  }

  // Shuffle and write
  outputPairs.sort(() => Math.random() - 0.5);
  const outPath = path.resolve(__dirname, '..', 'data', 'phase2_paraphrased.jsonl');
  fs.writeFileSync(outPath, outputPairs.map(p => JSON.stringify(p)).join('\n') + '\n', 'utf-8');

  console.log(`\nGenerated ${outputPairs.length} paraphrased pairs (${errors} errors skipped)`);
  console.log(`Written to: ${outPath}`);
  console.log('Done. Phase 2 complete ✓');
}

main().catch(console.error);
