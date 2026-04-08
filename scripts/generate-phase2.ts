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

  console.log(`Loaded ${sourcePairs.length} source pairs from Phase 1`);

  // Filter out OOS (no slots to preserve)
  const withSlots = sourcePairs.filter(p => p.ner_labels.some(l => l !== 'O'));
  const noSlots = sourcePairs.filter(p => p.ner_labels.every(l => l === 'O'));

  console.log(`  ${withSlots.length} pairs with NER slots → will paraphrase`);
  console.log(`  ${noSlots.length} pairs without slots → skip paraphrase\n`);

  // Only paraphrase a sampled subset to reach ~12K total
  const TARGET = 12000;
  const sampledCount = Math.min(withSlots.length, Math.floor(TARGET / AXES.length));
  const sampled = withSlots.sort(() => Math.random() - 0.5).slice(0, sampledCount);

  console.log(`Sampling ${sampled.length} pairs × ${AXES.length} axes = ~${sampled.length * AXES.length} output pairs`);
  console.log(`Starting paraphrase...\n`);

  const outputPairs: TrainingPair[] = [];
  let errors = 0;

  for (let i = 0; i < sampled.length; i++) {
    const pair = sampled[i];
    const { bracketedText, slots } = encodeBrackets(pair);

    for (const axis of AXES) {
      try {
        const paraphrased = await callGroq(bracketedText, axis);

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

      // Light rate limiting: 20 req/s → 50ms between
      await sleep(50);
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
