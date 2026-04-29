/**
 * generate-phase5.ts — Cross-provider composite training data
 *
 * Reads composite-shapes.json and generates naturalistic composite
 * utterances across all provider pairings. Every 2/3-tool composite
 * gets training data with varied slot combinations.
 *
 * Output: data/phase5_cross_provider.jsonl
 * Target: ~3,000 pairs
 *
 * Usage: npx tsx scripts/generate-phase5.ts
 */

import * as fs from 'fs';
import * as path from 'path';
import { buildSteps, buildParamSchema } from './lib/orchestration';

interface CompositeShape {
  label: string;
  steps: string[];
  types: string[];
  frequency: string;
  example: string;
}

interface SlotVocab {
  tags: Record<string, { bio: string[]; values: string[] }>;
}

interface CompositeShapes {
  shapes: {
    two_tool_composites: { labels: CompositeShape[] };
    three_tool_composites: { labels: CompositeShape[] };
  };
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

// Provider roles loaded from orchestration-schema.json via lib/orchestration.ts

// ─── Connectors between steps ───────────────────────────────────────

const CONNECTORS_2 = [
  'and', 'then', 'and then', 'after that', ', then',
];

const CONNECTORS_3_MID = [
  ', then', 'and', ', create a', ', make a',
];

const CONNECTORS_3_END = [
  'and', 'then', 'and finally', 'and then',
];

// ─── Step-specific phrase generators ────────────────────────────────

function phraseForTool(tool: string, vocab: SlotVocab): { text: string; slots: Array<{ tag: string; value: string }> } {
  const slots: Array<{ tag: string; value: string }> = [];

  function pick(tag: string): string {
    const val = pickRandom(vocab.tags[tag].values);
    slots.push({ tag, value: val });
    return val;
  }

  switch (tool) {
    case 'fetch_entity':
      return { text: `pull the ${pick('DATE')} ${pick('ENTITY_TYPE')}`, slots };
    case 'create_entity':
      return { text: `create a new ${pick('ENTITY_TYPE')}`, slots };
    case 'send_email':
      return { text: `email it to ${pick('RECIPIENT')}`, slots };
    case 'fetch_emails':
      return { text: `get the emails from ${pick('PERSON')}`, slots };
    case 'fetch_calendar_events':
      return { text: `check my ${pick('DATE')} calendar`, slots };
    case 'create_calendar_event':
      return { text: `schedule a meeting ${pick('DATE')}`, slots };
    case 'send_slack_message':
      return { text: `post it in ${pick('CHANNEL')} on Slack`, slots };
    case 'fetch_slack_messages':
      return { text: `check ${pick('CHANNEL')} on Slack`, slots };
    case 'send_teams_message':
      return { text: `share in ${pick('CHANNEL')} on Teams`, slots };
    case 'fetch_teams_entity':
      return { text: `get the Teams messages from ${pick('DATE')}`, slots };
    case 'generate_file':
      return { text: `make a ${pick('FORMAT')}`, slots };
    case 'save_file':
      return { text: `save it to ${pick('DESTINATION')}`, slots };
    case 'read_file':
      return { text: `read the ${pick('FILEPATH')}`, slots };
    case 'highlight':
      return { text: `flag it in ${pick('COLOR')}`, slots };
    case 'pin':
      return { text: `pin it`, slots };
    case 'remind':
      return { text: `remind me ${pick('REMINDER_TIME')}`, slots };
    case 'create_note':
      return { text: `save a note about it`, slots };
    case 'fetch_notion_page':
      return { text: `find the ${pick('SUBJECT')} in Notion`, slots };
    case 'search_web':
      return { text: `search for ${pick('QUERY')}`, slots };
    default:
      return { text: tool.replace(/_/g, ' '), slots };
  }
}

// ─── BIO label assignment ───────────────────────────────────────────

function assignBioLabels(
  tokens: string[],
  allSlots: Array<{ tag: string; value: string }>,
): string[] {
  const labels = tokens.map(() => 'O');

  for (const { tag, value } of allSlots) {
    const valTokens = tokenize(value);
    for (let i = 0; i <= tokens.length - valTokens.length; i++) {
      if (labels[i] !== 'O') continue;
      const match = valTokens.every((vt, j) =>
        tokens[i + j].toLowerCase() === vt.toLowerCase()
      );
      if (match) {
        labels[i] = `B-${tag}`;
        for (let j = 1; j < valTokens.length; j++) {
          labels[i + j] = `I-${tag}`;
        }
        break;
      }
    }
  }

  return labels;
}

// ─── Main ───────────────────────────────────────────────────────────

function main() {
  console.log('ASO Phase 5 — Cross-Provider Composite Generation');
  console.log('=================================================\n');

  const shapes = loadConfig<CompositeShapes>('composite-shapes.json');
  const vocab = loadConfig<SlotVocab>('ner-slot-vocab.json');

  const allComposites = [
    ...shapes.shapes.two_tool_composites.labels,
    ...shapes.shapes.three_tool_composites.labels,
  ];

  console.log(`Loaded ${allComposites.length} composite shapes`);

  // Pairs per shape based on frequency
  const PAIRS_PER_FREQ: Record<string, number> = {
    high: 120,
    medium: 80,
    low: 50,
  };

  const pairs: any[] = [];

  for (const shape of allComposites) {
    const count = PAIRS_PER_FREQ[shape.frequency] || 60;

    for (let i = 0; i < count; i++) {
      // Generate phrases for each step
      const stepPhrases = shape.steps.map(step => phraseForTool(step, vocab));
      const allSlots = stepPhrases.flatMap(sp => sp.slots);

      // Join with connectors
      let text: string;
      if (shape.steps.length === 2) {
        text = `${stepPhrases[0].text} ${pickRandom(CONNECTORS_2)} ${stepPhrases[1].text}`;
      } else {
        text = `${stepPhrases[0].text} ${pickRandom(CONNECTORS_3_MID)} ${stepPhrases[1].text} ${pickRandom(CONNECTORS_3_END)} ${stepPhrases[2].text}`;
      }

      const tokens = tokenize(text);
      const nerLabels = assignBioLabels(tokens, allSlots);

      const resolvedParams: Record<string, any> = {};
      for (const s of allSlots) {
        resolvedParams[s.tag] = { raw: s.value, source: 'template' };
      }

      pairs.push({
        text,
        intent_label: shape.label,
        tokens,
        ner_labels: nerLabels,
        resolved_params: resolvedParams,
        param_schema: buildParamSchema(shape.steps, resolvedParams),
        plan_template: shape.label,
        steps: buildSteps(shape.steps, resolvedParams),
        phase: 'phase5_cross_provider',
      });
    }
  }

  // Shuffle + write
  pairs.sort(() => Math.random() - 0.5);
  const outPath = path.resolve(__dirname, '..', 'data', 'phase5_cross_provider.jsonl');
  fs.writeFileSync(outPath, pairs.map(p => JSON.stringify(p)).join('\n') + '\n', 'utf-8');

  console.log(`\nTotal: ${pairs.length} pairs across ${allComposites.length} shapes`);
  console.log(`Written to: ${outPath}`);
  console.log('Done. Phase 5 complete ✓');
}

main();
