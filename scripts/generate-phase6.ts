/**
 * generate-phase6.ts — Desktop + attention composite training data
 *
 * Desktop file generation, attention tool patterns, and window
 * management intents. These are the Phase 1 desktop-specific additions.
 *
 * Output: data/phase6_desktop_composites.jsonl
 * Target: ~3,000 pairs
 *
 * Usage: npx tsx scripts/generate-phase6.ts
 */

import * as fs from 'fs';
import * as path from 'path';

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

// ─── Desktop-specific templates ─────────────────────────────────────

interface DesktopTemplate {
  text: string;
  intent_label: string;
  slots: string[];
  category: string; // 'desktop_single', 'desktop_composite', 'attention', 'window_management'
}

const DESKTOP_TEMPLATES: DesktopTemplate[] = [
  // ─── generate_file variants ───
  { text: 'make a {FORMAT} of the {ENTITY_TYPE}', intent_label: 'generate_file', slots: ['FORMAT', 'ENTITY_TYPE'], category: 'desktop_single' },
  { text: 'create a {FORMAT} report', intent_label: 'generate_file', slots: ['FORMAT'], category: 'desktop_single' },
  { text: 'generate a {FORMAT} using the {TEMPLATE}', intent_label: 'generate_file', slots: ['FORMAT', 'TEMPLATE'], category: 'desktop_single' },
  { text: 'export to {FORMAT}', intent_label: 'generate_file', slots: ['FORMAT'], category: 'desktop_single' },
  { text: 'build a {FORMAT} from the data', intent_label: 'generate_file', slots: ['FORMAT'], category: 'desktop_single' },
  { text: 'whip up a quick {FORMAT}', intent_label: 'generate_file', slots: ['FORMAT'], category: 'desktop_single' },
  { text: 'I need a {FORMAT} with the latest numbers', intent_label: 'generate_file', slots: ['FORMAT'], category: 'desktop_single' },
  { text: 'put together a {FORMAT} for the meeting', intent_label: 'generate_file', slots: ['FORMAT'], category: 'desktop_single' },

  // ─── save_file variants ───
  { text: 'save it to {DESTINATION}', intent_label: 'save_file', slots: ['DESTINATION'], category: 'desktop_single' },
  { text: 'put that file on {DESTINATION}', intent_label: 'save_file', slots: ['DESTINATION'], category: 'desktop_single' },
  { text: 'upload to {DESTINATION}', intent_label: 'save_file', slots: ['DESTINATION'], category: 'desktop_single' },
  { text: 'store the report on {DESTINATION}', intent_label: 'save_file', slots: ['DESTINATION'], category: 'desktop_single' },

  // ─── read_file variants ───
  { text: 'read the {FILEPATH}', intent_label: 'read_file', slots: ['FILEPATH'], category: 'desktop_single' },
  { text: 'open {FILEPATH} and show me the contents', intent_label: 'read_file', slots: ['FILEPATH'], category: 'desktop_single' },
  { text: 'parse the {FORMAT} file', intent_label: 'read_file', slots: ['FORMAT'], category: 'desktop_single' },
  { text: 'import {FILEPATH}', intent_label: 'read_file', slots: ['FILEPATH'], category: 'desktop_single' },
  { text: 'what is in {FILEPATH}', intent_label: 'read_file', slots: ['FILEPATH'], category: 'desktop_single' },

  // ─── Desktop composites ───
  { text: 'make a {FORMAT} of {DATE} {ENTITY_TYPE} and email to {RECIPIENT}', intent_label: 'fetch_entity__generate_file__send_email', slots: ['FORMAT', 'DATE', 'ENTITY_TYPE', 'RECIPIENT'], category: 'desktop_composite' },
  { text: 'export {ENTITY_TYPE} to {FORMAT} and save to {DESTINATION}', intent_label: 'fetch_entity__generate_file__save_file', slots: ['ENTITY_TYPE', 'FORMAT', 'DESTINATION'], category: 'desktop_composite' },
  { text: 'create a {FORMAT} from {FILEPATH} and send it to {RECIPIENT}', intent_label: 'read_file__generate_file__send_email', slots: ['FORMAT', 'FILEPATH', 'RECIPIENT'], category: 'desktop_composite' },
  { text: 'pull {ENTITY_TYPE} create a {FORMAT} and put on {DESTINATION}', intent_label: 'fetch_entity__generate_file__save_file', slots: ['ENTITY_TYPE', 'FORMAT', 'DESTINATION'], category: 'desktop_composite' },
  { text: 'make a {FORMAT} of the {ENTITY_TYPE} and share in {CHANNEL}', intent_label: 'fetch_entity__generate_file__send_slack_message', slots: ['FORMAT', 'ENTITY_TYPE', 'CHANNEL'], category: 'desktop_composite' },
  { text: 'read {FILEPATH} and create {ENTITY_TYPE} from it', intent_label: 'read_file__create_entity', slots: ['FILEPATH', 'ENTITY_TYPE'], category: 'desktop_composite' },
  { text: 'generate a {FORMAT} and save to {DESTINATION}', intent_label: 'generate_file__save_file', slots: ['FORMAT', 'DESTINATION'], category: 'desktop_composite' },
  { text: 'make a {FORMAT} and email it to {RECIPIENT}', intent_label: 'generate_file__send_email', slots: ['FORMAT', 'RECIPIENT'], category: 'desktop_composite' },

  // ─── Attention tools ───
  { text: 'highlight this {ENTITY_TYPE}', intent_label: 'highlight', slots: ['ENTITY_TYPE'], category: 'attention' },
  { text: 'flag that in {COLOR}', intent_label: 'highlight', slots: ['COLOR'], category: 'attention' },
  { text: 'mark it as {LABEL_TEXT}', intent_label: 'highlight', slots: ['LABEL_TEXT'], category: 'attention' },
  { text: 'put a {COLOR} flag on this', intent_label: 'highlight', slots: ['COLOR'], category: 'attention' },
  { text: 'flag all {ENTITY_TYPE} with {FILTER_FIELD} {FILTER_OP} {FILTER_VAL}', intent_label: 'fetch_entity__highlight', slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL'], category: 'attention' },

  { text: 'pin this {ENTITY_TYPE}', intent_label: 'pin', slots: ['ENTITY_TYPE'], category: 'attention' },
  { text: 'keep {PERSON} pinned', intent_label: 'pin', slots: ['PERSON'], category: 'attention' },
  { text: 'pin this to my sidebar', intent_label: 'pin', slots: [], category: 'attention' },

  { text: 'remind me {REMINDER_TIME}', intent_label: 'remind', slots: ['REMINDER_TIME'], category: 'attention' },
  { text: 'follow up on this {REMINDER_TIME}', intent_label: 'remind', slots: ['REMINDER_TIME'], category: 'attention' },
  { text: 'set a reminder for {REMINDER_TIME}', intent_label: 'remind', slots: ['REMINDER_TIME'], category: 'attention' },
  { text: 'remind me to reply to {PERSON} {REMINDER_TIME}', intent_label: 'fetch_emails__remind', slots: ['PERSON', 'REMINDER_TIME'], category: 'attention' },
  { text: 'check on {ENTITY_TYPE} and remind me {REMINDER_TIME}', intent_label: 'fetch_entity__remind', slots: ['ENTITY_TYPE', 'REMINDER_TIME'], category: 'attention' },

  // ─── Window management (__DESKTOP_ACTION__) ───
  { text: 'put Salesforce on the left half', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'tile the windows side by side', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'switch to Excel', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'bring up the report', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'minimize Chrome', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'hide that window', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'what apps are open', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'open that file', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'show me the desktop', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'put the calendar next to the CRM', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'resize the Notion window', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
  { text: 'arrange my workspace for sales', intent_label: '__DESKTOP_ACTION__', slots: [], category: 'window_management' },
];

// ─── Expansion ──────────────────────────────────────────────────────

function expandDesktopTemplate(
  template: DesktopTemplate,
  vocab: SlotVocab,
): any {
  const slotValues: Record<string, string> = {};

  for (const slotName of template.slots) {
    const slotDef = vocab.tags[slotName];
    if (!slotDef) continue;
    slotValues[slotName] = pickRandom(slotDef.values);
  }

  // Build text
  const parts = template.text.split(/(\{[A-Z_]+\})/);
  const tokens: string[] = [];
  const nerLabels: string[] = [];

  for (const part of parts) {
    const slotMatch = part.match(/^\{([A-Z_]+)\}$/);
    if (slotMatch) {
      const slotName = slotMatch[1];
      const value = slotValues[slotName];
      if (!value) continue;
      const valueTokens = tokenize(value);
      for (let i = 0; i < valueTokens.length; i++) {
        tokens.push(valueTokens[i]);
        nerLabels.push(i === 0 ? `B-${slotName}` : `I-${slotName}`);
      }
    } else {
      const plainTokens = tokenize(part);
      for (const t of plainTokens) {
        tokens.push(t);
        nerLabels.push('O');
      }
    }
  }

  const resolvedParams: Record<string, any> = {};
  for (const [tag, raw] of Object.entries(slotValues)) {
    resolvedParams[tag] = { raw, source: 'template' };
  }

  const toolNames = template.intent_label.split('__').filter(n => !n.startsWith('_'));
  const TOOL_PROVIDERS_MAP: Record<string, any> = {
    fetch_entity: { provider: 'salesforce-ybzg', source: 'cache' },
    generate_file: { provider: '__DESKTOP__', source: 'desktop' },
    save_file: { provider: '__DESKTOP__', source: 'desktop' },
    read_file: { provider: '__DESKTOP__', source: 'desktop' },
    send_email: { provider: 'google-mail-ynxw', source: 'action' },
    send_slack_message: { provider: 'slack', source: 'action' },
    send_teams_message: { provider: 'microsoft-teams', source: 'action' },
    create_entity: { provider: 'salesforce-ybzg', source: 'action' },
    highlight: { provider: '__DESKTOP__', source: 'attention' },
    pin: { provider: '__DESKTOP__', source: 'attention' },
    remind: { provider: '__DESKTOP__', source: 'attention' },
    fetch_emails: { provider: 'google-mail-ynxw', source: 'cache' },
  };

  return {
    text: tokens.join(' '),
    intent_label: template.intent_label,
    tokens,
    ner_labels: nerLabels,
    resolved_params: resolvedParams,
    plan_template: template.intent_label,
    steps: toolNames.map(t => ({
      tool: t,
      source: TOOL_PROVIDERS_MAP[t]?.source || 'desktop',
      provider: TOOL_PROVIDERS_MAP[t]?.provider || '__DESKTOP__',
    })),
    phase: 'phase6_desktop_composites',
    category: template.category,
  };
}

// ─── Main ───────────────────────────────────────────────────────────

function main() {
  console.log('ASO Phase 6 — Desktop + Attention Composite Generation');
  console.log('======================================================\n');

  const vocab = loadConfig<SlotVocab>('ner-slot-vocab.json');
  const pairs: any[] = [];

  const EXPANSIONS_PER_TEMPLATE = 60;

  for (const template of DESKTOP_TEMPLATES) {
    const num = template.slots.length === 0 ? 15 : EXPANSIONS_PER_TEMPLATE;
    for (let i = 0; i < num; i++) {
      pairs.push(expandDesktopTemplate(template, vocab));
    }
  }

  // Shuffle + write
  pairs.sort(() => Math.random() - 0.5);
  const outPath = path.resolve(__dirname, '..', 'data', 'phase6_desktop_composites.jsonl');
  fs.writeFileSync(outPath, pairs.map((p: any) => JSON.stringify(p)).join('\n') + '\n', 'utf-8');

  // Stats by category
  const cats: Record<string, number> = {};
  for (const p of pairs) cats[p.category] = (cats[p.category] || 0) + 1;

  console.log(`Category breakdown:`);
  for (const [cat, count] of Object.entries(cats)) {
    console.log(`  ${cat.padEnd(25)} ${count}`);
  }

  console.log(`\nTotal: ${pairs.length} pairs`);
  console.log(`Written to: ${outPath}`);
  console.log('Done. Phase 6 complete ✓');
}

main();
