/**
 * generate-phase1.ts — Mechanical template expansion
 *
 * Reads tool-config.json + config/composite-shapes.json + config/ner-slot-vocab.json
 * and produces ~6,000 BIO-aligned training pairs via cartesian slot-fill.
 *
 * Output: data/phase1_templates.jsonl
 * Cost: $0 (no LLM calls)
 * BIO alignment: Perfect (templates are hand-crafted with tagged slots)
 *
 * Usage: npx tsx scripts/generate-phase1.ts
 */

import * as fs from 'fs';
import * as path from 'path';

// ─── Types ──────────────────────────────────────────────────────────

interface TrainingPair {
  text: string;
  intent_label: string;
  tokens: string[];
  ner_labels: string[];
  resolved_params: Record<string, { raw: string; normalized?: string; source?: string }>;
  plan_template: string;
  steps: Array<{ tool: string; source: string; provider: string }>;
  phase: 'phase1_template';
}

interface SlotVocab {
  tags: Record<string, { bio: string[]; values: string[] }>;
}

interface CompositeShapes {
  shapes: {
    single_tool: { labels: string[] };
    two_tool_composites: { labels: Array<{ label: string; steps: string[]; types: string[]; frequency: string; example: string }> };
    three_tool_composites: { labels: Array<{ label: string; steps: string[]; types: string[]; frequency: string; example: string }> };
    system_labels: { labels: string[] };
  };
}

interface Normalizers {
  normalizers: Record<string, { mapping: Record<string, any> }>;
}

// ─── Tool → Provider mapping (from tool-config.json) ────────────────

const TOOL_PROVIDERS: Record<string, { provider: string; source: string }> = {
  request_missing_parameters: { provider: '__META__', source: 'meta' },
  fetch_emails: { provider: 'google-mail-ynxw', source: 'cache' },
  send_email: { provider: 'google-mail-ynxw', source: 'action' },
  fetch_calendar_events: { provider: 'google-calendar', source: 'cache' },
  create_calendar_event: { provider: 'google-calendar', source: 'action' },
  update_calendar_event: { provider: 'google-calendar', source: 'action' },
  fetch_entity: { provider: 'salesforce-ybzg', source: 'cache' },
  create_entity: { provider: 'salesforce-ybzg', source: 'action' },
  update_entity: { provider: 'salesforce-ybzg', source: 'action' },
  fetch_outlook_entity: { provider: 'outlook', source: 'cache' },
  create_outlook_entity: { provider: 'outlook', source: 'action' },
  update_outlook_entity: { provider: 'outlook', source: 'action' },
  fetch_outlook_event_body: { provider: 'outlook', source: 'cache' },
  fetch_notion_page: { provider: 'notion', source: 'cache' },
  create_notion_page: { provider: 'notion', source: 'action' },
  update_notion_page: { provider: 'notion', source: 'action' },
  create_note: { provider: 'notion', source: 'action' },
  search_notes: { provider: 'notion', source: 'cache' },
  send_slack_message: { provider: 'slack', source: 'action' },
  fetch_slack_messages: { provider: 'slack', source: 'cache' },
  fetch_teams_entity: { provider: 'microsoft-teams', source: 'cache' },
  send_teams_message: { provider: 'microsoft-teams', source: 'action' },
  generate_file: { provider: '__DESKTOP__', source: 'desktop' },
  save_file: { provider: '__DESKTOP__', source: 'desktop' },
  read_file: { provider: '__DESKTOP__', source: 'desktop' },
  highlight: { provider: '__DESKTOP__', source: 'attention' },
  pin: { provider: '__DESKTOP__', source: 'attention' },
  remind: { provider: '__DESKTOP__', source: 'attention' },
  browse_url: { provider: '__INTERNAL__', source: 'internal' },
  search_web: { provider: '__INTERNAL__', source: 'internal' },
};

// ─── Template definitions ───────────────────────────────────────────
// Templates use {SLOT_NAME} for BIO-tagged slots and plain text for O tokens.
// Multiple templates per tool for diversity.

interface Template {
  text: string;           // e.g. "show my {ENTITY_TYPE} from {DATE}"
  intent_label: string;
  slots: string[];        // which NER tags this template uses
}

const SINGLE_TOOL_TEMPLATES: Template[] = [
  // ─── Email (Gmail) ───
  { text: 'show my emails', intent_label: 'fetch_emails', slots: [] },
  { text: 'get my emails from {PERSON}', intent_label: 'fetch_emails', slots: ['PERSON'] },
  { text: 'show emails from {DATE}', intent_label: 'fetch_emails', slots: ['DATE'] },
  { text: 'find emails about {SUBJECT}', intent_label: 'fetch_emails', slots: ['SUBJECT'] },
  { text: 'unread emails from {PERSON}', intent_label: 'fetch_emails', slots: ['PERSON'] },
  { text: 'check my inbox', intent_label: 'fetch_emails', slots: [] },
  { text: 'any emails from {PERSON} about {SUBJECT}', intent_label: 'fetch_emails', slots: ['PERSON', 'SUBJECT'] },
  { text: 'show me recent emails', intent_label: 'fetch_emails', slots: [] },
  { text: 'emails with attachments from {DATE}', intent_label: 'fetch_emails', slots: ['DATE'] },

  { text: 'email {RECIPIENT} about {SUBJECT}', intent_label: 'send_email', slots: ['RECIPIENT', 'SUBJECT'] },
  { text: 'send an email to {RECIPIENT}', intent_label: 'send_email', slots: ['RECIPIENT'] },
  { text: 'write to {RECIPIENT} about {SUBJECT}', intent_label: 'send_email', slots: ['RECIPIENT', 'SUBJECT'] },
  { text: 'send a follow-up to {RECIPIENT}', intent_label: 'send_email', slots: ['RECIPIENT'] },
  { text: 'email the {SUBJECT} to {RECIPIENT}', intent_label: 'send_email', slots: ['SUBJECT', 'RECIPIENT'] },

  // ─── Calendar ───
  { text: 'what is on my calendar {DATE}', intent_label: 'fetch_calendar_events', slots: ['DATE'] },
  { text: 'show my meetings {DATE}', intent_label: 'fetch_calendar_events', slots: ['DATE'] },
  { text: 'any meetings with {PERSON} {DATE}', intent_label: 'fetch_calendar_events', slots: ['PERSON', 'DATE'] },
  { text: 'what do I have {DATE}', intent_label: 'fetch_calendar_events', slots: ['DATE'] },
  { text: 'show my schedule for {DATE}', intent_label: 'fetch_calendar_events', slots: ['DATE'] },
  { text: 'check my calendar', intent_label: 'fetch_calendar_events', slots: [] },

  { text: 'schedule a meeting with {RECIPIENT} {DATE}', intent_label: 'create_calendar_event', slots: ['RECIPIENT', 'DATE'] },
  { text: 'book time for {SUBJECT} {DATE}', intent_label: 'create_calendar_event', slots: ['SUBJECT', 'DATE'] },
  { text: 'create an event called {SUBJECT}', intent_label: 'create_calendar_event', slots: ['SUBJECT'] },
  { text: 'set up a call with {RECIPIENT} {DATE}', intent_label: 'create_calendar_event', slots: ['RECIPIENT', 'DATE'] },

  { text: 'move the {SUBJECT} to {DATE}', intent_label: 'update_calendar_event', slots: ['SUBJECT', 'DATE'] },
  { text: 'reschedule {SUBJECT} to {DATE}', intent_label: 'update_calendar_event', slots: ['SUBJECT', 'DATE'] },
  { text: 'cancel the {SUBJECT}', intent_label: 'update_calendar_event', slots: ['SUBJECT'] },
  { text: 'update the {SUBJECT} meeting', intent_label: 'update_calendar_event', slots: ['SUBJECT'] },

  // ─── CRM (Salesforce) ───
  { text: 'pull my {ENTITY_TYPE}', intent_label: 'fetch_entity', slots: ['ENTITY_TYPE'] },
  { text: 'show {DATE} {ENTITY_TYPE}', intent_label: 'fetch_entity', slots: ['DATE', 'ENTITY_TYPE'] },
  { text: 'get {ENTITY_TYPE} with {FILTER_FIELD} {FILTER_OP} {FILTER_VAL}', intent_label: 'fetch_entity', slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL'] },
  { text: 'find {ENTITY_TYPE} from {DATE}', intent_label: 'fetch_entity', slots: ['ENTITY_TYPE', 'DATE'] },
  { text: 'show me all {ENTITY_TYPE}', intent_label: 'fetch_entity', slots: ['ENTITY_TYPE'] },
  { text: '{ENTITY_TYPE} owned by {PERSON}', intent_label: 'fetch_entity', slots: ['ENTITY_TYPE', 'PERSON'] },
  { text: 'get the {ENTITY_TYPE} for {PERSON}', intent_label: 'fetch_entity', slots: ['ENTITY_TYPE', 'PERSON'] },

  { text: 'create a {ENTITY_TYPE} for {PERSON}', intent_label: 'create_entity', slots: ['ENTITY_TYPE', 'PERSON'] },
  { text: 'add a new {ENTITY_TYPE}', intent_label: 'create_entity', slots: ['ENTITY_TYPE'] },
  { text: 'log a {ENTITY_TYPE} for {PERSON}', intent_label: 'create_entity', slots: ['ENTITY_TYPE', 'PERSON'] },
  { text: 'create a new {ENTITY_TYPE} called {PERSON}', intent_label: 'create_entity', slots: ['ENTITY_TYPE', 'PERSON'] },

  { text: 'update the {ENTITY_TYPE} status to {TASK_STATUS}', intent_label: 'update_entity', slots: ['ENTITY_TYPE', 'TASK_STATUS'] },
  { text: 'change {ENTITY_TYPE} stage to {FILTER_VAL}', intent_label: 'update_entity', slots: ['ENTITY_TYPE', 'FILTER_VAL'] },
  { text: 'mark the {ENTITY_TYPE} as {TASK_STATUS}', intent_label: 'update_entity', slots: ['ENTITY_TYPE', 'TASK_STATUS'] },

  // ─── Outlook ───
  { text: 'check my Outlook inbox', intent_label: 'fetch_outlook_entity', slots: [] },
  { text: 'Outlook emails from {PERSON}', intent_label: 'fetch_outlook_entity', slots: ['PERSON'] },
  { text: 'show my Outlook emails from {DATE}', intent_label: 'fetch_outlook_entity', slots: ['DATE'] },

  { text: 'send via Outlook to {RECIPIENT}', intent_label: 'create_outlook_entity', slots: ['RECIPIENT'] },
  { text: 'create an Outlook event for {DATE}', intent_label: 'create_outlook_entity', slots: ['DATE'] },

  { text: 'mark that Outlook email as read', intent_label: 'update_outlook_entity', slots: [] },
  { text: 'archive the Outlook email from {PERSON}', intent_label: 'update_outlook_entity', slots: ['PERSON'] },

  { text: 'get the body of that Outlook meeting', intent_label: 'fetch_outlook_event_body', slots: [] },

  // ─── Notion ───
  { text: 'find my {SUBJECT} in Notion', intent_label: 'fetch_notion_page', slots: ['SUBJECT'] },
  { text: 'show the Notion page about {SUBJECT}', intent_label: 'fetch_notion_page', slots: ['SUBJECT'] },
  { text: 'query the project database', intent_label: 'fetch_notion_page', slots: [] },

  { text: 'create a page in Notion about {SUBJECT}', intent_label: 'create_notion_page', slots: ['SUBJECT'] },
  { text: 'add a new Notion page for {SUBJECT}', intent_label: 'create_notion_page', slots: ['SUBJECT'] },

  { text: 'update the Notion page status to {TASK_STATUS}', intent_label: 'update_notion_page', slots: ['TASK_STATUS'] },
  { text: 'archive the {SUBJECT} page in Notion', intent_label: 'update_notion_page', slots: ['SUBJECT'] },

  { text: 'jot this down', intent_label: 'create_note', slots: [] },
  { text: 'save a note about {SUBJECT}', intent_label: 'create_note', slots: ['SUBJECT'] },
  { text: 'make a note of {SUBJECT}', intent_label: 'create_note', slots: ['SUBJECT'] },

  { text: 'find my notes on {QUERY}', intent_label: 'search_notes', slots: ['QUERY'] },
  { text: 'search notes for {QUERY}', intent_label: 'search_notes', slots: ['QUERY'] },

  // ─── Slack ───
  { text: 'message {CHANNEL} on Slack', intent_label: 'send_slack_message', slots: ['CHANNEL'] },
  { text: 'DM {RECIPIENT} on Slack', intent_label: 'send_slack_message', slots: ['RECIPIENT'] },
  { text: 'post in {CHANNEL} about {SUBJECT}', intent_label: 'send_slack_message', slots: ['CHANNEL', 'SUBJECT'] },
  { text: 'send a Slack message to {CHANNEL}', intent_label: 'send_slack_message', slots: ['CHANNEL'] },

  { text: 'what did {PERSON} say in {CHANNEL}', intent_label: 'fetch_slack_messages', slots: ['PERSON', 'CHANNEL'] },
  { text: 'Slack messages about {SUBJECT}', intent_label: 'fetch_slack_messages', slots: ['SUBJECT'] },
  { text: 'check {CHANNEL} on Slack', intent_label: 'fetch_slack_messages', slots: ['CHANNEL'] },
  { text: 'show recent messages in {CHANNEL}', intent_label: 'fetch_slack_messages', slots: ['CHANNEL'] },

  // ─── Teams ───
  { text: 'Teams messages from {DATE}', intent_label: 'fetch_teams_entity', slots: ['DATE'] },
  { text: 'what is in the {CHANNEL} on Teams', intent_label: 'fetch_teams_entity', slots: ['CHANNEL'] },
  { text: 'check the Teams channel', intent_label: 'fetch_teams_entity', slots: [] },

  { text: 'post in the {CHANNEL} on Teams', intent_label: 'send_teams_message', slots: ['CHANNEL'] },
  { text: 'send a Teams message to {CHANNEL}', intent_label: 'send_teams_message', slots: ['CHANNEL'] },
  { text: 'message the team on Teams about {SUBJECT}', intent_label: 'send_teams_message', slots: ['SUBJECT'] },

  // ─── Desktop ───
  { text: 'make a {FORMAT} of the {ENTITY_TYPE}', intent_label: 'generate_file', slots: ['FORMAT', 'ENTITY_TYPE'] },
  { text: 'generate a {FORMAT}', intent_label: 'generate_file', slots: ['FORMAT'] },
  { text: 'create a {FORMAT} report', intent_label: 'generate_file', slots: ['FORMAT'] },
  { text: 'make a {FORMAT} using the {TEMPLATE}', intent_label: 'generate_file', slots: ['FORMAT', 'TEMPLATE'] },
  { text: 'export to {FORMAT}', intent_label: 'generate_file', slots: ['FORMAT'] },

  { text: 'save it to {DESTINATION}', intent_label: 'save_file', slots: ['DESTINATION'] },
  { text: 'put that on {DESTINATION}', intent_label: 'save_file', slots: ['DESTINATION'] },
  { text: 'save the file to {DESTINATION}', intent_label: 'save_file', slots: ['DESTINATION'] },

  { text: 'read the {FILEPATH}', intent_label: 'read_file', slots: ['FILEPATH'] },
  { text: 'parse that {FORMAT}', intent_label: 'read_file', slots: ['FORMAT'] },
  { text: 'import the {FILEPATH}', intent_label: 'read_file', slots: ['FILEPATH'] },
  { text: 'open {FILEPATH}', intent_label: 'read_file', slots: ['FILEPATH'] },

  // ─── Attention ───
  { text: 'highlight this {ENTITY_TYPE}', intent_label: 'highlight', slots: ['ENTITY_TYPE'] },
  { text: 'flag that email in {COLOR}', intent_label: 'highlight', slots: ['COLOR'] },
  { text: 'mark it as {LABEL_TEXT}', intent_label: 'highlight', slots: ['LABEL_TEXT'] },

  { text: 'pin this {ENTITY_TYPE}', intent_label: 'pin', slots: ['ENTITY_TYPE'] },
  { text: 'keep this visible', intent_label: 'pin', slots: [] },
  { text: 'pin {PERSON} for quick access', intent_label: 'pin', slots: ['PERSON'] },

  { text: 'remind me {REMINDER_TIME}', intent_label: 'remind', slots: ['REMINDER_TIME'] },
  { text: 'follow up {REMINDER_TIME}', intent_label: 'remind', slots: ['REMINDER_TIME'] },
  { text: 'set a reminder for {REMINDER_TIME}', intent_label: 'remind', slots: ['REMINDER_TIME'] },
  { text: 'remind me to check on this {REMINDER_TIME}', intent_label: 'remind', slots: ['REMINDER_TIME'] },

  // ─── Research ───
  { text: 'look up {QUERY}', intent_label: 'search_web', slots: ['QUERY'] },
  { text: 'search for {QUERY}', intent_label: 'search_web', slots: ['QUERY'] },
  { text: 'search the web for {QUERY}', intent_label: 'search_web', slots: ['QUERY'] },

  { text: 'check that link', intent_label: 'browse_url', slots: [] },
  { text: 'open {URL}', intent_label: 'browse_url', slots: ['URL'] },
  { text: 'look at {URL}', intent_label: 'browse_url', slots: ['URL'] },
];

// ─── Composite templates ────────────────────────────────────────────

const COMPOSITE_TEMPLATES: Template[] = [
  // fetch_entity → send_email
  { text: 'pull the {DATE} {ENTITY_TYPE} and email them to {RECIPIENT}', intent_label: 'fetch_entity__send_email', slots: ['DATE', 'ENTITY_TYPE', 'RECIPIENT'] },
  { text: 'get {ENTITY_TYPE} with {FILTER_FIELD} {FILTER_OP} {FILTER_VAL} and send to {RECIPIENT}', intent_label: 'fetch_entity__send_email', slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL', 'RECIPIENT'] },
  { text: 'email {RECIPIENT} the {ENTITY_TYPE} from {DATE}', intent_label: 'fetch_entity__send_email', slots: ['RECIPIENT', 'ENTITY_TYPE', 'DATE'] },

  // fetch_entity → generate_file
  { text: 'make a {FORMAT} of {DATE} {ENTITY_TYPE}', intent_label: 'fetch_entity__generate_file', slots: ['FORMAT', 'DATE', 'ENTITY_TYPE'] },
  { text: 'export {ENTITY_TYPE} to {FORMAT}', intent_label: 'fetch_entity__generate_file', slots: ['ENTITY_TYPE', 'FORMAT'] },
  { text: 'take the {ENTITY_TYPE} and create a {FORMAT}', intent_label: 'fetch_entity__generate_file', slots: ['ENTITY_TYPE', 'FORMAT'] },

  // fetch_entity → send_slack_message
  { text: 'pull the {ENTITY_TYPE} and post in {CHANNEL} on Slack', intent_label: 'fetch_entity__send_slack_message', slots: ['ENTITY_TYPE', 'CHANNEL'] },
  { text: 'share the {ENTITY_TYPE} summary in {CHANNEL}', intent_label: 'fetch_entity__send_slack_message', slots: ['ENTITY_TYPE', 'CHANNEL'] },

  // fetch_entity → send_teams_message
  { text: 'get the {ENTITY_TYPE} and share in {CHANNEL} on Teams', intent_label: 'fetch_entity__send_teams_message', slots: ['ENTITY_TYPE', 'CHANNEL'] },

  // fetch_entity → highlight
  { text: 'flag all {ENTITY_TYPE} closing {DATE}', intent_label: 'fetch_entity__highlight', slots: ['ENTITY_TYPE', 'DATE'] },
  { text: 'highlight {ENTITY_TYPE} with {FILTER_FIELD} {FILTER_OP} {FILTER_VAL}', intent_label: 'fetch_entity__highlight', slots: ['ENTITY_TYPE', 'FILTER_FIELD', 'FILTER_OP', 'FILTER_VAL'] },

  // fetch_entity → create_note
  { text: 'pull the {ENTITY_TYPE} details and save a note', intent_label: 'fetch_entity__create_note', slots: ['ENTITY_TYPE'] },

  // fetch_emails → create_entity
  { text: 'log the email from {PERSON} as a new {ENTITY_TYPE}', intent_label: 'fetch_emails__create_entity', slots: ['PERSON', 'ENTITY_TYPE'] },
  { text: 'take the email from {PERSON} and create a {ENTITY_TYPE}', intent_label: 'fetch_emails__create_entity', slots: ['PERSON', 'ENTITY_TYPE'] },

  // fetch_emails → create_note
  { text: 'save the key points from {PERSON} email as a note', intent_label: 'fetch_emails__create_note', slots: ['PERSON'] },

  // fetch_emails → send_slack_message
  { text: 'forward the {SUBJECT} email summary to {CHANNEL}', intent_label: 'fetch_emails__send_slack_message', slots: ['SUBJECT', 'CHANNEL'] },

  // fetch_calendar_events → send_email
  { text: 'send my {DATE} schedule to {RECIPIENT}', intent_label: 'fetch_calendar_events__send_email', slots: ['DATE', 'RECIPIENT'] },
  { text: 'email {RECIPIENT} my meetings for {DATE}', intent_label: 'fetch_calendar_events__send_email', slots: ['RECIPIENT', 'DATE'] },

  // fetch_calendar_events → send_slack_message
  { text: 'post {DATE} meetings in {CHANNEL}', intent_label: 'fetch_calendar_events__send_slack_message', slots: ['DATE', 'CHANNEL'] },

  // fetch_notion_page → send_email
  { text: 'email the {SUBJECT} notes to {RECIPIENT}', intent_label: 'fetch_notion_page__send_email', slots: ['SUBJECT', 'RECIPIENT'] },

  // fetch_slack_messages → create_note
  { text: 'save what {PERSON} said in {CHANNEL} as a note', intent_label: 'fetch_slack_messages__create_note', slots: ['PERSON', 'CHANNEL'] },

  // read_file → create_entity
  { text: 'import the {ENTITY_TYPE} from {FILEPATH} into Salesforce', intent_label: 'read_file__create_entity', slots: ['ENTITY_TYPE', 'FILEPATH'] },
  { text: 'take the {FILEPATH} and create {ENTITY_TYPE} from it', intent_label: 'read_file__create_entity', slots: ['FILEPATH', 'ENTITY_TYPE'] },

  // read_file → send_email
  { text: 'grab the summary from {FILEPATH} and email to {RECIPIENT}', intent_label: 'read_file__send_email', slots: ['FILEPATH', 'RECIPIENT'] },

  // search_web → create_note
  { text: 'look up {QUERY} and save a summary', intent_label: 'search_web__create_note', slots: ['QUERY'] },
  { text: 'research {QUERY} and make a note of it', intent_label: 'search_web__create_note', slots: ['QUERY'] },

  // generate_file → save_file
  { text: 'create a {FORMAT} report and save to {DESTINATION}', intent_label: 'generate_file__save_file', slots: ['FORMAT', 'DESTINATION'] },
  { text: 'make a {FORMAT} and put it on {DESTINATION}', intent_label: 'generate_file__save_file', slots: ['FORMAT', 'DESTINATION'] },

  // generate_file → send_email
  { text: 'make a {FORMAT} and email it to {RECIPIENT}', intent_label: 'generate_file__send_email', slots: ['FORMAT', 'RECIPIENT'] },
  { text: 'create a {FORMAT} summary and send to {RECIPIENT}', intent_label: 'generate_file__send_email', slots: ['FORMAT', 'RECIPIENT'] },

  // fetch_entity → remind
  { text: 'check on that {ENTITY_TYPE} and remind me {REMINDER_TIME}', intent_label: 'fetch_entity__remind', slots: ['ENTITY_TYPE', 'REMINDER_TIME'] },

  // fetch_emails → remind
  { text: 'remind me to reply to {PERSON} email {REMINDER_TIME}', intent_label: 'fetch_emails__remind', slots: ['PERSON', 'REMINDER_TIME'] },

  // ─── 3-tool composites ───
  // fetch_entity → generate_file → send_email
  { text: 'pull {DATE} {ENTITY_TYPE} make a {FORMAT} and email to {RECIPIENT}', intent_label: 'fetch_entity__generate_file__send_email', slots: ['DATE', 'ENTITY_TYPE', 'FORMAT', 'RECIPIENT'] },
  { text: 'take the {ENTITY_TYPE} create a {FORMAT} report and send to {RECIPIENT}', intent_label: 'fetch_entity__generate_file__send_email', slots: ['ENTITY_TYPE', 'FORMAT', 'RECIPIENT'] },

  // fetch_entity → generate_file → save_file
  { text: 'export {ENTITY_TYPE} to {FORMAT} and save to {DESTINATION}', intent_label: 'fetch_entity__generate_file__save_file', slots: ['ENTITY_TYPE', 'FORMAT', 'DESTINATION'] },
  { text: 'pull {DATE} {ENTITY_TYPE} make a {FORMAT} and put on {DESTINATION}', intent_label: 'fetch_entity__generate_file__save_file', slots: ['DATE', 'ENTITY_TYPE', 'FORMAT', 'DESTINATION'] },

  // fetch_entity → generate_file → send_slack_message
  { text: 'make a {FORMAT} of {ENTITY_TYPE} and share in {CHANNEL}', intent_label: 'fetch_entity__generate_file__send_slack_message', slots: ['FORMAT', 'ENTITY_TYPE', 'CHANNEL'] },

  // fetch_emails → create_entity → send_slack_message
  { text: 'log the email from {PERSON} as a {ENTITY_TYPE} and notify {CHANNEL}', intent_label: 'fetch_emails__create_entity__send_slack_message', slots: ['PERSON', 'ENTITY_TYPE', 'CHANNEL'] },

  // fetch_entity → send_email → remind
  { text: 'email the {ENTITY_TYPE} update to {RECIPIENT} and remind me to check {REMINDER_TIME}', intent_label: 'fetch_entity__send_email__remind', slots: ['ENTITY_TYPE', 'RECIPIENT', 'REMINDER_TIME'] },

  // read_file → create_entity → send_email
  { text: 'import {ENTITY_TYPE} from {FILEPATH} and email a confirmation to {RECIPIENT}', intent_label: 'read_file__create_entity__send_email', slots: ['ENTITY_TYPE', 'FILEPATH', 'RECIPIENT'] },
];

// ─── OOS / negative templates ───────────────────────────────────────

const OOS_TEMPLATES: string[] = [
  'play some music',
  'what is the weather like',
  'tell me a joke',
  'set the thermostat to 72',
  'order pizza',
  'turn off the lights',
  'what time is it',
  'how tall is Mount Everest',
  'translate hello to Spanish',
  'what is 42 times 7',
];

// ─── Generation engine ──────────────────────────────────────────────

function loadConfig<T>(filename: string): T {
  const filePath = path.resolve(__dirname, '..', 'config', filename);
  return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
}

function pickRandom<T>(arr: T[]): T {
  return arr[Math.floor(Math.random() * arr.length)];
}

function pickN<T>(arr: T[], n: number): T[] {
  const shuffled = [...arr].sort(() => Math.random() - 0.5);
  return shuffled.slice(0, n);
}

function tokenize(text: string): string[] {
  return text.split(/\s+/).filter(Boolean);
}

/**
 * Expand a template with random slot values and produce BIO labels.
 * Multi-word slot values get B-TAG for first token, I-TAG for rest.
 */
function expandTemplate(
  template: Template,
  vocab: SlotVocab,
  normalizers: Normalizers,
): TrainingPair | null {
  const slotValues: Record<string, string> = {};

  // Pick a random value for each slot
  for (const slotName of template.slots) {
    const slotDef = vocab.tags[slotName];
    if (!slotDef) continue;
    slotValues[slotName] = pickRandom(slotDef.values);
  }

  // Expand the template text
  let expandedText = template.text;
  for (const [slotName, value] of Object.entries(slotValues)) {
    expandedText = expandedText.replace(`{${slotName}}`, value);
  }

  // Tokenize and assign BIO labels
  const tokens: string[] = [];
  const nerLabels: string[] = [];

  // Split text into segments: plain text and slot references
  const parts = template.text.split(/(\{[A-Z_]+\})/);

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

  // Build resolved_params
  const resolvedParams: Record<string, any> = {};
  for (const [slotName, rawValue] of Object.entries(slotValues)) {
    const normMap = normalizers.normalizers[slotName]?.mapping;
    const normalized = normMap?.[rawValue];
    resolvedParams[slotName] = {
      raw: rawValue,
      ...(normalized !== undefined ? { normalized: typeof normalized === 'object' ? JSON.stringify(normalized) : String(normalized) } : {}),
      source: 'template',
    };
  }

  // Build steps from label
  const toolNames = template.intent_label.split('__');
  const steps = toolNames.map(toolName => ({
    tool: toolName,
    source: TOOL_PROVIDERS[toolName]?.source || 'unknown',
    provider: TOOL_PROVIDERS[toolName]?.provider || 'unknown',
  }));

  return {
    text: tokens.join(' '),
    intent_label: template.intent_label,
    tokens,
    ner_labels: nerLabels,
    resolved_params: resolvedParams,
    plan_template: template.intent_label,
    steps,
    phase: 'phase1_template',
  };
}

// ─── Main ───────────────────────────────────────────────────────────

function main() {
  console.log('ASO Phase 1 — Template Expansion Training Data Generator');
  console.log('=========================================================\n');

  const vocab = loadConfig<SlotVocab>('ner-slot-vocab.json');
  const normalizers = loadConfig<Normalizers>('entity-normalizers.json');
  const shapes = loadConfig<CompositeShapes>('composite-shapes.json');

  console.log(`Loaded ${Object.keys(vocab.tags).length} NER tag types`);
  console.log(`Loaded ${Object.keys(normalizers.normalizers).length} normalizer mappings`);
  console.log(`Loaded ${shapes.shapes.single_tool.labels.length} single-tool labels`);
  console.log(`Loaded ${shapes.shapes.two_tool_composites.labels.length} 2-tool composite shapes`);
  console.log(`Loaded ${shapes.shapes.three_tool_composites.labels.length} 3-tool composite shapes\n`);

  const allTemplates = [...SINGLE_TOOL_TEMPLATES, ...COMPOSITE_TEMPLATES];
  const pairs: TrainingPair[] = [];

  // For each template, generate multiple expansions with different slot values
  const EXPANSIONS_PER_TEMPLATE = 60; // ~100 templates × 60 expansions ≈ ~6,000 pairs

  for (const template of allTemplates) {
    const numExpansions = template.slots.length === 0 ? 1 : EXPANSIONS_PER_TEMPLATE;

    for (let i = 0; i < numExpansions; i++) {
      const pair = expandTemplate(template, vocab, normalizers);
      if (pair) pairs.push(pair);
    }
  }

  // Add OOS examples
  for (const text of OOS_TEMPLATES) {
    const toks = tokenize(text);
    pairs.push({
      text,
      intent_label: '__OUT_OF_SCOPE__',
      tokens: toks,
      ner_labels: toks.map(() => 'O'),
      resolved_params: {},
      plan_template: '__OUT_OF_SCOPE__',
      steps: [],
      phase: 'phase1_template',
    });
  }

  // Shuffle
  pairs.sort(() => Math.random() - 0.5);

  // Write output
  const outPath = path.resolve(__dirname, '..', 'data', 'phase1_templates.jsonl');
  const lines = pairs.map(p => JSON.stringify(p));
  fs.writeFileSync(outPath, lines.join('\n') + '\n', 'utf-8');

  // Stats
  const labelCounts: Record<string, number> = {};
  for (const p of pairs) {
    labelCounts[p.intent_label] = (labelCounts[p.intent_label] || 0) + 1;
  }

  console.log(`Generated ${pairs.length} training pairs`);
  console.log(`Written to: ${outPath}`);
  console.log(`\nLabel distribution:`);

  const sorted = Object.entries(labelCounts).sort((a, b) => b[1] - a[1]);
  for (const [label, count] of sorted) {
    console.log(`  ${label.padEnd(50)} ${count}`);
  }

  console.log(`\nUnique labels: ${Object.keys(labelCounts).length}`);
  console.log(`\nDone. Phase 1 complete ✓`);
}

main();
