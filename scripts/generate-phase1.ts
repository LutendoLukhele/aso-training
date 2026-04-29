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
import { buildSteps, buildParamSchema } from './lib/orchestration';

// ─── Types ──────────────────────────────────────────────────────────

interface TrainingPair {
  text: string;
  intent_label: string;
  tokens: string[];
  ner_labels: string[];
  resolved_params: Record<string, { raw: string; normalized?: string; source?: string }>;
  param_schema: Record<string, { tool: string; arg: string; normalize: boolean }>;
  plan_template: string;
  steps: Array<{ tool: string; source: string; provider: string; arguments: Record<string, any> }>;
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

// Provider roles + param mappings are loaded by scripts/lib/orchestration.ts
// from config/orchestration-schema.json — no hardcoded Nango keys here.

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
  { text: 'show the full Outlook email body', intent_label: 'fetch_outlook_event_body', slots: [] },
  { text: 'read the body of the Outlook event', intent_label: 'fetch_outlook_event_body', slots: [] },
  { text: 'what does the Outlook meeting invite say', intent_label: 'fetch_outlook_event_body', slots: [] },
  { text: 'get the content of that Outlook message', intent_label: 'fetch_outlook_event_body', slots: [] },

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

  // fetch_emails → highlight
  { text: 'flag the email from {PERSON} in {COLOR}', intent_label: 'fetch_emails__highlight', slots: ['PERSON', 'COLOR'] },
  { text: 'highlight emails about {SUBJECT} from {DATE}', intent_label: 'fetch_emails__highlight', slots: ['SUBJECT', 'DATE'] },
  { text: 'mark emails from {PERSON} as {LABEL_TEXT}', intent_label: 'fetch_emails__highlight', slots: ['PERSON', 'LABEL_TEXT'] },

  // fetch_calendar_events → generate_file
  { text: 'export my {DATE} meetings to a {FORMAT}', intent_label: 'fetch_calendar_events__generate_file', slots: ['DATE', 'FORMAT'] },
  { text: 'create a {FORMAT} of this week\'s schedule', intent_label: 'fetch_calendar_events__generate_file', slots: ['FORMAT'] },
  { text: 'make a {FORMAT} from the {DATE} calendar', intent_label: 'fetch_calendar_events__generate_file', slots: ['FORMAT', 'DATE'] },

  // fetch_notion_page → send_slack_message
  { text: 'post the {SUBJECT} notes in {CHANNEL}', intent_label: 'fetch_notion_page__send_slack_message', slots: ['SUBJECT', 'CHANNEL'] },
  { text: 'share the Notion page about {SUBJECT} in {CHANNEL}', intent_label: 'fetch_notion_page__send_slack_message', slots: ['SUBJECT', 'CHANNEL'] },
  { text: 'send the {SUBJECT} Notion summary to {CHANNEL}', intent_label: 'fetch_notion_page__send_slack_message', slots: ['SUBJECT', 'CHANNEL'] },

  // fetch_slack_messages → create_entity
  { text: 'turn that {CHANNEL} Slack thread into a {ENTITY_TYPE}', intent_label: 'fetch_slack_messages__create_entity', slots: ['CHANNEL', 'ENTITY_TYPE'] },
  { text: 'log what {PERSON} said in {CHANNEL} as a {ENTITY_TYPE}', intent_label: 'fetch_slack_messages__create_entity', slots: ['PERSON', 'CHANNEL', 'ENTITY_TYPE'] },
  { text: 'create a {ENTITY_TYPE} from the {CHANNEL} messages', intent_label: 'fetch_slack_messages__create_entity', slots: ['ENTITY_TYPE', 'CHANNEL'] },

  // read_file → send_slack_message
  { text: 'read {FILEPATH} and post a summary in {CHANNEL}', intent_label: 'read_file__send_slack_message', slots: ['FILEPATH', 'CHANNEL'] },
  { text: 'share the contents of {FILEPATH} in {CHANNEL}', intent_label: 'read_file__send_slack_message', slots: ['FILEPATH', 'CHANNEL'] },
  { text: 'parse {FILEPATH} and send to {CHANNEL} on Slack', intent_label: 'read_file__send_slack_message', slots: ['FILEPATH', 'CHANNEL'] },

  // search_web → send_email
  { text: 'look up {QUERY} and email the results to {RECIPIENT}', intent_label: 'search_web__send_email', slots: ['QUERY', 'RECIPIENT'] },
  { text: 'research {QUERY} and send a summary to {RECIPIENT}', intent_label: 'search_web__send_email', slots: ['QUERY', 'RECIPIENT'] },
  { text: 'search for {QUERY} and email {RECIPIENT} the findings', intent_label: 'search_web__send_email', slots: ['QUERY', 'RECIPIENT'] },

  // fetch_outlook_entity → create_entity
  { text: 'log the Outlook email from {PERSON} as a {ENTITY_TYPE}', intent_label: 'fetch_outlook_entity__create_entity', slots: ['PERSON', 'ENTITY_TYPE'] },
  { text: 'take the Outlook message and create a {ENTITY_TYPE}', intent_label: 'fetch_outlook_entity__create_entity', slots: ['ENTITY_TYPE'] },
  { text: 'import the Outlook email from {PERSON} as a new {ENTITY_TYPE}', intent_label: 'fetch_outlook_entity__create_entity', slots: ['PERSON', 'ENTITY_TYPE'] },

  // fetch_outlook_entity → send_slack_message
  { text: 'forward the Outlook email from {PERSON} to {CHANNEL}', intent_label: 'fetch_outlook_entity__send_slack_message', slots: ['PERSON', 'CHANNEL'] },
  { text: 'post the Outlook update from {PERSON} in {CHANNEL}', intent_label: 'fetch_outlook_entity__send_slack_message', slots: ['PERSON', 'CHANNEL'] },
  { text: 'share the Outlook email about {SUBJECT} in {CHANNEL}', intent_label: 'fetch_outlook_entity__send_slack_message', slots: ['SUBJECT', 'CHANNEL'] },

  // fetch_teams_entity → create_note
  { text: 'save the Teams message from {PERSON} as a note', intent_label: 'fetch_teams_entity__create_note', slots: ['PERSON'] },
  { text: 'note down what was discussed in the {CHANNEL} Teams channel', intent_label: 'fetch_teams_entity__create_note', slots: ['CHANNEL'] },
  { text: 'take the Teams update and save it as a note', intent_label: 'fetch_teams_entity__create_note', slots: [] },

  // fetch_entity → pin
  { text: 'pin the {ENTITY_TYPE} for {PERSON}', intent_label: 'fetch_entity__pin', slots: ['ENTITY_TYPE', 'PERSON'] },
  { text: 'pull the {ENTITY_TYPE} and pin it', intent_label: 'fetch_entity__pin', slots: ['ENTITY_TYPE'] },
  { text: 'get that {ENTITY_TYPE} and keep it pinned', intent_label: 'fetch_entity__pin', slots: ['ENTITY_TYPE'] },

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

  // fetch_calendar_events → generate_file → send_email
  { text: 'export {DATE} meetings to {FORMAT} and email to {RECIPIENT}', intent_label: 'fetch_calendar_events__generate_file__send_email', slots: ['DATE', 'FORMAT', 'RECIPIENT'] },
  { text: 'make a {FORMAT} of this week\'s schedule and send it to {RECIPIENT}', intent_label: 'fetch_calendar_events__generate_file__send_email', slots: ['FORMAT', 'RECIPIENT'] },
  { text: 'take the {DATE} calendar create a {FORMAT} and email {RECIPIENT}', intent_label: 'fetch_calendar_events__generate_file__send_email', slots: ['DATE', 'FORMAT', 'RECIPIENT'] },

  // fetch_entity → generate_file → send_teams_message
  { text: 'create a {FORMAT} of {ENTITY_TYPE} and share in {CHANNEL} on Teams', intent_label: 'fetch_entity__generate_file__send_teams_message', slots: ['FORMAT', 'ENTITY_TYPE', 'CHANNEL'] },
  { text: 'pull {ENTITY_TYPE} make a {FORMAT} and post it in the {CHANNEL} Teams channel', intent_label: 'fetch_entity__generate_file__send_teams_message', slots: ['ENTITY_TYPE', 'FORMAT', 'CHANNEL'] },
  { text: 'export {ENTITY_TYPE} to {FORMAT} and send to {CHANNEL} on Teams', intent_label: 'fetch_entity__generate_file__send_teams_message', slots: ['ENTITY_TYPE', 'FORMAT', 'CHANNEL'] },

  // search_web → generate_file → send_email
  { text: 'research {QUERY} make a {FORMAT} and email it to {RECIPIENT}', intent_label: 'search_web__generate_file__send_email', slots: ['QUERY', 'FORMAT', 'RECIPIENT'] },
  { text: 'look up {QUERY} create a {FORMAT} report and send to {RECIPIENT}', intent_label: 'search_web__generate_file__send_email', slots: ['QUERY', 'FORMAT', 'RECIPIENT'] },
  { text: 'search for {QUERY} put it in a {FORMAT} and email {RECIPIENT}', intent_label: 'search_web__generate_file__send_email', slots: ['QUERY', 'FORMAT', 'RECIPIENT'] },

  // fetch_notion_page → generate_file → send_email
  { text: 'take the {SUBJECT} Notion page export to {FORMAT} and email {RECIPIENT}', intent_label: 'fetch_notion_page__generate_file__send_email', slots: ['SUBJECT', 'FORMAT', 'RECIPIENT'] },
  { text: 'pull the {SUBJECT} notes create a {FORMAT} and send to {RECIPIENT}', intent_label: 'fetch_notion_page__generate_file__send_email', slots: ['SUBJECT', 'FORMAT', 'RECIPIENT'] },
  { text: 'export {SUBJECT} from Notion to {FORMAT} and email {RECIPIENT}', intent_label: 'fetch_notion_page__generate_file__send_email', slots: ['SUBJECT', 'FORMAT', 'RECIPIENT'] },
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
  'dim the bedroom lights',
  'call mom',
  'navigate to the airport',
  'book a flight to London',
  'show me the news',
  'take a photo',
  'what is Bitcoin at',
  'add milk to the shopping list',
  'open Instagram',
  'record a voice memo',
  'set an alarm for 7am',
  'what is the capital of France',
  'how do I cook risotto',
  'unlock the front door',
  'play the next episode',
];

// Ambiguous — could match multiple intents
const AMBIGUOUS_TEMPLATES: string[] = [
  'send it',
  'check that',
  'get the thing',
  'update it',
  'show me',
  'do the usual',
  'the same as last time',
  'pull it up',
  'forward that',
  'share this',
  'save it somewhere',
  'make one of those',
  'remind me',
  'flag it',
  'get me the numbers',
  'do what you did before',
  'the one from yesterday',
  'that file',
  'send that over',
  'look into it',
];

// Desktop action — OS-level actions outside ASO tool scope
const DESKTOP_ACTION_TEMPLATES: string[] = [
  'take a screenshot',
  'open the terminal',
  'copy this to clipboard',
  'paste it here',
  'move this window',
  'open finder',
  'switch to the other app',
  'close this tab',
  'zoom in',
  'full screen please',
  'open system preferences',
  'empty the trash',
  'show desktop',
  'open a new window',
  'minimize this',
];

// Request missing parameters — user gave incomplete intent
const REQUEST_MISSING_TEMPLATES: string[] = [
  'send the email',
  'create the report',
  'schedule the meeting',
  'update the record',
  'post the message',
  'generate the file',
  'fetch the data',
  'log the activity',
  'save the document',
  'remind me about it',
  'search for it',
  'make a note',
  'export the results',
  'send the summary',
  'create the task',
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

  // Build steps with symbolic provider roles + resolved arguments
  const toolNames = template.intent_label.split('__').filter(t => !t.startsWith('_'));
  const steps = buildSteps(toolNames, resolvedParams);
  const paramSchema = buildParamSchema(toolNames, resolvedParams);

  return {
    text: tokens.join(' '),
    intent_label: template.intent_label,
    tokens,
    ner_labels: nerLabels,
    resolved_params: resolvedParams,
    param_schema: paramSchema,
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
      param_schema: {},
      plan_template: '__OUT_OF_SCOPE__',
      steps: [],
      phase: 'phase1_template',
    });
  }

  // Add AMBIGUOUS examples
  for (const text of AMBIGUOUS_TEMPLATES) {
    const toks = tokenize(text);
    pairs.push({
      text,
      intent_label: '__AMBIGUOUS__',
      tokens: toks,
      ner_labels: toks.map(() => 'O'),
      resolved_params: {},
      param_schema: {},
      plan_template: '__AMBIGUOUS__',
      steps: [],
      phase: 'phase1_template',
    });
  }

  // Add DESKTOP_ACTION examples
  for (const text of DESKTOP_ACTION_TEMPLATES) {
    const toks = tokenize(text);
    pairs.push({
      text,
      intent_label: '__DESKTOP_ACTION__',
      tokens: toks,
      ner_labels: toks.map(() => 'O'),
      resolved_params: {},
      param_schema: {},
      plan_template: '__DESKTOP_ACTION__',
      steps: [],
      phase: 'phase1_template',
    });
  }

  // Add request_missing_parameters examples
  for (const text of REQUEST_MISSING_TEMPLATES) {
    const toks = tokenize(text);
    pairs.push({
      text,
      intent_label: 'request_missing_parameters',
      tokens: toks,
      ner_labels: toks.map(() => 'O'),
      resolved_params: {},
      param_schema: {},
      plan_template: 'request_missing_parameters',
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
