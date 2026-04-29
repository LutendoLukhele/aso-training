/**
 * scripts/lib/orchestration.ts
 *
 * Shared helpers for training data generators.
 *
 * Responsibilities:
 *  1. Replace hardcoded Nango provider config keys with symbolic roles
 *     (e.g. __CRM__, __EMAIL__) that the runtime resolves via
 *     ProviderAwareToolFilter after querying the user's active connections.
 *
 *  2. Build per-step `arguments` by looking up which NER slots were
 *     extracted and mapping them to tool argument paths via paramMappings.
 *
 *  3. Build a top-level `param_schema` that documents the NER-slot →
 *     tool-argument mapping for each training pair — giving the model
 *     explicit supervision on WHY slots were extracted.
 */

import * as fs from 'fs';
import * as path from 'path';

// ─── Schema types ────────────────────────────────────────────────────

export interface ProviderRole {
  role: string;   // e.g. "__CRM__", "__EMAIL__"
  source: string; // e.g. "cache", "action", "desktop"
}

export interface ParamMapping {
  from_slot: string;  // NER slot key from ner-slot-vocab.json
  normalize: boolean; // use entity-normalizers.json when true
}

export interface OrchestrationSchema {
  providerRoles:  Record<string, ProviderRole>;
  paramMappings:  Record<string, Record<string, ParamMapping>>;
}

// ─── Resolved types (written into JSONL) ────────────────────────────

export interface ResolvedStep {
  tool:      string;
  source:    string;
  provider:  string;               // symbolic role — never a Nango key
  arguments: Record<string, any>;  // filled with extracted slot values
}

export interface ParamSchemaEntry {
  tool:      string;
  arg:       string;  // dot-path, e.g. "filters.dateRange"
  normalize: boolean;
}

export type ParamSchema = Record<string, ParamSchemaEntry>;

// ─── Module-level cache ──────────────────────────────────────────────

let _schema: OrchestrationSchema | null = null;

function loadSchema(): OrchestrationSchema {
  if (_schema) return _schema;
  const p = path.resolve(__dirname, '..', '..', 'config', 'orchestration-schema.json');
  _schema = JSON.parse(fs.readFileSync(p, 'utf-8')) as OrchestrationSchema;
  return _schema;
}

// ─── Public helpers ──────────────────────────────────────────────────

/**
 * Returns the symbolic role + source for a tool.
 * Falls back to provider: "__UNKNOWN__" so nothing is lost on new tools.
 */
export function getProviderRole(toolName: string): ProviderRole {
  const schema = loadSchema();
  return schema.providerRoles[toolName] ?? { role: '__UNKNOWN__', source: 'unknown' };
}

/**
 * Builds the `arguments` object for one tool step by matching extracted
 * NER slots to the tool's paramMappings.
 *
 * @param toolName       - e.g. "fetch_entity"
 * @param resolvedParams - the pair's resolved_params Record
 */
export function buildStepArguments(
  toolName: string,
  resolvedParams: Record<string, { raw: string; normalized?: string }>,
): Record<string, any> {
  const schema   = loadSchema();
  const mappings = schema.paramMappings[toolName];
  if (!mappings) return {};

  const args: Record<string, any> = {};
  for (const [argPath, mapping] of Object.entries(mappings)) {
    const slotVal = resolvedParams[mapping.from_slot];
    if (!slotVal) continue;
    const value =
      mapping.normalize && slotVal.normalized ? slotVal.normalized : slotVal.raw;
    setNested(args, argPath, value);
  }
  return args;
}

/**
 * Builds the top-level `param_schema` for a training pair — documents
 * which NER slot maps to which tool + argument path.
 *
 * Only includes slots that were actually extracted in this pair.
 *
 * @param toolNames      - ordered list of tool names in the plan
 * @param resolvedParams - the pair's resolved_params Record
 */
export function buildParamSchema(
  toolNames: string[],
  resolvedParams: Record<string, { raw: string; normalized?: string }>,
): ParamSchema {
  const schema      = loadSchema();
  const paramSchema: ParamSchema = {};

  for (const toolName of toolNames) {
    const mappings = schema.paramMappings[toolName];
    if (!mappings) continue;
    for (const [argPath, mapping] of Object.entries(mappings)) {
      if (resolvedParams[mapping.from_slot] && !paramSchema[mapping.from_slot]) {
        paramSchema[mapping.from_slot] = {
          tool:      toolName,
          arg:       argPath,
          normalize: mapping.normalize,
        };
      }
    }
  }
  return paramSchema;
}

/**
 * Convenience wrapper: given a list of tool names and resolved params,
 * returns the full `steps` array with symbolic provider roles + arguments.
 */
export function buildSteps(
  toolNames: string[],
  resolvedParams: Record<string, { raw: string; normalized?: string }>,
): ResolvedStep[] {
  return toolNames.map(t => {
    const role = getProviderRole(t);
    return {
      tool:      t,
      source:    role.source,
      provider:  role.role,
      arguments: buildStepArguments(t, resolvedParams),
    };
  });
}

// ─── Private util ────────────────────────────────────────────────────

function setNested(obj: Record<string, any>, dotPath: string, value: any): void {
  const parts = dotPath.split('.');
  let cur = obj;
  for (let i = 0; i < parts.length - 1; i++) {
    if (cur[parts[i]] === undefined) cur[parts[i]] = {};
    cur = cur[parts[i]];
  }
  cur[parts[parts.length - 1]] = value;
}
