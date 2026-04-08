# ASO Training — Phase 0

Training data generation pipeline for the ASO 2-model intent classification + NER system.

## Architecture

Two DistilBERT ONNX models (~132 MB total):
- **M1 — Intent Classifier**: classifies user utterance → one of 73 intent labels
- **M2 — NER Extractor**: token-level BIO tagging → 41 tags (20 entity types × B/I + O)

## Pipeline Overview

```
Phase 1  →  Phase 2  →  Phase 3-6  →  Combine  →  Validate
templates   paraphrase  adversarial    merge       BIO check
~6k pairs   ~12k        ~13k           dedup       alignment
                                       split 80/10/10
```

| Phase | Script | Description | Target |
|-------|--------|-------------|--------|
| 1 | `generate-phase1.ts` | Mechanical template expansion with BIO tags | ~6,000 |
| 2 | `generate-phase2.ts` | LLM paraphrase (Groq, 4 axes) | ~12,000 |
| 3 | `generate-phase3.ts` | Adversarial/negative examples | ~3,000 |
| 4 | `generate-phase4.ts` | Complex multi-filter CRM queries | ~4,000 |
| 5 | `generate-phase5.ts` | Cross-provider composites | ~3,000 |
| 6 | `generate-phase6.ts` | Desktop + attention composites | ~3,000 |

**Total target: ~31,000 BIO-aligned pairs**

## Quick Start

```bash
npm install

# Run the full pipeline
npm run pipeline

# Or run phases individually
npm run phase1
npm run phase2   # requires GROQ_API_KEY
npm run phase3
npm run phase4
npm run phase5
npm run phase6
npm run combine
npm run validate
```

## Directory Structure

```
aso-training/
├── config/
│   ├── composite-shapes.json    # 73 intent labels (single + composite + system)
│   ├── ner-slot-vocab.json      # 20 entity types, slot value arrays
│   └── entity-normalizers.json  # raw text → normalized API values
├── scripts/
│   ├── generate-phase1.ts       # Template expansion
│   ├── generate-phase2.ts       # LLM paraphrase
│   ├── generate-phase3.ts       # Adversarial examples
│   ├── generate-phase4.ts       # Complex filters
│   ├── generate-phase5.ts       # Cross-provider composites
│   ├── generate-phase6.ts       # Desktop composites
│   ├── combine-and-split.ts     # Merge + dedup + stratified split
│   └── validate-bio-alignment.ts # BIO tag validation
├── eval/
│   ├── intent_eval.py           # Intent classification metrics
│   └── ner_eval.py              # NER span-level metrics
├── data/                        # Generated JSONL files (gitignored)
│   ├── phase1_templates.jsonl
│   ├── phase2_paraphrased.jsonl
│   ├── ...
│   ├── train.jsonl
│   ├── val.jsonl
│   └── test.jsonl
├── models/
│   ├── intent_classifier/       # ONNX model output
│   └── ner_extractor/           # ONNX model output
├── package.json
├── tsconfig.json
└── README.md
```

## Config Files

### composite-shapes.json
Defines all 73 valid intent labels:
- 29 single-tool intents (e.g., `send_email`, `fetch_entity`, `create_document`)
- 30 two-tool composites (e.g., `fetch_entity+send_email`, `search_email+summarize_thread`)
- 10 three-tool composites
- 4 system labels (`__OUT_OF_SCOPE__`, `__AMBIGUOUS__`, `__DESKTOP_ACTION__`, `request_missing_parameters`)

### ner-slot-vocab.json
20 entity types with value arrays for template expansion:
`DATE`, `ENTITY_TYPE`, `FILTER_FIELD`, `FILTER_OP`, `FILTER_VAL`, `RECIPIENT`, `PERSON`, `FORMAT`, `TEMPLATE`, `FILEPATH`, `DESTINATION`, `CHANNEL`, `PROVIDER`, `SUBJECT`, `REMINDER_TIME`, `COLOR`, `LABEL_TEXT`, `URL`, `QUERY`, `TASK_STATUS`

### entity-normalizers.json
Maps raw user language to API-compatible values (e.g., "spreadsheet" → "xlsx", "over" → "greaterThan").

## Evaluation

After training models:

```bash
# Intent classification metrics
npm run eval:intent

# NER span-level metrics
npm run eval:ner
```

Eval scripts produce accuracy, macro/weighted F1, per-label reports, confusion matrices, and error examples.

## Environment Variables

| Variable | Required By | Description |
|----------|-------------|-------------|
| `GROQ_API_KEY` | Phase 2, 3 | Groq API key for LLM paraphrase |

## Coverage Targets

- Every intent label: ≥100 training pairs
- Every BIO tag: ≥50 occurrences
- Composite intents: frequency-weighted (high/medium/low)
- Zero orphan I-tags, zero tag-count mismatches

## License

Private — ASO project internal use.
