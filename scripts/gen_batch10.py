#!/usr/bin/env python3
"""Batch 10: richer __AMBIGUOUS__ pairs.
Current 81 ambiguous pairs are mostly pronoun-only. This batch adds:
- Cross-intent ambiguity (could be email OR slack, fetch OR create, etc.)
- Partial-context references ("the one we discussed", "the project")
- Scope-ambiguous ("all of them", "everything")
- Action-ambiguous ("handle it", "take care of that")
"""
import json

def t(text): return text.split()
def pair(text):
    toks = t(text)
    return {"text": text, "tokens": toks, "ner_labels": ["O"]*len(toks),
            "intent_label": "__AMBIGUOUS__", "resolved_params": {}, "param_schema": {},
            "plan_template": "__AMBIGUOUS__", "steps": []}

P = []

utterances = [
    # channel-ambiguous (email vs slack vs teams)
    "send that to the team",
    "share this with everyone",
    "forward it to them",
    "let the team know",
    "send it over",
    "get this to the group",
    "pass it on",
    "send it to the people who need it",
    "notify the relevant people",
    "loop them in",
    # fetch-ambiguous (entity vs email vs notes vs calendar)
    "get the details",
    "pull that up",
    "show me what we have",
    "find the information",
    "get the latest",
    "pull the records",
    "show me everything on this",
    "what do we have on that",
    "look it up",
    "get me the info",
    # create-ambiguous (entity vs note vs calendar vs file)
    "log that",
    "record it",
    "note that down",
    "add that in",
    "create something for this",
    "put that somewhere",
    "keep a record of that",
    "document it",
    "save a note",
    "track that for me",
    # deictic/partial-context references
    "the one from earlier",
    "the project we talked about",
    "that deal",
    "the thing from last week",
    "the meeting notes",
    "what John sent",
    "from the call yesterday",
    "the report I mentioned",
    "the pipeline thing",
    "what we agreed on",
    # scope-ambiguous
    "do all of them",
    "handle everything",
    "take care of the rest",
    "clean all of that up",
    "do it for everything in the list",
    "all of the above",
    "the whole thing",
    "update everything",
    "get all of it",
    "run through the whole pipeline",
]

for text in utterances:
    P.append(pair(text))

out = "/Users/lutendolukhele/Desktop/aso-training/data/phase7_batch10_raw.jsonl"
with open(out, "w") as f:
    for p in P:
        f.write(json.dumps(p) + "\n")

print(f"Written {len(P)} pairs to {out}")
print(f"  {len(P):3d}  __AMBIGUOUS__")
