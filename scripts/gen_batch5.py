#!/usr/bin/env python3
"""Batch 5: top-up the 4 labels still below 80 pairs in combined.jsonl."""
import json

CURRENT = {
    "fetch_outlook_event_body": 55,
    "request_missing_parameters": 63,
    "__OUT_OF_SCOPE__": 76,
    "__DESKTOP_ACTION__": 77,
}
TARGET = 85  # slight buffer above 80

def pair(text, label):
    toks = text.split()
    return {
        "text": text, "tokens": toks,
        "ner_labels": ["O"] * len(toks),
        "intent_label": label,
        "resolved_params": {}, "param_schema": {},
        "plan_template": label, "steps": []
    }

P = []

# ── fetch_outlook_event_body  (need ~30 more) ───────────────────────────────
FOB = "fetch_outlook_event_body"
for text in [
    "check the body of that Outlook appointment",
    "get the agenda from that Outlook invite",
    "what is written in the notes of the Outlook meeting",
    "open the Outlook event description",
    "pull the full text out of that Outlook calendar item",
    "show me the meeting notes inside that Outlook event",
    "read out the details in that Outlook calendar entry",
    "expand that Outlook meeting and read the description",
    "what information is inside that calendar block in Outlook",
    "grab the description from the Outlook appointment",
    "view what is in that Outlook event",
    "read the internal notes on that Outlook meeting",
    "display the full body of that Outlook calendar event",
    "look at what the Outlook invite says",
    "what does the description field say for that Outlook event",
    "scan the Outlook meeting body for me",
    "list the details contained in that Outlook appointment",
    "open and read the Outlook event",
    "check what details are attached to that Outlook calendar block",
    "pull the meeting description out of Outlook",
    "describe what is in that Outlook event",
    "give me the contents of that Outlook meeting invite",
    "read the Outlook meeting's description back to me",
    "show the full description for that Outlook calendar entry",
    "what does it say in that Outlook appointment body",
    "access the description field of that Outlook event",
    "view the body text of that Outlook calendar appointment",
    "read through the Outlook event details",
    "summarise what the Outlook invite says",
    "get me the full content of that Outlook entry",
]:
    P.append(pair(text, FOB))

# ── request_missing_parameters  (need ~22 more) ─────────────────────────────
RMP = "request_missing_parameters"
for text in [
    "what",
    "huh",
    "sure ok",
    "which one",
    "and then",
    "after that",
    "next step",
    "following that",
    "like that",
    "same for the rest",
    "do similar for that",
    "apply that here too",
    "keep going",
    "what about the others",
    "and the rest",
    "copy that pattern",
    "apply everywhere",
    "do it automatically",
    "just handle it",
    "sort it out",
    "fix it",
    "resolve it",
]:
    P.append(pair(text, RMP))

# ── __OUT_OF_SCOPE__  (need ~9 more) ────────────────────────────────────────
OOS = "__OUT_OF_SCOPE__"
for text in [
    "what is the capital of France",
    "translate this to Spanish",
    "how do I boil an egg",
    "recommend a good restaurant near me",
    "write a poem about summer",
    "what does this word mean",
    "convert 50 miles to kilometres",
    "help me draft a cover letter",
    "tell me a fun fact",
]:
    P.append(pair(text, OOS))

# ── __DESKTOP_ACTION__  (need ~8 more) ──────────────────────────────────────
DA = "__DESKTOP_ACTION__"
for text in [
    "shrink this window",
    "expand the browser to full screen",
    "move this dialog box out of the way",
    "bring Chrome to the foreground",
    "switch to the desktop",
    "show the app switcher",
    "resize the Outlook window",
    "make the chat panel bigger",
]:
    P.append(pair(text, DA))

out = "/Users/lutendolukhele/Desktop/aso-training/data/phase7_batch5_raw.jsonl"
with open(out, "w") as f:
    for p in P:
        f.write(json.dumps(p) + "\n")

from collections import Counter
print(f"Written {len(P)} pairs to {out}")
for label, n in sorted(Counter(p["intent_label"] for p in P).items(), key=lambda x: -x[1]):
    print(f"  {n:3d}  {label}")
