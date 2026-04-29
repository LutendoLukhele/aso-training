#!/usr/bin/env python3
"""Batch 8: idiomatic single-tool utterances for highlight, pin, remind, save_file, read_file.
These labels have 190-280 combined pairs but ZERO phase7 hand-authored pairs.
All come from mechanical templates — this adds natural, unscripted surface forms.
"""
import json

def t(text): return text.split()

def bio(tokens, phrases, tag):
    labels = ["O"] * len(tokens)
    for phrase in phrases:
        ptoks = phrase.split()
        for i in range(len(tokens) - len(ptoks) + 1):
            if tokens[i:i+len(ptoks)] == ptoks:
                labels[i] = "B-" + tag
                for j in range(1, len(ptoks)):
                    labels[i+j] = "I-" + tag
    return labels

def pair(text, label, ner_labels, resolved_params, param_schema, plan_template, steps):
    toks = t(text)
    assert len(toks) == len(ner_labels), f"Mismatch: {text!r}\n{toks}\n{ner_labels}"
    return {"text": text, "tokens": toks, "ner_labels": ner_labels,
            "intent_label": label, "resolved_params": resolved_params,
            "param_schema": param_schema, "plan_template": plan_template, "steps": steps}

P = []
META = "__META__"
DESKTOP = "__DESKTOP__"

# ── highlight (20 natural utterances) ───────────────────────────────────────
def hl_step(): return [{"tool":"highlight","source":"action","provider":META,"arguments":{}}]

for text in [
    "flag that for me",
    "mark this as important",
    "put a flag on it",
    "tag it for review",
    "annotate that",
    "highlight this entry",
    "draw attention to this one",
    "mark it so I can find it",
    "flag it before I forget",
    "can you mark that deal",
    "tag that contact for follow-up",
    "please flag the opportunity",
    "mark it urgent",
    "just flag it",
    "highlight the record",
    "give it a flag",
    "mark that as needs review",
    "flag this before the meeting",
    "annotate the entry with a note",
    "mark up that account",
]:
    toks = t(text)
    P.append(pair(text, "highlight", ["O"]*len(toks), {}, {}, "highlight", hl_step()))

# ── pin (20 natural utterances) ──────────────────────────────────────────────
def pin_step(): return [{"tool":"pin","source":"action","provider":META,"arguments":{}}]

for text in [
    "pin it",
    "keep that one at the top",
    "stick it to my dashboard",
    "pin this so I can find it quickly",
    "bookmark it",
    "keep this one visible",
    "lock it to the top of my view",
    "pin that to my home screen",
    "can you pin this for me",
    "mark it as pinned",
    "keep it front and centre",
    "put it on my pinboard",
    "pin the deal",
    "add it to my pinned items",
    "I want this pinned",
    "make sure this stays at the top",
    "pin this for later",
    "keep that pinned please",
    "pin the record so the team can see it",
    "lock this one to the top",
]:
    toks = t(text)
    P.append(pair(text, "pin", ["O"]*len(toks), {}, {}, "pin", pin_step()))

# ── remind (20 natural utterances with REMINDER_TIME slots) ──────────────────
def remind_step(rt): return [{"tool":"remind","source":"action","provider":META,"arguments":{"reminderTime":rt}}]
def remind_ps(): return {"REMINDER_TIME":{"tool":"remind","arg":"reminderTime"}}

raw_remind = [
    ("bug me tomorrow morning", "tomorrow morning"),
    ("chase me on this Friday", "Friday"),
    ("nudge me at end of day", "end of day"),
    ("ping me in an hour", "an hour"),
    ("remind me to do this next Monday", "next Monday"),
    ("set a reminder for 9am", "9am"),
    ("follow up with me tomorrow", "tomorrow"),
    ("I need a reminder for Thursday", "Thursday"),
    ("ping me about this in 2 days", "2 days"),
    ("remind me before the meeting at 2pm", "2pm"),
    ("chase me on this at the end of the week", "the end of the week"),
    ("set me a nudge for first thing tomorrow", "first thing tomorrow"),
    ("I want a reminder on Monday morning", "Monday morning"),
    ("can you remind me about this in 30 minutes", "30 minutes"),
    ("alert me next Tuesday", "next Tuesday"),
    ("ping me later today about this", "later today"),
    ("please remind me at noon", "noon"),
    ("chase me on this tomorrow at 10", "tomorrow at 10"),
    ("remind me in the morning", "the morning"),
    ("set a follow-up for next Friday", "next Friday"),
]
for text, rt in raw_remind:
    toks = t(text)
    labels = bio(toks, [rt], "REMINDER_TIME")
    P.append(pair(text, "remind", labels, {"REMINDER_TIME": rt}, remind_ps(), "remind", remind_step(rt)))

# ── save_file (20 natural utterances) ────────────────────────────────────────
def save_step(dest): return [{"tool":"save_file","source":"action","provider":DESKTOP,"arguments":{"destination":dest}}]
def save_ps(): return {"DESTINATION":{"tool":"save_file","arg":"destination"}}

raw_save = [
    ("save it to SharePoint", "SharePoint"),
    ("store this on OneDrive", "OneDrive"),
    ("put this in the shared drive", "the shared drive"),
    ("save it to Google Drive", "Google Drive"),
    ("archive it on SharePoint", "SharePoint"),
    ("keep a copy on OneDrive", "OneDrive"),
    ("dump this in the team folder on SharePoint", "SharePoint"),
    ("back it up to Google Drive", "Google Drive"),
    ("save the file to my OneDrive", "my OneDrive"),
    ("store this on the shared drive", "the shared drive"),
    ("push this to SharePoint", "SharePoint"),
    ("drop it in our Google Drive folder", "our Google Drive folder"),
    ("save it somewhere on OneDrive", "OneDrive"),
    ("archive this to the team drive", "the team drive"),
    ("put a copy on SharePoint for the team", "SharePoint"),
    ("keep it on Google Drive", "Google Drive"),
    ("save the document to our shared drive", "our shared drive"),
    ("store it in OneDrive under my documents", "OneDrive"),
    ("save to SharePoint in the sales folder", "SharePoint"),
    ("park this on Google Drive", "Google Drive"),
]
for text, dest in raw_save:
    toks = t(text)
    labels = bio(toks, [dest], "DESTINATION")
    P.append(pair(text, "save_file", labels, {"DESTINATION": dest}, save_ps(), "save_file", save_step(dest)))

# ── read_file (20 natural utterances) ────────────────────────────────────────
def read_step(fp): return [{"tool":"read_file","source":"desktop","provider":DESKTOP,"arguments":{"filePath":fp}}]
def read_ps(): return {"FILEPATH":{"tool":"read_file","arg":"filePath"}}

raw_read = [
    ("open the pipeline_q3.xlsx file", "pipeline_q3.xlsx"),
    ("read the contents of report.pdf", "report.pdf"),
    ("load the leads.csv file", "leads.csv"),
    ("open accounts.xlsx for me", "accounts.xlsx"),
    ("read through the meeting_notes.docx", "meeting_notes.docx"),
    ("pull the data from quarterly_review.xlsx", "quarterly_review.xlsx"),
    ("check what is in the contracts.pdf", "contracts.pdf"),
    ("open the spreadsheet called deals_q4.xlsx", "deals_q4.xlsx"),
    ("load up the contacts.csv file", "contacts.csv"),
    ("read the file named forecast.xlsx", "forecast.xlsx"),
    ("open that PDF called proposal.pdf", "proposal.pdf"),
    ("load the data from opportunities.csv", "opportunities.csv"),
    ("read summary.docx", "summary.docx"),
    ("pull up the file revenue_2025.xlsx", "revenue_2025.xlsx"),
    ("check the contents of intake_form.xlsx", "intake_form.xlsx"),
    ("open the document project_plan.docx", "project_plan.docx"),
    ("read the data in pipeline_export.csv", "pipeline_export.csv"),
    ("load the spreadsheet called kpis.xlsx", "kpis.xlsx"),
    ("open and read budget.xlsx", "budget.xlsx"),
    ("scan through the file client_list.csv", "client_list.csv"),
]
for text, fp in raw_read:
    toks = t(text)
    labels = bio(toks, [fp], "FILEPATH")
    P.append(pair(text, "read_file", labels, {"FILEPATH": fp}, read_ps(), "read_file", read_step(fp)))

out = "/Users/lutendolukhele/Desktop/aso-training/data/phase7_batch8_raw.jsonl"
with open(out, "w") as f:
    for p in P:
        f.write(json.dumps(p) + "\n")

from collections import Counter
print(f"Written {len(P)} pairs to {out}")
for label, n in sorted(Counter(p["intent_label"] for p in P).items(), key=lambda x: -x[1]):
    print(f"  {n:3d}  {label}")
