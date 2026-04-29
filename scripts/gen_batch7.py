#!/usr/bin/env python3
"""Batch 7: attention-label near-miss confusion pairs.
highlight vs pin vs remind vs fetch_entity__highlight vs fetch_entity__remind vs fetch_entity__pin.
The key signal is whether a fetch precedes the action and whether it's time-based (remind)
vs persistent visibility (pin) vs transient marking (highlight).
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

CRM = "__CRM__"
META = "__META__"

# ── highlight (standalone — no fetch needed) (10) ───────────────────────────
def hl_step(): return [{"tool":"highlight","source":"action","provider":META,"arguments":{}}]

for text in [
    "flag that deal",
    "mark this one",
    "highlight it",
    "tag this record",
    "annotate that contact",
    "flag the opportunity for review",
    "mark that lead as important",
    "put a flag on this account",
    "tag the deal for follow-up",
    "highlight the entry for the team to see",
]:
    toks = t(text)
    P.append(pair(text, "highlight", ["O"]*len(toks), {}, {}, "highlight", hl_step()))

# ── pin (standalone) (10) ────────────────────────────────────────────────────
def pin_step(): return [{"tool":"pin","source":"action","provider":META,"arguments":{}}]

for text in [
    "pin that",
    "keep this one handy",
    "pin it to the top",
    "bookmark this record",
    "stick that at the top",
    "pin this for quick access",
    "keep that one visible",
    "lock this to my dashboard",
    "pin the deal so I can find it",
    "bookmark that account",
]:
    toks = t(text)
    P.append(pair(text, "pin", ["O"]*len(toks), {}, {}, "pin", pin_step()))

# ── remind (standalone — time-triggered, no fetch) (10) ─────────────────────
def remind_step(rt): return [{"tool":"remind","source":"action","provider":META,"arguments":{"reminderTime":rt}}]

raw_remind = [
    ("remind me tomorrow", "tomorrow"),
    ("set a reminder for Monday", "Monday"),
    ("chase me on this in 2 hours", "2 hours"),
    ("bug me about this tomorrow morning", "tomorrow morning"),
    ("remind me in 30 minutes", "30 minutes"),
    ("set a follow-up reminder for Friday", "Friday"),
    ("ping me about this next week", "next week"),
    ("remind me to check back in 3 days", "3 days"),
    ("nudge me about this at 9am", "9am"),
    ("remind me first thing tomorrow", "first thing tomorrow"),
]
for text, rt in raw_remind:
    toks = t(text)
    labels = bio(toks, [rt], "REMINDER_TIME")
    P.append(pair(text, "remind", labels, {"REMINDER_TIME": rt}, {"REMINDER_TIME":{"tool":"remind","arg":"reminderTime"}}, "remind", remind_step(rt)))

# ── fetch_entity__highlight (fetch first, THEN highlight) (10) ──────────────
def feh_steps(et, fv): return [
    {"tool":"fetch_entity","source":"cache","provider":CRM,"arguments":{"entityType":et,"filterValue":fv}},
    {"tool":"highlight","source":"action","provider":META,"arguments":{}},
]

raw_feh = [
    ("flag all deals closing this month", "deals", "this month", "ENTITY_TYPE", "DATE"),
    ("highlight the open opportunities from last quarter", "opportunities", "last quarter", "ENTITY_TYPE", "DATE"),
    ("mark all leads from the enterprise segment", "leads", "the enterprise segment", "ENTITY_TYPE", "FILTER_VAL"),
    ("flag accounts with no activity in 60 days", "accounts", "60 days", "ENTITY_TYPE", "DATE"),
    ("highlight deals over 100k", "deals", "100k", "ENTITY_TYPE", "FILTER_VAL"),
    ("mark the contacts added this week", "contacts", "this week", "ENTITY_TYPE", "DATE"),
    ("flag stalled opportunities in the pipeline", "opportunities", "stalled", "ENTITY_TYPE", "FILTER_VAL"),
    ("highlight all cases assigned to me", "cases", "me", "ENTITY_TYPE", "PERSON"),
    ("mark the leads owned by Sarah", "leads", "Sarah", "ENTITY_TYPE", "PERSON"),
    ("flag open tasks due today", "tasks", "today", "ENTITY_TYPE", "DATE"),
]
for text, et, fv, et_tag, fv_tag in raw_feh:
    toks = t(text)
    labels = bio(toks, [et, fv], "ENTITY_TYPE")
    labels = bio(toks, [fv], fv_tag) if fv_tag != "ENTITY_TYPE" else labels
    # build combined BIO
    final = bio(toks, [et], "ENTITY_TYPE")
    final2 = bio(toks, [fv], fv_tag)
    combined = ["O"] * len(toks)
    for i, l in enumerate(final):
        if l != "O": combined[i] = l
    for i, l in enumerate(final2):
        if l != "O": combined[i] = l
    rp = {"ENTITY_TYPE": et, fv_tag: fv}
    ps = {"ENTITY_TYPE":{"tool":"fetch_entity","arg":"entityType"}, fv_tag:{"tool":"fetch_entity","arg":"filterValue"}}
    P.append(pair(text, "fetch_entity__highlight", combined, rp, ps, "fetch_entity__highlight", feh_steps(et, fv)))

# ── fetch_entity__remind (fetch first, THEN remind) (10) ────────────────────
def fer_steps(et, fv, rt): return [
    {"tool":"fetch_entity","source":"cache","provider":CRM,"arguments":{"entityType":et,"filterValue":fv}},
    {"tool":"remind","source":"action","provider":META,"arguments":{"reminderTime":rt}},
]

raw_fer = [
    ("check on the Acme deal and remind me tomorrow", "deal", "Acme", "tomorrow", "ENTITY_TYPE", "FILTER_VAL", "REMINDER_TIME"),
    ("pull the open leads and remind me to follow up on Monday", "leads", "open", "Monday", "ENTITY_TYPE", "FILTER_VAL", "REMINDER_TIME"),
    ("look at the overdue tasks and ping me in 2 hours", "tasks", "overdue", "2 hours", "ENTITY_TYPE", "FILTER_VAL", "REMINDER_TIME"),
    ("review pending opportunities and remind me Friday", "opportunities", "pending", "Friday", "ENTITY_TYPE", "FILTER_VAL", "REMINDER_TIME"),
    ("get the Q3 deals and chase me Monday morning", "deals", "Q3", "Monday morning", "ENTITY_TYPE", "DATE", "REMINDER_TIME"),
    ("fetch accounts without activity and remind me tomorrow", "accounts", "without activity", "tomorrow", "ENTITY_TYPE", "FILTER_VAL", "REMINDER_TIME"),
    ("pull the stalled pipeline and remind me next week", "pipeline", "stalled", "next week", "ENTITY_TYPE", "FILTER_VAL", "REMINDER_TIME"),
    ("check the closing deals and ping me Thursday", "deals", "closing", "Thursday", "ENTITY_TYPE", "FILTER_VAL", "REMINDER_TIME"),
    ("look at my open cases and remind me at 3pm", "cases", "open", "3pm", "ENTITY_TYPE", "FILTER_VAL", "REMINDER_TIME"),
    ("grab that lead and bug me about it tomorrow", "lead", "that", "tomorrow", "ENTITY_TYPE", "FILTER_VAL", "REMINDER_TIME"),
]
for text, et, fv, rt, et_tag, fv_tag, rt_tag in raw_fer:
    toks = t(text)
    combined = ["O"] * len(toks)
    for tok_phrase, tag in [(et, et_tag), (fv, fv_tag), (rt, rt_tag)]:
        for bl in bio(toks, [tok_phrase], tag):
            pass
        tmp = bio(toks, [tok_phrase], tag)
        for i, l in enumerate(tmp):
            if l != "O":
                combined[i] = l
    rp = {et_tag: et, fv_tag: fv, rt_tag: rt}
    ps = {et_tag:{"tool":"fetch_entity","arg":"entityType"},
          fv_tag:{"tool":"fetch_entity","arg":"filterValue"},
          rt_tag:{"tool":"remind","arg":"reminderTime"}}
    P.append(pair(text, "fetch_entity__remind", combined, rp, ps, "fetch_entity__remind", fer_steps(et, fv, rt)))

# ── fetch_entity__pin (fetch first, THEN pin) (10) ──────────────────────────
def fep_steps(et, fv): return [
    {"tool":"fetch_entity","source":"cache","provider":CRM,"arguments":{"entityType":et,"filterValue":fv}},
    {"tool":"pin","source":"action","provider":META,"arguments":{}},
]

raw_fep = [
    ("pin the Acme account for quick access", "account", "Acme"),
    ("bookmark the enterprise deal", "deal", "enterprise"),
    ("keep the top opportunity visible", "opportunity", "top"),
    ("pin my highest-value accounts", "accounts", "highest-value"),
    ("stick the VP contact at the top", "contact", "VP"),
    ("pin all deals closing this week", "deals", "this week"),
    ("bookmark the Q4 pipeline summary", "pipeline", "Q4"),
    ("keep the Acme and Meridian accounts pinned", "accounts", "Acme and Meridian"),
    ("pin the stalled deals so I can see them easily", "deals", "stalled"),
    ("lock the renewal opportunities to my dashboard", "opportunities", "renewal"),
]
for text, et, fv in raw_fep:
    toks = t(text)
    combined = ["O"] * len(toks)
    for tok_phrase, tag in [(et, "ENTITY_TYPE"), (fv, "FILTER_VAL")]:
        tmp = bio(toks, [tok_phrase], tag)
        for i, l in enumerate(tmp):
            if l != "O":
                combined[i] = l
    rp = {"ENTITY_TYPE": et, "FILTER_VAL": fv}
    ps = {"ENTITY_TYPE":{"tool":"fetch_entity","arg":"entityType"},
          "FILTER_VAL":{"tool":"fetch_entity","arg":"filterValue"}}
    P.append(pair(text, "fetch_entity__pin", combined, rp, ps, "fetch_entity__pin", fep_steps(et, fv)))

out = "/Users/lutendolukhele/Desktop/aso-training/data/phase7_batch7_raw.jsonl"
with open(out, "w") as f:
    for p in P:
        f.write(json.dumps(p) + "\n")

from collections import Counter
print(f"Written {len(P)} pairs to {out}")
for label, n in sorted(Counter(p["intent_label"] for p in P).items(), key=lambda x: -x[1]):
    print(f"  {n:3d}  {label}")
