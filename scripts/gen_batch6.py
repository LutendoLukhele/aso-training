#!/usr/bin/env python3
"""Batch 6: channel-routing confusion pairs.
send_email vs send_slack_message vs send_teams_message — the recipient/channel
determines the label. Named recipients → email; #channel → slack; Teams channel → teams.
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

# ── send_email (15 confusion-boundary) ──────────────────────────────────────
EMAIL = "__EMAIL__"
def email_step(recip): return [{"tool":"send_email","source":"action","provider":EMAIL,"arguments":{"recipient":recip}}]
def email_ps(): return {"RECIPIENT":{"tool":"send_email","arg":"recipient"}}

raw_email = [
    ("send the update to Sarah","Sarah"),
    ("email the report to the team","the team"),
    ("send it to Mike Chen","Mike Chen"),
    ("forward the summary to Alex","Alex"),
    ("shoot the pipeline numbers to Rachel","Rachel"),
    ("drop an email to the VP about this","the VP"),
    ("send the client brief to Tom Harris","Tom Harris"),
    ("fire off the notes to everyone on the distribution list","everyone on the distribution list"),
    ("email the contract to Legal","Legal"),
    ("send the deck to David and the leadership team","David and the leadership team"),
    ("message Sarah by email about the proposal","Sarah"),
    ("push the report over to finance","finance"),
    ("shoot an email to the whole sales team","the whole sales team"),
    ("send the Q3 summary to our investor group","our investor group"),
    ("drop a note to John by email","John"),
]
for text, recip in raw_email:
    toks = t(text)
    labels = bio(toks, [recip], "RECIPIENT")
    P.append(pair(text, "send_email", labels, {"RECIPIENT": recip}, email_ps(), "send_email", email_step(recip)))

# ── send_slack_message (15 confusion-boundary) ──────────────────────────────
SLACK = "__SLACK__"
def slack_step(ch): return [{"tool":"send_slack_message","source":"action","provider":SLACK,"arguments":{"channel":ch}}]
def slack_ps(): return {"CHANNEL":{"tool":"send_slack_message","arg":"channel"}}

raw_slack = [
    ("send the update to #general","#general"),
    ("post the report in #sales","#sales"),
    ("drop a message in #engineering","#engineering"),
    ("share the pipeline numbers in the #deals channel","#deals"),
    ("push an update to #product on Slack","#product"),
    ("fire off a Slack message to #standup","#standup"),
    ("post the client brief in #account-management","#account-management"),
    ("send the notes to #all-hands on Slack","#all-hands"),
    ("message #finance on Slack about the report","#finance"),
    ("shoot an update to #marketing","#marketing"),
    ("ping #devops on Slack with this","#devops"),
    ("drop the summary in #leadership","#leadership"),
    ("share the deck in #exec on Slack","#exec"),
    ("post the Q3 summary in #revenue-ops","#revenue-ops"),
    ("send to #customer-success on Slack","#customer-success"),
]
for text, ch in raw_slack:
    toks = t(text)
    labels = bio(toks, [ch], "CHANNEL")
    P.append(pair(text, "send_slack_message", labels, {"CHANNEL": ch}, slack_ps(), "send_slack_message", slack_step(ch)))

# ── send_teams_message (15 confusion-boundary) ──────────────────────────────
TEAMS = "__TEAMS__"
def teams_step(ch): return [{"tool":"send_teams_message","source":"action","provider":TEAMS,"arguments":{"channel":ch}}]
def teams_ps(): return {"CHANNEL":{"tool":"send_teams_message","arg":"channel"}}

raw_teams = [
    ("post the update in the sales channel on Teams","the sales channel"),
    ("send the report to the general channel on Teams","the general channel"),
    ("drop a message in the engineering team on Teams","the engineering team"),
    ("share the pipeline in the deals channel on Teams","the deals channel"),
    ("push the brief to the product channel on Teams","the product channel"),
    ("fire off a Teams message to the standup channel","the standup channel"),
    ("post in the account management team on Teams","the account management team"),
    ("send the notes to the all-hands channel on Teams","the all-hands channel"),
    ("message the finance team on Teams","the finance team"),
    ("shoot an update to the marketing channel on Teams","the marketing channel"),
    ("notify the devops channel on Teams","the devops channel"),
    ("drop the summary in the leadership channel on Teams","the leadership channel"),
    ("share the deck with the exec team on Teams","the exec team"),
    ("post the Q3 summary in the revenue ops channel on Teams","the revenue ops channel"),
    ("send to the customer success channel on Teams","the customer success channel"),
]
for text, ch in raw_teams:
    toks = t(text)
    labels = bio(toks, [ch], "CHANNEL")
    P.append(pair(text, "send_teams_message", labels, {"CHANNEL": ch}, teams_ps(), "send_teams_message", teams_step(ch)))

out = "/Users/lutendolukhele/Desktop/aso-training/data/phase7_batch6_raw.jsonl"
with open(out, "w") as f:
    for p in P:
        f.write(json.dumps(p) + "\n")

from collections import Counter
print(f"Written {len(P)} pairs to {out}")
for label, n in sorted(Counter(p["intent_label"] for p in P).items(), key=lambda x: -x[1]):
    print(f"  {n:3d}  {label}")
