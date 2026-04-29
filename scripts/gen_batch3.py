#!/usr/bin/env python3
"""Generate batch 3: create_note, create_notion_page, fetch_notion_page, update_notion_page."""
import json

def bio(tokens, phrases, tag):
    labels = ["O"] * len(tokens)
    for phrase in phrases:
        pts = phrase.split()
        for i in range(len(tokens) - len(pts) + 1):
            if tokens[i:i+len(pts)] == pts:
                labels[i] = f"B-{tag}"
                for j in range(1, len(pts)):
                    labels[i+j] = f"I-{tag}"
    return labels

def pair(text, label, ner_labels, resolved_params, param_schema, plan_template, steps):
    toks = text.split()
    assert len(toks) == len(ner_labels), f"Mismatch in: {text!r}\ntoks={toks}\ntags={ner_labels}"
    return {"text": text, "tokens": toks, "ner_labels": ner_labels,
            "intent_label": label, "resolved_params": resolved_params,
            "param_schema": param_schema, "plan_template": plan_template, "steps": steps}

pairs = []

# ── create_note (25) ─────────────────────────────────────────────────────────
CN = "__NOTES__"
CN_PS = {"SUBJECT": {"tool": "create_note", "arg": "title"}}
for text, title in [
    ("create a note called Q3 retrospective", "Q3 retrospective"),
    ("make a new note titled budget planning", "budget planning"),
    ("jot down a note about API integration", "API integration"),
    ("start a note on onboarding checklist", "onboarding checklist"),
    ("create a quick note for team feedback", "team feedback"),
    ("write a note titled product decisions", "product decisions"),
    ("make a note about the client meeting", "the client meeting"),
    ("create a note on sales pipeline review", "sales pipeline review"),
    ("start a new note called sprint retrospective", "sprint retrospective"),
    ("note down ideas for the roadmap", "ideas for the roadmap"),
    ("create a note titled hiring plan", "hiring plan"),
    ("jot down a note for pricing strategy", "pricing strategy"),
    ("make a note about architecture decisions", "architecture decisions"),
    ("write a note called competitive analysis", "competitive analysis"),
    ("create a new note about churn reduction", "churn reduction"),
    ("start a note on enterprise expansion", "enterprise expansion"),
    ("create a note for the OKR planning session", "the OKR planning session"),
    ("write a note titled revenue forecast", "revenue forecast"),
    ("make a note about deal blockers", "deal blockers"),
    ("create a note on meeting action items", "meeting action items"),
    ("start a note for GTM strategy", "GTM strategy"),
    ("jot a note about demo feedback", "demo feedback"),
    ("create a note titled launch checklist", "launch checklist"),
    ("write a note on contract renewal", "contract renewal"),
    ("make a note about the board meeting", "the board meeting"),
]:
    toks = text.split()
    labels = bio(toks, [title], "SUBJECT")
    pairs.append(pair(text, "create_note", labels, {"SUBJECT": title}, CN_PS, "create_note",
                      [{"tool": "create_note", "source": "action", "provider": CN, "arguments": {"title": title}}]))

# ── create_notion_page (25) ──────────────────────────────────────────────────
CNP = "__NOTES__"
CNP_PS = {"SUBJECT": {"tool": "create_notion_page", "arg": "title"}}
for text, title in [
    ("create a Notion page for Q3 planning", "Q3 planning"),
    ("make a new Notion page titled onboarding guide", "onboarding guide"),
    ("add a Notion page called product roadmap", "product roadmap"),
    ("create a Notion page about team OKRs", "team OKRs"),
    ("start a Notion page for the hiring plan", "the hiring plan"),
    ("create a new Notion page titled sprint goals", "sprint goals"),
    ("make a Notion page for competitive analysis", "competitive analysis"),
    ("add a page in Notion for revenue forecast", "revenue forecast"),
    ("create a Notion page on pricing strategy", "pricing strategy"),
    ("start a new page in Notion called GTM playbook", "GTM playbook"),
    ("create a Notion page for architecture decisions", "architecture decisions"),
    ("make a new Notion page about churn reduction", "churn reduction"),
    ("add a Notion page titled deal review", "deal review"),
    ("create a Notion page about sales enablement", "sales enablement"),
    ("start a Notion page for support runbook", "support runbook"),
    ("create a new page in Notion for customer interviews", "customer interviews"),
    ("make a Notion page titled launch checklist", "launch checklist"),
    ("add a page in Notion called product decisions", "product decisions"),
    ("create a Notion page for meeting templates", "meeting templates"),
    ("start a Notion page on API documentation", "API documentation"),
    ("create a Notion page for the executive summary", "the executive summary"),
    ("make a page in Notion called team norms", "team norms"),
    ("add a new Notion page titled board deck", "board deck"),
    ("create a Notion page about partner enablement", "partner enablement"),
    ("start a new Notion page for the integration guide", "the integration guide"),
]:
    toks = text.split()
    labels = bio(toks, [title], "SUBJECT")
    pairs.append(pair(text, "create_notion_page", labels, {"SUBJECT": title}, CNP_PS, "create_notion_page",
                      [{"tool": "create_notion_page", "source": "action", "provider": CNP, "arguments": {"title": title}}]))

# ── fetch_notion_page (25) ───────────────────────────────────────────────────
FNP = "__NOTES__"
FNP_PS = {"SUBJECT": {"tool": "fetch_notion_page", "arg": "query"}}
for text, query in [
    ("open the Notion page for Q3 planning", "Q3 planning"),
    ("find the Notion page about product roadmap", "product roadmap"),
    ("get the Notion page titled onboarding guide", "onboarding guide"),
    ("pull up the Notion page on team OKRs", "team OKRs"),
    ("show me the Notion page called sprint goals", "sprint goals"),
    ("fetch the Notion page for competitive analysis", "competitive analysis"),
    ("retrieve the Notion page about revenue forecast", "revenue forecast"),
    ("find the Notion page on pricing strategy", "pricing strategy"),
    ("get the GTM playbook from Notion", "GTM playbook"),
    ("open the Notion page for architecture decisions", "architecture decisions"),
    ("pull the Notion page about churn reduction", "churn reduction"),
    ("find the deal review page in Notion", "deal review"),
    ("fetch the Notion page about sales enablement", "sales enablement"),
    ("get the support runbook from Notion", "support runbook"),
    ("show the Notion page for customer interviews", "customer interviews"),
    ("open the launch checklist in Notion", "launch checklist"),
    ("retrieve the product decisions page from Notion", "product decisions"),
    ("find the meeting templates page in Notion", "meeting templates"),
    ("get the Notion page on API documentation", "API documentation"),
    ("open the executive summary in Notion", "the executive summary"),
    ("fetch the team norms page from Notion", "team norms"),
    ("pull up the board deck in Notion", "board deck"),
    ("find the partner enablement page in Notion", "partner enablement"),
    ("get the integration guide from Notion", "the integration guide"),
    ("open the hiring plan page in Notion", "the hiring plan"),
]:
    toks = text.split()
    labels = bio(toks, [query], "SUBJECT")
    pairs.append(pair(text, "fetch_notion_page", labels, {"SUBJECT": query}, FNP_PS, "fetch_notion_page",
                      [{"tool": "fetch_notion_page", "source": "cache", "provider": FNP, "arguments": {"query": query}}]))

# ── update_notion_page (25) ──────────────────────────────────────────────────
UNP = "__NOTES__"
UNP_PS = {"SUBJECT": {"tool": "update_notion_page", "arg": "title"}}
for text, title in [
    ("update the Notion page for Q3 planning", "Q3 planning"),
    ("edit the product roadmap page in Notion", "product roadmap"),
    ("modify the onboarding guide in Notion", "onboarding guide"),
    ("update the team OKRs page in Notion", "team OKRs"),
    ("edit the sprint goals Notion page", "sprint goals"),
    ("update the competitive analysis in Notion", "competitive analysis"),
    ("revise the revenue forecast page in Notion", "revenue forecast"),
    ("edit the pricing strategy Notion page", "pricing strategy"),
    ("update the GTM playbook in Notion", "GTM playbook"),
    ("modify the architecture decisions page in Notion", "architecture decisions"),
    ("edit the churn reduction page in Notion", "churn reduction"),
    ("update the deal review Notion page", "deal review"),
    ("revise the sales enablement page in Notion", "sales enablement"),
    ("edit the support runbook in Notion", "support runbook"),
    ("update the customer interviews page in Notion", "customer interviews"),
    ("modify the launch checklist in Notion", "launch checklist"),
    ("edit the product decisions page in Notion", "product decisions"),
    ("update the meeting templates in Notion", "meeting templates"),
    ("revise the API documentation in Notion", "API documentation"),
    ("edit the executive summary in Notion", "the executive summary"),
    ("update the team norms page in Notion", "team norms"),
    ("modify the board deck in Notion", "board deck"),
    ("edit the partner enablement page in Notion", "partner enablement"),
    ("update the integration guide in Notion", "the integration guide"),
    ("revise the hiring plan Notion page", "hiring plan"),
]:
    toks = text.split()
    labels = bio(toks, [title], "SUBJECT")
    pairs.append(pair(text, "update_notion_page", labels, {"SUBJECT": title}, UNP_PS, "update_notion_page",
                      [{"tool": "update_notion_page", "source": "action", "provider": UNP, "arguments": {"title": title}}]))

out = "/Users/lutendolukhele/Desktop/aso-training/data/phase7_batch3_raw.jsonl"
with open(out, "w") as f:
    for p in pairs:
        f.write(json.dumps(p) + "\n")

from collections import Counter
print(f"Written {len(pairs)} pairs to {out}")
for label, n in sorted(Counter(p["intent_label"] for p in pairs).items(), key=lambda x: -x[1]):
    print(f"  {n:3d}  {label}")
