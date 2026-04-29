#!/usr/bin/env python3
"""Generate batch 2 training pairs for 8 weak labels."""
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
    assert len(toks) == len(ner_labels), f"Mismatch in: {text!r}"
    assert text == " ".join(toks), f"Tokenisation: {text!r}"
    return {"text": text, "tokens": toks, "ner_labels": ner_labels,
            "intent_label": label, "resolved_params": resolved_params,
            "param_schema": param_schema, "plan_template": plan_template, "steps": steps}

pairs = []

# ── browse_url (20) ──────────────────────────────────────────────────────────
BU = "__INTERNAL__"
BU_PS = {"URL": {"tool": "browse_url", "arg": "url"}}
for text, url in [
    ("open https://app.salesforce.com", "https://app.salesforce.com"),
    ("navigate to https://notion.so/my-workspace", "https://notion.so/my-workspace"),
    ("go to https://mail.google.com", "https://mail.google.com"),
    ("load https://calendar.google.com", "https://calendar.google.com"),
    ("open https://slack.com/app", "https://slack.com/app"),
    ("browse to https://teams.microsoft.com", "https://teams.microsoft.com"),
    ("pull up https://hubspot.com/contacts", "https://hubspot.com/contacts"),
    ("visit https://airtable.com/my-base", "https://airtable.com/my-base"),
    ("go to https://docs.google.com/spreadsheets", "https://docs.google.com/spreadsheets"),
    ("open the page at https://github.com/org/repo", "https://github.com/org/repo"),
    ("navigate to https://linear.app/aso", "https://linear.app/aso"),
    ("open https://www.notion.so/project-tracker", "https://www.notion.so/project-tracker"),
    ("go to https://zoom.us/my/meeting", "https://zoom.us/my/meeting"),
    ("load the URL https://app.hubspot.com/deals", "https://app.hubspot.com/deals"),
    ("open that link https://pipedrive.com/pipeline", "https://pipedrive.com/pipeline"),
    ("go to https://trello.com/boards", "https://trello.com/boards"),
    ("navigate to https://asana.com/0/inbox", "https://asana.com/0/inbox"),
    ("open https://jira.atlassian.com/board", "https://jira.atlassian.com/board"),
    ("visit https://intercom.io/inbox", "https://intercom.io/inbox"),
    ("pull up https://freshdesk.com/tickets", "https://freshdesk.com/tickets"),
]:
    toks = text.split()
    labels = bio(toks, [url], "URL")
    pairs.append(pair(text, "browse_url", labels, {"URL": url}, BU_PS, "browse_url",
                      [{"tool": "browse_url", "source": "internal", "provider": BU, "arguments": {"url": url}}]))

# ── update_outlook_entity (20) ───────────────────────────────────────────────
UOE = "__OUTLOOK__"
for text, person in [
    ("update John Smith's contact in Outlook", "John Smith"),
    ("edit the Outlook entry for Sarah Connor", "Sarah Connor"),
    ("change Jane Doe's phone number in Outlook", "Jane Doe"),
    ("update the email address for Mark Lee in Outlook", "Mark Lee"),
    ("modify the Outlook contact for Alice Brown", "Alice Brown"),
    ("update David's company in the Outlook address book", "David"),
    ("edit Bob Williams in my Outlook contacts", "Bob Williams"),
    ("change the Outlook contact details for Emily Clark", "Emily Clark"),
    ("update the job title for Tom Harris in Outlook", "Tom Harris"),
    ("edit Rachel Green's Outlook contact", "Rachel Green"),
    ("update the Outlook entry for Michael Scott", "Michael Scott"),
    ("change Emily's department in Outlook contacts", "Emily"),
    ("edit Andrew's contact record in Outlook", "Andrew"),
    ("update the Outlook contact for Nina Patel", "Nina Patel"),
    ("modify Lucas Turner's info in Outlook", "Lucas Turner"),
    ("update Outlook contact for Karen White", "Karen White"),
    ("edit the contact page for Steve Rogers in Outlook", "Steve Rogers"),
    ("change the company for Sandra Kim in Outlook", "Sandra Kim"),
    ("update address for Oliver Reed in Outlook", "Oliver Reed"),
    ("edit Chris Evans in my Outlook address book", "Chris Evans"),
]:
    toks = text.split()
    labels = bio(toks, [person], "PERSON")
    pairs.append(pair(text, "update_outlook_entity", labels, {"PERSON": person}, {},
                      "update_outlook_entity",
                      [{"tool": "update_outlook_entity", "source": "action", "provider": UOE,
                        "arguments": {"entityName": person}}]))

# ── search_notes (20) ────────────────────────────────────────────────────────
SN = "__NOTES__"
SN_PS = {"QUERY": {"tool": "search_notes", "arg": "query"}}
for text, query in [
    ("search my notes for Q3 planning", "Q3 planning"),
    ("find notes about the onboarding process", "the onboarding process"),
    ("look up my notes on budget review", "budget review"),
    ("search notes for product roadmap", "product roadmap"),
    ("pull notes mentioning client feedback", "client feedback"),
    ("find my notes about the sales kickoff", "the sales kickoff"),
    ("search for notes on API integration", "API integration"),
    ("look through notes that mention competitive analysis", "competitive analysis"),
    ("find notes about team retrospective", "team retrospective"),
    ("search notes for pricing strategy", "pricing strategy"),
    ("look up notes with hiring plan", "hiring plan"),
    ("find anything in my notes about sprint goals", "sprint goals"),
    ("search notes mentioning churn rate", "churn rate"),
    ("look for notes on GTM strategy", "GTM strategy"),
    ("search my notes for deal blockers", "deal blockers"),
    ("find notes about the enterprise expansion", "the enterprise expansion"),
    ("look up notes on OKR planning", "OKR planning"),
    ("find all notes related to revenue forecast", "revenue forecast"),
    ("search notes for meeting summaries", "meeting summaries"),
    ("look through my notes for architecture decisions", "architecture decisions"),
]:
    toks = text.split()
    labels = bio(toks, [query], "QUERY")
    pairs.append(pair(text, "search_notes", labels, {"QUERY": query}, SN_PS, "search_notes",
                      [{"tool": "search_notes", "source": "cache", "provider": SN, "arguments": {"query": query}}]))

# ── search_web (20) ──────────────────────────────────────────────────────────
SW = "__INTERNAL__"
SW_PS = {"QUERY": {"tool": "search_web", "arg": "query"}}
for text, query in [
    ("search the web for latest CRM trends", "latest CRM trends"),
    ("look up enterprise SaaS pricing benchmarks online", "enterprise SaaS pricing benchmarks"),
    ("google sales automation tools", "sales automation tools"),
    ("search online for Salesforce vs HubSpot comparison", "Salesforce vs HubSpot comparison"),
    ("find articles about AI in sales", "AI in sales"),
    ("web search for customer success best practices", "customer success best practices"),
    ("look up cold email open rate statistics", "cold email open rate statistics"),
    ("search for B2B lead generation strategies", "B2B lead generation strategies"),
    ("find the latest Gartner report on CRM", "the latest Gartner report on CRM"),
    ("google what is account-based marketing", "what is account-based marketing"),
    ("search the internet for pipeline management tips", "pipeline management tips"),
    ("look up how to calculate customer lifetime value", "how to calculate customer lifetime value"),
    ("web search on demand generation playbooks", "demand generation playbooks"),
    ("find current ARR benchmarks for SaaS startups", "current ARR benchmarks for SaaS startups"),
    ("search for Outreach vs SalesLoft comparison", "Outreach vs SalesLoft comparison"),
    ("look up email deliverability best practices", "email deliverability best practices"),
    ("google SDR productivity metrics", "SDR productivity metrics"),
    ("search online for churn reduction strategies", "churn reduction strategies"),
    ("find information about intent data providers", "intent data providers"),
    ("look up what is a MEDDIC sales framework", "what is a MEDDIC sales framework"),
]:
    toks = text.split()
    labels = bio(toks, [query], "QUERY")
    pairs.append(pair(text, "search_web", labels, {"QUERY": query}, SW_PS, "search_web",
                      [{"tool": "search_web", "source": "internal", "provider": SW, "arguments": {"query": query}}]))

# ── send_teams_message (20) ──────────────────────────────────────────────────
TM = "__TEAMS__"
TM_PS = {"CHANNEL": {"tool": "send_teams_message", "arg": "channel"}}
for text, channel in [
    ("post a message in the sales channel on Teams", "the sales channel"),
    ("send a Teams message to the general channel", "the general channel"),
    ("message the engineering team on Teams", "the engineering team"),
    ("drop a note in the product channel on Teams", "the product channel"),
    ("send a Teams update to the support team", "the support team"),
    ("post in the deals channel on Teams", "the deals channel"),
    ("message the leadership channel on Teams", "the leadership channel"),
    ("send a Teams message to the dev team", "the dev team"),
    ("post an update in the marketing channel on Teams", "the marketing channel"),
    ("send a message to the onboarding channel on Teams", "the onboarding channel"),
    ("notify the design team on Teams", "the design team"),
    ("post in the Q4 planning channel on Teams", "the Q4 planning channel"),
    ("send a Teams message to the customer success channel", "the customer success channel"),
    ("drop a message in the growth channel on Teams", "the growth channel"),
    ("message the revenue ops channel on Teams", "the revenue ops channel"),
    ("send a note to the all-hands channel on Teams", "the all-hands channel"),
    ("post a Teams message to the finance team", "the finance team"),
    ("send to the recruiting channel on Teams", "the recruiting channel"),
    ("message the partnerships channel in Teams", "the partnerships channel"),
    ("post in the enterprise sales team on Teams", "the enterprise sales team"),
]:
    toks = text.split()
    labels = bio(toks, [channel], "CHANNEL")
    pairs.append(pair(text, "send_teams_message", labels, {"CHANNEL": channel}, TM_PS, "send_teams_message",
                      [{"tool": "send_teams_message", "source": "action", "provider": TM, "arguments": {"channel": channel}}]))

# ── create_outlook_entity (20) ───────────────────────────────────────────────
COE = "__OUTLOOK__"
for text, person in [
    ("add a new contact in Outlook for Jessica Liu", "Jessica Liu"),
    ("create an Outlook contact for Robert Chen", "Robert Chen"),
    ("add Daniel Park to my Outlook address book", "Daniel Park"),
    ("create a new Outlook contact for Maria Gonzalez", "Maria Gonzalez"),
    ("save Sophie Turner as a contact in Outlook", "Sophie Turner"),
    ("add Sophie Turner to Outlook contacts", "Sophie Turner"),
    ("create an Outlook entry for Priya Sharma", "Priya Sharma"),
    ("add a new Outlook contact for James Wilson", "James Wilson"),
    ("make a contact in Outlook for Amara Osei", "Amara Osei"),
    ("create Outlook contact for Noah Fitzgerald", "Noah Fitzgerald"),
    ("add Emma Watson to my Outlook address book", "Emma Watson"),
    ("create a new Outlook contact entry for Carlos Romero", "Carlos Romero"),
    ("add Mia Hopkins to Outlook", "Mia Hopkins"),
    ("create Outlook contact for Liam Ahmed", "Liam Ahmed"),
    ("add Zoe Martin as a contact in Outlook", "Zoe Martin"),
    ("save Ethan Brooks to Outlook contacts", "Ethan Brooks"),
    ("create an Outlook contact for Yuki Tanaka", "Yuki Tanaka"),
    ("add Hannah Scott to my Outlook address book", "Hannah Scott"),
    ("create a new Outlook entry for Omar Hassan", "Omar Hassan"),
    ("add Chloe Davidson to Outlook contacts", "Chloe Davidson"),
]:
    toks = text.split()
    labels = bio(toks, [person], "PERSON")
    pairs.append(pair(text, "create_outlook_entity", labels, {"PERSON": person}, {},
                      "create_outlook_entity",
                      [{"tool": "create_outlook_entity", "source": "action", "provider": COE,
                        "arguments": {"entityName": person}}]))

# ── fetch_teams_entity (20) ──────────────────────────────────────────────────
FTE = "__TEAMS__"
FTE_PS = {"CHANNEL": {"tool": "fetch_teams_entity", "arg": "channel"}}
for text, channel in [
    ("pull messages from the sales channel on Teams", "the sales channel"),
    ("get recent posts from the engineering team on Teams", "the engineering team"),
    ("fetch Teams messages in the general channel", "the general channel"),
    ("show me conversations in the product channel on Teams", "the product channel"),
    ("retrieve messages from the support team on Teams", "the support team"),
    ("get all posts in the deals channel on Teams", "the deals channel"),
    ("fetch the leadership channel messages on Teams", "the leadership channel"),
    ("show recent activity in the dev team on Teams", "the dev team"),
    ("pull up Teams messages in the marketing channel", "the marketing channel"),
    ("get messages from the onboarding channel on Teams", "the onboarding channel"),
    ("fetch Teams activity for the design team", "the design team"),
    ("show messages in the Q4 planning channel on Teams", "the Q4 planning channel"),
    ("retrieve Teams messages for the customer success channel", "the customer success channel"),
    ("fetch conversations from the growth channel on Teams", "the growth channel"),
    ("get the Teams thread in the revenue ops channel", "the revenue ops channel"),
    ("pull all-hands channel messages from Teams", "the all-hands channel"),
    ("show posts from the finance team on Teams", "the finance team"),
    ("fetch Teams messages in the recruiting channel", "the recruiting channel"),
    ("get messages from the partnerships channel in Teams", "the partnerships channel"),
    ("pull the enterprise sales team channel on Teams", "the enterprise sales team"),
]:
    toks = text.split()
    labels = bio(toks, [channel], "CHANNEL")
    pairs.append(pair(text, "fetch_teams_entity", labels, {"CHANNEL": channel}, FTE_PS, "fetch_teams_entity",
                      [{"tool": "fetch_teams_entity", "source": "cache", "provider": FTE, "arguments": {"channel": channel}}]))

# ── fetch_outlook_entity (20) ─────────────────────────────────────────────────
FOE = "__OUTLOOK__"
FOE_PS = {"SUBJECT": {"tool": "fetch_outlook_entity", "arg": "subject"}}
for text, subject in [
    ("find the Outlook contact for Sarah Connor", "Sarah Connor"),
    ("look up John Smith in my Outlook contacts", "John Smith"),
    ("get the Outlook entry for Mark Lee", "Mark Lee"),
    ("retrieve Alice Brown's Outlook contact details", "Alice Brown"),
    ("pull Jane Doe from Outlook", "Jane Doe"),
    ("search Outlook for the contact David Chen", "David Chen"),
    ("fetch the Outlook record for Emily Clark", "Emily Clark"),
    ("find Bob Williams in Outlook", "Bob Williams"),
    ("retrieve Tom Harris's Outlook contact", "Tom Harris"),
    ("look up Rachel Green in Outlook", "Rachel Green"),
    ("get Michael Scott's contact from Outlook", "Michael Scott"),
    ("fetch the Outlook entry for Nina Patel", "Nina Patel"),
    ("find Lucas Turner in my Outlook contacts", "Lucas Turner"),
    ("retrieve Karen White from Outlook", "Karen White"),
    ("look up Steve Rogers in Outlook", "Steve Rogers"),
    ("get Sandra Kim's Outlook record", "Sandra Kim"),
    ("pull Oliver Reed from Outlook contacts", "Oliver Reed"),
    ("find Chris Evans in Outlook", "Chris Evans"),
    ("retrieve the Outlook contact for Angela Martin", "Angela Martin"),
    ("look up Dwight Schrute in Outlook", "Dwight Schrute"),
]:
    toks = text.split()
    labels = bio(toks, [subject], "SUBJECT")
    pairs.append(pair(text, "fetch_outlook_entity", labels, {"SUBJECT": subject}, FOE_PS, "fetch_outlook_entity",
                      [{"tool": "fetch_outlook_entity", "source": "cache", "provider": FOE, "arguments": {"subject": subject}}]))

out = "/Users/lutendolukhele/Desktop/aso-training/data/phase7_batch2_raw.jsonl"
with open(out, "w") as f:
    for p in pairs:
        f.write(json.dumps(p) + "\n")

from collections import Counter
print(f"Written {len(pairs)} pairs to {out}")
for label, n in sorted(Counter(p["intent_label"] for p in pairs).items(), key=lambda x: -x[1]):
    print(f"  {n:3d}  {label}")
