#!/usr/bin/env python3
"""Batch 9: natural, unscripted composite utterances for the 5 highest-volume composite labels.
These labels are dominated by mechanical templates. This adds genuine human phrasing variety.

Labels:
  fetch_entity__generate_file__send_email   (614 combined, 0 phase7)
  fetch_entity__send_email                  (615 combined, 0 phase7)
  generate_file__send_email                 (598 combined, 0 phase7)
  fetch_entity__generate_file               (610 combined, 0 phase7)
  read_file__create_entity                  (578 combined, 0 phase7)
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

def merge_bio(*bio_lists):
    if not bio_lists: return []
    result = list(bio_lists[0])
    for bl in bio_lists[1:]:
        for i, l in enumerate(bl):
            if l != "O":
                result[i] = l
    return result

def pair(text, label, ner_labels, resolved_params, param_schema, plan_template, steps):
    toks = t(text)
    assert len(toks) == len(ner_labels), f"Mismatch: {text!r}\n{toks}\n{ner_labels}"
    return {"text": text, "tokens": toks, "ner_labels": ner_labels,
            "intent_label": label, "resolved_params": resolved_params,
            "param_schema": param_schema, "plan_template": plan_template, "steps": steps}

P = []
CRM = "__CRM__"
EMAIL = "__EMAIL__"
DESKTOP = "__DESKTOP__"

# ── fetch_entity__generate_file__send_email (20) ────────────────────────────
def fegse_steps(et, fmt, recip): return [
    {"tool":"fetch_entity","source":"cache","provider":CRM,"arguments":{"entityType":et}},
    {"tool":"generate_file","source":"desktop","provider":DESKTOP,"arguments":{"format":fmt}},
    {"tool":"send_email","source":"action","provider":EMAIL,"arguments":{"recipient":recip}},
]
fegse_ps = {"ENTITY_TYPE":{"tool":"fetch_entity","arg":"entityType"},
            "FORMAT":{"tool":"generate_file","arg":"format"},
            "RECIPIENT":{"tool":"send_email","arg":"recipient"}}

raw_fegse = [
    ("pull the pipeline deals throw them in a spreadsheet and blast it to the team","deals","spreadsheet","the team"),
    ("grab my open leads build a CSV from them and send it to Sarah","leads","CSV","Sarah"),
    ("fetch the Q3 opportunities make a deck and email it to the IC","opportunities","deck","the IC"),
    ("pull all closed-won accounts export to Excel and send to management","accounts","Excel","management"),
    ("get the overdue tasks compile a report and fire it off to my manager","tasks","report","my manager"),
    ("pull the enterprise leads generate a PDF summary and email it to the exec team","leads","PDF","the exec team"),
    ("fetch new contacts from this month make a spreadsheet and send it to marketing","contacts","spreadsheet","marketing"),
    ("grab the Acme deal history build an Excel report and shoot it to the VP","deals","Excel","the VP"),
    ("get all opportunities closing this quarter make a slide deck and email the board","opportunities","slide deck","the board"),
    ("pull stalled deals put them in a CSV and send to the revenue ops team","deals","CSV","the revenue ops team"),
    ("fetch leads owned by Sarah export them to a spreadsheet and email her the file","leads","spreadsheet","her"),
    ("get the pipeline snapshot generate a PDF and send it to all stakeholders","pipeline","PDF","all stakeholders"),
    ("pull Q4 wins compile them into a report and email to the leadership team","wins","report","the leadership team"),
    ("grab upsell opportunities build a deck and send it to the account managers","opportunities","deck","the account managers"),
    ("fetch all renewals due in 30 days export to Excel and email the CS team","renewals","Excel","the CS team"),
    ("pull the top accounts by ARR make a slide deck and blast to the exec team","accounts","slide deck","the exec team"),
    ("get all open cases generate a CSV and fire it to the support lead","cases","CSV","the support lead"),
    ("pull my pipeline export to PDF and email it to my skip-level","pipeline","PDF","my skip-level"),
    ("grab new inbound leads this week make a spreadsheet and send it to SDR leadership","leads","spreadsheet","SDR leadership"),
    ("fetch all deals in negotiation build a report and send it to Finance","deals","report","Finance"),
]
for text, et, fmt, recip in raw_fegse:
    toks = t(text)
    combined = merge_bio(
        bio(toks, [et], "ENTITY_TYPE"),
        bio(toks, [fmt], "FORMAT"),
        bio(toks, [recip], "RECIPIENT"),
    )
    rp = {"ENTITY_TYPE": et, "FORMAT": fmt, "RECIPIENT": recip}
    P.append(pair(text, "fetch_entity__generate_file__send_email", combined, rp, fegse_ps,
                  "fetch_entity__generate_file__send_email", fegse_steps(et, fmt, recip)))

# ── fetch_entity__send_email (20) ────────────────────────────────────────────
def fese_steps(et, recip): return [
    {"tool":"fetch_entity","source":"cache","provider":CRM,"arguments":{"entityType":et}},
    {"tool":"send_email","source":"action","provider":EMAIL,"arguments":{"recipient":recip}},
]
fese_ps = {"ENTITY_TYPE":{"tool":"fetch_entity","arg":"entityType"},
           "RECIPIENT":{"tool":"send_email","arg":"recipient"}}

raw_fese = [
    ("pull the Q3 leads and fire them over to Sarah","leads","Sarah"),
    ("get my open deals and send them to the team","deals","the team"),
    ("grab the pipeline and email it to my manager","pipeline","my manager"),
    ("fetch the top accounts and shoot them to the VP","accounts","the VP"),
    ("pull all enterprise opportunities and email the IC","opportunities","the IC"),
    ("get the stalled deals and send them to revenue ops","deals","revenue ops"),
    ("grab this quarter's renewals and fire it to the CS team","renewals","the CS team"),
    ("pull contacts added this week and send them to marketing","contacts","marketing"),
    ("fetch overdue tasks and email my manager","tasks","my manager"),
    ("get the latest leads and blast them to the SDR team","leads","the SDR team"),
    ("pull all deals closing this month and send to Finance","deals","Finance"),
    ("grab the Acme deal history and email it to the exec","deals","the exec"),
    ("fetch new inbound leads and send them to the sales manager","leads","the sales manager"),
    ("pull the top opportunities by value and email the board","opportunities","the board"),
    ("get accounts without activity and send the list to me","accounts","me"),
    ("fetch the pipeline breakdown and send it to the leadership team","pipeline","the leadership team"),
    ("pull all closed-won deals this year and email to the CEO","deals","the CEO"),
    ("get all support cases and shoot them to the CS lead","cases","the CS lead"),
    ("grab the renewal pipeline and send it to account management","pipeline","account management"),
    ("pull deals in negotiation and email the RevOps team","deals","the RevOps team"),
]
for text, et, recip in raw_fese:
    toks = t(text)
    combined = merge_bio(bio(toks, [et], "ENTITY_TYPE"), bio(toks, [recip], "RECIPIENT"))
    rp = {"ENTITY_TYPE": et, "RECIPIENT": recip}
    P.append(pair(text, "fetch_entity__send_email", combined, rp, fese_ps,
                  "fetch_entity__send_email", fese_steps(et, recip)))

# ── generate_file__send_email (20) ───────────────────────────────────────────
def gfse_steps(fmt, recip): return [
    {"tool":"generate_file","source":"desktop","provider":DESKTOP,"arguments":{"format":fmt}},
    {"tool":"send_email","source":"action","provider":EMAIL,"arguments":{"recipient":recip}},
]
gfse_ps = {"FORMAT":{"tool":"generate_file","arg":"format"},
           "RECIPIENT":{"tool":"send_email","arg":"recipient"}}

raw_gfse = [
    ("build a PDF summary and send it to the team","PDF","the team"),
    ("make a spreadsheet and email it to Sarah","spreadsheet","Sarah"),
    ("create a deck and blast it to the exec team","deck","the exec team"),
    ("put together a report and fire it off to my manager","report","my manager"),
    ("generate an Excel file and shoot it to Finance","Excel","Finance"),
    ("make a slide deck and send to all stakeholders","slide deck","all stakeholders"),
    ("draft a PDF and email the board","PDF","the board"),
    ("build a CSV export and send to the data team","CSV","the data team"),
    ("create a summary report and email it to the VP","report","the VP"),
    ("make a one-pager PDF and send it to the client","PDF","the client"),
    ("generate a spreadsheet and shoot it to the SDR team","spreadsheet","the SDR team"),
    ("build an Excel summary and email to RevOps","Excel","RevOps"),
    ("put together a PDF briefing and send to the leadership team","PDF","the leadership team"),
    ("make a CSV and fire it to the operations team","CSV","the operations team"),
    ("generate a slide deck and email it to account management","slide deck","account management"),
    ("draft a report and send it to my skip-level","report","my skip-level"),
    ("create a PDF document and email all department heads","PDF","all department heads"),
    ("build a spreadsheet and send to the whole sales team","spreadsheet","the whole sales team"),
    ("make an Excel doc and fire it to Marketing","Excel","Marketing"),
    ("generate a summary PDF and blast it to the investor group","PDF","the investor group"),
]
for text, fmt, recip in raw_gfse:
    toks = t(text)
    combined = merge_bio(bio(toks, [fmt], "FORMAT"), bio(toks, [recip], "RECIPIENT"))
    rp = {"FORMAT": fmt, "RECIPIENT": recip}
    P.append(pair(text, "generate_file__send_email", combined, rp, gfse_ps,
                  "generate_file__send_email", gfse_steps(fmt, recip)))

# ── fetch_entity__generate_file (20) ────────────────────────────────────────
def fegf_steps(et, fmt): return [
    {"tool":"fetch_entity","source":"cache","provider":CRM,"arguments":{"entityType":et}},
    {"tool":"generate_file","source":"desktop","provider":DESKTOP,"arguments":{"format":fmt}},
]
fegf_ps = {"ENTITY_TYPE":{"tool":"fetch_entity","arg":"entityType"},
           "FORMAT":{"tool":"generate_file","arg":"format"}}

raw_fegf = [
    ("pull the pipeline and make a spreadsheet","pipeline","spreadsheet"),
    ("grab my leads and build a CSV","leads","CSV"),
    ("fetch all open deals and create an Excel report","deals","Excel"),
    ("get the top accounts and put them in a PDF","accounts","PDF"),
    ("pull enterprise opportunities and make a deck","opportunities","deck"),
    ("grab stalled deals and build a report","deals","report"),
    ("fetch contacts from this quarter and generate a spreadsheet","contacts","spreadsheet"),
    ("pull all cases and export to CSV","cases","CSV"),
    ("get the renewal pipeline and make an Excel file","pipeline","Excel"),
    ("fetch Q4 wins and build a summary PDF","wins","PDF"),
    ("pull overdue tasks and create a report","tasks","report"),
    ("grab all closed-won deals and make a slide deck","deals","slide deck"),
    ("fetch new inbound leads and build a spreadsheet","leads","spreadsheet"),
    ("pull all deals in negotiation and export to Excel","deals","Excel"),
    ("get accounts without activity and make a CSV","accounts","CSV"),
    ("fetch the ARR breakdown and create a PDF","pipeline","PDF"),
    ("pull all open opportunities and generate a deck","opportunities","deck"),
    ("grab the Acme history and build a report","deals","report"),
    ("fetch all high-value accounts and make a spreadsheet","accounts","spreadsheet"),
    ("pull pending renewals and export to a PDF","renewals","PDF"),
]
for text, et, fmt in raw_fegf:
    toks = t(text)
    combined = merge_bio(bio(toks, [et], "ENTITY_TYPE"), bio(toks, [fmt], "FORMAT"))
    rp = {"ENTITY_TYPE": et, "FORMAT": fmt}
    P.append(pair(text, "fetch_entity__generate_file", combined, rp, fegf_ps,
                  "fetch_entity__generate_file", fegf_steps(et, fmt)))

# ── read_file__create_entity (20) ────────────────────────────────────────────
def rfce_steps(fp, et): return [
    {"tool":"read_file","source":"desktop","provider":DESKTOP,"arguments":{"filePath":fp}},
    {"tool":"create_entity","source":"action","provider":CRM,"arguments":{"entityType":et}},
]
rfce_ps = {"FILEPATH":{"tool":"read_file","arg":"filePath"},
           "ENTITY_TYPE":{"tool":"create_entity","arg":"entityType"}}

raw_rfce = [
    ("import the leads from leads.csv into Salesforce","leads.csv","leads"),
    ("load contacts.xlsx and create them as contacts in the CRM","contacts.xlsx","contacts"),
    ("read the file accounts.csv and add them as accounts","accounts.csv","accounts"),
    ("import deals from pipeline_q3.xlsx into the CRM","pipeline_q3.xlsx","deals"),
    ("take the data in new_leads.csv and log them as leads","new_leads.csv","leads"),
    ("load the spreadsheet clients.xlsx and create client records","clients.xlsx","clients"),
    ("read opportunities.csv and import as opportunities","opportunities.csv","opportunities"),
    ("open the file inbound_leads.xlsx and add them to Salesforce","inbound_leads.xlsx","leads"),
    ("import the contacts from this week's export.csv","export.csv","contacts"),
    ("load intake_form.xlsx and create the accounts in the CRM","intake_form.xlsx","accounts"),
    ("take the CSV prospects.csv and register them as leads","prospects.csv","leads"),
    ("read the file new_accounts.xlsx and add them as accounts in Salesforce","new_accounts.xlsx","accounts"),
    ("import deals.csv and create each row as an opportunity","deals.csv","opportunity"),
    ("load customers.xlsx and create customer records in the CRM","customers.xlsx","customers"),
    ("read partner_list.csv and add them as contacts","partner_list.csv","contacts"),
    ("take the data from enriched_leads.xlsx and import as leads","enriched_leads.xlsx","leads"),
    ("open trade_show_contacts.csv and log them all as contacts","trade_show_contacts.csv","contacts"),
    ("import the file growth_accounts.xlsx into Salesforce as accounts","growth_accounts.xlsx","accounts"),
    ("read renewal_pipeline.csv and create the entries as renewal opportunities","renewal_pipeline.csv","opportunities"),
    ("load event_registrations.xlsx and create each attendee as a lead","event_registrations.xlsx","leads"),
]
for text, fp, et in raw_rfce:
    toks = t(text)
    combined = merge_bio(bio(toks, [fp], "FILEPATH"), bio(toks, [et], "ENTITY_TYPE"))
    rp = {"FILEPATH": fp, "ENTITY_TYPE": et}
    P.append(pair(text, "read_file__create_entity", combined, rp, rfce_ps,
                  "read_file__create_entity", rfce_steps(fp, et)))

out = "/Users/lutendolukhele/Desktop/aso-training/data/phase7_batch9_raw.jsonl"
with open(out, "w") as f:
    for p in P:
        f.write(json.dumps(p) + "\n")

from collections import Counter
print(f"Written {len(P)} pairs to {out}")
for label, n in sorted(Counter(p["intent_label"] for p in P).items(), key=lambda x: -x[1]):
    print(f"  {n:3d}  {label}")
