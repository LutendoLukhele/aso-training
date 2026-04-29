#!/usr/bin/env python3
"""Batch 4: 30 extra pairs each for the 5 slot-free bottom-floor labels."""
import json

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

# ── fetch_outlook_event_body (+30) ──────────────────────────────────────────
FOB = "fetch_outlook_event_body"
for text in [
    "what does the Outlook event say",
    "get the details from that Outlook invite",
    "show me what is in that Outlook calendar item",
    "read the Outlook appointment body",
    "view the description of that Outlook event",
    "expand the Outlook meeting to read it",
    "look at the body text of the Outlook invite",
    "grab the full text of that Outlook entry",
    "display the content of the Outlook event",
    "what does that Outlook calendar entry contain",
    "show the notes section of that Outlook meeting",
    "what is written in the description of that Outlook invite",
    "open the Outlook event and read the notes",
    "what information is in that Outlook calendar block",
    "check the full body of that Outlook appointment",
    "extract the meeting notes from the Outlook event",
    "show the description field for that Outlook calendar slot",
    "show me the full invite body in Outlook",
    "look up the text attached to that Outlook entry",
    "can you read me the Outlook event description",
    "tell me what that Outlook event says",
    "get the content out of that Outlook calendar item",
    "read out the Outlook invite details",
    "pull the full description from that Outlook appointment",
    "what agenda is listed on that Outlook meeting",
    "look inside that Outlook calendar block and read it",
    "show the body of the Outlook event I just mentioned",
    "get what was written in that Outlook invite",
    "fetch the meeting text from Outlook",
    "read the attached notes on that Outlook event",
]:
    P.append(pair(text, FOB))

# ── request_missing_parameters (+30) ────────────────────────────────────────
RMP = "request_missing_parameters"
for text in [
    "do that",
    "go ahead",
    "proceed with it",
    "just do it",
    "finish it",
    "go on",
    "move forward",
    "carry on",
    "execute",
    "run it",
    "kick it off",
    "start it",
    "make it so",
    "action that",
    "confirm",
    "ok do it",
    "yes go",
    "sounds good proceed",
    "that one",
    "check it",
    "get it done",
    "handle that",
    "take care of it",
    "wrap it up",
    "follow through",
    "follow up on that",
    "yes that",
    "continue with it",
    "do the needful",
    "deal with it",
]:
    P.append(pair(text, RMP))

# ── __DESKTOP_ACTION__ (+30) ─────────────────────────────────────────────────
DA = "__DESKTOP_ACTION__"
for text in [
    "snap this window to the right",
    "tile my windows",
    "bring the Slack window to the front",
    "make this app full screen",
    "minimise everything except Chrome",
    "move this window to the other monitor",
    "put the Outlook window on the left half",
    "split my screen between Notion and Chrome",
    "close this window",
    "switch to the Notion window",
    "maximise the current window",
    "restore this window to its default size",
    "put Chrome on the left side of the screen",
    "show my desktop",
    "arrange my open apps side by side",
    "snap Chrome to the left",
    "move Salesforce to the second screen",
    "fullscreen the Zoom call",
    "hide the Finder window",
    "open a new Chrome window",
    "switch to the previous app",
    "zoom in on this window",
    "minimise the current window",
    "resize the Teams window to half the screen",
    "push this window to the background",
    "cycle through my open applications",
    "pin this window to always be on top",
    "show all windows for this app",
    "tile Notion and Salesforce vertically",
    "close all background windows",
]:
    P.append(pair(text, DA))

# ── __OUT_OF_SCOPE__ (+30) ───────────────────────────────────────────────────
OOS = "__OUT_OF_SCOPE__"
for text in [
    "tell me a joke",
    "what time is it in Tokyo",
    "play some background music",
    "set a bedtime alarm",
    "who won the game last night",
    "what is the weather tomorrow",
    "write me a haiku",
    "call my mum",
    "navigate home",
    "turn on the lights",
    "how many calories are in a banana",
    "add milk to my shopping list",
    "read me the news headlines",
    "find a nearby coffee shop",
    "how do you say hello in Japanese",
    "what year was Python created",
    "give me a random number",
    "roll a dice",
    "flip a coin",
    "open my meditation app",
    "start a timer for 20 minutes",
    "tell me something interesting",
    "summarise the news",
    "help me with my taxes",
    "what movies are showing near me",
    "compose a birthday message for my friend",
    "send flowers to my wife",
    "order pizza",
    "check my bank balance",
    "when does the next train leave",
]:
    P.append(pair(text, OOS))

# ── __AMBIGUOUS__ (+30) ──────────────────────────────────────────────────────
AMB = "__AMBIGUOUS__"
for text in [
    "that",
    "the next one",
    "go from there",
    "this one",
    "take it from here",
    "same thing for the other one",
    "same as before but different",
    "you know what I mean",
    "do the usual",
    "use the last settings",
    "whatever you think is best",
    "the thing we talked about earlier",
    "the one from the email",
    "the important one",
    "check what I sent you",
    "it was the thing from last week",
    "same approach as last time",
    "the big one",
    "you know that project",
    "the list I shared",
    "him",
    "her",
    "them",
    "those",
    "it for sure",
    "the ones from before",
    "not that one the other one",
    "this but better",
    "no the other thing",
    "that deal you know which one",
]:
    P.append(pair(text, AMB))

out = "/Users/lutendolukhele/Desktop/aso-training/data/phase7_batch4_raw.jsonl"
with open(out, "w") as f:
    for p in P:
        f.write(json.dumps(p) + "\n")

from collections import Counter
print(f"Written {len(P)} pairs to {out}")
for label, n in sorted(Counter(p["intent_label"] for p in P).items(), key=lambda x: -x[1]):
    print(f"  {n:3d}  {label}")
