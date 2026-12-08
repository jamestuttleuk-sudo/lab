"""
NIKO dialogue — talk to it like a mechanic's assistant
------------------------------------------------------
A conversation manager for diagnostics. It greets you, listens to the problem,
works out what it points to (symptom knowledge for golf buggies), proposes a
plan, asks you to accept, and then hands over to the guided investigation. It
remembers the thread of the conversation and what you already told it.

What it is NOT: a general chatbot. It understands a lot of diagnostic language
through rules and a symptom table, and it falls back to asking sensible
questions. Free-form conversation on any topic would need a hosted language
model, which can be added behind this same interface.

Stateless on the server: the phone holds the `dialog` dict and sends it back.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import catalog
import engineer
from voice import YES, NO, _contains

# Symptom knowledge: what people say, what it usually points to, and why.
SYMPTOMS: List[Dict[str, Any]] = [
    {"id": "cutout", "summary": "cutting out under load",
     "patterns": [r"cut(?:s|ting)? (?:out|off)", r"loses? power", r"stutter", r"judder", r"splutter", r"hesitat",
                  r"drops? (?:power|out)", r"dies? (?:on|when|going)"],
     "plan": [("pack_voltage", "a tired or sagging pack is the usual cause when power drops under load"),
              ("motor_current", "current spikes can trip the controller's protection"),
              ("controller_temp", "an overheating controller will cut power to protect itself")]},
    {"id": "gauge", "summary": "a wrong battery reading",
     "patterns": [r"(?:battery|fuel|charge|power) (?:gauge|meter|level|indicator|percentage|percent|reading)",
                  r"gauge", r"percentage", r"shows? (?:full|empty|zero)", r"battery (?:says|reads|shows)",
                  r"wrong (?:battery|charge)", r"jumps? (?:about|around)"],
     "plan": [("battery_soc", "that is the signal the gauge reads"),
              ("pack_voltage", "voltage helps check the percentage makes sense")]},
    {"id": "speedo", "summary": "a speedometer problem",
     "patterns": [r"speedo", r"speedometer", r"speed (?:reading|display|gauge|shows?|is)", r"(?:shows?|reads?) (?:zero|0) (?:mph|kph|km)"],
     "plan": [("speed", "that is the value the speedo displays")]},
    {"id": "nogo", "summary": "no drive",
     "patterns": [r"won'?t (?:go|move|drive|start)", r"will not (?:go|move|drive)", r"no (?:power|drive|go)",
                  r"doesn'?t (?:go|move|drive)", r"dead", r"nothing happens", r"throttle (?:not|doesn'?t|isn'?t)",
                  r"pedal (?:not|doesn'?t|isn'?t)", r"no response"],
     "plan": [("throttle_pedal", "if the controller never hears the pedal, nothing moves"),
              ("pack_voltage", "a flat or disconnected pack gives the same symptom"),
              ("brake_pedal", "a stuck brake signal can inhibit drive")]},
    {"id": "brake", "summary": "a brake signal problem",
     "patterns": [r"brake (?:light|switch|sensor|signal)", r"brake lights?", r"brakes? (?:not|don'?t|stuck)"],
     "plan": [("brake_pedal", "that finds the brake switch signal")]},
    {"id": "lights", "summary": "a lighting problem",
     "patterns": [r"(?:head)?lights? (?:not|don'?t|won'?t|aren'?t|isn'?t)", r"lights? (?:out|dead|flicker)", r"lamp"],
     "plan": [("headlights", "that finds the light switch signal")]},
    {"id": "horn", "summary": "a horn problem",
     "patterns": [r"horn (?:not|doesn'?t|won'?t|dead)", r"no horn"],
     "plan": [("horn", "that finds the horn signal")]},
    {"id": "overheat", "summary": "overheating",
     "patterns": [r"overheat", r"too hot", r"gets? hot", r"burning", r"smell", r"smoke", r"thermal"],
     "plan": [("controller_temp", "that shows how hot the controller really gets"),
              ("motor_current", "high current is the usual cause of heat")]},
    {"id": "range", "summary": "poor range",
     "patterns": [r"range", r"doesn'?t last", r"drains? (?:fast|quickly)", r"flat (?:quickly|fast)", r"runs? out",
                  r"battery (?:dies|drains|goes flat)", r"holds? (?:no )?charge"],
     "plan": [("pack_voltage", "voltage under load shows how healthy the pack is"),
              ("battery_soc", "that shows how the percentage falls"),
              ("motor_current", "high draw eats range")]},
    {"id": "faults", "summary": "a fault or warning light",
     "patterns": [r"fault", r"error", r"warning", r"dash light", r"check (?:engine|light)", r"flashing", r"code"],
     "plan": [("fault_codes", "that is where the controller reports faults")]},
    {"id": "newveh", "summary": "mapping a new vehicle",
     "patterns": [r"new (?:vehicle|buggy|cart|car)", r"don'?t have (?:the )?(?:data ?sheet|manual|info)", r"no (?:data ?sheet|manual)",
                  r"reverse engineer", r"decode", r"map (?:it|the|this)", r"work out (?:the )?(?:can|ids?)", r"unknown (?:vehicle|buggy|cart)"],
     "plan": [("battery_soc", "the battery percentage is the best first signal to crack"),
              ("speed", "then speed"),
              ("throttle_pedal", "then the throttle")]},
]

GREET = r"^(?:hello|hi|hey|hiya|howdy|yo|good (?:morning|afternoon|evening)|morning|evening)\b"
ACCEPT = {"yes", "yeah", "yep", "yup", "sure", "okay", "ok", "go ahead", "do it", "let's go", "lets go", "start",
          "accept", "sounds good", "please", "go on", "that's right", "correct", "i accept", "agreed", "fine", "alright"}
DECLINE = {"no", "nope", "nah", "not that", "something else", "different", "skip", "skip that", "not that one", "wrong"}
WANT = r"\b(?:i )?(?:want|need|like|wanna|trying|going|would like|'d like)(?: to)? (?:find|decode|map|check|test|work out|look at|do|see|get)\b"

CAPABILITY = ("I help you find which CAN IDs and bytes do what on a vehicle. I can find the battery percentage, voltage, "
              "speed, motor current, temperature, and the throttle, brake, horn and lights. I listen to what's wrong, "
              "suggest where to start, walk you through it by voice, test each finding on the vehicle once it's lifted "
              "off the ground, and keep a map of every vehicle so I can remember it later.")

CHIPS = ["Start diagnostics", "Continue", "Vehicle maps", "Live CAN feed"]


def _norm(d: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    d = dict(d or {})
    d.setdefault("state", "idle")
    d.setdefault("plan", [])
    d.setdefault("planIdx", 0)
    d.setdefault("clarify", 0)
    d.setdefault("turns", [])
    d.setdefault("vehicle", "")
    d.setdefault("symptom", "")
    return d


def _clean(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9'%/ ]", " ", text.lower()).split())


def _item(fid: str, reason: str) -> Dict[str, Any]:
    f = catalog.get_function(fid) or {"id": fid, "name": fid, "mode": fid, "status": "planned"}
    return {"functionId": fid, "mode": f["mode"], "name": f["name"], "reason": reason,
            "ready": f["status"] == "ready"}


def _symptoms(t: str) -> List[Dict[str, Any]]:
    hits = []
    for s in SYMPTOMS:
        n = sum(1 for p in s["patterns"] if re.search(p, t))
        if n:
            hits.append((n, s))
    hits.sort(key=lambda h: -h[0])
    return [s for _, s in hits]


def _say_list(names: List[str]) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _reply(d: Dict[str, Any], text: str, reply: str, action: Optional[Dict[str, Any]] = None,
           profile: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    d["turns"] = (d["turns"] + [{"u": text[:120], "a": reply[:160]}])[-8:]
    return {"reply": reply, "say": reply, "dialog": d, "action": action, "profile": profile or {}, "chips": CHIPS}


def _propose(d: Dict[str, Any], text: str, intro: str, plan: List[Dict[str, Any]]) -> Dict[str, Any]:
    ready = [p for p in plan if p["ready"]]
    if not ready:
        first = plan[0]
        d["state"], d["plan"], d["planIdx"] = "proposed_open", [], 0
        return _reply(d, text, f"{intro} I can't decode {first['name'].lower()} yet, but the live CAN feed shows what the "
                               "controller is sending so we can watch for it. Shall I open it?")
    d["plan"], d["planIdx"], d["state"] = ready, 0, "proposed"
    first = ready[0]
    line = f"{intro} {first['reason'].capitalize()}, so I'd start with the {first['name'].lower()}."
    if len(ready) > 1:
        line += f" After that, {_say_list([p['name'].lower() for p in ready[1:3]])}."
    line += f" Shall I start with the {first['name'].lower()}?"
    return _reply(d, text, line)


def _start(d: Dict[str, Any], text: str) -> Dict[str, Any]:
    item = d["plan"][d["planIdx"]]
    d["planIdx"] += 1
    d["state"] = "idle"
    return _reply(d, text, f"Right, starting the {item['name'].lower()} check.",
                  {"type": "start", "functionId": item["functionId"], "mode": item["mode"], "name": item["name"]})


def chat(text: str, dialog: Optional[Dict[str, Any]] = None, ctx: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    d, ctx = _norm(dialog), ctx or {}
    t = _clean(text)
    if not t:
        return _reply(d, text, "I'm listening.")

    # --- answering a question the assistant just asked
    if d["state"] in ("proposed", "proposed_open"):
        accepted = _contains(t, ACCEPT | YES) and not _contains(t, DECLINE)
        declined = _contains(t, DECLINE | NO)
        if d["state"] == "proposed" and accepted:
            return _start(d, text)
        if d["state"] == "proposed_open" and accepted:
            d["state"] = "idle"
            return _reply(d, text, "Opening the live CAN feed.", {"type": "open", "page": "live_can"})
        if declined:
            if d["state"] == "proposed" and d["planIdx"] + 1 < len(d["plan"]):
                d["planIdx"] += 1
                nxt = d["plan"][d["planIdx"]]
                return _reply(d, text, f"No problem. What about the {nxt['name'].lower()} instead? {nxt['reason'].capitalize()}.")
            d["state"], d["plan"], d["planIdx"] = "asked_problem", [], 0
            return _reply(d, text, "No problem. Tell me more about what's happening, or say which part you'd like to look at.")

    # --- jumps to other parts of the app
    eng = engineer.parse(text)
    if eng and eng["type"] in ("recall", "carry_over", "export"):
        replies = {"recall": "Let me think back.", "carry_over": "Okay, I'll start from what that vehicle taught us.",
                   "export": "Preparing that for you."}
        return _reply(d, text, replies[eng["type"]], eng)
    if re.search(r"\b(live (?:can )?(?:feed|data|bus)|sniffer|raw can)\b", t):
        return _reply(d, text, "Opening the live CAN feed.", {"type": "open", "page": "live_can"})
    if re.search(r"\b(?:vehicle )?maps?\b|\bthe table\b|\bmy vehicles\b", t) and re.search(r"\b(show|open|see|view|go to|pull up|bring up)\b", t):
        return _reply(d, text, "Opening your vehicle maps.", {"type": "open", "page": "maps"})
    if re.search(r"\b(continue|carry on|pick up|resume|where we left off|left off)\b", t):
        if ctx.get("savedName"):
            return _reply(d, text, f"Picking up the {str(ctx['savedName']).lower()} check where we left off.",
                          {"type": "open", "page": "continue"})
        remaining = d["plan"][d["planIdx"]:]
        if remaining:
            return _propose(d, text, "Carrying on with the plan.", remaining)
        return _reply(d, text, "There's nothing half-finished. What would you like to look at next?")
    if re.search(r"\b(start|begin|open|go to)\b.*\b(diagnostics?|diagnosis|a new (?:test|check))\b", t):
        return _reply(d, text, "Okay, here's the list. Pick one, or just tell me what you want to find.",
                      {"type": "open", "page": "picker"})

    # --- small talk
    if re.search(GREET, t):
        extra = ""
        if re.search(r"\b(problem|issue|fault|wrong)\b", t):
            extra = " Tell me what's happening."
        d["state"] = "asked_problem"
        if d["clarify"] == 0 and not d["turns"]:
            return _reply(d, text, "Hello. What seems to be the problem?" + extra)
        return _reply(d, text, "Hello again. What are we looking at?" + extra)
    if re.search(r"\b(thanks|thank you|cheers|nice one|brilliant|great)\b", t) and len(t.split()) <= 5:
        return _reply(d, text, "Any time. What next?")
    if re.search(r"\bhow are you\b", t):
        return _reply(d, text, "Ready to work. What's going on with the vehicle?")
    if re.search(r"\b(who are you|what are you|what can you do|what do you do|how does this work|what is this|help me|what should i do)\b", t):
        return _reply(d, text, CAPABILITY + " What would you like to start with?")

    # --- explicit request for a function
    fn = catalog.route(t)
    if fn and re.search(WANT, t):
        d["symptom"] = f"find the {fn['name'].lower()}"
        return _propose(d, text, f"Okay, you want the {fn['name'].lower()}.",
                        [_item(fn["id"], "that is what you asked for")])

    # --- a symptom
    hits = _symptoms(t)
    if hits:
        s = hits[0]
        d["symptom"] = s["summary"]
        profile = {"problem": text.strip()[:140]}
        plan = [_item(fid, why) for fid, why in s["plan"]]
        return {**_propose(d, text, f"That sounds like {s['summary']}.", plan), "profile": profile}
    if fn:
        return _propose(d, text, f"Right, the {fn['name'].lower()}.", [_item(fn["id"], "that is what you mentioned")])

    # --- a vehicle description
    m = re.match(r"^(?:it'?s|it is|this is|that'?s|we have|i have|i've got|got) (?:an? |the |my )?([a-z0-9 ]{3,40})$", t)
    if m and len(m.group(1).split()) <= 6:
        desc = m.group(1).strip().title()
        d["vehicle"] = desc
        d["state"] = "asked_problem"
        return _reply(d, text, f"Got it, {desc}. And what's it doing?", profile={"description": desc})

    # --- not understood: ask something useful rather than a menu
    d["clarify"] += 1
    if d["clarify"] == 1:
        return _reply(d, text, "I want to be sure I get this right. Tell me what's happening, for example the battery "
                               "gauge is wrong, it cuts out on hills, or you need to map a new buggy.")
    if d["clarify"] == 2:
        return _reply(d, text, "I'm still not sure what that points to. Is it about the battery, the speed, the pedals or the lights?")
    d["clarify"] = 0
    return _reply(d, text, "Let me show you everything I can look at, and you can pick.", {"type": "open", "page": "picker"})


def session_fallback(text: str, screen: Dict[str, Any]) -> Dict[str, Any]:
    """Inside a guided investigation: answer like a person, then steer back to the task."""
    t = _clean(text)
    prompt = screen.get("say") or screen.get("title") or ""
    if re.search(GREET, t):
        return {"reply": "Hello. " + prompt}
    if re.search(r"\b(thanks|thank you|cheers)\b", t):
        return {"reply": "No problem. " + prompt}
    if re.search(r"\b(help|what do i do|what now|what should i|i don'?t know|confused|not sure)\b", t):
        body = (screen.get("body") or "").strip()
        return {"reply": ("Here's where we are. " + (body + " " if body else "") + prompt).strip()}
    if re.search(r"\b(struggl\w*|trouble|difficult\w*|problem with|can'?t get|won'?t go|stuck)\b", t):
        return {"reply": "What exactly are you struggling with? Tell me what you can see and we'll sort it."}
    if re.search(r"\b(why|how come|what for)\b", t):
        return {"reply": "Each step narrows down which byte on the bus is the real signal. " + prompt}
    return {"reply": "I'm not sure that fits right now. " + prompt}
