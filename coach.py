"""
NIKO coach — the session talks like a person, not a script
----------------------------------------------------------
Two jobs:

  say_for   builds what the assistant says on each screen: it acknowledges what
            you just told it, explains why on the first pass, varies its wording,
            and stays short when you've heard it before.
  answer    understands the things people actually say mid-task ("it's already
            unplugged", "where's the plug?", "I can't see the dash", "how long
            do I drive?") and responds, or acts, instead of replying "I didn't
            catch that".

Rule-based and local. It can't hold a free conversation about anything; it is
good at the conversation a mechanic has while doing this job.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

from detective import QUANTITIES

UNIT_WORDS = {"%": "percent", "V": "volts", "km/h": "kilometres an hour", "A": "amps", "degC": "degrees"}

CAN_PLUG_HELP = ("It's the small communication connector between the battery pack and the vehicle, separate from the "
                 "heavy power leads. Only unplug that little one. Never pull the big power cables for this.")


def _clean(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9'%/ ]", " ", text.lower()).split())


def _unit(q: str) -> str:
    return UNIT_WORDS.get(QUANTITIES[q]["unit"], QUANTITIES[q]["unit"])


def _pick(options: list, turn: int) -> str:
    return options[turn % len(options)]


def say_for(s: Dict[str, Any], sc: Dict[str, Any]) -> Optional[str]:
    """What to say for this screen, or None to use the plain title/body."""
    q, phase, turn = s["quantity"], s["phase"], s.get("turn", 0)
    name = QUANTITIES[q]["name"]
    ack = (s.get("ack") or "").strip()
    note = (sc.get("note") or "").strip()
    lead = " ".join(x for x in (ack, note) if x)
    lead = (lead + " ") if lead else ""
    first = turn == 0

    if phase == "baseline":
        if first:
            return ("Let's find the battery percentage. First I want to learn which messages belong to the vehicle itself, "
                    "so I can ignore them. Could you unplug the small CAN connector from the battery, not the big power "
                    "leads, then switch the ignition on? Tell me when that's done, or say skip if you can't.")
        return lead + "Whenever you're ready: battery CAN connector off, ignition on, then tell me."

    if phase == "battery":
        return lead + _pick([
            "Good. Now plug the battery's CAN connector back in and switch the ignition on again. Tell me when you're set.",
            "Now put the connector back and turn the ignition on. Say ready and I'll listen.",
        ], turn)

    if phase == "cap1":
        return (lead + f"Let's find the {name}. Get the vehicle into the state you want to read, ignition on, and "
                       "tell me when you're ready. I'll listen to the bus for a few seconds.")

    if phase in ("ask1", "ask2"):
        if phase == "ask1" and s.get("fullHint"):
            return lead + _pick(["Quick check: is the battery showing a full hundred percent right now?",
                                 "Before we go on, is the battery at a hundred percent at the moment?"], turn)
        if q == "soc":
            return lead + _pick(["What's the battery showing right now? Give me the percentage, and the voltage too if you can see it.",
                                 "Tell me what the battery reads at the moment. The percentage, and the voltage if you have it."]
                                if phase == "ask1" else
                                ["And what's it showing now?", "What does the battery say now?"], turn)
        return lead + (f"What's the {name} showing right now, in {_unit(q)}?" if phase == "ask1"
                       else f"And what's the {name} now?")

    if phase == "drive":
        if note:
            return lead + "Let's give it a bit longer. Carry on and tell me when you're back."
        if q == "soc":
            return lead + _pick([
                "Thanks, that's saved. Now I need the number to move. Drive until the battery drops a few percent, about "
                "twenty minutes should do it, then tell me when you're back. Take your time, I'll keep our place.",
                "Got that. Now go for a drive until the battery drops a few percent, and tell me when you're back.",
            ], turn)
        return lead + f"Now change the {name} by a good amount, let it settle, and tell me when you've done it."

    if phase == "cap2":
        return lead + "Welcome back. Park up with the ignition on and say ready when you want me to listen again."

    if phase == "test":
        inj = sc.get("inject") or {}
        shown = inj.get("expectedDisplay")
        if shown is None:
            return None
        return lead + (f"I'm going to send about {shown:g} {_unit(q) if inj.get('mode') == q else _unit('voltage' if inj.get('mode') == 'voltage' else q)} "
                       "to the vehicle now. Watch the display and tell me what it shows, a different number, or nothing.")

    if phase == "done":
        res = s.get("result") or {}
        signals = res.get("signals") or {}
        if not signals:
            return (lead + "I couldn't pin it down this time, but everything is saved so we can pick it up again.")
        main = signals.get(q) or next(iter(signals.values()))
        end = ", and the live test confirmed it" if main.get("verified") else ", though I haven't tested it on the vehicle yet"
        return lead + f"That's the {name}. It's on {main['key']}, byte {main['byteOffset']}{end}. I've added it to the map."

    return None


def answer(text: str, s: Dict[str, Any], screen: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Understand a mid-task remark. Returns {"reply", "event"?, "intent"?} or None."""
    t = _clean(text)
    phase, q = s["phase"], s["quantity"]
    name = QUANTITIES[q]["name"]

    def out(reply: str, event: Optional[Dict[str, Any]] = None, intent: Optional[str] = None) -> Dict[str, Any]:
        return {"reply": reply, "event": event, "intent": intent}

    if re.search(r"\b(where(?:'s| is)|what(?:'s| is)|which|show me)\b.*\b(plug|connector|can plug)\b", t) or \
            re.search(r"\bhow do i (?:unplug|disconnect|find)\b", t):
        return out(CAN_PLUG_HELP)

    if phase in ("baseline", "battery", "cap1", "cap2"):
        done_words = (r"\b(already|just|i'?ve|i have|it'?s|is|now)\b.*\b(unplugged|disconnected|removed|pulled|plugged in|"
                      r"plugged back|reconnected|connected|in|done|ready|parked|on)\b|\b(unplugged|disconnected|reconnected|"
                      r"plugged (?:it )?(?:back )?in|done that|all set|set)\b")
        if re.search(done_words, t) and not re.search(r"\b(not|n't|never|can'?t)\b", t):
            return out("Great, listening now.", intent="capture_now")
        if re.search(r"\b(can'?t|cannot|won'?t|unable|don'?t want|not able|no access|stuck|jammed)\b", t):
            if phase == "baseline":
                return out("That's fine, we can do without it. I'll just have more messages to sort through, so it may "
                           "take an extra reading. Say skip to carry on without it.")
            if phase == "battery":
                return out("If the connector won't go back in, stop here and check it before forcing anything.")
        if re.search(r"\b(why|what for|what does that do|what(?:'s| is) that for)\b", t):
            why = {"baseline": "With the battery off the bus, whatever I hear is the vehicle's own traffic. Then I can "
                               "subtract it later and only look at what the battery sends.",
                   "battery": "With the battery back on, the new messages that appear must be the battery's.",
                   "cap1": "I need a first snapshot of the bus to compare against.",
                   "cap2": "A second snapshot lets me see which byte actually changed."}[phase]
            return out(why)

    if phase in ("ask1", "ask2"):
        if re.search(r"\b(don'?t know|no idea|can'?t (?:see|tell|read|find)|not sure|dash(?:board)? is off|no display|nothing (?:showing|on))\b", t):
            return out(f"No worries. A charger display or a multimeter on the pack works too. If you can't get any reading of the {name}, "
                       "we can watch the live feed instead, or come back to this later.")
        if re.search(r"\b(why|what for)\b", t):
            return out(f"I match the number you give me against the bytes on the bus. The one that follows your {name} is the signal.")

    if phase == "drive":
        if re.search(r"\b(back|done|finished|home|parked|stopped|been driving|did it|have driven|i'?ve driven)\b", t) and not re.search(r"\b(not|n't)\b", t):
            return out("Welcome back.", event={"type": "continue"})
        if re.search(r"\b(how (?:far|long|much|many)|how big)\b", t):
            return out("Until the battery drops at least three percent. Twenty minutes of driving usually does it, but a bigger "
                       "drop makes the answer more certain.")
        if re.search(r"\b(can'?t|won'?t|unable|no way|not able)\b.*\b(drive|go|move|change)\b", t):
            return out("No problem. Anything that changes the number works: run the lights or the motor with the wheels lifted, "
                       "or take a reading again after a short charge.")

    if phase == "safety":
        if re.search(r"\b(why|what for|how come)\b", t):
            return out("I'm about to transmit onto the vehicle's CAN bus. If it were on the ground and I sent the wrong "
                       "signal, it could move. With the wheels lifted, nothing can go anywhere.")
        if re.search(r"\bhow\b", t):
            return out("Jack it up or put it on stands so every drive wheel is clear of the ground, then confirm.")

    if phase == "test":
        if re.search(r"\b(what|how)\b.*\b(look|check|see|doing|do i|am i)\b|\bwhat now\b", t):
            return out("I'm sending a made-up value to the vehicle's display. Watch it, and tell me whether it shows that number, "
                       "a different number, or doesn't move.")
        if re.search(r"\b(why|what for)\b", t):
            return out("If the display follows my made-up value, I've found the right byte for certain.")

    if re.search(r"\b(what(?:'s| is) happening|what are you doing|where are we|what step)\b", t):
        return out(f"We're finding the {name}. " + (screen.get("body") or screen.get("title") or ""))
    return None
