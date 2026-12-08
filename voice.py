"""
NIKO voice layer — turns what the user SAYS into session events. Zero tokens.
-----------------------------------------------------------------------------
The phone does speech-to-text on-device and speaks the screen's "say" text with
on-device text-to-speech. This module is a small deterministic grammar that
maps the transcribed words onto the same events the buttons send, so the whole
investigation can run hands-free ("eighty two percent", "ready", "nothing").
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

_UNITS = {"zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
          "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_DIGIT = {**{k: v for k, v in _UNITS.items() if v < 10}}

YES = {"yes", "yeah", "yep", "yup", "correct", "right", "affirmative", "sure", "it is", "it does", "it did", "it reacted",
       "it moved", "it changed", "reacted", "match", "confirmed"}
NO = {"no", "nope", "nah", "negative", "not really", "wrong"}
NOTHING = {"nothing", "no change", "nothing happened", "didn't change", "did not change", "no reaction", "nope nothing",
           "didn't react", "did not react", "didn't do anything"}
DIFFERENT = {"different", "something else", "other", "changed something", "wrong value", "different value",
             "something else changed", "it changed something else"}
READY = {"ready", "go", "start", "begin", "okay", "ok", "now", "pressing", "holding", "i'm pressing", "im pressing",
         "i am pressing", "i'm holding", "done", "continue", "i'm back", "im back", "im ready", "i'm ready", "next"}
SKIP = {"skip", "skip it", "skip test", "pass"}
SAFE_YES = {"off the ground", "lifted", "wheels are off", "wheels off", "jacked up", "on stands", "all clear",
            "confirm", "confirmed", "i confirm", "it's up", "its up", "clear"}
SAFE_NO = {"no", "not yet", "cancel", "skip", "skip testing", "nope"}
REPEAT = {"repeat", "say again", "say that again", "what", "pardon", "again", "repeat that", "what was that"}
RESTART = {"start over", "restart", "begin again", "new investigation", "hunt again"}


def _words_to_number(words: list) -> Optional[float]:
    total, current, seen = 0, 0, False
    decimals = []
    after_point = False
    for w in words:
        if w in ("point", "dot"):
            after_point = True
            continue
        if after_point:
            if w in _DIGIT:
                decimals.append(str(_DIGIT[w]))
            elif w.isdigit():
                decimals.append(w)
            continue
        if w in _UNITS:
            current += _UNITS[w]
            seen = True
        elif w in _TENS:
            current += _TENS[w]
            seen = True
        elif w == "hundred":
            current = max(current, 1) * 100
            seen = True
        elif w == "and":
            continue
    if not seen:
        return None
    total += current
    if decimals:
        return float(f"{total}.{''.join(decimals)}")
    return float(total)


def extract_number(text: str) -> Optional[float]:
    t = text.lower().replace("-", " ").replace("%", " percent ")
    m = re.search(r"\d+(?:\.\d+)?", t)
    if m:
        return float(m.group(0))
    return _words_to_number(re.findall(r"[a-z']+", t))


def _contains(text: str, phrases: set) -> bool:
    return any(re.search(rf"\b{re.escape(p)}\b", text) for p in phrases)


def parse(text: str, screen: Dict[str, Any]) -> Dict[str, Any]:
    """Returns {"type": ...} intent. Types: answer, continue, capture_now, test_result,
    skip, restart, repeat, unknown."""
    t = " ".join(text.lower().strip().split())
    kind = screen.get("kind")
    if not t:
        return {"type": "unknown"}
    if _contains(t, RESTART):
        return {"type": "restart"}
    if re.search(r"\b(stop|abort|halt|emergency)\b", t):
        return {"type": "stop"}
    if _contains(t, REPEAT) and kind != "question":
        return {"type": "repeat"}

    if kind == "safety_confirm":
        if _contains(t, SAFE_NO):
            return {"type": "cancel_safety"}
        if _contains(t, YES | SAFE_YES):
            return {"type": "confirm_safe"}
        return {"type": "unknown"}

    if kind == "question":
        if "quick" in screen and (_contains(t, YES) and not _contains(t, NO)):
            return {"type": "answer", "soc": screen["quick"]["soc"]}
        n = extract_number(t)
        if n is not None and 0 <= n <= 900:
            fields = [f["id"] for f in (screen.get("fields") or [{"id": "soc"}])]
            multi = "volt" in t and bool(re.search(r"percent|%", t))
            chunks = [c for c in re.split(r"\band\b|,|\bwith\b|\bplus\b", t) if c.strip()] if multi else [t]
            found: Dict[str, float] = {}
            for chunk in chunks:
                num = extract_number(chunk)
                if num is None or not 0 <= num <= 900:
                    continue
                if re.search(r"\bvolts?\b", chunk) and ("volt" in fields or not screen.get("fields")):
                    found["volt"] = num
                elif fields[0] not in found:
                    found[fields[0]] = num
            if found:
                return {"type": "answer", **found}
        if _contains(t, REPEAT):
            return {"type": "repeat"}
        return {"type": "unknown"}

    if kind == "inject_test":
        if _contains(t, SKIP):
            return {"type": "test_result", "result": "skip_test"}
        if _contains(t, NOTHING):
            return {"type": "test_result", "result": "nomatch"}
        if _contains(t, DIFFERENT):
            return {"type": "test_result", "result": "partial"}
        if _contains(t, YES):
            return {"type": "test_result", "result": "match"}
        if _contains(t, NO):
            return {"type": "test_result", "result": "nomatch"}
        n = extract_number(t)
        expected = (screen.get("inject") or {}).get("expectedDisplay")
        if n is not None and expected is not None:
            return {"type": "test_result", "result": "match" if abs(n - float(expected)) <= 3 else "partial",
                    "observed": n}
        return {"type": "unknown"}

    if kind in ("capture", "timed_capture"):
        if _contains(t, SKIP) and any(a.get("id") == "skip" for a in screen.get("actions", [])):
            return {"type": "skip"}
        if _contains(t, READY):
            return {"type": "capture_now"}
        return {"type": "unknown"}

    if kind == "instruction":
        if _contains(t, READY | YES):
            return {"type": "continue"}
        return {"type": "unknown"}

    if kind == "done":
        return {"type": "unknown"}
    return {"type": "unknown"}


def reply_for(intent: Dict[str, Any]) -> str:
    t = intent["type"]
    if t == "answer":
        if "volt" in intent:
            return f"Got it, {intent['volt']:g} volts."
        val = intent.get("soc", intent.get("value"))
        return f"Got it, {val:g}." if "value" in intent else f"Got it, {val:g} percent."
    if t == "test_result":
        return {"match": "Great, that one reacted.", "partial": "Noted, something else changed.",
                "nomatch": "Okay, nothing from that one.", "skip_test": "Skipping."}.get(intent["result"], "Okay.")
    if t == "unknown":
        return "Sorry, I didn't catch that."
    return ""
