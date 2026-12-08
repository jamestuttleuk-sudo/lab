"""
NIKO memory — what we learned on past vehicles, ready to use on this one
------------------------------------------------------------------------
No language model. Three plain mechanisms that work well for this job:

  recall    "that Land Rover last week, the one that cut out" is matched against
            every saved vehicle's name, profile, notes, journal and dates.
  hints     signals found on earlier vehicles are handed to the detectives as a
            head start (same CAN ID, same byte, same scaling = much more likely).
  related   look-alike vehicles by CAN ID fingerprint, shared signals and symptoms.

The phone owns the vehicle maps and sends them in; nothing is stored here.
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import catalog

FUNCTION_MODE = {"battery_soc": "soc", "pack_voltage": "voltage", "speed": "speed", "motor_current": "current",
                 "controller_temp": "temperature", "throttle_pedal": "throttle", "brake_pedal": "brake",
                 "horn": "horn", "headlights": "lights"}

STOP = set("""a an the and or but of to in on at for with from by about as is are was were be been it its this that these those
i me my we us our you your do does did done can could would should will just so than then there here have has had
remember remembered remind what when where which who how why last next time times ago week weeks month months day days
yesterday today tonight ever again same thing sort kind slightly different similar like one ones something anything
vehicle vehicles cart carts buggy buggies car cars problem problems issue issues fault faults
please tell show give look looking quite bit little really""".split())

DEFAULT_NAMES = {"my vehicle", "unknown ev", "unknown ev #1", "new vehicle"}


# ---------------------------------------------------------------- text helpers

def stem(word: str) -> str:
    w = word.lower()
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) > 3 and w[-1] == w[-2]:
        w = w[:-1]
    return w


def tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


def stems(text: str) -> set:
    return {stem(w) for w in tokens(text)}


def parse_iso(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def age_days(doc: Dict[str, Any], now: float) -> float:
    ts = parse_iso(doc.get("updatedAt")) or parse_iso(doc.get("createdAt")) or now
    return max(0.0, (now - ts) / 86400.0)


def age_phrase(days: float) -> str:
    if days < 1:
        return "today"
    if days < 2:
        return "yesterday"
    if days < 14:
        return f"{int(days)} days ago"
    if days < 60:
        return f"about {int(round(days / 7))} weeks ago"
    return f"about {int(round(days / 30))} months ago"


def time_window(text: str) -> Tuple[Optional[Tuple[float, float]], str]:
    """(min_days, max_days) the user is pointing at, plus the text with those words removed."""
    t = text.lower()
    rules = [
        (r"\byesterday\b", (0.0, 2.5)), (r"\blast night\b", (0.0, 2.0)), (r"\btoday\b", (0.0, 1.0)),
        (r"\bthis week\b", (0.0, 7.5)), (r"\blast week\b", (3.0, 15.0)), (r"\blast month\b", (14.0, 62.0)),
        (r"\bthis month\b", (0.0, 32.0)), (r"\b(?:a )?few days ago\b", (1.0, 7.0)),
        (r"\b(?:a )?couple of weeks ago\b", (7.0, 21.0)), (r"\bother day\b", (1.0, 10.0)),
    ]
    for pat, win in rules:
        if re.search(pat, t):
            return win, re.sub(pat, " ", t)
    m = re.search(r"\b(\d+) (day|week|month)s? ago\b", t)
    if m:
        n, unit = int(m.group(1)), {"day": 1, "week": 7, "month": 30}[m.group(2)]
        mid = n * unit
        return (max(0.0, mid * 0.6 - 1), mid * 1.5 + 2), re.sub(r"\b\d+ (?:day|week|month)s? ago\b", " ", t)
    return None, t


# ---------------------------------------------------------------- map text

def profile_text(doc: Dict[str, Any]) -> str:
    p = doc.get("profile") or {}
    parts = [doc.get("vehicleName", "")] + [str(p.get(k, "")) for k in ("description", "controller", "battery")]
    parts += [str(x) for x in p.get("tags", [])]
    return " ".join(parts)


def body_text(doc: Dict[str, Any]) -> str:
    p = doc.get("profile") or {}
    parts = [str(p.get("problem", ""))]
    parts += [str(j.get("text", "")) for j in doc.get("journal", [])]
    parts += [str(r.get("notes", "")) for r in doc.get("rows", {}).values()]
    return " ".join(parts)


def confirmed_names(doc: Dict[str, Any]) -> List[str]:
    out = []
    for f in catalog.FUNCTIONS:
        r = doc.get("rows", {}).get(f["id"])
        if r and r.get("status") == "confirmed":
            out.append(f["name"].lower())
    return out


def describe(doc: Dict[str, Any], now: Optional[float] = None) -> str:
    now = time.time() if now is None else now
    p = doc.get("profile") or {}
    bits = [f"{doc.get('vehicleName', 'That vehicle')}, {age_phrase(age_days(doc, now))}."]
    if p.get("description") and p["description"].lower() not in doc.get("vehicleName", "").lower():
        bits.append(p["description"].rstrip(".") + ".")
    if p.get("problem"):
        bits.append("The problem was " + p["problem"].rstrip(".") + ".")
    names = confirmed_names(doc)
    if names:
        bits.append("We confirmed " + ", ".join(names[:5]) + ".")
    else:
        bits.append("Nothing was confirmed on it.")
    notes = [j for j in doc.get("journal", []) if j.get("kind") in ("note", "remember")]
    if notes:
        bits.append("Last note: " + str(notes[-1]["text"]).rstrip(".") + ".")
    return " ".join(bits)


# ---------------------------------------------------------------- recall

def recall(text: str, maps: List[Dict[str, Any]], now: Optional[float] = None,
           exclude_id: Optional[str] = None) -> Dict[str, Any]:
    now = time.time() if now is None else now
    window, rest = time_window(text)
    want = stems(rest)
    results = []
    for doc in maps:
        if doc.get("id") == exclude_id:
            continue
        name_s, body_s = stems(profile_text(doc)), stems(body_text(doc))
        score, reasons = 0.0, []
        for w in sorted(want):
            if w in name_s:
                score += 2.0
                reasons.append(f"name or profile mentions '{w}'")
            elif w in body_s:
                score += 1.0
                reasons.append(f"notes mention '{w}'")
        days = age_days(doc, now)
        if window:
            if window[0] <= days <= window[1]:
                score += 3.0
                reasons.append(f"from {age_phrase(days)}")
            else:
                score -= 2.0
        elif not want:
            score += max(0.0, 2.0 - days / 30.0)
        if score >= 2.0:
            results.append({"mapId": doc.get("id"), "name": doc.get("vehicleName"), "score": round(score, 2),
                            "ageDays": round(days, 1), "reasons": reasons, "summary": describe(doc, now)})
    results.sort(key=lambda r: (-r["score"], r["ageDays"]))
    if not results:
        return {"matches": [], "reply": "I don't have a saved vehicle that matches that."}
    best = results[0]
    reply = "Yes, I remember. " + best["summary"]
    if len(results) > 1 and results[1]["score"] >= best["score"] - 1:
        reply += f" It could also be {results[1]['name']}."
    return {"matches": results[:3], "reply": reply}


# ---------------------------------------------------------------- similarity

def _ids(doc: Dict[str, Any]) -> set:
    return {str(i).lower() for i in doc.get("idsSeen", [])}


def _signal_keys(doc: Dict[str, Any]) -> set:
    out = set()
    for fid, r in doc.get("rows", {}).items():
        s = r.get("signal")
        if s and r.get("status") in ("confirmed", "candidate"):
            out.add((fid, str(s["canId"]).lower(), s["startByte"], s["byteLen"], s["endian"]))
    return out


def related(current: Dict[str, Any], maps: List[Dict[str, Any]], now: Optional[float] = None) -> Dict[str, Any]:
    now = time.time() if now is None else now
    mine_ids, mine_sig = _ids(current), _signal_keys(current)
    mine_problem = stems((current.get("profile") or {}).get("problem", "") + " " +
                         " ".join(str(j.get("text", "")) for j in current.get("journal", []) if j.get("kind") != "said"))
    mine_profile = stems(profile_text(current))
    found = []
    for doc in maps:
        if doc.get("id") == current.get("id"):
            continue
        reasons, score = [], 0.0
        a, b = mine_ids, _ids(doc)
        if a and b:
            j = len(a & b) / len(a | b)
            if j >= 0.3:
                score += 4.0 * j
                reasons.append(f"{len(a & b)} of the same CAN IDs")
        shared = mine_sig & _signal_keys(doc)
        if shared:
            score += 1.5 * len(shared)
            reasons.append(f"{len(shared)} signal{'s' if len(shared) != 1 else ''} in the same place")
        overlap = mine_problem & stems(body_text(doc))
        if overlap:
            score += 1.5 * min(len(overlap), 3)
            reasons.append("similar symptoms (" + ", ".join(sorted(overlap)[:3]) + ")")
        common = mine_profile & stems(profile_text(doc))
        if common:
            score += 0.7 * min(len(common), 3)
            reasons.append("same kind of vehicle (" + ", ".join(sorted(common)[:2]) + ")")
        if score >= 1.5:
            found.append({"mapId": doc.get("id"), "name": doc.get("vehicleName"), "score": round(score, 2),
                          "reasons": reasons, "summary": describe(doc, now)})
    found.sort(key=lambda r: -r["score"])
    if not found:
        return {"related": [], "reply": "Nothing we've done before looks like this yet."}
    top = found[0]
    reply = f"The closest is {top['name']}: " + ", ".join(top["reasons"][:3]) + ". " + top["summary"]
    return {"related": found[:3], "reply": reply}


# ---------------------------------------------------------------- hints

def hints_for(function_id: str, current: Dict[str, Any], maps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Head-start signals for the detectives: where earlier vehicles had this same function."""
    fids = catalog.modes_for(function_id) if catalog.get_function(function_id) else [function_id]
    mine_ids, mine_profile = _ids(current), stems(profile_text(current))
    acc: Dict[tuple, Dict[str, Any]] = {}
    for doc in maps:
        if doc.get("id") == current.get("id"):
            continue
        affinity = 0.4 * min(len(mine_profile & stems(profile_text(doc))), 3)
        theirs = _ids(doc)
        if mine_ids and theirs and len(mine_ids & theirs) / len(mine_ids | theirs) >= 0.5:
            affinity += 1.0
        for fid in fids:
            mode = FUNCTION_MODE.get(fid)
            row = doc.get("rows", {}).get(fid)
            sig = row.get("signal") if row else None
            if not mode or not sig or row.get("status") not in ("confirmed", "candidate"):
                continue
            key = (mode, str(sig["canId"]).lower(), sig["startByte"], sig["byteLen"], sig["endian"])
            weight = (2.5 if row.get("verified") else 1.5) + affinity
            cur = acc.get(key)
            if cur is None:
                acc[key] = {"mode": mode, "function": fid, "functionName": (catalog.get_function(fid) or {}).get("name", fid),
                            "key": sig["canId"], "startByte": sig["startByte"], "byteLen": sig["byteLen"],
                            "endian": sig["endian"], "scale": sig.get("scale"), "offset": sig.get("offset", 0.0),
                            "weight": weight, "source": doc.get("vehicleName", "an earlier vehicle"), "seenOn": 1}
            else:
                cur["seenOn"] += 1
                cur["weight"] = max(cur["weight"], weight) + 0.5
                cur["source"] += f" and {doc.get('vehicleName', 'another')}"
    out = list(acc.values())
    for h in out:
        h["weight"] = round(min(h["weight"], 4.5), 2)
    return sorted(out, key=lambda h: -h["weight"])
