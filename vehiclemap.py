"""
NIKO vehicle map â€” the document that records what we have decoded on one vehicle
--------------------------------------------------------------------------------
The phone owns this document (the free Render tier cannot keep files), sends it
with each request, and gets the updated copy back. Every catalog function has a
row from the start, so a half-finished map is just a map with some rows unknown.

  standard table  all catalog functions, found or not (the master sheet)
  found table     only what we decoded, regrouped by CAN ID (the working sheet)
"""

from __future__ import annotations

import copy
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import catalog
from can_ai_brain import generate_dbc
from voice import _words_to_number

STATUS_LABEL = {"unknown": "Not found", "candidate": "Candidate", "confirmed": "Confirmed", "rejected": "Rejected"}
MODE_TO_FUNCTION = {"soc": "battery_soc", "voltage": "pack_voltage", "speed": "speed",
                    "current": "motor_current", "temperature": "controller_temp"}
COMPONENT_TO_FUNCTION = {"throttle": "throttle_pedal", "brake": "brake_pedal", "horn": "horn", "lights": "headlights"}
UNITS = {f["id"]: f["unit"] for f in catalog.FUNCTIONS}


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _blank_row() -> Dict[str, Any]:
    return {"status": "unknown", "signal": None, "probability": 0.0, "verified": False,
            "notes": "", "candidates": [], "updatedAt": None}


def new_map(vehicle_name: str, baud_kbps: int) -> Dict[str, Any]:
    return {"version": 1, "id": f"map-{int(time.time() * 1000)}-{__import__('secrets').token_hex(2)}",
            "vehicleName": vehicle_name.strip() or "Unknown EV", "baudKbps": baud_kbps,
            "createdAt": _now(), "updatedAt": _now(),
            "rows": {f["id"]: _blank_row() for f in catalog.FUNCTIONS},
            "profile": {}, "journal": [], "idsSeen": [],
            "cursor": None, "log": []}


def _touch(doc: Dict[str, Any], what: str) -> None:
    doc["updatedAt"] = _now()
    doc["log"] = (doc.get("log", []) + [{"at": doc["updatedAt"], "what": what}])[-60:]


def _signal_from_hyp(h: Dict[str, Any], unit: str) -> Dict[str, Any]:
    frames = h.get("frames") or {}
    return {"canId": h["key"], "canIdInt": h["id"], "extended": h["extd"], "startByte": h["byteOffset"],
            "byteLen": h["byteLen"], "endian": h["endian"], "scale": h.get("scale"), "offset": h.get("offset", 0.0),
            "unit": unit, "rest": h.get("restValue"), "active": h.get("activeValue"), "sig": h.get("sig"),
            "dlc": h.get("dlc", 8), "frameRest": frames.get("rest"), "frameActive": frames.get("active")}


def _ensure_rows(doc: Dict[str, Any]) -> None:
    doc.setdefault("profile", {})
    doc.setdefault("journal", [])
    doc.setdefault("idsSeen", [])
    for f in catalog.FUNCTIONS:
        doc["rows"].setdefault(f["id"], _blank_row())


def journal_add(doc: Dict[str, Any], kind: str, text: str) -> None:
    """A line in the vehicle's memory: what we did, found, noted or were told to remember."""
    doc.setdefault("journal", []).append({"at": _now(), "kind": kind, "text": text[:200]})
    doc["journal"] = doc["journal"][-300:]


def apply_result(doc: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Fold a finished session (value or component hunt) into the map."""
    doc = copy.deepcopy(doc)
    _ensure_rows(doc)
    changed: List[str] = []
    if result.get("signals") is not None:                       # value session
        for mode, h in result["signals"].items():
            fid = MODE_TO_FUNCTION.get(mode)
            if not fid or not h:
                continue
            verified = bool(h.get("verified"))
            doc["rows"][fid] = {"status": "confirmed" if verified else "candidate",
                                "signal": _signal_from_hyp(h, UNITS.get(fid, "")),
                                "probability": h.get("probability", 0.0), "verified": verified,
                                "notes": doc["rows"][fid].get("notes", ""), "candidates": [], "updatedAt": _now()}
            changed.append(fid)
    elif "component" in result:                                 # component hunt
        fid = COMPONENT_TO_FUNCTION.get(result["component"])
        if fid:
            found = result.get("found")
            related = result.get("related") or []
            if found:
                doc["rows"][fid] = {"status": "confirmed", "signal": _signal_from_hyp(found, ""),
                                    "probability": found.get("probability", 0.0), "verified": True,
                                    "notes": doc["rows"][fid].get("notes", ""), "candidates": [], "updatedAt": _now()}
            elif related:
                doc["rows"][fid] = {"status": "candidate", "signal": _signal_from_hyp(related[0], ""),
                                    "probability": related[0].get("probability", 0.0), "verified": False,
                                    "notes": "Changed something else when tested, not confirmed.",
                                    "candidates": [], "updatedAt": _now()}
            changed.append(fid)
    if changed:
        _touch(doc, "Session result: " + ", ".join(changed))
    for fid in changed:
        r = doc["rows"][fid]
        name = (catalog.get_function(fid) or {}).get("name", fid)
        sig = r["signal"]
        if sig:
            journal_add(doc, "event", f"{name}: {sig['canId']} byte {sig['startByte']}, "
                                      + ("confirmed by a live test" if r["verified"] else "not yet verified"))
        else:
            journal_add(doc, "event", f"{name}: nothing found this time")
    ids = result.get("seenIds")
    if ids:
        doc["idsSeen"] = sorted(set(doc.get("idsSeen", [])) | {str(i) for i in ids})[:200]
    return doc


def carry_over(doc: Dict[str, Any], source: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Start this vehicle from what another one taught us. Rows arrive as unverified candidates."""
    doc = copy.deepcopy(doc)
    _ensure_rows(doc)
    names: List[str] = []
    for f in catalog.FUNCTIONS:
        sr = source.get("rows", {}).get(f["id"])
        cr = doc["rows"].get(f["id"])
        if sr and sr.get("signal") and sr.get("status") in ("confirmed", "candidate") and cr and cr["status"] == "unknown":
            doc["rows"][f["id"]] = {
                "status": "candidate", "signal": copy.deepcopy(sr["signal"]),
                "probability": min(0.6, sr.get("probability") or 0.5), "verified": False,
                "notes": f"Carried over from {source.get('vehicleName')}; check it on this vehicle.",
                "candidates": [], "updatedAt": _now()}
            names.append(f["name"].lower())
    if names:
        _touch(doc, "Carried over from " + str(source.get("vehicleName")))
        journal_add(doc, "event", f"Carried over {', '.join(names)} from {source.get('vehicleName')}")
    return doc, names


def set_cursor(doc: Dict[str, Any], function_id: Optional[str], state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Remember where we stopped (the session state lets us resume mid-investigation)."""
    doc = copy.deepcopy(doc)
    doc["cursor"] = None if function_id is None else {"functionId": function_id, "state": state, "at": _now()}
    _touch(doc, "Left off at " + (function_id or "nothing"))
    return doc


def next_function(doc: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Resume pointer: an unfinished cursor first, otherwise the next unknown ready function."""
    cur = doc.get("cursor")
    if cur and catalog.get_function(cur["functionId"]):
        return catalog.get_function(cur["functionId"])
    done = {fid for fid, r in doc["rows"].items() if r["status"] in ("confirmed", "candidate")}
    for fid in catalog.PRIORITY:
        f = catalog.get_function(fid)
        if f and f["status"] == "ready" and fid not in done:
            return f
    return None


def progress(doc: Dict[str, Any]) -> Dict[str, int]:
    ready = [f["id"] for f in catalog.FUNCTIONS if f["status"] == "ready"]
    rows = doc["rows"]
    return {"ready": len(ready),
            "confirmed": sum(1 for f in ready if rows.get(f, {}).get("status") == "confirmed"),
            "candidates": sum(1 for f in ready if rows.get(f, {}).get("status") == "candidate"),
            "planned": sum(1 for f in catalog.FUNCTIONS if f["status"] == "planned")}


# --------------------------------------------------------------------------
# tables
# --------------------------------------------------------------------------

def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def standard_table(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Master sheet: every catalog function, in catalog order, found or not."""
    group_name = {g["id"]: g["name"] for g in catalog.GROUPS}
    rows = []
    for f in catalog.FUNCTIONS:
        r = doc["rows"].get(f["id"]) or _blank_row()
        sig = r["signal"] or {}
        status = STATUS_LABEL[r["status"]] if f["status"] == "ready" or r["status"] != "unknown" else "Planned"
        rows.append({"functionId": f["id"], "mode": f["mode"], "ready": f["status"] == "ready",
                     "group": group_name[f["group"]], "function": f["name"], "status": status,
                     "canId": sig.get("canId", ""), "startByte": _fmt(sig.get("startByte")),
                     "length": _fmt(sig.get("byteLen")),
                     "byteOrder": {"le": "Little", "be": "Big"}.get(sig.get("endian"), ""),
                     "scale": _fmt(sig.get("scale")), "offset": _fmt(sig.get("offset")) if sig else "",
                     "unit": sig.get("unit") or f["unit"],
                     "restActive": (f"{_fmt(sig.get('rest'))} / {_fmt(sig.get('active'))}"
                                    if sig.get("rest") is not None else ""),
                     "confidence": f"{round(r['probability'] * 100)}%" if r["signal"] else "",
                     "verified": "Yes" if r["verified"] else ("No" if r["signal"] else ""),
                     "notes": r.get("notes", "")})
    return rows


def found_table(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Working sheet: only decoded signals, regrouped under their CAN ID."""
    by_id: Dict[str, List[Tuple[str, Dict[str, Any], Dict[str, Any]]]] = {}
    for f in catalog.FUNCTIONS:
        r = doc["rows"].get(f["id"])
        if r and r["signal"]:
            by_id.setdefault(r["signal"]["canId"], []).append((f["name"], r["signal"], r))
    out = []
    for can_id in sorted(by_id):
        for name, sig, r in sorted(by_id[can_id], key=lambda t: t[1]["startByte"]):
            span = (f"B{sig['startByte']}" if sig["byteLen"] == 1
                    else f"B{sig['startByte']}-B{sig['startByte'] + sig['byteLen'] - 1}")
            out.append({"canId": can_id, "bytes": span, "signal": name,
                        "decode": (f"x {_fmt(sig['scale'])} {sig['offset']:+g} {sig['unit']}".strip()
                                   if sig.get("scale") is not None
                                   else f"rest {_fmt(sig.get('rest'))}, active {_fmt(sig.get('active'))}"),
                        "byteOrder": {"le": "Little", "be": "Big"}.get(sig["endian"], ""),
                        "status": STATUS_LABEL[r["status"]], "verified": "Yes" if r["verified"] else "No"})
    return out


def dbc_text(doc: Dict[str, Any]) -> str:
    """DBC for the battery signals (the ones the DBC writer understands)."""
    def rule(fid: str) -> Optional[Dict[str, Any]]:
        sig = doc["rows"].get(fid, {}).get("signal")
        if not sig or sig.get("scale") is None:
            return None
        return {"key": sig["canId"], "id": sig["canIdInt"], "extd": sig["extended"], "dlc": 8,
                "byteOffset": sig["startByte"], "byteLen": sig["byteLen"], "endian": sig["endian"],
                "scale": sig["scale"], "offset": sig["offset"]}
    return generate_dbc(doc["vehicleName"], doc["baudKbps"], rule("battery_soc"), rule("pack_voltage"))


def bridge_rules(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Rules for the NIKO display from every battery row that has a decode."""
    out = []
    for fid, mode in (("battery_soc", "soc"), ("pack_voltage", "voltage")):
        r = doc["rows"].get(fid)
        sig = r["signal"] if r else None
        if sig and sig.get("scale") is not None:
            out.append({"mode": mode, "canId": sig["canId"], "canIdInt": sig["canIdInt"],
                        "extended": sig["extended"], "startByte": sig["startByte"], "byteLen": sig["byteLen"],
                        "endian": sig["endian"], "scale": sig["scale"], "offset": sig["offset"],
                        "verified": r["verified"]})
    return out


# --------------------------------------------------------------------------
# voice editing
# --------------------------------------------------------------------------

_SPOKEN_HEX = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
               "seven": "7", "eight": "8", "nine": "9"}
_STOP_WORDS = {"byte", "scale", "offset", "endian", "big", "little", "bytes", "length", "two", "wide"}


def parse_hex_id(text: str) -> Optional[int]:
    t = text.lower()
    m = re.search(r"0x([0-9a-f]+)", t)
    if m:
        return int(m.group(1), 16)
    toks = re.findall(r"[a-z0-9]+", t)
    start = next((i for i, w in enumerate(toks) if w in ("id", "to") and i + 1 < len(toks)), None)
    if start is None:
        return None
    chars: List[str] = []
    for w in toks[start + 1:]:
        if w in ("byte", "scale", "offset", "big", "little", "endian"):
            break
        if w in _SPOKEN_HEX:
            chars.append(_SPOKEN_HEX[w])
        elif re.fullmatch(r"[0-9a-f]{1,8}", w):
            chars.append(w)
        elif w in ("the", "id", "can"):
            continue
        else:
            return None if not chars else int("".join(chars), 16)
    return int("".join(chars), 16) if chars else None


def _number_after(text: str, keyword: str) -> Optional[float]:
    toks = re.findall(r"[a-z0-9.\-]+", text.lower())
    if keyword not in toks:
        return None
    seg: List[str] = []
    for w in toks[toks.index(keyword) + 1:]:
        if w in ("byte", "scale", "offset", "big", "little", "endian", "id", "length"):
            break
        seg.append(w)
    for w in seg:
        try:
            return float(w)
        except ValueError:
            pass
    return _words_to_number([w for w in seg if w.isalpha()])


def summary_text(doc: Dict[str, Any]) -> str:
    p = progress(doc)
    nxt = next_function(doc)
    parts = [f"{p['confirmed']} of {p['ready']} functions confirmed"]
    if p["candidates"]:
        parts.append(f"{p['candidates']} candidate{'s' if p['candidates'] != 1 else ''} waiting to be checked")
    if nxt:
        parts.append(f"next up is {nxt['name'].lower()}")
    return ", ".join(parts) + "."


def edit_by_voice(doc: Dict[str, Any], text: str) -> Tuple[Dict[str, Any], str, Dict[str, Any]]:
    """Returns (updated map, spoken reply, intent). Intent type 'next' asks the phone to continue."""
    t = " ".join(text.lower().split())
    doc = copy.deepcopy(doc)
    _ensure_rows(doc)
    fn = catalog.route(t)

    if re.search(r"\b(what do we have|read (me )?the (table|map)|summary|summarise|summarize|how far)\b", t):
        return doc, summary_text(doc), {"type": "summary"}

    if re.search(r"\b(continue|carry on|where we left off|pick up|next one|what'?s next)\b", t):
        nxt = next_function(doc)
        if nxt is None:
            return doc, "Everything ready is already mapped.", {"type": "none"}
        return doc, f"Carrying on with {nxt['name'].lower()}.", {"type": "next", "functionId": nxt["id"],
                                                                 "mode": nxt["mode"]}

    m = re.search(r"\brename (?:the )?(?:vehicle|map) (?:to|as) (.+)$", t)
    if m:
        doc["vehicleName"] = m.group(1).strip().title()
        _touch(doc, "Renamed")
        return doc, f"Renamed to {doc['vehicleName']}.", {"type": "rename"}

    m = re.search(r"\badd (?:a )?note (?:to [a-z ]+? )?(?:saying |that )?(.+)$", t)
    if m and fn:
        note = m.group(1).strip()
        doc["rows"][fn["id"]]["notes"] = (doc["rows"][fn["id"]]["notes"] + " " + note).strip()
        _touch(doc, f"Note on {fn['id']}")
        return doc, f"Noted on {fn['name'].lower()}.", {"type": "note", "functionId": fn["id"]}

    if fn and re.search(r"\b(clear|forget|reset|remove|delete)\b", t):
        doc["rows"][fn["id"]] = _blank_row()
        _touch(doc, f"Cleared {fn['id']}")
        return doc, f"Cleared {fn['name'].lower()}.", {"type": "clear", "functionId": fn["id"]}

    m = re.search(r"\bmark\b.*\b(confirmed|correct|verified|wrong|rejected|incorrect|unknown)\b", t)
    if fn and m:
        word = m.group(1)
        row = doc["rows"][fn["id"]]
        if word in ("confirmed", "correct", "verified"):
            if not row["signal"]:
                return doc, f"There is nothing saved for {fn['name'].lower()} yet.", {"type": "refused"}
            row["status"], row["verified"] = "confirmed", True
        elif word in ("wrong", "rejected", "incorrect"):
            row["status"], row["verified"] = "rejected", False
        else:
            row.update(_blank_row())
        row["updatedAt"] = _now()
        _touch(doc, f"Marked {fn['id']} {word}")
        return doc, f"Marked {fn['name'].lower()} as {STATUS_LABEL[row['status']].lower()}.", {"type": "mark"}

    if fn and re.search(r"\bset\b", t):
        length = 2 if re.search(r"\b(two bytes|2 bytes|16 bit|sixteen bit|word)\b", t) else 1
        t = re.sub(r"\b(?:two|2|one|1) bytes?\b|\b(?:16|sixteen) bit\b|\bword\b", " ", t)
        can_id = parse_hex_id(t)
        byte = _number_after(t, "byte")
        if can_id is None or byte is None:
            return doc, "I need the CAN ID and the byte number to set that.", {"type": "unknown"}
        scale = _number_after(t, "scale")
        offset = _number_after(t, "offset")
        endian = "be" if re.search(r"\bbig\b", t) else "le"
        extended = can_id > 0x7FF
        key = f"0x{can_id:08X}" if extended else f"0x{can_id:03X}"
        doc["rows"][fn["id"]] = {
            "status": "candidate", "verified": False, "probability": 0.0, "candidates": [],
            "notes": "Entered by voice.", "updatedAt": _now(),
            "signal": {"canId": key, "canIdInt": can_id, "extended": extended, "startByte": int(byte),
                       "byteLen": length, "endian": endian, "scale": scale if scale is not None else 1.0,
                       "offset": offset if offset is not None else 0.0, "unit": UNITS.get(fn["id"], ""),
                       "rest": None, "active": None, "sig": f"{key}:{int(byte)}:{length}:{endian}"}}
        _touch(doc, f"Set {fn['id']} by voice")
        return doc, f"Set {fn['name'].lower()} to {key} byte {int(byte)}.", {"type": "set", "functionId": fn["id"]}

    m = re.search(r"\b(?:the )?(?:problem|fault|issue|symptom) (?:is|was) (.+)$", t)
    if m:
        doc["profile"]["problem"] = m.group(1).strip()
        journal_add(doc, "note", "Problem: " + m.group(1).strip())
        _touch(doc, "Problem noted")
        return doc, "Noted the problem.", {"type": "profile"}

    for key, pat in (("controller", r"\bthe controller is (?:an? )?(.+)$"), ("battery", r"\bthe battery is (?:an? )?(.+)$")):
        m = re.search(pat, t)
        if m:
            doc["profile"][key] = m.group(1).strip().title()
            _touch(doc, f"{key} noted")
            return doc, f"Noted the {key}.", {"type": "profile"}

    m = re.search(r"\btag (?:it|this|that)(?: as)? (.+)$", t)
    if m:
        doc["profile"].setdefault("tags", []).append(m.group(1).strip())
        _touch(doc, "Tagged")
        return doc, "Tagged.", {"type": "profile"}

    m = re.search(r"\bremember (?:that )?(.+)$", t)
    if m:
        journal_add(doc, "remember", m.group(1).strip())
        _touch(doc, "Remembered")
        return doc, "I'll remember that.", {"type": "remember"}

    m = re.search(r"\b(?:this is|it is|it'?s) (?:an? |the )?(.+)$", t)
    if m and len(m.group(1).split()) <= 8:
        desc = m.group(1).strip().title()
        doc["profile"]["description"] = desc
        if doc.get("vehicleName", "").strip().lower() in ("my vehicle", "unknown ev", "unknown ev #1", "new vehicle"):
            doc["vehicleName"] = desc
        _touch(doc, "Described")
        return doc, f"Got it, {desc}.", {"type": "profile"}

    return doc, "Sorry, I didn't catch what to change.", {"type": "unknown"}


def match_map_name(text: str, names: List[str]) -> Optional[int]:
    """Index of the saved map the user named ('open the Garia map'), or None."""
    t = re.sub(r"[^a-z0-9 ]", " ", text.lower())
    best, best_score = None, 0
    for i, name in enumerate(names):
        words = [w for w in re.sub(r"[^a-z0-9 ]", " ", name.lower()).split() if len(w) > 1]
        score = sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", t))
        if score > best_score:
            best, best_score = i, score
    return best
