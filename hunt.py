"""
NIKO component hunt — find which CAN ID/byte belongs to a physical control
--------------------------------------------------------------------------
Throttle pedal, brake pedal, horn, headlights ...

The server drives a timed protocol (rest / press / release / press ...). The
phone captures the CAN bus during each step. Every byte/word is then scored on
how cleanly it separates "active" from "rest" across ALL repeats, and the best
few candidates are tested one at a time by injecting a frame (vehicle lifted)
while the user reports what happened.
"""

from __future__ import annotations

import math
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

from can_ai_brain import analyze_byte_behavior
import safety
from detective import NULL_LOGIT, _logit

LEAD_IN_MS = 2000
STEP_MS_REST = 4000
STEP_MS_ACTIVE = 5000
MAX_CANDIDATES = 5
MIN_EFFECT = 2.0
NOISE_FLOOR = 0.5

PROTOCOLS: Dict[str, Dict[str, Any]] = {
    "throttle": {
        "name": "Throttle pedal", "kind": "analog",
        "rest": "Keep your foot off the throttle.",
        "active": ["Press the throttle and hold it.", "Press it again and hold.", "Once more. Press and hold."],
        "release": ["Release the throttle.", "Release.", "And release."],
        "verb": "throttle",
    },
    "brake": {
        "name": "Brake pedal", "kind": "binary",
        "rest": "Keep your foot off the brake.",
        "active": ["Press the brake and hold it.", "Press it again and hold.", "Once more. Press and hold."],
        "release": ["Release the brake.", "Release.", "And release."],
        "verb": "brake",
    },
    "horn": {
        "name": "Horn", "kind": "binary",
        "rest": "Do not touch the horn.",
        "active": ["Press the horn and hold it.", "Press it again.", "Once more."],
        "release": ["Release the horn.", "Release.", "And release."],
        "verb": "horn",
    },
    "lights": {
        "name": "Headlights", "kind": "binary",
        "rest": "Make sure the headlights are off.",
        "active": ["Switch the headlights on.", "Switch them on again.", "On once more."],
        "release": ["Switch them off.", "Off again.", "And off."],
        "verb": "headlights",
    },
}


def protocol_steps(component: str) -> List[Dict[str, Any]]:
    p = PROTOCOLS[component]
    steps = [{"label": "rest", "say": p["rest"], "ms": STEP_MS_REST}]
    for i in range(3):
        steps.append({"label": "active", "say": p["active"][i], "ms": STEP_MS_ACTIVE})
        steps.append({"label": "rest", "say": p["release"][i], "ms": STEP_MS_REST})
    steps.pop()  # finish on the last press, no trailing release needed
    steps.append({"label": "rest", "say": p["release"][2], "ms": STEP_MS_REST})
    return steps


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------

def _read(sample: List[int], pos: int, blen: int, endian: str) -> Optional[int]:
    if pos + blen > len(sample):
        return None
    if blen == 1:
        return sample[pos]
    if endian == "le":
        return sample[pos] | (sample[pos + 1] << 8)
    return (sample[pos] << 8) | sample[pos + 1]


def analyze(captures: List[Dict[str, Any]], kind: str,
            hints: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """captures: [{"label": "rest"|"active", "map": {...}}, ...] in protocol order."""
    labels = [c["label"] for c in captures]
    rest_idx = [i for i, l in enumerate(labels) if l == "rest"]
    act_idx = [i for i, l in enumerate(labels) if l == "active"]
    if not rest_idx or not act_idx:
        return []

    keys: List[str] = []
    for c in captures:
        for k in c["map"]:
            if k not in keys:
                keys.append(k)

    found: List[Dict[str, Any]] = []
    for key in keys:
        entries = [c["map"].get(key) for c in captures]
        present = [bool(e and e.get("samples")) for e in entries]
        if not any(present):
            continue
        ref = next(e for e, p in zip(entries, present) if p)
        dlc = max(int(e.get("dlc") or len(e["samples"][0])) for e, p in zip(entries, present) if p)
        stats = [analyze_byte_behavior(e["samples"], dlc) if p else None for e, p in zip(entries, present)]
        absent_in_rest = all(not present[i] for i in rest_idx)

        for blen, endian in ((1, "le"), (2, "le"), (2, "be")):
            for pos in range(0, dlc - blen + 1):
                vals: List[Optional[int]] = []
                spreads: List[float] = []
                penalty = 0.0
                for i, e in enumerate(entries):
                    if not present[i]:
                        vals.append(None)
                        continue
                    raws = sorted(r for r in (_read(s, pos, blen, endian) for s in e["samples"]) if r is not None)
                    if not raws:
                        vals.append(None)
                        continue
                    vals.append(raws[len(raws) // 2])
                    spreads.append(float(raws[-1] - raws[0]))
                    for b in range(blen):
                        if stats[i] is not None and pos + b < len(stats[i]):
                            penalty = max(penalty, stats[i][pos + b]["penalty"])
                if penalty >= 0.80:
                    continue

                if blen == 2:
                    # a 16-bit word where one byte never changes is just the other 1-byte signal
                    redundant = False
                    for p in (pos, pos + 1):
                        seen = set()
                        for i, e in enumerate(entries):
                            if not present[i]:
                                seen.add(0)
                                continue
                            for smp in e["samples"]:
                                if p < len(smp):
                                    seen.add(smp[p])
                        if len(seen) == 1:
                            redundant = True
                    if redundant:
                        continue

                def val(i: int) -> float:
                    return 0.0 if vals[i] is None else float(vals[i])

                rest_v = [val(i) for i in rest_idx]
                act_v = [val(i) for i in act_idx]
                if sum(act_v) / len(act_v) >= sum(rest_v) / len(rest_v):
                    gap = min(act_v) - max(rest_v)
                else:
                    gap = min(rest_v) - max(act_v)
                if gap <= 0:
                    continue
                noise = max(NOISE_FLOOR, sorted(spreads)[len(spreads) // 2] if spreads else NOISE_FLOOR)
                effect = gap / noise
                if effect < MIN_EFFECT:
                    continue
                cycles = len(act_idx)
                evidence = [
                    {"detector": "contrast", "weight": 1.5,
                     "score": 0.03 + 0.94 * (1 - math.exp(-effect / 4.0)),
                     "note": f"Active and rest differ by {gap:g} against noise {noise:g}"},
                    {"detector": "repeats", "weight": 1.0,
                     "score": {1: 0.55, 2: 0.75, 3: 0.90}.get(cycles, 0.95),
                     "note": f"Separated rest from active in all {cycles} press(es)"},
                    {"detector": "noise", "weight": 1.0, "score": 0.92 - 0.8 * penalty,
                     "note": "Not a counter or checksum"},
                ]
                if absent_in_rest:
                    evidence.append({"detector": "appearance", "weight": 1.0, "score": 0.85,
                                     "note": "This ID only appears while the control is active"})
                for hint in hints or []:
                    if (str(hint.get("key", "")).lower() == key.lower() and hint.get("startByte") == pos
                            and hint.get("byteLen") == blen and hint.get("endian") == endian):
                        evidence.append({"detector": "memory", "weight": float(hint.get("weight", 2.0)) / 2.2,
                                         "score": 0.9,
                                         "note": f"Same place as on {hint.get('source', 'an earlier vehicle')}"})
                logit = sum(e["weight"] * _logit(e["score"]) for e in evidence)
                found.append({
                    "key": key, "id": int(ref["id"]), "extd": bool(ref.get("extd", True)), "dlc": dlc,
                    "byteOffset": pos, "byteLen": blen, "endian": endian,
                    "restValue": sorted(rest_v)[len(rest_v) // 2],
                    "activeValue": sorted(act_v)[len(act_v) // 2],
                    "effect": round(effect, 1), "logit": logit, "evidence": evidence,
                    "frames": {"rest": next((e["samples"][-1] for i, e in enumerate(entries) if present[i] and i in rest_idx), None),
                               "active": next((e["samples"][-1] for i, e in enumerate(entries) if present[i] and i in act_idx), None)},
                })

    # collapse overlapping hits on the same ID, keep the strongest (1-byte wins ties)
    found.sort(key=lambda h: (-round(h["logit"], 3), h["byteLen"]))
    kept: List[Dict[str, Any]] = []
    for h in found:
        span = set(range(h["byteOffset"], h["byteOffset"] + h["byteLen"]))
        clash = any(k["key"] == h["key"] and span & set(range(k["byteOffset"], k["byteOffset"] + k["byteLen"])) for k in kept)
        if not clash:
            kept.append(h)

    denom = math.exp(NULL_LOGIT) + sum(math.exp(min(h["logit"], 60.0)) for h in kept)
    out = []
    for h in kept[:MAX_CANDIDATES]:
        p = math.exp(min(h["logit"], 60.0)) / denom
        h["probability"] = round(p, 4)
        h["confidence"] = max(1, min(99, int(round(p * 100))))
        h["sig"] = f"{h['key']}:{h['byteOffset']}:{h['byteLen']}:{h['endian']}"
        h["evidence"] = [{**e, "score": round(e["score"], 3)} for e in h["evidence"]]
        out.append(h)
    return out


def test_plan(h: Dict[str, Any]) -> Dict[str, Any]:
    base = list(h["frames"]["active"] or h["frames"]["rest"] or [0] * 8)
    base = (base + [0] * 8)[: max(h["dlc"], 1)]
    raw = int(h["activeValue"]) if h["activeValue"] >= 0 else 0
    if h["byteLen"] == 1:
        base[h["byteOffset"]] = raw & 0xFF
    elif h["endian"] == "le":
        base[h["byteOffset"]], base[h["byteOffset"] + 1] = raw & 0xFF, (raw >> 8) & 0xFF
    else:
        base[h["byteOffset"]], base[h["byteOffset"] + 1] = (raw >> 8) & 0xFF, raw & 0xFF
    return {"canId": h["key"], "canIdInt": h["id"], "extended": h["extd"], "dlc": len(base),
            "data": base, "rateHz": 50, "durationMs": 4000, "rawValue": raw, "sig": h["sig"]}


# --------------------------------------------------------------------------
# session
# --------------------------------------------------------------------------

def new_hunt(vehicle_name: str, component: str, baud_kbps: int,
             hints: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    if component not in PROTOCOLS:
        raise ValueError(f"Unknown component '{component}'")
    return {
        "type": "hunt", "id": uuid.uuid4().hex[:12], "component": component,
        "vehicleName": vehicle_name.strip() or "Unknown EV", "baudKbps": baud_kbps,
        "createdAt": time.time(), "updatedAt": time.time(),
        "phase": "intro", "stepIndex": 0, "captures": [], "candidates": [],
        "tested": [], "pending": None, "result": None, "note": "", "interlock": safety.new_interlock(),
        "hints": hints or [],
    }


def _progress(s: Dict[str, Any]) -> Dict[str, Any]:
    total = len(protocol_steps(s["component"]))
    if s["phase"] == "step":
        return {"stage": s["stepIndex"] + 1, "of": total + 1, "label": "Capture"}
    if s["phase"] in ("test", "safety", "done"):
        return {"stage": total + 1, "of": total + 1, "label": "Verify"}
    return {"stage": 0, "of": total + 1, "label": "Start"}


def screen_for(s: Dict[str, Any]) -> Dict[str, Any]:
    p = PROTOCOLS[s["component"]]
    base = {"sessionId": s["id"], "phase": s["phase"], "vehicleName": s["vehicleName"],
            "component": s["component"], "note": s.get("note", ""), "progress": _progress(s)}

    if s["phase"] == "intro":
        return {**base, "kind": "instruction", "id": "intro",
                "title": f"Find the {p['verb']}",
                "body": "Vehicle on, battery connected, vehicle lifted off the ground. I will tell you when to press and release.",
                "say": f"Let's find the {p['verb']}. Vehicle on, battery connected, and lifted off the ground. Say ready when you are.",
                "button": "Ready", "actions": []}

    if s["phase"] == "step":
        step = protocol_steps(s["component"])[s["stepIndex"]]
        return {**base, "kind": "timed_capture", "id": f"step_{s['stepIndex']}",
                "title": step["say"].rstrip("."), "body": "",
                "say": step["say"], "autoStart": True,
                "capture": {"kind": "hunt", "label": step["label"], "leadInMs": LEAD_IN_MS,
                            "durationMs": step["ms"], "baudKbps": s["baudKbps"]},
                "actions": []}

    if s["phase"] == "safety":
        return safety.safety_screen(s, {**base, "progress": _progress(s)})

    if s["phase"] == "test":
        pend = s["pending"]
        h = pend["hyp"]
        n, total = pend["index"] + 1, len(s["candidates"])
        return {**base, "kind": "inject_test", "id": f"test_{pend['index']}",
                "title": f"Test {n} of {total}: did anything change?",
                "body": f"{h['key']} byte {h['byteOffset']}, {h['confidence']}% likely.",
                "say": f"Test {n} of {total}. Sending a test signal now. Did the {p['verb']} react, or did anything else change?",
                "inject": {**pend["plan"], "mode": "component"},
                "safety": "Keep clear of the wheels. The vehicle must be lifted off the ground.",
                "actions": [{"id": "match", "label": f"Yes, the {p['verb']} reacted"},
                            {"id": "partial", "label": "Something else changed"},
                            {"id": "nomatch", "label": "Nothing"},
                            {"id": "skip_test", "label": "Skip"}]}

    if s["phase"] == "done":
        found = s["result"] and s["result"]["found"]
        return {**base, "kind": "done", "id": "done",
                "title": f"{p['name']} found" if found else "Not found yet",
                "body": s.get("note", ""), "say": (s.get("note") or "Finished."),
                "result": s["result"], "actions": [{"id": "restart", "label": "Hunt again"}]}

    return {**base, "kind": "error", "id": "unknown", "title": "Something went wrong", "body": "", "actions": []}


def _enter_test(s: Dict[str, Any], index: int) -> bool:
    todo = [i for i in range(index, len(s["candidates"]))]
    if not todo:
        return False
    i = todo[0]
    h = s["candidates"][i]
    s["pending"] = {"index": i, "hyp": h, "plan": test_plan(h)}
    s["phase"] = "test" if safety.is_armed(s) else "safety"
    return True


def _finish(s: Dict[str, Any], save: Optional[Callable[[Dict[str, Any]], None]]) -> None:
    safety.revoke(s)
    p = PROTOCOLS[s["component"]]
    found = next((t for t in s["tested"] if t["result"] == "match"), None)
    related = [t for t in s["tested"] if t["result"] == "partial"]
    s["result"] = {"component": s["component"], "name": p["name"], "vehicleName": s["vehicleName"],
                   "baudKbps": s["baudKbps"],
                   "seenIds": sorted({k for c in s["captures"] for k in c["map"]})[:150],
                   "found": found["hyp"] if found else None,
                   "related": [t["hyp"] for t in related],
                   "tested": [{"sig": t["hyp"]["sig"], "result": t["result"]} for t in s["tested"]]}
    s["phase"] = "done"
    if found:
        h = found["hyp"]
        s["note"] = (f"{p['name']} is {h['key']} byte {h['byteOffset']}. "
                     f"Rest reads {h['restValue']:g}, active reads {h['activeValue']:g}.")
        if save is not None:
            save({"vehicleName": s["vehicleName"], "baudKbps": s["baudKbps"],
                  "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "component": s["component"], "signal": h})
    elif related:
        s["note"] = "No exact match, but some tests changed something else. Those IDs are saved as related."
    else:
        s["note"] = "None of the candidates reacted. Try again with the control pressed harder, or check the baud rate."


def handle_event(s: Dict[str, Any], ev: Dict[str, Any],
                 save: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    t = str(ev.get("type", ""))
    s["note"] = ""
    if t == "restart":
        fresh = new_hunt(s["vehicleName"], s["component"], s["baudKbps"], s.get("hints"))
        fresh["id"] = s["id"]
        s.clear()
        s.update(fresh)
        return screen_for(s)

    if t == "stop":
        safety.revoke(s)
        if s["phase"] == "test":
            s["phase"] = "safety"
        s["note"] = "Stopped."
        sc = screen_for(s)
        sc["stop"] = True
        return sc

    if s["phase"] == "safety":
        if t == "confirm_safe":
            if safety.confirm(s) >= 2:
                s["phase"] = "test"
        elif t == "cancel_safety":
            _finish(s, save)
        return screen_for(s)

    if s["phase"] == "test" and not safety.is_armed(s):
        s["phase"] = "safety"
        return screen_for(s)

    if s["phase"] == "intro":
        if t in ("continue", "ready"):
            s["phase"], s["stepIndex"] = "step", 0
        return screen_for(s)

    if s["phase"] == "step":
        if t == "capture" and ev.get("map") is not None:
            steps = protocol_steps(s["component"])
            s["captures"].append({"label": steps[s["stepIndex"]]["label"], "map": ev["map"]})
            s["stepIndex"] += 1
            if s["stepIndex"] >= len(steps):
                s["candidates"] = analyze(s["captures"], PROTOCOLS[s["component"]]["kind"],
                                          [h for h in s.get("hints", []) if h.get("mode") == s["component"]])
                if not s["candidates"] or not _enter_test(s, 0):
                    s["tested"] = []
                    _finish(s, save)
        return screen_for(s)

    if s["phase"] == "test":
        pend = s["pending"]
        result = str(ev.get("result") or t)
        if result in ("match", "partial", "nomatch", "skip_test"):
            if result != "skip_test":
                s["tested"].append({"hyp": pend["hyp"], "result": result, "note": ev.get("note", "")})
            if result == "match" or not _enter_test(s, pend["index"] + 1):
                _finish(s, save)
        return screen_for(s)

    return screen_for(s)
