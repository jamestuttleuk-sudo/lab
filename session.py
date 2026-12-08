"""
NIKO guided investigation session — the server runs the whole conversation
--------------------------------------------------------------------------
The phone app is a thin renderer: it shows ONE screen at a time, sends back
what happened (a capture, an answer, a test result) and gets the next screen.
All thinking, questions and decisions live here.

Flows
  battery ("soc"): baseline -> battery -> ask1 -> drive -> cap2 -> ask2 -> test
  any other quantity (speed, current, temperature): cap1 -> ask1 -> change -> cap2 -> ask2 -> test
  before the first live test: safety (two confirmations that the vehicle is off the ground)
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import safety
import coach
from can_ai_brain import generate_dbc, isolate_battery_ids
from detective import QUANTITIES, _make_ctx, build_locations, detect, detect_quantity, propose_table_fit

SESSION_TTL_S = 72 * 3600
MIN_TEST_PROBABILITY = 0.15
MAX_EXTRA_ROUNDS = 3
STAGES = 5
CAPTURE_MS = 3500
MIN_CHANGE = {"soc": 2.0, "speed": 3.0, "current": 3.0, "temperature": 3.0}

GUIDE = {
    "soc": {"ask": "What does the battery show?", "askBody": "Read it from the vehicle's own display or the charger.",
            "change": "Drive for a while",
            "changeBody": "Drive until the battery drops at least 3%. About 20 minutes is plenty."},
    "speed": {"ask": "What speed does the dash show?", "askBody": "Read the vehicle's own speedometer.",
              "change": "Change your speed",
              "changeBody": "Hold a steady speed, then change it by at least 5. Keep the vehicle lifted."},
    "current": {"ask": "What current does it show?", "askBody": "Read it from a meter or the controller display.",
                "change": "Change the load",
                "changeBody": "Press the throttle a different amount so the current changes by at least 5 amps."},
    "temperature": {"ask": "What temperature does it show?", "askBody": "Read it from the dash or a thermometer.",
                    "change": "Let it change",
                    "changeBody": "Wait or drive until the temperature moves by at least 3 degrees."},
}


class SessionStore:
    """In-memory sessions with a best-effort JSON backup on disk.

    Render's free tier wipes local files whenever the service sleeps or redeploys, so
    the phone keeps the durable copy and sends it back to resume (see server.py)."""

    def __init__(self, directory: Optional[Path] = None) -> None:
        self._mem: Dict[str, Dict[str, Any]] = {}
        self._dir = directory
        if self._dir is not None:
            try:
                self._dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                self._dir = None

    def _path(self, sid: str) -> Optional[Path]:
        return (self._dir / f"{sid}.json") if self._dir is not None else None

    def save(self, s: Dict[str, Any]) -> None:
        s["updatedAt"] = time.time()
        self._mem[s["id"]] = s
        p = self._path(s["id"])
        if p is not None:
            try:
                p.write_text(json.dumps(s), encoding="utf-8")
            except OSError:
                pass

    def get(self, sid: str) -> Optional[Dict[str, Any]]:
        s = self._mem.get(sid)
        if s is None:
            p = self._path(sid)
            if p is not None and p.exists():
                try:
                    s = json.loads(p.read_text(encoding="utf-8"))
                    self._mem[sid] = s
                except (OSError, ValueError):
                    s = None
        if s is None:
            return None
        if time.time() - float(s.get("updatedAt", 0)) > SESSION_TTL_S:
            self._mem.pop(sid, None)
            return None
        return s


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def new_session(vehicle_name: str, baud_kbps: int, quantity: str = "soc",
                hints: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    if quantity not in QUANTITIES or quantity == "voltage":
        raise ValueError(f"Unsupported quantity '{quantity}'")
    return {
        "id": uuid.uuid4().hex[:12],
        "type": "value",
        "quantity": quantity,
        "vehicleName": vehicle_name.strip() or "Unknown EV",
        "baudKbps": baud_kbps,
        "createdAt": time.time(),
        "updatedAt": time.time(),
        "phase": "baseline" if quantity == "soc" else "cap1",
        "baseline": {},
        "isolatedKeys": [],
        "batteryMap": {},
        "pendingMap": {},
        "readings": [],
        "feedback": [],
        "pending": None,
        "confirmed": {},
        "extraRounds": 0,
        "fullHint": False,
        "note": "",
        "lastDetect": None,
        "result": None,
        "interlock": safety.new_interlock(),
        "hints": hints or [],
        "recallNote": "",
    }


def _filter(cap: Dict[str, Any], keys: List[str]) -> Dict[str, Any]:
    if not keys:
        return cap
    out = {k: v for k, v in cap.items() if k in set(keys)}
    return out or cap


def _full_battery_hint(cap: Dict[str, Any]) -> bool:
    """True when some byte/word decodes to ~100% under a standard SOC encoding."""
    if not cap:
        return False
    snaps = [{"map": cap, "target": 100.0, "tolerance": 0.6}]
    ctx = _make_ctx("soc", snaps)
    return any(propose_table_fit(ctx, loc) is not None for loc in build_locations(snaps))


def _progress(stage: int, label: str) -> Dict[str, Any]:
    return {"stage": stage, "of": STAGES, "label": label}


def _recall_note(s: Dict[str, Any], cap: Dict[str, Any]) -> str:
    """Memory: say so when a signal found on an earlier vehicle shows up in this capture."""
    seen = {str(k).lower() for k in cap}
    best: Optional[Dict[str, Any]] = None
    for h in s.get("hints") or []:
        if str(h.get("key", "")).lower() in seen and (best is None or h.get("weight", 0) > best.get("weight", 0)):
            best = h
    if best is None:
        return ""
    return (f"This looks like {best.get('source', 'a vehicle we did before')}: "
            f"{best['key']} is here too, as its {str(best.get('functionName', 'signal')).lower()}.")


def _tested_sigs(s: Dict[str, Any], mode: str) -> set:
    return {f["sig"] for f in s["feedback"] if f.get("mode") == mode}


def _unit_text(unit: str) -> str:
    return unit if unit == "%" else " " + unit


# --------------------------------------------------------------------------
# screens (what the phone shows)
# --------------------------------------------------------------------------

def screen_for(s: Dict[str, Any]) -> Dict[str, Any]:
    """Screen plus the sentence the phone should speak."""
    sc = _screen_for(s)
    if "say" not in sc:
        spoken = coach.say_for(s, sc)
        if spoken:
            sc["say"] = spoken
    if "say" not in sc:
        parts = [sc.get("note") or "", sc.get("title") or "", sc.get("body") or ""]
        if sc.get("kind") == "inject_test":
            inj = sc["inject"]
            parts = [sc.get("note") or "",
                     f"Sending a test signal now. Does it show about {inj['expectedDisplay']:g}{_unit_text(inj.get('unit', ''))}?"]
        sc["say"] = " ".join(p.strip().rstrip(".") + "." for p in parts if p and p.strip())
    return sc


def _screen_for(s: Dict[str, Any]) -> Dict[str, Any]:
    phase = s["phase"]
    q = s["quantity"]
    spec = QUANTITIES[q]
    guide = GUIDE[q]
    base = {"sessionId": s["id"], "phase": phase, "vehicleName": s["vehicleName"], "quantity": q,
            "note": s.get("note", "")}

    if phase == "baseline":
        return {**base, "kind": "capture", "id": "baseline",
                "title": "Unplug the battery",
                "body": "Unplug the battery CAN plug and switch the ignition on.",
                "button": "Capture",
                "capture": {"kind": "baseline", "durationMs": CAPTURE_MS, "baudKbps": s["baudKbps"]},
                "actions": [{"id": "skip", "label": "Skip"}],
                "progress": _progress(1, "Vehicle")}

    if phase == "battery":
        return {**base, "kind": "capture", "id": "battery",
                "title": "Plug the battery back in",
                "body": "Reconnect the battery CAN plug and switch the ignition on.",
                "button": "Capture",
                "capture": {"kind": "battery", "durationMs": CAPTURE_MS, "baudKbps": s["baudKbps"]},
                "actions": [],
                "progress": _progress(2, "Battery")}

    if phase == "cap1":
        return {**base, "kind": "capture", "id": "cap1",
                "title": f"Capture the {spec['name']}",
                "body": "Ignition on, vehicle in its current state.",
                "button": "Capture",
                "capture": {"kind": "reading", "durationMs": CAPTURE_MS, "baudKbps": s["baudKbps"]},
                "actions": [], "progress": _progress(2, "Capture")}

    if phase in ("ask1", "ask2"):
        first = phase == "ask1"
        if q == "soc":
            fields = [
                {"id": "soc", "label": "Battery", "unit": "%", "min": 0, "max": 100, "required": True},
                {"id": "volt", "label": "Pack voltage (optional)", "unit": "V", "min": 0, "max": 900, "required": False},
            ]
        else:
            fields = [{"id": "value", "label": spec["name"].capitalize(), "unit": spec["unit"],
                       "min": spec["lo"], "max": spec["hi"], "required": True}]
        screen = {**base, "kind": "question", "id": phase, "fields": fields, "actions": [],
                  "progress": _progress(3 if first else 4, "Reading 1" if first else "Reading 2")}
        if first and s.get("fullHint"):
            screen.update({"title": "Is the battery at 100%?",
                           "body": "Check the vehicle's own display or the charger.",
                           "quick": {"label": "Yes, 100%", "soc": 100}})
        else:
            screen.update({"title": guide["ask"], "body": guide["askBody"]})
        if first and s.get("recallNote") and not s.get("note"):
            screen["note"] = s["recallNote"]
        return screen

    if phase == "drive":
        return {**base, "kind": "instruction", "id": "drive",
                "title": guide["change"],
                "body": guide["changeBody"] + (" Your progress is saved on your phone, so you can close the app."
                                               if q == "soc" else ""),
                "button": "Done", "actions": [], "progress": _progress(4, "Change")}

    if phase == "cap2":
        return {**base, "kind": "capture", "id": "cap2",
                "title": "Capture again",
                "body": "Ignition on, hold it steady.",
                "button": "Capture",
                "capture": {"kind": "reading", "durationMs": CAPTURE_MS, "baudKbps": s["baudKbps"]},
                "actions": [], "progress": _progress(4, "Reading 2")}

    if phase == "safety":
        return safety.safety_screen(s, {**base, "progress": _progress(5, "Safety")})

    if phase == "test":
        p = s["pending"]
        plan = p["plan"]
        unit = plan.get("unit", "")
        hyp = p["hyp"]
        return {**base, "kind": "inject_test", "id": "test_" + p["mode"],
                "title": f"Does it show {plan['expectedDisplay']:g}{_unit_text(unit)}?",
                "body": f"{hyp['confidence']}% likely: {hyp['key']} byte {hyp['byteOffset']}. "
                        "Vehicle off the ground.",
                "inject": {**plan, "mode": p["mode"], "sig": hyp["sig"]},
                "safety": "Vehicle must be off the ground. Say stop at any time.",
                "actions": [{"id": "match", "label": "Yes"},
                            {"id": "partial", "label": "Different value"},
                            {"id": "nomatch", "label": "No change"},
                            {"id": "skip_test", "label": "Skip test"}],
                "progress": _progress(5, "Verify")}

    if phase == "done":
        res = s["result"] or {}
        found = bool(res.get("signals"))
        return {**base, "kind": "done", "id": "done",
                "title": "Signal found" if found else "No match yet",
                "body": s.get("note", ""), "result": s["result"],
                "actions": [{"id": "restart", "label": "New investigation"}],
                "progress": _progress(5, "Done")}

    return {**base, "kind": "error", "id": "unknown", "title": "Something went wrong",
            "body": "Unknown session state.", "actions": [{"id": "restart", "label": "Start over"}],
            "progress": _progress(1, "")}


# --------------------------------------------------------------------------
# decisions
# --------------------------------------------------------------------------

def _detect(s: Dict[str, Any]) -> Dict[str, Any]:
    q = s["quantity"]
    if q == "soc":
        soc = [{"map": r["map"], "target": r["value"], "tolerance": r["tol"]} for r in s["readings"]]
        volt = [{"map": r["map"], "target": r["aux"], "tolerance": r["auxTol"]}
                for r in s["readings"] if r.get("aux") is not None]
        res = detect(soc, volt, s["feedback"], s.get("hints"))
        res["byMode"] = {"soc": res["socCandidates"], "voltage": res["voltageCandidates"]}
    else:
        snaps = [{"map": r["map"], "target": r["value"], "tolerance": r["tol"]} for r in s["readings"]]
        res = detect_quantity(q, snaps, s["feedback"], s.get("hints"))
        res["byMode"] = {q: res["candidates"]}
    s["lastDetect"] = {
        "top": {m: [{k: h[k] for k in ("sig", "key", "byteOffset", "probability")} for h in c[:3]]
                for m, c in res["byMode"].items()},
        "nextAction": res["nextAction"],
    }
    return res


def _pick_test(s: Dict[str, Any], res: Dict[str, Any], mode: str) -> Optional[Dict[str, Any]]:
    done = _tested_sigs(s, mode)
    for h in res["byMode"].get(mode, []):
        if h["sig"] in done or h["probability"] < MIN_TEST_PROBABILITY:
            continue
        if "testPlan" in h:
            return {"mode": mode, "plan": h["testPlan"], "hyp": h}
    return None


def _go_test(s: Dict[str, Any], pending: Dict[str, Any]) -> None:
    """Queue a live test, asking for the off-ground confirmations first if needed."""
    s["pending"] = pending
    s["phase"] = "test" if safety.is_armed(s) else "safety"


def _finish(s: Dict[str, Any], save_vehicle: Optional[Callable[[Dict[str, Any]], None]]) -> None:
    safety.revoke(s)
    signals = {m: h for m, h in s["confirmed"].items() if h}
    rules = []
    for mode, h in signals.items():
        rules.append({"mode": mode, "canId": h["key"], "canIdInt": h["id"], "extended": h["extd"],
                      "startByte": h["byteOffset"], "byteLen": h["byteLen"], "endian": h["endian"],
                      "scale": h["scale"], "offset": h["offset"], "probability": h["probability"],
                      "verified": bool(h.get("verified"))})
    soc, volt = signals.get("soc"), signals.get("voltage")
    seen = set(s["batteryMap"]) | set(s["baseline"])
    for r in s["readings"]:
        seen |= set(r["map"])
    s["result"] = {"vehicleName": s["vehicleName"], "baudKbps": s["baudKbps"], "quantity": s["quantity"],
                   "seenIds": sorted(seen)[:150],
                   "signals": signals, "soc": soc, "voltage": volt, "matrixRules": rules,
                   "dbc": generate_dbc(s["vehicleName"], s["baudKbps"], soc, volt) if s["quantity"] == "soc" else ""}
    s["phase"] = "done"
    if not signals:
        s["note"] = "Nothing lined up with your readings. The captures are saved, so try again after more changes."
    else:
        main = signals.get(s["quantity"]) or next(iter(signals.values()))
        s["note"] = "Confirmed with a live test." if main.get("verified") else "Found, not yet verified on the vehicle."
        if save_vehicle is not None:
            save_vehicle({"vehicleName": s["vehicleName"], "baudKbps": s["baudKbps"],
                          "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          "soc": soc, "voltage": volt, "signals": signals})


def _after_main(s: Dict[str, Any], res: Dict[str, Any],
                save_vehicle: Optional[Callable[[Dict[str, Any]], None]]) -> None:
    """Main signal settled: for battery, offer a voltage test if credible."""
    if s["quantity"] == "soc":
        nxt = _pick_test(s, res, "voltage") if res["byMode"].get("voltage") else None
        if nxt is not None and nxt["hyp"]["probability"] >= 0.3:
            _go_test(s, nxt)
            return
    _finish(s, save_vehicle)


def _decide(s: Dict[str, Any], save_vehicle: Optional[Callable[[Dict[str, Any]], None]]) -> None:
    res = _detect(s)
    nxt = _pick_test(s, res, s["quantity"])
    if nxt is not None:
        s["note"] = ""
        _go_test(s, nxt)
        return
    if s["extraRounds"] >= MAX_EXTRA_ROUNDS:
        _finish(s, save_vehicle)
        return
    s["extraRounds"] += 1
    s["pending"], s["phase"] = None, "drive"
    s["note"] = "Nothing lines up yet. Change it a bit more, then capture again."


# --------------------------------------------------------------------------
# events (what the phone reports)
# --------------------------------------------------------------------------

def _ack_value(s: Dict[str, Any], v: float, aux: Optional[float]) -> str:
    unit = coach._unit(s["quantity"])
    text = f"{v:g} {unit}, got it."
    if aux is not None:
        text = f"{v:g} {unit} and {aux:g} volts, got it."
    return text


def _num(v: Any, lo: float, hi: float) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if lo <= f <= hi else None


def _answer_value(s: Dict[str, Any], ev: Dict[str, Any]) -> Optional[float]:
    spec = QUANTITIES[s["quantity"]]
    raw = ev.get("value", ev.get("soc"))
    return _num(raw, spec["lo"] if s["quantity"] != "soc" else 0, spec["hi"] if s["quantity"] != "soc" else 100)


def _reading(s: Dict[str, Any], ev: Dict[str, Any], value: float, cap: Dict[str, Any]) -> Dict[str, Any]:
    spec = QUANTITIES[s["quantity"]]
    aux = None
    if s["quantity"] == "soc" and ev.get("volt") not in (None, ""):
        aux = _num(ev.get("volt"), 0.1, 900)
    return {"map": cap, "value": value, "tol": spec["tol"], "aux": aux,
            "auxTol": max(0.5, (aux or 0) * 0.01)}


def handle_event(s: Dict[str, Any], ev: Dict[str, Any],
                 save_vehicle: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    t = str(ev.get("type", ""))
    phase = s["phase"]
    q = s["quantity"]
    s["note"] = ""
    s["turn"] = s.get("turn", 0) + 1
    s["ack"] = ""

    if t == "restart":
        fresh = new_session(s["vehicleName"], s["baudKbps"], q, s.get("hints"))
        fresh["id"] = s["id"]
        s.clear()
        s.update(fresh)
        return screen_for(s)

    if t == "stop":
        safety.revoke(s)
        if phase == "test":
            s["phase"] = "safety"
        s["note"] = "Stopped."
        sc = screen_for(s)
        sc["stop"] = True
        return sc

    if phase == "baseline":
        if t == "skip":
            s["baseline"], s["phase"] = {}, "battery"
        elif t == "capture" and ev.get("kind") == "baseline" and ev.get("map"):
            s["baseline"], s["phase"] = ev["map"], "battery"
        return screen_for(s)

    if phase == "battery":
        if t == "capture" and ev.get("kind") == "battery" and ev.get("map"):
            cap = ev["map"]
            iso = isolate_battery_ids(s["baseline"], cap) if s["baseline"] else {"batteryOnly": cap, "sharedChanged": {}}
            keys = list(iso["batteryOnly"]) or list(iso["sharedChanged"]) or list(cap)
            s["isolatedKeys"] = keys
            s["batteryMap"] = _filter(cap, keys)
            s["recallNote"] = _recall_note(s, cap)
            s["fullHint"] = _full_battery_hint(s["batteryMap"])
            s["phase"] = "ask1"
        return screen_for(s)

    if phase == "cap1":
        if t == "capture" and ev.get("map"):
            s["batteryMap"] = ev["map"]
            s["recallNote"] = _recall_note(s, ev["map"])
            s["phase"] = "ask1"
        return screen_for(s)

    if phase == "ask1":
        if t == "answer":
            v = _answer_value(s, ev)
            if v is None:
                s["note"] = "That number is out of range."
                return screen_for(s)
            s["readings"].append(_reading(s, ev, v, s["batteryMap"]))
            s["ack"] = _ack_value(s, v, s["readings"][-1].get("aux"))
            s["phase"] = "drive"
        return screen_for(s)

    if phase == "drive":
        if t == "continue":
            s["phase"] = "cap2"
        return screen_for(s)

    if phase == "cap2":
        if t == "capture" and ev.get("map"):
            s["pendingMap"] = _filter(ev["map"], s["isolatedKeys"])
            s["phase"] = "ask2"
        return screen_for(s)

    if phase == "ask2":
        if t == "answer":
            v = _answer_value(s, ev)
            if v is None:
                s["note"] = "That number is out of range."
                return screen_for(s)
            last = s["readings"][-1]["value"]
            need = MIN_CHANGE.get(q, 3.0)
            if abs(v - last) < need:
                s["pendingMap"], s["phase"] = {}, "drive"
                s["note"] = f"Only {abs(v - last):g} change. It needs at least {need:g}."
                return screen_for(s)
            s["readings"].append(_reading(s, ev, v, s["pendingMap"]))
            s["ack"] = _ack_value(s, v, s["readings"][-1].get("aux"))
            s["pendingMap"] = {}
            _decide(s, save_vehicle)
        return screen_for(s)

    if phase == "safety":
        if t == "confirm_safe":
            if safety.confirm(s) >= 2:
                s["phase"] = "test"
        elif t == "cancel_safety":
            p = s["pending"]
            if p is not None:
                s["confirmed"][p["mode"]] = {**p["hyp"], "verified": False}
            _finish(s, save_vehicle)
        return screen_for(s)

    if phase == "test":
        if not safety.is_armed(s):
            s["phase"] = "safety"
            return screen_for(s)
        p = s["pending"]
        if t in ("test_result", "match", "partial", "nomatch", "skip_test"):
            result = str(ev.get("result") or t)
            hyp, mode = p["hyp"], p["mode"]
            if result == "skip_test":
                s["confirmed"][mode] = {**hyp, "verified": False}
            elif result in ("match", "partial", "nomatch"):
                s["feedback"].append({"sig": hyp["sig"], "mode": mode, "result": result})
                s["ack"] = {"match": "That matches.", "partial": "Interesting, something changed, but not that.",
                            "nomatch": "Okay, that wasn't it."}[result]
                if result == "match":
                    s["confirmed"][mode] = {**hyp, "verified": True}
            else:
                return screen_for(s)

            confirmed = s["confirmed"].get(mode)
            res = _detect(s)
            if mode == q:
                if confirmed is not None:
                    _after_main(s, res, save_vehicle)
                else:
                    nxt = _pick_test(s, res, mode)
                    if nxt is not None:
                        _go_test(s, nxt)
                    elif s["extraRounds"] >= MAX_EXTRA_ROUNDS:
                        _finish(s, save_vehicle)
                    else:
                        s["extraRounds"] += 1
                        s["pending"], s["phase"] = None, "drive"
                        s["note"] = "That one did not check out. Change it a bit more for a fresh reading."
            else:
                if confirmed is not None:
                    _finish(s, save_vehicle)
                else:
                    nxt = _pick_test(s, res, mode)
                    if nxt is not None and nxt["hyp"]["probability"] >= 0.3:
                        _go_test(s, nxt)
                    else:
                        _finish(s, save_vehicle)
        return screen_for(s)

    return screen_for(s)
