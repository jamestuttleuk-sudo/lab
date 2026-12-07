"""
NIKO function catalog — the standard table of what a golf buggy can tell us
---------------------------------------------------------------------------
One row per function, grouped, with the keywords people actually say. A small
specialist "agent" per group knows how to investigate its rows. The phone's
Advanced Diagnostics menu and the voice router are both driven by this table.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

GROUPS: List[Dict[str, Any]] = [
    {"id": "display", "name": "Display", "agent": "Display agent",
     "blurb": "What the LCD cluster shows: battery, voltage, speed, faults."},
    {"id": "controller", "name": "Controller", "agent": "Controller agent",
     "blurb": "Motor controller messages used for diagnosing."},
    {"id": "controls", "name": "Driver controls", "agent": "Controls agent",
     "blurb": "Pedals and switches the driver operates."},
    {"id": "remap", "name": "Remap", "agent": "Remap agent",
     "blurb": "Turn found signals into rules for the NIKO display."},
]

# mode = what a diagnostic session launches; status: ready | planned
FUNCTIONS: List[Dict[str, Any]] = [
    {"id": "battery_soc", "group": "display", "name": "Battery percentage", "unit": "%", "mode": "battery",
     "status": "ready", "keywords": ["battery", "percentage", "percent", "state of charge", "soc", "fuel gauge", "gauge"]},
    {"id": "pack_voltage", "group": "display", "name": "Pack voltage", "unit": "V", "mode": "battery",
     "status": "ready", "keywords": ["voltage", "volts", "pack voltage", "battery voltage"]},
    {"id": "speed", "group": "display", "name": "Speed", "unit": "km/h", "mode": "speed",
     "status": "ready", "keywords": ["speed", "speedo", "speedometer", "mph", "kph", "km/h"]},
    {"id": "fault_codes", "group": "display", "name": "Fault codes", "unit": "", "mode": "faults",
     "status": "planned", "keywords": ["fault", "faults", "error", "error code", "fault code", "warning light"]},
    {"id": "motor_current", "group": "controller", "name": "Motor current", "unit": "A", "mode": "current",
     "status": "ready", "keywords": ["current", "amps", "amp", "motor current", "load"]},
    {"id": "controller_temp", "group": "controller", "name": "Temperature", "unit": "degC", "mode": "temperature",
     "status": "ready", "keywords": ["temperature", "temp", "hot", "overheating", "controller temperature"]},
    {"id": "motor_rpm", "group": "controller", "name": "Motor RPM", "unit": "rpm", "mode": "rpm",
     "status": "planned", "keywords": ["rpm", "revs", "motor speed"]},
    {"id": "throttle_pedal", "group": "controls", "name": "Throttle pedal", "unit": "", "mode": "throttle",
     "status": "ready", "keywords": ["throttle", "accelerator", "pedal", "go pedal"]},
    {"id": "brake_pedal", "group": "controls", "name": "Brake pedal", "unit": "", "mode": "brake",
     "status": "ready", "keywords": ["brake", "brakes", "brake pedal"]},
    {"id": "horn", "group": "controls", "name": "Horn", "unit": "", "mode": "horn",
     "status": "ready", "keywords": ["horn", "beep"]},
    {"id": "headlights", "group": "controls", "name": "Headlights", "unit": "", "mode": "lights",
     "status": "ready", "keywords": ["lights", "headlights", "lamp", "lamps"]},
    {"id": "direction", "group": "controls", "name": "Forward / reverse", "unit": "", "mode": "direction",
     "status": "planned", "keywords": ["direction", "forward", "reverse", "fnr", "gear"]},
]

_BY_ID = {f["id"]: f for f in FUNCTIONS}
PRIORITY = ["battery_soc", "pack_voltage", "speed", "throttle_pedal", "brake_pedal", "motor_current",
            "controller_temp", "horn", "headlights"]


def get_function(fid: str) -> Optional[Dict[str, Any]]:
    return _BY_ID.get(fid)


def agent_for(fid: str) -> str:
    f = _BY_ID.get(fid)
    if f is None:
        return "Engineer"
    return next((g["agent"] for g in GROUPS if g["id"] == f["group"]), "Engineer")


def menu() -> Dict[str, Any]:
    """Groups with their functions, in the order the phone should show them."""
    groups = []
    for g in GROUPS:
        fns = [{k: f[k] for k in ("id", "name", "unit", "mode", "status", "keywords")}
               for f in FUNCTIONS if f["group"] == g["id"]]
        groups.append({**g, "functions": fns})
    return {"groups": groups, "ready": sum(1 for f in FUNCTIONS if f["status"] == "ready"),
            "planned": sum(1 for f in FUNCTIONS if f["status"] == "planned")}


def route(text: str) -> Optional[Dict[str, Any]]:
    """Pick the catalog function a spoken request is about, by keyword score."""
    t = " " + re.sub(r"[^a-z0-9/ ]", " ", text.lower()) + " "
    best, best_score = None, 0
    for f in FUNCTIONS:
        score = 0
        for kw in f["keywords"]:
            if f" {kw} " in t:
                score = max(score, len(kw.split()) * 2 + len(kw) / 20)
        if score > best_score:
            best, best_score = f, score
    return best


def modes_for(function_id: str) -> List[str]:
    """Which map rows a session of this function fills in."""
    f = _BY_ID[function_id]
    if f["mode"] == "battery":
        return ["battery_soc", "pack_voltage"]
    return [function_id]
