"""
NIKO safety interlock — no actuation until the vehicle is confirmed off the ground
---------------------------------------------------------------------------------
Two separate confirmations, in different words, are needed before the engine
hands the phone any frame to transmit. The arm lasts a few minutes, and is
revoked on stop, restart, finishing, or timing out.

What this can and cannot do: the server decides WHEN a command may be issued.
It cannot reach into the vehicle. The phone must still refuse to transmit
without an armed session, and the Bridge firmware should stop sending when the
phone stops talking (a dead-man timeout). `heartbeatMs` in every command is
there for that.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from typing import Any, Dict, List, Optional

INTERLOCK_TTL_S = 600          # armed for 10 minutes, then ask again
SECOND_CONFIRM_WINDOW_S = 120  # second confirmation must follow within 2 minutes
MAX_PERCENT = 60.0             # highest throttle test the engine will plan
MAX_DURATION_MS = 5000
MAX_RATE_HZ = 50
HEARTBEAT_MS = 500


class SafetyError(Exception):
    pass


def _now(now: Optional[float]) -> float:
    return time.time() if now is None else now


def new_interlock() -> Dict[str, Any]:
    return {"stage": 0, "stageAt": 0.0, "until": 0.0}


def is_armed(s: Dict[str, Any], now: Optional[float] = None) -> bool:
    il = s.get("interlock") or new_interlock()
    return il.get("stage", 0) >= 2 and il.get("until", 0.0) > _now(now)


def stage(s: Dict[str, Any], now: Optional[float] = None) -> int:
    """Current confirmation stage (0, 1 or 2); a stale first confirmation resets to 0."""
    il = s.setdefault("interlock", new_interlock())
    t = _now(now)
    if il["stage"] == 1 and t - il["stageAt"] > SECOND_CONFIRM_WINDOW_S:
        il.update(stage=0, stageAt=0.0, until=0.0)
    if il["stage"] >= 2 and il["until"] <= t:
        il.update(stage=0, stageAt=0.0, until=0.0)
    return il["stage"]


def confirm(s: Dict[str, Any], now: Optional[float] = None) -> int:
    """Advance one confirmation. Returns the new stage; 2 means armed."""
    t = _now(now)
    current = stage(s, t)
    il = s["interlock"]
    if current == 0:
        il.update(stage=1, stageAt=t, until=0.0)
    elif current == 1:
        il.update(stage=2, stageAt=t, until=t + INTERLOCK_TTL_S)
    return il["stage"]


def revoke(s: Dict[str, Any]) -> None:
    s["interlock"] = new_interlock()


# --- signed arm tokens, for actuation outside a guided session (ad-hoc voice commands) ---
# This is a guard against operator mistakes, not against a hostile client.

def _secret() -> bytes:
    return (os.environ.get("NIKO_SAFETY_SECRET") or "niko-safety-" + os.environ.get("NIKO_LAB_PASSCODE", "2026")).encode()


_REVOKED: set = set()


def issue_token(stage_no: int, now: Optional[float] = None) -> str:
    t = _now(now)
    payload = {"s": stage_no, "t": t, "until": t + INTERLOCK_TTL_S if stage_no >= 2 else 0.0,
               "jti": base64.urlsafe_b64encode(os.urandom(6)).decode()}
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    sig = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{body}.{sig}"


def read_token(token: Optional[str]) -> Optional[Dict[str, Any]]:
    if not token or "." not in token:
        return None
    body, sig = token.rsplit(".", 1)
    good = hmac.new(_secret(), body.encode(), hashlib.sha256).hexdigest()[:32]
    if not hmac.compare_digest(sig, good):
        return None
    try:
        payload = json.loads(base64.urlsafe_b64decode(body.encode()))
    except ValueError:
        return None
    return None if payload.get("jti") in _REVOKED else payload


def advance_token(token: Optional[str], now: Optional[float] = None) -> Dict[str, Any]:
    """No/stale token -> first confirmation; valid first token -> armed. Returns stage, armed, token."""
    t = _now(now)
    cur = read_token(token)
    if cur and cur["s"] == 1 and t - cur["t"] <= SECOND_CONFIRM_WINDOW_S:
        return {"stage": 2, "armed": True, "token": issue_token(2, t), "expiresInS": INTERLOCK_TTL_S}
    if cur and cur["s"] >= 2 and cur["until"] > t:
        return {"stage": 2, "armed": True, "token": token, "expiresInS": int(cur["until"] - t)}
    return {"stage": 1, "armed": False, "token": issue_token(1, t), "expiresInS": SECOND_CONFIRM_WINDOW_S}


def revoke_token(token: Optional[str]) -> None:
    cur = read_token(token)
    if cur:
        _REVOKED.add(cur["jti"])


def session_from_token(token: Optional[str], now: Optional[float] = None) -> Dict[str, Any]:
    """A session-shaped dict whose interlock reflects the token, for plan_frame / plan_throttle."""
    cur = read_token(token)
    if cur and cur["s"] >= 2:
        return {"interlock": {"stage": 2, "stageAt": cur["t"], "until": cur["until"]}}
    return {"interlock": new_interlock()}


def safety_screen(s: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    st = stage(s)
    if st == 0:
        title, body = "Is the vehicle off the ground?", "All wheels lifted clear. Needed before I send anything."
        say = "Before I send anything, is the vehicle off the ground, with all wheels lifted clear?"
        label = "Yes, it's lifted"
    else:
        title, body = "Confirm again", "Wheels off the ground, nothing touching them, and everyone standing clear."
        say = "Please confirm again. Wheels off the ground, nothing touching them, and everyone clear?"
        label = "Confirm, all clear"
    return {**base, "kind": "safety_confirm", "id": f"safety_{st + 1}", "title": title, "body": body, "say": say,
            "safety": {"stage": st + 1, "of": 2},
            "actions": [{"id": "confirm_safe", "label": label},
                        {"id": "cancel_safety", "label": "Skip testing"}]}


def _check_frame(can_id: int, data: List[int], extended: bool) -> None:
    limit = 0x1FFFFFFF if extended else 0x7FF
    if not isinstance(can_id, int) or can_id < 0 or can_id > limit:
        raise SafetyError("CAN ID out of range")
    if not data or len(data) > 8 or any((not isinstance(b, int)) or b < 0 or b > 255 for b in data):
        raise SafetyError("Frame data must be 1 to 8 bytes")


def plan_frame(s: Dict[str, Any], can_id: int, data: List[int], extended: bool = True,
               rate_hz: int = 10, duration_ms: int = 3000, now: Optional[float] = None) -> Dict[str, Any]:
    """Validate and describe a frame for the phone to send. Raises SafetyError if not allowed."""
    if not is_armed(s, now):
        raise SafetyError("Vehicle-off-ground confirmation is required first")
    _check_frame(can_id, data, extended)
    rate = max(1, min(int(rate_hz), MAX_RATE_HZ))
    dur = max(200, min(int(duration_ms), MAX_DURATION_MS))
    return {"canIdInt": can_id, "canId": f"0x{can_id:08X}" if extended else f"0x{can_id:03X}",
            "extended": extended, "data": list(data), "rateHz": rate, "durationMs": dur,
            "heartbeatMs": HEARTBEAT_MS, "stopOnDisconnect": True,
            "limits": {"maxRateHz": MAX_RATE_HZ, "maxDurationMs": MAX_DURATION_MS}}


def plan_throttle(s: Dict[str, Any], signal: Dict[str, Any], percent: float,
                  now: Optional[float] = None) -> Dict[str, Any]:
    """Frame for 'throttle at N%' built from a hunted throttle signal (rest and active values)."""
    if not is_armed(s, now):
        raise SafetyError("Vehicle-off-ground confirmation is required first")
    if percent < 0 or percent > MAX_PERCENT:
        raise SafetyError(f"Throttle tests are limited to {MAX_PERCENT:g}%")
    frames = signal.get("frames") or {}
    base = list(frames.get("rest") or frames.get("active") or [])
    if not base:
        raise SafetyError("No frame template saved for this signal")
    rest, active = float(signal["restValue"]), float(signal["activeValue"])
    raw = int(round(rest + (active - rest) * percent / 100.0))
    blen, pos, endian = int(signal["byteLen"]), int(signal["byteOffset"]), signal["endian"]
    raw &= (1 << (8 * blen)) - 1
    base = (base + [0] * 8)[: max(int(signal.get("dlc", len(base))), blen + pos)]
    if blen == 1:
        base[pos] = raw
    elif endian == "le":
        base[pos], base[pos + 1] = raw & 0xFF, (raw >> 8) & 0xFF
    else:
        base[pos], base[pos + 1] = (raw >> 8) & 0xFF, raw & 0xFF
    cmd = plan_frame(s, int(signal["id"]), base, bool(signal.get("extd", True)), 20, 3000, now)
    cmd.update({"percent": percent, "rawValue": raw})
    return cmd
