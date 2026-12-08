"""
NIKO Autonomous CAN Prober & Passive Drive Watcher
--------------------------------------------------
Two strictly separated modes:
1. DRIVE MODE (passive_deltas): READ-ONLY. Never generates or plans any CAN TX.
   Watches successive live CAN snapshots while driving and highlights the exact
   (CAN ID, byte offset) pairs that changed monotonically or stepped, so the AI
   can proactively ask "Byte 2 on 0x18FF50E5 just dropped by 1 — did your gauge
   drop 1%?".
2. RAMP PROBE MODE (plan_sweep / next_probe): ONLY runs after the mechanic
   physically presses the two-step "wheels off the ground / safe location"
   confirmation buttons (verified via safety.py HMAC token). Systematically
   cycles through candidate (CAN ID, byte) slots one at a time so the mechanic
   doesn't have to craft and send manual CAN frames by hand.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import safety


def passive_deltas(before: Dict[str, Any], after: Dict[str, Any], limit: int = 8) -> Dict[str, Any]:
    """Purely passive comparison of two CAN snapshots captured during a drive."""
    changes: List[Dict[str, Any]] = []
    for key, entry in after.items():
        if key not in before:
            continue
        s1 = (before[key] or {}).get("samples") or []
        s2 = (entry or {}).get("samples") or []
        if not s1 or not s2:
            continue
        b1, b2 = s1[-1], s2[-1]
        n = min(len(b1), len(b2))
        for idx in range(n):
            v1, v2 = int(b1[idx]), int(b2[idx])
            if v1 != v2:
                changes.append({
                    "canId": key,
                    "byteOffset": idx,
                    "before": v1,
                    "after": v2,
                    "delta": v2 - v1,
                })
    # Prioritize small clean steps (1..15) typical of SoC/voltage/temp changes over noisy counters
    changes.sort(key=lambda c: (0 if 1 <= abs(c["delta"]) <= 15 else 1, abs(c["delta"]), c["canId"]))
    top = changes[:limit]
    if not top:
        summary = "No bytes moved between those two snapshots yet."
    else:
        c0 = top[0]
        direction = "went up" if c0["delta"] > 0 else "dropped"
        summary = (f"{c0['canId']} byte {c0['byteOffset']} {direction} by {abs(c0['delta'])} "
                   f"({c0['before']} to {c0['after']}).")
    return {"mode": "passive_read_only", "txAllowed": False, "changes": top, "summary": summary}


def plan_sweep(snapshot: Dict[str, Any], known_ids: Optional[List[str]] = None,
               max_probes: int = 24) -> Dict[str, Any]:
    """Builds an ordered queue of single-byte test probes for ramp-only active testing."""
    skip = {k.lower() for k in (known_ids or [])}
    queue: List[Dict[str, Any]] = []
    for key, entry in sorted(snapshot.items()):
        if key.lower() in skip:
            continue
        samples = (entry or {}).get("samples") or []
        if not samples:
            continue
        base = [int(x) for x in samples[-1][:8]]
        can_id_int = int(entry.get("id", int(key, 16)))
        extd = bool(entry.get("extd", can_id_int > 0x7FF))
        # Probe each byte with a clean non-destructive test value (e.g. +20 or 50)
        for byte_idx in range(len(base)):
            test_frame = list(base)
            orig = test_frame[byte_idx]
            test_val = 50 if abs(orig - 50) >= 15 else 100
            test_frame[byte_idx] = test_val
            queue.append({
                "canId": key,
                "canIdInt": can_id_int,
                "extended": extd,
                "byteOffset": byte_idx,
                "orig": orig,
                "testValue": test_val,
                "data": test_frame,
            })
            if len(queue) >= max_probes:
                break
        if len(queue) >= max_probes:
            break
    return {"queue": queue, "index": 0, "total": len(queue), "results": []}


def next_probe(sweep: Dict[str, Any], token: Optional[str]) -> Dict[str, Any]:
    """Returns the next safe test frame ONLY if the two-step physical safety interlock is armed."""
    armed_ctx = safety.session_from_token(token)
    if not safety.is_armed(armed_ctx):
        raise safety.SafetyError(
            "Vehicle must be in a safe location with wheels off the ground and confirmed by physical button press first"
        )
    queue = sweep.get("queue") or []
    idx = int(sweep.get("index", 0))
    if idx >= len(queue):
        return {"done": True, "sweep": sweep, "frame": None, "say": "That's the end of the byte sweep."}
    item = queue[idx]
    plan = safety.plan_frame(armed_ctx, item["canIdInt"], item["data"], item["extended"],
                             rate_hz=10.0, duration_ms=2000)
    updated = dict(sweep)
    updated["index"] = idx + 1
    say = (f"Sending {item['canId']} byte {item['byteOffset']} changed from {item['orig']} to {item['testValue']}. "
           f"Watch the dash — did anything move?")
    return {"done": False, "sweep": updated, "probe": item, "frame": plan, "say": say}
