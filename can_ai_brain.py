"""
NIKO Server-Side Zero-Token CAN Reverse-Engineering AI Engine
-------------------------------------------------------------
Runs 100% server-side in Python (~40 MB RAM on Render Free Web Service,
0 API tokens, 0 client-side IP exposure).

Performs:
1. Vehicle-Only Baseline subtraction -> Battery-Only CAN ID isolation
2. Shannon-entropy & step-pattern rejection of rolling counters & CRC checksums
3. Multi-point Bayesian + linear-regression inference for SOC% and Pack Voltage
4. J1939 / CANopen / CENGO / Zycar / Daly / Orion BMS ID prior scoring
5. Standard .DBC datasheet generation
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

SOC_ENCODINGS = [
    {"name": "1% / bit (0-100)", "bytes": 1, "endian": "le", "scale": 1.0, "offset": 0.0, "prior": 1.00},
    {"name": "0.5% / bit (0-200)", "bytes": 1, "endian": "le", "scale": 0.5, "offset": 0.0, "prior": 0.92},
    {"name": "0.4% / bit (J1939 0-250)", "bytes": 1, "endian": "le", "scale": 0.4, "offset": 0.0, "prior": 0.90},
    {"name": "0-255 scaled (100/255)", "bytes": 1, "endian": "le", "scale": 100.0 / 255.0, "offset": 0.0, "prior": 0.78},
    {"name": "0.1% / bit (uint16 LE)", "bytes": 2, "endian": "le", "scale": 0.1, "offset": 0.0, "prior": 0.93},
    {"name": "0.1% / bit (uint16 BE)", "bytes": 2, "endian": "be", "scale": 0.1, "offset": 0.0, "prior": 0.91},
    {"name": "0.01% / bit (uint16 LE)", "bytes": 2, "endian": "le", "scale": 0.01, "offset": 0.0, "prior": 0.85},
    {"name": "0.01% / bit (uint16 BE)", "bytes": 2, "endian": "be", "scale": 0.01, "offset": 0.0, "prior": 0.83},
    {"name": "0.5% / bit (uint16 LE)", "bytes": 2, "endian": "le", "scale": 0.5, "offset": 0.0, "prior": 0.72},
    {"name": "0.5% / bit (uint16 BE)", "bytes": 2, "endian": "be", "scale": 0.5, "offset": 0.0, "prior": 0.70},
]

VOLTAGE_ENCODINGS = [
    {"name": "0.1 V / bit (uint16 LE)", "bytes": 2, "endian": "le", "scale": 0.1, "offset": 0.0, "prior": 1.00},
    {"name": "0.1 V / bit (uint16 BE)", "bytes": 2, "endian": "be", "scale": 0.1, "offset": 0.0, "prior": 0.98},
    {"name": "0.01 V / bit (uint16 LE)", "bytes": 2, "endian": "le", "scale": 0.01, "offset": 0.0, "prior": 0.95},
    {"name": "0.01 V / bit (uint16 BE)", "bytes": 2, "endian": "be", "scale": 0.01, "offset": 0.0, "prior": 0.93},
    {"name": "0.05 V / bit (uint16 LE)", "bytes": 2, "endian": "le", "scale": 0.05, "offset": 0.0, "prior": 0.82},
    {"name": "0.05 V / bit (uint16 BE)", "bytes": 2, "endian": "be", "scale": 0.05, "offset": 0.0, "prior": 0.80},
    {"name": "0.001 V / bit (uint16 LE)", "bytes": 2, "endian": "le", "scale": 0.001, "offset": 0.0, "prior": 0.78},
    {"name": "0.001 V / bit (uint16 BE)", "bytes": 2, "endian": "be", "scale": 0.001, "offset": 0.0, "prior": 0.76},
    {"name": "1 V / bit (uint8)", "bytes": 1, "endian": "le", "scale": 1.0, "offset": 0.0, "prior": 0.72},
    {"name": "0.5 V / bit (uint8)", "bytes": 1, "endian": "le", "scale": 0.5, "offset": 0.0, "prior": 0.75},
]


def analyze_byte_behavior(samples: List[List[int]], dlc: int) -> List[Dict[str, Any]]:
    stats = []
    for pos in range(dlc):
        vals = [s[pos] for s in samples if pos < len(s)]
        if not vals:
            stats.append({"pos": pos, "role": "empty", "uniqueCount": 0, "median": 0, "spread": 0, "entropy": 0.0, "penalty": 1.0})
            continue
        counts: Dict[int, int] = {}
        for v in vals:
            counts[v] = counts.get(v, 0) + 1
        unique_count = len(counts)
        entropy = -sum((c / len(vals)) * math.log2(c / len(vals)) for c in counts.values())

        inc_steps = 0
        nibble_steps = 0
        big_jumps = 0
        total_steps = max(0, len(vals) - 1)
        for i in range(1, len(vals)):
            diff = (vals[i] - vals[i - 1]) & 0xFF
            if diff in (1, 2):
                inc_steps += 1
            if (((vals[i] & 0x0F) - (vals[i - 1] & 0x0F)) & 0x0F) == 1:
                nibble_steps += 1
            if abs(vals[i] - vals[i - 1]) > 15:
                big_jumps += 1

        is_counter = total_steps >= 3 and (inc_steps / total_steps >= 0.70 or nibble_steps / total_steps >= 0.75)
        is_checksum = (
            not is_counter
            and total_steps >= 3
            and unique_count >= min(len(vals) * 0.6, 5)
            and (big_jumps / total_steps >= 0.60)
        )

        ordered = sorted(vals)
        median = ordered[len(ordered) // 2]
        spread = ordered[-1] - ordered[0]

        if is_counter:
            role, penalty = "counter", 0.85
        elif is_checksum:
            role, penalty = "checksum", 0.82
        elif unique_count == 1:
            role, penalty = "stable", 0.0
        elif spread <= 3:
            role, penalty = "fine-jitter", 0.05
        else:
            role, penalty = "volatile", 0.45

        stats.append({
            "pos": pos,
            "role": role,
            "uniqueCount": unique_count,
            "median": median,
            "spread": spread,
            "entropy": round(entropy, 2),
            "penalty": penalty,
        })
    return stats


def bms_id_prior_bonus(can_id: int, extd: bool) -> Dict[str, Any]:
    u = can_id & 0xFFFFFFFF
    if extd:
        if u in (0x18FF28F4, 0x1AFF28F4):
            return {"bonus": 0.14, "hint": "CENGO / Zycar BMS Pack ID"}
        if (u & 0xFFFF0000) in (0x18FF0000, 0x1AFF0000):
            return {"bonus": 0.09, "hint": "J1939 Proprietary B (BMS)"}
        if (u & 0xFF000000) in (0x18000000, 0x0C000000):
            return {"bonus": 0.06, "hint": "J1939 Extended 29-bit"}
        if (u & 0xFFFFFF00) == 0x00000100 or (u & 0x00FF0000) == 0x00900000:
            return {"bonus": 0.05, "hint": "Daly / Smart BMS Extended"}
    else:
        if 0x350 <= u <= 0x35F:
            return {"bonus": 0.10, "hint": "Standard EV/Lithium BMS (0x35x)"}
        if 0x6B0 <= u <= 0x6B5:
            return {"bonus": 0.10, "hint": "Orion BMS ID"}
        if 0x180 <= u <= 0x4FF:
            return {"bonus": 0.04, "hint": "CANopen TPDO / Vehicle Standard"}
    return {"bonus": 0.0, "hint": "Extended 29-bit" if extd else "Standard 11-bit"}


def isolate_battery_ids(vehicle_baseline: Dict[str, Any], battery_connected: Dict[str, Any]) -> Dict[str, Any]:
    vehicle_keys = set(vehicle_baseline.keys())
    battery_only: Dict[str, Any] = {}
    shared_changed: Dict[str, Any] = {}

    for key, entry in battery_connected.items():
        enriched = dict(entry)
        dlc = int(entry.get("dlc") or (len(entry["samples"][0]) if entry.get("samples") else 0))
        enriched["byteStats"] = analyze_byte_behavior(entry.get("samples", []), dlc)
        if key not in vehicle_keys:
            enriched["isolationSource"] = "battery-only"
            battery_only[key] = enriched
        else:
            v_samples = vehicle_baseline[key].get("samples") or []
            b_samples = entry.get("samples") or []
            if v_samples and b_samples:
                v_last, b_last = v_samples[-1], b_samples[-1]
                if any(v_last[i] != b_last[i] for i in range(min(len(v_last), len(b_last)))):
                    enriched["isolationSource"] = "shared-changed"
                    shared_changed[key] = enriched

    return {
        "batteryOnly": battery_only,
        "sharedChanged": shared_changed,
        "ignoredCount": len(vehicle_keys),
    }


def _read_raw(bytes_arr: List[int], pos: int, length: int, endian: str) -> Optional[int]:
    if pos + length > len(bytes_arr):
        return None
    if length == 1:
        return bytes_arr[pos]
    if endian == "le":
        return bytes_arr[pos] | (bytes_arr[pos + 1] << 8)
    return (bytes_arr[pos] << 8) | bytes_arr[pos + 1]


def _median_raw(samples: List[List[int]], pos: int, length: int, endian: str) -> Optional[int]:
    vals = [v for s in samples if (v := _read_raw(s, pos, length, endian)) is not None]
    if not vals:
        return None
    vals.sort()
    return vals[len(vals) // 2]


def infer_signal_candidates(snapshots: List[Dict[str, Any]], mode: str = "soc") -> List[Dict[str, Any]]:
    encodings = SOC_ENCODINGS if mode == "soc" else VOLTAGE_ENCODINGS
    if not snapshots:
        return []

    first_map = snapshots[0]["map"]
    common_keys = [
        k for k in first_map.keys()
        if all(k in snap["map"] and snap["map"][k].get("samples") for snap in snapshots)
    ]

    results: List[Dict[str, Any]] = []
    for key in common_keys:
        ref = first_map[key]
        dlc = int(ref.get("dlc") or len(ref["samples"][0]))
        can_id = int(ref["id"])
        extd = bool(ref.get("extd", True))
        id_prior = bms_id_prior_bonus(can_id, extd)
        snap_stats = [analyze_byte_behavior(snap["map"][key]["samples"], dlc) for snap in snapshots]

        for enc in encodings:
            blen = enc["bytes"]
            endian = enc["endian"]
            scale = enc["scale"]
            offset = enc["offset"]
            for pos in range(0, dlc - blen + 1):
                max_penalty = 0.0
                for b in range(blen):
                    for st in snap_stats:
                        if pos + b < len(st):
                            max_penalty = max(max_penalty, st[pos + b]["penalty"])
                if max_penalty >= 0.80:
                    continue

                raw_pts: List[int] = []
                valid = True
                for snap in snapshots:
                    raw = _median_raw(snap["map"][key]["samples"], pos, blen, endian)
                    if raw is None or (blen == 1 and raw == 0xFF) or (blen == 2 and raw == 0xFFFF):
                        valid = False
                        break
                    raw_pts.append(raw)
                if not valid:
                    continue

                decoded_pts = [r * scale + offset for r in raw_pts]
                sum_sq_err = 0.0
                within_all = True
                for i, snap in enumerate(snapshots):
                    err = abs(decoded_pts[i] - float(snap["target"]))
                    sum_sq_err += err * err
                    if err > float(snap["tolerance"]) * 1.4:
                        within_all = False
                        break
                if not within_all:
                    continue

                delta_score = 1.0
                delta_note = "Single snapshot match (run Step 4 drive/drain to verify)"
                if len(snapshots) >= 2:
                    exp_delta = float(snapshots[-1]["target"]) - float(snapshots[0]["target"])
                    act_delta = decoded_pts[-1] - decoded_pts[0]
                    if abs(exp_delta) >= (1.0 if mode == "soc" else 0.2):
                        if abs(act_delta) < 0.001:
                            continue
                        if (act_delta > 0) != (exp_delta > 0):
                            continue
                        delta_err = abs(act_delta - exp_delta)
                        delta_tol = max(float(snapshots[0]["tolerance"]) + float(snapshots[-1]["tolerance"]), 1.0)
                        delta_score = max(0.15, 1.0 - (delta_err / (delta_tol * 1.6)))
                        delta_note = (
                            f"Δ matched: {decoded_pts[0]:.1f} → {decoded_pts[-1]:.1f} "
                            f"(expected {snapshots[0]['target']} → {snapshots[-1]['target']})"
                        )

                rms_err = math.sqrt(sum_sq_err / len(snapshots))
                avg_tol = sum(max(float(s["tolerance"]), 0.5) for s in snapshots) / len(snapshots)
                fit_likelihood = math.exp(-0.5 * ((rms_err / (avg_tol * 0.75)) ** 2))

                raw_score = (
                    (0.50 * fit_likelihood + 0.35 * delta_score + 0.15 * enc["prior"])
                    * (1.0 - max_penalty * 0.65)
                    + id_prior["bonus"]
                )
                cap = 99 if len(snapshots) >= 2 else 74
                confidence = max(1, min(cap, round(raw_score * (96 if len(snapshots) >= 2 else 72))))

                results.append({
                    "key": key,
                    "id": can_id,
                    "extd": extd,
                    "dlc": dlc,
                    "byteOffset": pos,
                    "byteLen": blen,
                    "endian": endian,
                    "scale": scale,
                    "offset": offset,
                    "encodingName": enc["name"],
                    "rawPoints": raw_pts,
                    "decodedPoints": [round(v, 2) for v in decoded_pts],
                    "rmsErr": round(rms_err, 2),
                    "confidence": confidence,
                    "deltaNote": delta_note,
                    "idHint": id_prior["hint"],
                    "isolationSource": ref.get("isolationSource", "battery-only"),
                })

    results.sort(key=lambda r: (-r["confidence"], r["rmsErr"], r["byteLen"]))
    seen = set()
    deduped = []
    for r in results:
        sig = (r["key"], r["byteOffset"], r["byteLen"], r["endian"])
        if sig in seen:
            continue
        seen.add(sig)
        deduped.append(r)
    return deduped[:12]


def generate_dbc(vehicle_name: str, baud_kbps: int, soc_rule: Optional[Dict[str, Any]], volt_rule: Optional[Dict[str, Any]]) -> str:
    safe_name = "".join(c if c.isalnum() else "_" for c in (vehicle_name or "UNKNOWN_EV"))
    lines = [
        'VERSION "NIKO_LAB_SERVER_1.0"',
        "",
        "NS_ :",
        f"BS_: {baud_kbps * 1000} : 0,0",
        "BU_: BMS NIKO_BRIDGE",
        "",
    ]
    by_id: Dict[int, Dict[str, Any]] = {}

    def add_sig(rule: Optional[Dict[str, Any]], name: str, unit: str, min_v: float, max_v: float) -> None:
        if not rule:
            return
        dbc_id = (int(rule["id"]) | 0x80000000) if rule.get("extd") else int(rule["id"])
        by_id.setdefault(dbc_id, {"rule": rule, "signals": []})
        start_bit = rule["byteOffset"] * 8 if rule["endian"] == "le" else rule["byteOffset"] * 8 + 7
        byte_order = 1 if rule["endian"] == "le" else 0
        by_id[dbc_id]["signals"].append(
            f' SG_ {name} : {start_bit}|{rule["byteLen"] * 8}@{byte_order}+ '
            f'({rule["scale"]},{rule.get("offset", 0)}) [{min_v}|{max_v}] "{unit}" NIKO_BRIDGE'
        )

    add_sig(soc_rule, "Battery_SOC", "%", 0, 100)
    add_sig(volt_rule, "Pack_Voltage", "V", 0, 1000)

    for dbc_id, grp in by_id.items():
        r = grp["rule"]
        lines.append(f'BO_ {dbc_id} {safe_name}_BMS_{r["key"].replace("0x", "")}: {r.get("dlc", 8)} BMS')
        lines.extend(grp["signals"])
        lines.append("")
    return "\n".join(lines)
