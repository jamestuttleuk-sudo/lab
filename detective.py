"""
NIKO Detective Ensemble â€” multi-analyst CAN reverse-engineering engine
----------------------------------------------------------------------
Zero tokens, zero GPU, runs inside Render's 512 MB Free tier.

Several independent "detectives" examine the same captured CAN data from
different angles, run concurrently, and their evidence is merged into one
probability per hypothesis ("this byte/word is the battery SOC / voltage").

  PROPOSERS  (suggest HOW the value is encoded)
    table_fit      standard BMS encodings (1%/bit, 0.5%/bit, 0.1V/bit ...)
    two_point      solves scale & offset straight from your readings, so it
                   also finds unusual / inverted encodings (e.g. 100 - SOC)
    bcd_literal    SOC stored as hex-looking decimal (0x82 means 82%)

  JUDGES     (add or remove belief in a location)
    reaction       did the value actually move when the battery changed?
    noise          rolling counters / checksums / jittery bytes lose belief
    id_prior       J1939 / CENGO / Zycar / Orion style BMS ID patterns
    coherence      SOC and voltage tend to live in the same BMS frame

Evidence is combined in log-odds. Probabilities are normalised against a
"none of these" hypothesis, so one weak candidate never shows as 100%.

Live-test feedback ("I sent this frame, the dash did / did not change") is
folded back in, and the best next action is recommended.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from can_ai_brain import (
    SOC_ENCODINGS,
    VOLTAGE_ENCODINGS,
    analyze_byte_behavior,
    bms_id_prior_bonus,
    generate_dbc,
    _median_raw,
)

ENGINE_NAME = "niko-detective-ensemble-v2"

NULL_LOGIT = 4.0               # bar a candidate must clear to beat "none of these"
SINGLE_READING_DAMPING = 0.6   # one reading can never confirm a hypothesis
FEEDBACK_LOGIT = {"match": 4.0, "partial": 1.0, "nomatch": -5.0}
MAX_RETURNED = 12
TEST_PLAN_COUNT = 3

PROPOSER_WEIGHT = {"table_fit": 1.2, "two_point": 1.0, "bcd_literal": 1.0}
JUDGE_WEIGHT = {"reaction": 0.8, "noise": 1.0, "id_prior": 0.5, "coherence": 0.6}

SOC_NICE_SCALES = sorted({
    s
    for base in (1.0, 0.5, 0.4, 0.25, 0.2, 0.1, 0.05, 0.01, 2.0,
                 100 / 255, 100 / 250, 100 / 1023, 100 / 4095, 100 / 65535)
    for s in (base, -base)
})
SOC_NICE_OFFSETS = [0.0, 100.0, -100.0, 50.0, -50.0, 25.0, -25.0, 40.0, -40.0]
VOLT_NICE_SCALES = [1.0, 0.5, 0.25, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001]
VOLT_NICE_OFFSETS = [0.0]


def _enc(name: str, nbytes: int, endian: str, scale: float, offset: float, prior: float) -> Dict[str, Any]:
    return {"name": name, "bytes": nbytes, "endian": endian, "scale": scale, "offset": offset, "prior": prior}


SPEED_ENCODINGS = [
    _enc("1 / bit (uint8)", 1, "le", 1.0, 0.0, 1.00),
    _enc("0.5 / bit (uint8)", 1, "le", 0.5, 0.0, 0.80),
    _enc("1 / bit (uint16 LE)", 2, "le", 1.0, 0.0, 0.85),
    _enc("1 / bit (uint16 BE)", 2, "be", 1.0, 0.0, 0.83),
    _enc("0.1 / bit (uint16 LE)", 2, "le", 0.1, 0.0, 0.95),
    _enc("0.1 / bit (uint16 BE)", 2, "be", 0.1, 0.0, 0.93),
    _enc("0.01 / bit (uint16 LE)", 2, "le", 0.01, 0.0, 0.90),
    _enc("0.01 / bit (uint16 BE)", 2, "be", 0.01, 0.0, 0.88),
    _enc("1/256 / bit (uint16 LE)", 2, "le", 1 / 256, 0.0, 0.80),
    _enc("1/256 / bit (uint16 BE)", 2, "be", 1 / 256, 0.0, 0.78),
]
CURRENT_ENCODINGS = [
    _enc("0.1 A / bit (int16 LE)", 2, "le", 0.1, 0.0, 1.00),
    _enc("0.1 A / bit (int16 BE)", 2, "be", 0.1, 0.0, 0.98),
    _enc("0.01 A / bit (int16 LE)", 2, "le", 0.01, 0.0, 0.90),
    _enc("0.01 A / bit (int16 BE)", 2, "be", 0.01, 0.0, 0.88),
    _enc("1 A / bit (int16 LE)", 2, "le", 1.0, 0.0, 0.85),
    _enc("1 A / bit (int16 BE)", 2, "be", 1.0, 0.0, 0.83),
    _enc("1 A / bit (int8)", 1, "le", 1.0, 0.0, 0.70),
]
TEMP_ENCODINGS = [
    _enc("1 degC / bit, offset -40 (uint8)", 1, "le", 1.0, -40.0, 1.00),
    _enc("1 degC / bit (uint8)", 1, "le", 1.0, 0.0, 0.90),
    _enc("0.1 degC / bit (uint16 LE)", 2, "le", 0.1, 0.0, 0.85),
    _enc("0.1 degC / bit (uint16 BE)", 2, "be", 0.1, 0.0, 0.83),
    _enc("0.01 degC / bit (uint16 LE)", 2, "le", 0.01, 0.0, 0.80),
    _enc("0.01 degC / bit (uint16 BE)", 2, "be", 0.01, 0.0, 0.78),
]

# Everything the ensemble knows how to look for. Add a row here to teach it a new quantity.
QUANTITIES: Dict[str, Dict[str, Any]] = {
    "soc": dict(name="battery percentage", unit="%", encodings=SOC_ENCODINGS, scales=SOC_NICE_SCALES,
                offsets=SOC_NICE_OFFSETS, min_delta=1.0, lo=-2.0, hi=102.0, signed=False, tol=2.0,
                test_values=(50.0, 25.0, 75.0), test_factor=0.0),
    "voltage": dict(name="pack voltage", unit="V", encodings=VOLTAGE_ENCODINGS, scales=VOLT_NICE_SCALES,
                    offsets=VOLT_NICE_OFFSETS, min_delta=0.2, lo=0.0, hi=1000.0, signed=False, tol=0.5,
                    test_values=(), test_factor=0.8),
    "speed": dict(name="vehicle speed", unit="km/h", encodings=SPEED_ENCODINGS,
                  scales=[1.0, 0.5, 0.25, 0.2, 0.1, 0.05, 0.01, 1 / 256, 0.001], offsets=[0.0],
                  min_delta=3.0, lo=0.0, hi=300.0, signed=False, tol=2.0,
                  test_values=(10.0, 20.0, 15.0), test_factor=0.0),
    "current": dict(name="motor current", unit="A", encodings=CURRENT_ENCODINGS,
                    scales=[1.0, 0.5, 0.25, 0.1, 0.05, 0.01], offsets=[0.0],
                    min_delta=3.0, lo=-1000.0, hi=1000.0, signed=True, tol=3.0,
                    test_values=(10.0, 20.0, 30.0), test_factor=0.0),
    "temperature": dict(name="temperature", unit="degC", encodings=TEMP_ENCODINGS,
                        scales=[1.0, 0.5, 0.1, 0.01], offsets=[0.0, -40.0, -50.0],
                        min_delta=3.0, lo=-50.0, hi=250.0, signed=False, tol=2.0,
                        test_values=(30.0, 50.0, 40.0), test_factor=0.0),
}


def _logit(p: float) -> float:
    p = min(max(p, 0.03), 0.97)
    return math.log(p / (1.0 - p))


def _mean(vals: List[float]) -> float:
    return sum(vals) / len(vals)


def _decode(raw: float, scale: float, offset: float) -> float:
    return raw * scale + offset


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------

@dataclass
class Loc:
    key: str
    can_id: int
    extd: bool
    dlc: int
    pos: int
    blen: int
    endian: str
    raws: List[int]
    penalty: float
    roles: List[str]
    last_frame: List[int]

    @property
    def sig(self) -> str:
        return f"{self.key}:{self.pos}:{self.blen}:{self.endian}"


@dataclass
class Proposal:
    detector: str
    score: float
    note: str
    encoding: str
    scale: float
    offset: float
    decoded: List[float]


@dataclass
class Ctx:
    mode: str
    targets: List[float]
    tols: List[float]
    encodings: List[Dict[str, Any]]
    nice_scales: List[float]
    nice_offsets: List[float]
    min_delta: float
    name: str = "value"
    unit: str = ""
    signed: bool = False
    lo: float = -2.0
    hi: float = 102.0
    test_values: Tuple[float, ...] = ()
    test_factor: float = 0.0

    def raws(self, loc: "Loc") -> List[int]:
        if not self.signed:
            return loc.raws
        full = 1 << (8 * loc.blen)
        half = full >> 1
        return [r - full if r >= half else r for r in loc.raws]

    @property
    def nsnap(self) -> int:
        return len(self.targets)

    @property
    def expected_delta(self) -> float:
        return self.targets[-1] - self.targets[0]

    @property
    def has_change(self) -> bool:
        return self.nsnap >= 2 and abs(self.expected_delta) >= self.min_delta


@dataclass
class Scored:
    loc: Loc
    proposals: List[Proposal] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    logit: float = 0.0
    chosen: Optional[Proposal] = None
    id_hint: str = ""


# --------------------------------------------------------------------------
# Location enumeration (shared by every detective)
# --------------------------------------------------------------------------

SLOW_STEADY_MODES = {"soc", "temperature"}


def build_locations(
    snapshots: List[Dict[str, Any]],
    mode: str = "",
    exclude_ids: Optional[List[str]] = None,
    exclude_bytes: Optional[List[int]] = None,
) -> List[Loc]:
    first = snapshots[0]["map"]
    skip_ids = {k.lower() for k in (exclude_ids or [])}
    skip_bytes = {int(b) for b in (exclude_bytes or [])}
    keys = [
        k for k in first
        if k.lower() not in skip_ids
        and all(k in s["map"] and s["map"][k].get("samples") for s in snapshots)
    ]
    locs: List[Loc] = []
    for key in keys:
        ref = first[key]
        dlc = int(ref.get("dlc") or len(ref["samples"][0]))
        can_id = int(ref["id"])
        extd = bool(ref.get("extd", True))
        stats = [analyze_byte_behavior(s["map"][key]["samples"], dlc) for s in snapshots]
        last_frame = list(snapshots[-1]["map"][key]["samples"][-1])
        for blen, endian in ((1, "le"), (2, "le"), (2, "be")):
            for pos in range(0, dlc - blen + 1):
                if any((pos + b) in skip_bytes for b in range(blen)):
                    continue
                raws: List[int] = []
                ok = True
                for s in snapshots:
                    r = _median_raw(s["map"][key]["samples"], pos, blen, endian)
                    if r is None or (blen == 1 and r == 0xFF) or (blen == 2 and r == 0xFFFF):
                        ok = False
                        break
                    raws.append(r)
                if not ok:
                    continue
                penalty = 0.0
                roles: List[str] = []
                max_spread = 0
                for st in stats:
                    for b in range(blen):
                        if pos + b < len(st):
                            penalty = max(penalty, st[pos + b]["penalty"])
                            roles.append(st[pos + b]["role"])
                            max_spread = max(max_spread, int(st[pos + b].get("spread", 0)))
                if penalty >= 0.80:      # rolling counter or checksum
                    continue
                # Common-sense physical rule: slow signals like Battery SoC or Temperature
                # cannot fluctuate wildly inside a single steady parked snapshot.
                if mode in SLOW_STEADY_MODES and ("volatile" in roles or max_spread > 4):
                    continue
                locs.append(Loc(key, can_id, extd, dlc, pos, blen, endian, raws,
                                penalty, roles, last_frame))
    return locs


# --------------------------------------------------------------------------
# Proposers
# --------------------------------------------------------------------------

def _delta_ok(ctx: Ctx, decoded: List[float]) -> Tuple[bool, float, str]:
    """(consistent, score, note) for the change between first and last reading."""
    if ctx.nsnap < 2:
        return True, 0.55, "Single reading â€” take a second reading after draining 3â€“5%"
    if not ctx.has_change:
        return True, 0.6, "Readings barely changed â€” little differential evidence"
    act = decoded[-1] - decoded[0]
    exp = ctx.expected_delta
    if abs(act) < 0.001 or (act > 0) != (exp > 0):
        return False, 0.0, ""
    tol = max(ctx.tols[0] + ctx.tols[-1], 1.0)
    score = max(0.15, 1.0 - abs(act - exp) / (tol * 1.6))
    note = (f"Î” matched: {decoded[0]:.1f} â†’ {decoded[-1]:.1f} "
            f"(expected {ctx.targets[0]:g} â†’ {ctx.targets[-1]:g})")
    return True, score, note


def propose_table_fit(ctx: Ctx, loc: Loc) -> Optional[Proposal]:
    best: Optional[Proposal] = None
    for enc in ctx.encodings:
        if enc["bytes"] != loc.blen:
            continue
        if loc.blen == 2 and enc["endian"] != loc.endian:
            continue
        decoded = [_decode(r, enc["scale"], enc["offset"]) for r in ctx.raws(loc)]
        errs = [abs(d - t) for d, t in zip(decoded, ctx.targets)]
        if any(e > tol * 1.4 for e, tol in zip(errs, ctx.tols)):
            continue
        ok, delta_score, note = _delta_ok(ctx, decoded)
        if not ok:
            continue
        rms = math.sqrt(sum(e * e for e in errs) / len(errs))
        avg_tol = _mean([max(t, 0.5) for t in ctx.tols])
        fit = math.exp(-0.5 * (rms / (avg_tol * 0.75)) ** 2)
        composite = 0.55 * fit + 0.35 * delta_score + 0.10 * enc["prior"]
        score = 0.20 + 0.78 * composite
        if best is None or score > best.score:
            best = Proposal("table_fit", score, note, enc["name"],
                            enc["scale"], enc["offset"], decoded)
    return best


def _regress(xs: List[float], ys: List[float]) -> Optional[Tuple[float, float]]:
    mx, my = _mean(xs), _mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    scale = sxy / sxx
    return scale, my - scale * mx


def _snap(value: float, nice: List[float], rel_tol: float) -> Optional[Tuple[float, float]]:
    best: Optional[Tuple[float, float]] = None
    for n in nice:
        if n == 0:
            continue
        err = abs(value - n) / abs(n)
        if err <= rel_tol and (best is None or err < best[1]):
            best = (n, err)
    return best


def _snap_offset(value: float, nice: List[float], abs_tol: float) -> Optional[float]:
    best: Optional[Tuple[float, float]] = None
    for n in nice:
        err = abs(value - n)
        if err <= abs_tol and (best is None or err < best[1]):
            best = (n, err)
    return best[0] if best else None


def propose_two_point(ctx: Ctx, loc: Loc) -> Optional[Proposal]:
    if not ctx.has_change:
        return None
    if loc.blen == 2 and all(r < 256 for r in ctx.raws(loc)):
        return None      # identical to the 1-byte location, avoid duplicates
    reg = _regress([float(r) for r in ctx.raws(loc)], ctx.targets)
    if reg is None:
        return None
    snapped = _snap(reg[0], ctx.nice_scales, 0.04)
    if snapped is None:
        return None
    scale, scale_err = snapped
    raw_off = _mean(ctx.targets) - scale * _mean([float(r) for r in ctx.raws(loc)])
    offset = _snap_offset(raw_off, ctx.nice_offsets, max(1.5, max(ctx.tols)))
    if offset is None:
        return None
    decoded = [_decode(r, scale, offset) for r in ctx.raws(loc)]
    if any(abs(d - t) > tol * 1.4 for d, t, tol in zip(decoded, ctx.targets, ctx.tols)):
        return None
    lo, hi = ctx.lo, ctx.hi
    if any(d < lo or d > hi for d in decoded):
        return None
    rms = math.sqrt(sum((d - t) ** 2 for d, t in zip(decoded, ctx.targets)) / len(decoded))
    avg_tol = _mean([max(t, 0.5) for t in ctx.tols])
    quality = max(0.0, 1.0 - rms / (avg_tol * 1.4))
    off_bonus = 0.10 if offset in (0.0, 100.0) else 0.05
    score = min(0.96, 0.55 + 0.20 * (1 - scale_err / 0.04) + off_bonus + 0.12 * quality)
    kind = "inverted " if scale < 0 else ""
    name = f"two-point solved: {kind}{abs(scale):.5g}/bit {offset:+g}"
    note = f"Solved from your readings: scale {scale:.5g}, offset {offset:+g}"
    return Proposal("two_point", score, note, name, scale, offset, decoded)


def propose_bcd(ctx: Ctx, loc: Loc) -> Optional[Proposal]:
    if ctx.mode != "soc" or loc.blen != 1:
        return None
    vals: List[float] = []
    for r in ctx.raws(loc):
        hi, lo = r >> 4, r & 0x0F
        if hi > 9 or lo > 9:
            return None
        vals.append(float(hi * 10 + lo))
    if any(abs(v - t) > tol for v, t, tol in zip(vals, ctx.targets, ctx.tols)):
        return None
    ok, _, note = _delta_ok(ctx, vals)
    if not ok:
        return None
    score = 0.88 if ctx.has_change else 0.60
    return Proposal("bcd_literal", score,
                    "Hex digits read as decimal (0x82 = 82%) " + note,
                    "BCD / hex-literal percent", 1.0, 0.0, vals)


PROPOSERS = {
    "table_fit": propose_table_fit,
    "two_point": propose_two_point,
    "bcd_literal": propose_bcd,
}


# --------------------------------------------------------------------------
# Judges
# --------------------------------------------------------------------------

def judge_reaction(ctx: Ctx, s: Scored) -> Optional[Tuple[float, str]]:
    if not ctx.has_change:
        return None
    raws = ctx.raws(s.loc)
    if raws[-1] == raws[0]:
        return 0.03, "Value did not move while the battery reading changed"
    if ctx.nsnap >= 3:
        order = sorted(range(ctx.nsnap), key=lambda i: ctx.targets[i])
        seq = [raws[i] for i in order]
        up = all(a <= b for a, b in zip(seq, seq[1:]))
        down = all(a >= b for a, b in zip(seq, seq[1:]))
        if (up or down) and len(set(seq)) > 1:
            return 0.85, "Moves monotonically with every reading"
        return 0.15, "Does not follow the battery readings in order"
    return 0.72, "Value moved when the battery reading moved"


def judge_noise(ctx: Ctx, s: Scored) -> Optional[Tuple[float, str]]:
    penalty = s.loc.penalty
    if penalty >= 0.45:
        return 0.92 - 0.8 * penalty, "Jumpy byte â€” low reliability"
    return 0.92 - 0.8 * penalty, "Stable between samples"


def judge_id_prior(ctx: Ctx, s: Scored) -> Optional[Tuple[float, str]]:
    info = bms_id_prior_bonus(s.loc.can_id, s.loc.extd)
    s.id_hint = info["hint"]
    if info["bonus"] <= 0:
        return None
    return min(0.9, 0.5 + info["bonus"] * 3), info["hint"]


JUDGES = {
    "reaction": judge_reaction,
    "noise": judge_noise,
    "id_prior": judge_id_prior,
}


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def _run_proposer(name: str, ctx: Ctx, locs: List[Loc]) -> Tuple[str, Dict[int, Proposal]]:
    fn = PROPOSERS[name]
    out: Dict[int, Proposal] = {}
    for i, loc in enumerate(locs):
        prop = fn(ctx, loc)
        if prop is not None:
            out[i] = prop
    return name, out


def _make_ctx(mode: str, snapshots: List[Dict[str, Any]]) -> Ctx:
    q = QUANTITIES[mode]
    return Ctx(
        mode=mode,
        targets=[float(s["target"]) for s in snapshots],
        tols=[float(s["tolerance"]) for s in snapshots],
        encodings=q["encodings"],
        nice_scales=q["scales"],
        nice_offsets=q["offsets"],
        min_delta=q["min_delta"],
        name=q["name"],
        unit=q["unit"],
        signed=q["signed"],
        lo=q["lo"],
        hi=q["hi"],
        test_values=tuple(q["test_values"]),
        test_factor=q["test_factor"],
    )


def apply_hints(ctx: Ctx, scored: List[Scored], hints: Optional[List[Dict[str, Any]]]) -> None:
    """Memory: a location where an earlier vehicle had this same signal gets a head start."""
    for h in hints or []:
        if h.get("mode") != ctx.mode:
            continue
        for s in scored:
            loc = s.loc
            if (loc.key.lower() != str(h.get("key", "")).lower() or loc.pos != h.get("startByte")
                    or loc.blen != h.get("byteLen") or loc.endian != h.get("endian")):
                continue
            bonus = float(h.get("weight", 2.0))
            note = f"Same place as on {h.get('source', 'an earlier vehicle')}"
            sc = h.get("scale")
            if sc and s.chosen is not None and s.chosen.scale and abs(s.chosen.scale - sc) / abs(sc) < 0.03:
                bonus += 1.0
                note += ", with the same scaling"
            s.evidence.append({"detector": "memory", "score": 0.9, "weight": bonus / 2.2, "note": note})
            s.logit += bonus


def score_mode(mode: str, snapshots: List[Dict[str, Any]], pool: ThreadPoolExecutor,
               hints: Optional[List[Dict[str, Any]]] = None) -> Tuple[Ctx, List[Scored]]:
    """Run every detective for one signal type (soc / voltage)."""
    ctx = _make_ctx(mode, snapshots)
    locs = build_locations(snapshots, mode=mode)
    scored = [Scored(loc=l) for l in locs]

    futures = [pool.submit(_run_proposer, n, ctx, locs) for n in PROPOSERS]
    for fut in futures:
        name, found = fut.result()
        for i, prop in found.items():
            scored[i].proposals.append(prop)

    scored = [s for s in scored if s.proposals]

    def run_judge(name: str) -> Tuple[str, Dict[int, Tuple[float, str]]]:
        res: Dict[int, Tuple[float, str]] = {}
        for i, s in enumerate(scored):
            verdict = JUDGES[name](ctx, s)
            if verdict is not None:
                res[i] = verdict
        return name, res

    for fut in [pool.submit(run_judge, n) for n in JUDGES]:
        name, verdicts = fut.result()
        for i, (score, note) in verdicts.items():
            scored[i].evidence.append(
                {"detector": name, "score": round(score, 3), "weight": JUDGE_WEIGHT[name], "note": note}
            )

    for s in scored:
        s.chosen = max(s.proposals, key=lambda p: (p.score, p.detector == "table_fit"))
        for p in s.proposals:
            s.evidence.append(
                {"detector": p.detector, "score": round(p.score, 3),
                 "weight": PROPOSER_WEIGHT[p.detector], "note": p.note}
            )
        s.logit = sum(e["weight"] * _logit(e["score"]) for e in s.evidence)
        if ctx.nsnap == 1:
            s.logit *= SINGLE_READING_DAMPING
    apply_hints(ctx, scored, hints)
    return ctx, scored


def apply_coherence(soc: List[Scored], volt: List[Scored]) -> None:
    """SOC and pack voltage usually share one BMS frame: reward that."""
    if not soc or not volt:
        return
    best_soc = max(soc, key=lambda s: s.logit)
    best_volt = max(volt, key=lambda s: s.logit)
    for group, other in ((soc, best_volt), (volt, best_soc)):
        if other.logit < NULL_LOGIT:
            continue
        for s in group:
            if s.loc.key == other.loc.key:
                note = "Shares a CAN ID with the strongest " + ("voltage" if group is soc else "SOC") + " candidate"
                s.evidence.append({"detector": "coherence", "score": 0.8,
                                   "weight": JUDGE_WEIGHT["coherence"], "note": note})
                s.logit += JUDGE_WEIGHT["coherence"] * _logit(0.8)


def apply_feedback(scored: List[Scored], mode: str, feedback: List[Dict[str, Any]]) -> None:
    for fb in feedback:
        if (fb.get("mode") or "soc") != mode:
            continue
        delta = FEEDBACK_LOGIT.get(str(fb.get("result", "")).lower())
        if delta is None:
            continue
        for s in scored:
            if s.loc.sig == fb.get("sig"):
                s.logit += delta
                s.evidence.append({
                    "detector": "live_test",
                    "score": round(1 / (1 + math.exp(-delta)), 3),
                    "weight": 1.0,
                    "note": f"Live vehicle test reported: {fb.get('result')}",
                })


def _test_value(ctx: Ctx) -> float:
    current = ctx.targets[-1]
    if ctx.test_values:
        return max(ctx.test_values, key=lambda v: abs(v - current))
    return round(current * ctx.test_factor, 1)


def build_test_plan(ctx: Ctx, s: Scored) -> Optional[Dict[str, Any]]:
    c = s.chosen
    if c is None or c.scale == 0:
        return None
    want = _test_value(ctx)
    raw = int(round((want - c.offset) / c.scale))
    bits = 8 * s.loc.blen
    lo_raw, hi_raw = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if ctx.signed else (0, (1 << bits) - 1)
    if raw < lo_raw or raw > hi_raw:
        return None
    shown = _decode(raw, c.scale, c.offset)
    wire = raw & ((1 << bits) - 1)
    frame = list(s.loc.last_frame) + [0] * (8 - len(s.loc.last_frame))
    frame = frame[: max(s.loc.dlc, 1)]
    if s.loc.blen == 1:
        frame[s.loc.pos] = wire
    elif s.loc.endian == "le":
        frame[s.loc.pos] = wire & 0xFF
        frame[s.loc.pos + 1] = (wire >> 8) & 0xFF
    else:
        frame[s.loc.pos] = (wire >> 8) & 0xFF
        frame[s.loc.pos + 1] = wire & 0xFF
    unit = ctx.unit if ctx.unit == "%" else " " + ctx.unit
    return {
        "canId": s.loc.key,
        "canIdInt": s.loc.can_id,
        "extended": s.loc.extd,
        "dlc": len(frame),
        "data": frame,
        "rateHz": 10,
        "rawValue": raw,
        "testValue": want,
        "quantity": ctx.mode,
        "unit": ctx.unit,
        "expectedDisplay": round(shown, 2),
        "steps": [
            "Unplug the battery CAN plug so the Bridge is the only sender of this ID.",
            "Lift the vehicle (wheels off the ground) and keep the area clear before sending anything.",
            "Switch the ignition ON.",
            f"Send this frame at 10 Hz. The display should show about {shown:.1f}{unit}.",
            "Report back: Match (it shows that), Partial (changed but wrong value) or No change.",
        ],
    }


def finalize(ctx: Ctx, scored: List[Scored], feedback: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    apply_feedback(scored, ctx.mode, feedback)
    if not scored:
        return []
    denom = math.exp(NULL_LOGIT) + sum(math.exp(min(s.logit, 60.0)) for s in scored)
    ranked = sorted(scored, key=lambda s: s.logit, reverse=True)
    out: List[Dict[str, Any]] = []
    for idx, s in enumerate(ranked[:MAX_RETURNED]):
        p = math.exp(min(s.logit, 60.0)) / denom
        c = s.chosen
        assert c is not None
        _, _, delta_note = _delta_ok(ctx, c.decoded)
        hyp = {
            "sig": s.loc.sig,
            "key": s.loc.key,
            "id": s.loc.can_id,
            "extd": s.loc.extd,
            "dlc": s.loc.dlc,
            "byteOffset": s.loc.pos,
            "byteLen": s.loc.blen,
            "endian": s.loc.endian,
            "scale": c.scale,
            "offset": c.offset,
            "encodingName": c.encoding,
            "rawPoints": ctx.raws(s.loc),
            "decodedPoints": [round(v, 2) for v in c.decoded],
            "rmsErr": round(math.sqrt(sum((d - t) ** 2 for d, t in zip(c.decoded, ctx.targets)) / len(c.decoded)), 2),
            "probability": round(p, 4),
            "confidence": max(1, min(99, int(round(p * 100)))),
            "logit": round(s.logit, 2),
            "idHint": s.id_hint or ("Extended 29-bit" if s.loc.extd else "Standard 11-bit"),
            "deltaNote": delta_note,
            "detectorsAgree": sum(1 for e in s.evidence if e["score"] >= 0.6),
            "evidence": s.evidence,
        }
        if idx < TEST_PLAN_COUNT:
            plan = build_test_plan(ctx, s)
            if plan:
                hyp["testPlan"] = plan
        out.append(hyp)
    return out


def next_action(ctx: Ctx, soc: List[Dict[str, Any]]) -> Dict[str, Any]:
    what = ctx.name
    if ctx.nsnap < 2:
        return {"type": "second_reading",
                "message": f"Take a second reading after the {what} changes noticeably. "
                           "That is what separates real signals from lookalikes."}
    if not soc:
        return {"type": "recapture",
                "message": f"No byte matches both readings. Check the CAN baud rate, make sure the "
                           f"{what} really changed, and widen the margin a little."}
    top = soc[0]
    second = soc[1] if len(soc) > 1 else None
    if top["probability"] >= 0.9 and (second is None or second["probability"] < 0.3):
        return {"type": "verify", "sig": top["sig"],
                "message": f"Strong lead: {top['key']} byte {top['byteOffset']} "
                           f"({top['confidence']}%). Confirm it with the live frame test."}
    if second is not None and second["probability"] >= 0.2:
        return {"type": "discriminate", "sigs": [top["sig"], second["sig"]],
                "message": f"Two close candidates ({top['key']} B{top['byteOffset']} {top['confidence']}% vs "
                           f"{second['key']} B{second['byteOffset']} {second['confidence']}%). "
                           "Run the live frame test on each, or drain another 3â€“5% and add a third reading."}
    return {"type": "verify", "sig": top["sig"],
            "message": f"Best lead: {top['key']} byte {top['byteOffset']} ({top['confidence']}%). "
                       "Run the live frame test, or add another reading to firm it up."}


def detect_quantity(quantity: str, snapshots: List[Dict[str, Any]],
                    feedback: Optional[List[Dict[str, Any]]] = None,
                    hints: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Ensemble run for any single quantity in QUANTITIES (speed, current, temperature, ...)."""
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        ctx, scored = score_mode(quantity, snapshots, pool, hints)
    cands = finalize(ctx, scored, feedback or [])
    return {"engine": ENGINE_NAME, "quantity": quantity, "candidates": cands,
            "nextAction": next_action(ctx, cands),
            "elapsedMs": round((time.perf_counter() - started) * 1000, 1)}


def detect(
    soc_snapshots: List[Dict[str, Any]],
    volt_snapshots: List[Dict[str, Any]],
    feedback: Optional[List[Dict[str, Any]]] = None,
    hints: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the whole ensemble and return ranked hypotheses for SOC and voltage."""
    started = time.perf_counter()
    feedback = feedback or []
    soc_ctx = volt_ctx = None
    soc_scored: List[Scored] = []
    volt_scored: List[Scored] = []

    with ThreadPoolExecutor(max_workers=4) as pool:
        if soc_snapshots:
            soc_ctx, soc_scored = score_mode("soc", soc_snapshots, pool)
        if volt_snapshots:
            volt_ctx, volt_scored = score_mode("voltage", volt_snapshots, pool)

    apply_coherence(soc_scored, volt_scored)
    soc_out = finalize(soc_ctx, soc_scored, feedback) if soc_ctx else []
    volt_out = finalize(volt_ctx, volt_scored, feedback) if volt_ctx else []

    action = next_action(soc_ctx, soc_out) if soc_ctx else {
        "type": "second_reading", "message": "Enter a battery percentage reading to begin."}

    dbc = generate_dbc("NIKO_VEHICLE", 250,
                       soc_out[0] if soc_out else None,
                       volt_out[0] if volt_out else None)
    return {
        "engine": ENGINE_NAME,
        "detectives": sorted(list(PROPOSERS) + list(JUDGES) + ["coherence"]),
        "socCandidates": soc_out,
        "voltageCandidates": volt_out,
        "nextAction": action,
        "dbc": dbc,
        "elapsedMs": round((time.perf_counter() - started) * 1000, 1),
    }
