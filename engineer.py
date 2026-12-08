"""
NIKO engineer — the voice commands that go beyond answering questions
---------------------------------------------------------------------
"Send this frame for me", "show me the live feed", "throttle at 50 percent",
"why do you think that", "export it". Deterministic, zero tokens. Anything that
moves hardware is turned into a command only if the safety interlock allows it
(see safety.py and the /api/actuate endpoints).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from vehiclemap import parse_hex_id
from voice import extract_number

_SPOKEN = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
           "seven": "7", "eight": "8", "nine": "9"}


def _hex_tokens(text: str) -> List[int]:
    """Data bytes from speech or text: '01 1A C8', '0x01 0x1a', or 'zero one one a c eight'."""
    toks = re.findall(r"[a-z0-9]+", text.lower())
    out: List[int] = []
    pending: List[str] = []
    for w in toks:
        if re.fullmatch(r"0x[0-9a-f]{1,2}", w):
            out.append(int(w, 16))
        elif re.fullmatch(r"[0-9a-f]{2}", w):
            out.append(int(w, 16))
        elif w in _SPOKEN or re.fullmatch(r"[a-f]", w) or re.fullmatch(r"[0-9]", w):
            pending.append(_SPOKEN.get(w, w))
            if len(pending) == 2:
                out.append(int("".join(pending), 16))
                pending = []
        else:
            break
    return out


def parse(text: str) -> Optional[Dict[str, Any]]:
    t = " ".join(text.lower().split())

    if re.search(r"\b(do the same|same sort of|same kind of|same thing|carry (?:it |that )?over|reuse|copy (?:it|that|the))\b", t):
        return {"type": "carry_over", "text": text}
    if re.search(r"\b(do you remember|remember when|last time|what did we do|have we (?:seen|done)|did we (?:ever )?(?:do|see|have)|"
                 r"is this like|seen this before|something like (?:this|that)|similar to)\b", t):
        return {"type": "recall", "text": text,
                "related": bool(re.search(r"\b(is this like|seen this before|something like (?:this|that)|similar to (?:this|that))\b", t))}

    if re.search(r"\b(export|print|pdf|excel|spreadsheet|xlsx)\b", t):
        fmt = "xlsx" if re.search(r"\b(excel|spreadsheet|xlsx)\b", t) else "pdf"
        return {"type": "export", "format": fmt}

    if re.search(r"\b(live (can )?(feed|data|bus|ids?)|sniffer|bus feed|can feed|raw can)\b", t):
        return {"type": "open_page", "page": "live_can"}
    if re.search(r"\b(show|open|bring up|pull up)\b.*\b(map|table|sheet)\b", t):
        return {"type": "open_page", "page": "map"}

    if re.search(r"\b(explain|why do you think|how sure|what makes you think|how confident|why that one)\b", t):
        return {"type": "explain"}

    m = re.search(r"\bthrottle\b.*?\b(?:at|to|for)\b\s+(.+?)\s*(?:percent|%|$)", t)
    if m and re.search(r"\b(set|run|do|apply|give|send|put)\b|\bthrottle (?:at|to|for)\b", t):
        n = extract_number(m.group(1))
        if n is not None and 0 <= n <= 100:
            return {"type": "throttle", "percent": n}

    if re.search(r"\bsend\b", t) and re.search(r"\b(frame|can id|id|message)\b", t):
        can_id = None
        m2 = re.search(r"0x([0-9a-f]{1,8})", t)
        if m2:
            can_id = int(m2.group(1), 16)
        else:
            m3 = re.search(r"\b(?:frame|id|message)\s+((?:[0-9a-f]{3,8}|(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|[a-f])\s?)+))\b",
                           t)
            if m3:
                spoken = m3.group(1).split()
                can_id = int("".join(_SPOKEN.get(w, w) for w in spoken), 16) if all(
                    w in _SPOKEN or re.fullmatch(r"[a-f]", w) for w in spoken) else int(spoken[0], 16)
        data_part = re.split(r"\b(?:with|data|bytes|payload)\b", t, maxsplit=1)
        data = _hex_tokens(data_part[1]) if len(data_part) > 1 else []
        if can_id is None or not data:
            return {"type": "send_frame", "error": "I need the CAN ID and the data bytes."}
        rate = re.search(r"\bat (\d+) ?(?:hz|hertz)\b", t)
        dur = re.search(r"\bfor (\d+(?:\.\d+)?) ?(?:s|sec|secs|seconds?)\b", t)
        return {"type": "send_frame", "canIdInt": can_id, "extended": can_id > 0x7FF, "data": data[:8],
                "rateHz": int(rate.group(1)) if rate else 10,
                "durationMs": int(float(dur.group(1)) * 1000) if dur else 3000}
    return None


def explain_hypothesis(hyp: Dict[str, Any]) -> str:
    """Plain-words reason, built from the detectives' evidence (no language model involved)."""
    good = [e for e in hyp.get("evidence", []) if e["score"] >= 0.6 and e["detector"] != "live_test"]
    bad = [e for e in hyp.get("evidence", []) if e["score"] < 0.4]
    head = (f"I'm {hyp['confidence']} percent sure about {hyp['key']} byte {hyp['byteOffset']}, "
            f"read as {hyp.get('encodingName', 'raw value')}.")
    reasons = " ".join(e["note"].rstrip(".") + "." for e in good[:3])
    caveat = (" What worries me: " + bad[0]["note"].rstrip(".") + ".") if bad else ""
    return (head + " " + reasons + caveat).strip()
