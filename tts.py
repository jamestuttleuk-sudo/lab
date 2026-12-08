"""
NIKO Neural Voice (TTS) — warm, casual British human voice via edge-tts.
Unlimited free neural MP3 synthesis with an in-memory cache for instant repeats.
If synthesis fails or edge-tts isn't installed, raises TTSError so the phone
gracefully falls back to Android's local TTS.
"""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Tuple

DEFAULT_VOICE = os.environ.get("NIKO_TTS_VOICE", "en-GB-RyanNeural")
DEFAULT_RATE = os.environ.get("NIKO_TTS_RATE", "+8%")
_CACHE_MAX = 64
_cache: OrderedDict[Tuple[str, str, str], bytes] = OrderedDict()


class TTSError(Exception):
    pass


async def synthesize(text: str, voice: str = "", rate: str = "") -> bytes:
    clean = " ".join((text or "").split()).strip()[:500]
    if not clean:
        raise TTSError("Empty text")
    v = (voice or DEFAULT_VOICE).strip() or DEFAULT_VOICE
    r = (rate or DEFAULT_RATE).strip() or DEFAULT_RATE
    key = (clean, v, r)
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    try:
        import edge_tts  # type: ignore
    except ImportError as exc:
        raise TTSError(f"edge-tts not installed: {exc}")
    try:
        buf = bytearray()
        async for chunk in edge_tts.Communicate(clean, voice=v, rate=r).stream():
            if chunk.get("type") == "audio":
                buf.extend(chunk["data"])
        if not buf:
            raise TTSError("No audio returned")
        data = bytes(buf)
        _cache[key] = data
        if len(_cache) > _CACHE_MAX:
            _cache.popitem(last=False)
        return data
    except Exception as exc:
        raise TTSError(f"TTS failed: {exc}")
