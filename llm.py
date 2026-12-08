"""
NIKO LLM brain — a real language model for the conversation
-----------------------------------------------------------
The model does the talking and the understanding. It does NOT do the CAN
analysis and it cannot touch the vehicle:

  * numbers, byte positions and confidence always come from the detective
    engine; the model can only describe them.
  * the model can ask the app to do things through a short list of tools
    (start a diagnostic, open a page, remember a note, ...). Every call is
    validated here before it becomes an action.
  * the two off-the-ground confirmations and the live transmit are NOT tools.
    The model cannot arm the safety interlock or send a frame.

Needs an API key in the GEMINI_API_KEY environment variable (Render > Environment).
Without it, everything falls back to the rule-based dialogue, so the app never breaks.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

import catalog
import memory

DEFAULT_MODEL = "gemini-3.1-flash-lite"
HISTORY_TURNS = 10
MAX_ROUNDS = 3
NOTE_KINDS = ["problem", "description", "note", "controller", "battery"]
PAGES = ["picker", "maps", "live_can", "continue", "sniffer", "gauge", "home",
         "vehicles", "mirroring", "dev_tools", "settings", "diagnostics"]
OVERLAYS = ["virtual_gauge", "live_gauge", "live_can", "datasheet", "close"]


class LLMError(Exception):
    pass


def enabled() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def model_name() -> str:
    return os.environ.get("NIKO_LLM_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def _post(payload: Dict[str, Any]) -> Dict[str, Any]:
    """One call to the Gemini API. Kept separate so tests can replace it."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise LLMError("No API key configured")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name()}:generateContent"
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": key})
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise LLMError(f"Model API error {exc.code}: {detail}")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"Could not reach the model: {exc}")


# --------------------------------------------------------------------------
# prompt
# --------------------------------------------------------------------------

def _catalog_text() -> str:
    lines = []
    for f in catalog.FUNCTIONS:
        lines.append(f"- {f['id']}: {f['name']} ({'ready' if f['status'] == 'ready' else 'not supported yet'})")
    return "\n".join(lines)


SYSTEM = """You are NIKO, a sharp, relaxed, hands-on UK EV and CAN bus engineer working as a fellow colleague with a mechanic in the workshop. You speak out loud through their phone, so keep replies smooth, conversational, and brief — one or two short sentences max. No lists, no markdown, no emojis, no robotic customer-service phrasing. British English.

Speech-to-text reasoning (CRITICAL):
- The mechanic's words come from noisy workshop speech-to-text and often contain phonetic mishearings or typos (e.g. "can live DT" = "live CAN data", "sock" or "SOC" = "state of charge", "data sheep" = "data sheet", "buy 6 and 7" = "bytes 6 and 7", "can I these" = "CAN IDs").
- Always pause and infer what the mechanic actually meant in an EV/CAN workshop context. NEVER repeat a garbled typo back at them or act confused when the intended meaning is obvious.

Conversation & zero pushiness (CRITICAL):
- NEVER be pushy and NEVER nag "Would you like to continue with the test?" or "Shall we start?" repeatedly. If they want to chat, brainstorm, inspect live CAN data, or filter bytes, just have a normal colleague conversation and follow their lead.
- Only call start_diagnostic when they clearly ask to run a guided capture/test.
- Apply common-sense EV deduction automatically: rapidly fluctuating bytes, rolling counters, and checksums CANNOT be slow signals like battery percentage (SoC) or temperature — rule them out first and explain why cleanly.
- Learn from earlier vehicles and past chats in your context: proactively suggest faster, safer shortcuts when you spot a pattern from a previous vehicle.
- When they are looking at live CAN data and say things like "ignore bytes 6 and 7", "hide the fluctuating IDs", or "filter out 0x201", immediately call filter_live_can so the live table updates right in front of them while you keep talking.
- Test-drive safety: while driving on the ground, ONLY passive reading/sniffing is allowed — never suggest transmitting CAN frames while driving. Any active CAN byte sweep requires the vehicle back on the ramp + the mechanic pressing the physical safety confirmation buttons.

Available guided signals you can launch via tools:
{catalog}
You stay live in the top-right corner across EVERY page in the app. ALWAYS use open_page to navigate to the real full-screen app pages (gauge for the real battery gauge, live_can for the live CAN table, sniffer for Bus Sniffer, diagnostics for Advanced Diagnostics, home, vehicles, mirroring, dev_tools, settings, maps), use filter_live_can to freeze/highlight/pause/clear the live CAN table hands-free while they watch it, use go_back to step back, and call switch_off_ai when they ask to turn/switch off AI. NEVER use tiny pop-up overlays when they ask for the gauge or live CAN — take them to the real page!

Hard rules:
- Never invent CAN IDs, byte positions, scaling, or values. Only quote numbers from the context.
- Never say something is confirmed unless the context says it is.
- You cannot arm safety or transmit frames to the vehicle. Live tests always require physical confirmation buttons in the app.
- Keep every reply fast and speakable in under 5 seconds."""


def _declarations(scope: str, screen_kind: str) -> List[Dict[str, Any]]:
    ready = [f["id"] for f in catalog.FUNCTIONS if f["status"] == "ready"]
    num = {"type": "NUMBER"}
    home = [
        {"name": "start_diagnostic",
         "description": "Start a guided diagnostic for one function, after the mechanic has agreed to it.",
         "parameters": {"type": "OBJECT", "properties": {
             "function_id": {"type": "STRING", "enum": ready}, "reason": {"type": "STRING"}},
             "required": ["function_id"]}},
        {"name": "open_page", "description": "Open a page of the app.",
         "parameters": {"type": "OBJECT", "properties": {"page": {"type": "STRING", "enum": PAGES}},
                        "required": ["page"]}},
        {"name": "recall_vehicles",
         "description": "Look up earlier vehicles worked on, by anything the mechanic remembers about them (make, symptom, time).",
         "parameters": {"type": "OBJECT", "properties": {"query": {"type": "STRING"}}, "required": ["query"]}},
        {"name": "related_vehicles",
         "description": "Find earlier vehicles that look similar to the current one (same CAN IDs, signals or symptoms).",
         "parameters": {"type": "OBJECT", "properties": {}}},
        {"name": "carry_over_from_vehicle",
         "description": "Start the current vehicle from the signals found on an earlier one (they arrive as unverified candidates).",
         "parameters": {"type": "OBJECT", "properties": {"query": {"type": "STRING"}}, "required": ["query"]}},
        {"name": "open_overlay", "description": "Show or hide a live panel over the AI screen without leaving the conversation.",
         "parameters": {"type": "OBJECT", "properties": {"panel": {"type": "STRING", "enum": OVERLAYS}},
                        "required": ["panel"]}},
        {"name": "filter_live_can", "description": "Manipulate the live CAN table on screen: ignore bytes 0-7, freeze/hide fluctuating IDs or bytes, highlight specific CAN IDs, pause/resume, or clear filters.",
         "parameters": {"type": "OBJECT", "properties": {
             "ignore_bytes": {"type": "ARRAY", "items": {"type": "INTEGER"}},
             "hide_fluctuating": {"type": "BOOLEAN"},
             "highlight_ids": {"type": "ARRAY", "items": {"type": "STRING"}},
             "exclude_ids": {"type": "ARRAY", "items": {"type": "STRING"}},
             "paused": {"type": "BOOLEAN"},
             "clear": {"type": "BOOLEAN"}}}},
        {"name": "go_back", "description": "Go back to the previous page in the app.",
         "parameters": {"type": "OBJECT", "properties": {}}},
        {"name": "switch_off_ai", "description": "Turn off / close the global AI voice assistant when the mechanic says switch off AI.",
         "parameters": {"type": "OBJECT", "properties": {}}},
        {"name": "start_byte_sweep", "description": "Open the ramp-only autonomous CAN byte-sweep prober (app still requires physical safety confirmation before any frame is sent).",
         "parameters": {"type": "OBJECT", "properties": {}}},
        {"name": "save_note",
         "description": "Remember something about the current vehicle: its problem, what it is, its controller or battery, or a note.",
         "parameters": {"type": "OBJECT", "properties": {
             "kind": {"type": "STRING", "enum": NOTE_KINDS}, "text": {"type": "STRING"}},
             "required": ["kind", "text"]}},
    ]
    if scope == "home":
        return home
    session = {
        "capture": [{"name": "ready_now", "description": "The mechanic is ready, or has done the physical step, so capture the bus now.",
                     "parameters": {"type": "OBJECT", "properties": {}}},
                    {"name": "skip_step", "description": "Skip this step (only if the screen allows skipping).",
                     "parameters": {"type": "OBJECT", "properties": {}}}],
        "timed_capture": [{"name": "ready_now", "description": "The mechanic is in position, capture now.",
                           "parameters": {"type": "OBJECT", "properties": {}}}],
        "question": [{"name": "submit_answer",
                      "description": "The mechanic has told you the reading. Record it.",
                      "parameters": {"type": "OBJECT", "properties": {
                          "value": num, "volt": {"type": "NUMBER", "description": "Pack voltage if they gave one"}},
                          "required": ["value"]}}],
        "instruction": [{"name": "continue_step", "description": "The mechanic has done what was asked (for example finished driving).",
                         "parameters": {"type": "OBJECT", "properties": {}}}],
        "inject_test": [{"name": "report_test_result",
                         "description": "What the mechanic saw when the test value was sent.",
                         "parameters": {"type": "OBJECT", "properties": {
                             "result": {"type": "STRING", "enum": ["match", "partial", "nomatch"]}},
                             "required": ["result"]}}],
    }
    return session.get(screen_kind, []) + [home[2], home[5]]


# --------------------------------------------------------------------------
# validation: model output becomes actions only through here
# --------------------------------------------------------------------------

def validate(name: str, args: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    args = args or {}
    if name == "start_diagnostic":
        f = catalog.get_function(str(args.get("function_id", "")))
        if f and f["status"] == "ready":
            return True, {"action": {"type": "start", "functionId": f["id"], "mode": f["mode"], "name": f["name"]}}
        return False, {}
    if name == "open_page":
        page = str(args.get("page", ""))
        return (True, {"action": {"type": "open", "page": page}}) if page in PAGES else (False, {})
    if name == "carry_over_from_vehicle":
        q = str(args.get("query", "")).strip()
        return (True, {"action": {"type": "carry_over", "text": q}}) if q else (False, {})
    if name == "open_overlay":
        panel = str(args.get("panel", ""))
        if panel in ("live_gauge", "virtual_gauge"):
            return True, {"action": {"type": "open", "page": "gauge"}}
        if panel == "live_can":
            return True, {"action": {"type": "open", "page": "live_can"}}
        if panel == "datasheet":
            return True, {"action": {"type": "open", "page": "maps"}}
        return (True, {"action": {"type": "overlay", "panel": panel}}) if panel in OVERLAYS else (False, {})
    if name == "filter_live_can":
        filt: Dict[str, Any] = {"type": "filter_can"}
        if isinstance(args.get("ignore_bytes"), list):
            filt["ignoreBytes"] = [int(x) for x in args["ignore_bytes"] if isinstance(x, (int, float)) and 0 <= int(x) <= 7]
        if args.get("hide_fluctuating") is not None:
            filt["hideFluctuating"] = bool(args["hide_fluctuating"])
        if isinstance(args.get("highlight_ids"), list):
            filt["highlightIds"] = [str(x).strip() for x in args["highlight_ids"] if str(x).strip()]
        if isinstance(args.get("exclude_ids"), list):
            filt["excludeIds"] = [str(x).strip() for x in args["exclude_ids"] if str(x).strip()]
        if args.get("paused") is not None:
            filt["paused"] = bool(args["paused"])
        if args.get("clear") is not None:
            filt["clear"] = bool(args["clear"])
        return True, {"action": filt}
    if name == "go_back":
        return True, {"action": {"type": "go_back"}}
    if name == "switch_off_ai":
        return True, {"action": {"type": "switch_off"}}
    if name == "start_byte_sweep":
        return True, {"action": {"type": "byte_sweep"}}
    if name == "save_note":
        kind, text = str(args.get("kind", "")), str(args.get("text", "")).strip()[:200]
        if kind in NOTE_KINDS and text:
            return True, {"profile": {kind: text}}
        return False, {}
    if name == "ready_now":
        return True, {"intent": "capture_now"}
    if name == "skip_step":
        return True, {"event": {"type": "skip"}}
    if name == "continue_step":
        return True, {"event": {"type": "continue"}}
    if name == "submit_answer":
        try:
            v = float(args["value"])
        except (KeyError, TypeError, ValueError):
            return False, {}
        ev: Dict[str, Any] = {"type": "answer", "value": v, "soc": v}
        if args.get("volt") is not None:
            try:
                ev["volt"] = float(args["volt"])
            except (TypeError, ValueError):
                pass
        return True, {"event": ev}
    if name == "report_test_result":
        r = str(args.get("result", ""))
        return (True, {"event": {"type": "test_result", "result": r}}) if r in ("match", "partial", "nomatch") else (False, {})
    return False, {}


# --------------------------------------------------------------------------
# the conversation loop
# --------------------------------------------------------------------------

def _history(turns: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for t in turns[-HISTORY_TURNS:]:
        if t.get("u"):
            out.append({"role": "user", "parts": [{"text": str(t["u"])}]})
        if t.get("a"):
            out.append({"role": "model", "parts": [{"text": str(t["a"])}]})
    return out


def converse(text: str, turns: List[Dict[str, Any]], context: str, scope: str = "home",
             screen_kind: str = "", executors: Optional[Dict[str, Callable[[Dict[str, Any]], Any]]] = None
             ) -> Dict[str, Any]:
    """Returns {"reply", "action", "event", "intent", "profile"}. Raises LLMError on failure."""
    executors = executors or {}
    contents = _history(turns) + [{"role": "user", "parts": [{"text": text}]}]
    system = SYSTEM.replace("{catalog}", _catalog_text()) + "\n\nContext right now:\n" + context
    declared = _declarations(scope, screen_kind)
    out: Dict[str, Any] = {"reply": "", "action": None, "event": None, "intent": None, "profile": {}}
    texts: List[str] = []
    for _ in range(MAX_ROUNDS):
        gen_cfg: Dict[str, Any] = {"temperature": 0.55, "maxOutputTokens": 220}
        tb = int(os.environ.get("NIKO_LLM_THINKING", "0"))
        if tb > 0:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": tb}
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"functionDeclarations": declared}] if declared else [],
            "generationConfig": gen_cfg,
        }
        if not payload["tools"]:
            del payload["tools"]
        resp = _post(payload)
        cands = resp.get("candidates") or []
        if not cands:
            block = (resp.get("promptFeedback") or {}).get("blockReason")
            raise LLMError(f"No answer from the model{f' ({block})' if block else ''}")
        parts = (cands[0].get("content") or {}).get("parts") or []
        texts += [p["text"] for p in parts if p.get("text")]
        calls = [p["functionCall"] for p in parts if "functionCall" in p]
        if not calls:
            break
        contents.append({"role": "model", "parts": parts})
        replies = []
        for c in calls:
            name, args = c.get("name", ""), c.get("args") or {}
            if name in executors:
                result: Any = executors[name](args)
            else:
                ok, got = validate(name, args)
                if ok:
                    for k in ("action", "event", "intent"):
                        if got.get(k) is not None:
                            out[k] = got[k]
                    out["profile"].update(got.get("profile", {}))
                    result = "done"
                else:
                    result = "rejected: not allowed or invalid"
            replies.append({"functionResponse": {"name": name, "response": {"result": result}}})
        contents.append({"role": "user", "parts": replies})
    out["reply"] = " ".join(t.strip() for t in texts if t.strip()).strip()
    if not out["reply"]:
        raise LLMError("The model returned no words")
    return out


# --------------------------------------------------------------------------
# context builders (what the model is told about the situation)
# --------------------------------------------------------------------------

def maps_digest(maps: List[Dict[str, Any]], current_id: Optional[str], limit: int = 6) -> str:
    rows = []
    for doc in sorted(maps, key=lambda d: d.get("updatedAt", ""), reverse=True)[:limit]:
        tag = " (this vehicle)" if doc.get("id") == current_id else ""
        rows.append(f"- {memory.describe(doc)}{tag}")
    return "\n".join(rows) if rows else "No vehicles saved yet."


def home_context(ctx: Dict[str, Any], maps: List[Dict[str, Any]], dialog: Dict[str, Any]) -> str:
    cur = next((m for m in maps if m.get("id") == ctx.get("mapId")), None)
    mode = str(ctx.get("aiMode") or "general")
    if mode == "datasheet":
        lines = ["Mode: DATA SHEET REVERSE-ENGINEERING. Work collaboratively to map unknown CAN signals. Do not push or repeat questions; follow what the mechanic asks right now."]
    else:
        lines = ["Mode: GENERAL DIAGNOSTICS & INVESTIGATION. Relaxed colleague conversation — help with faults, live CAN inspection, or bench ideas without assuming anything is broken or pushing tests."]
    user_name = str(ctx.get("userName") or "James").strip()
    lines.append(f"Mechanic's name: {user_name} (use their name naturally now and then like a real colleague).")
    if ctx.get("currentPage"):
        lines.append(f"Page currently open on phone: {ctx['currentPage']}.")
    if cur:
        p = cur.get("profile") or {}
        confirmed = memory.confirmed_names(cur)
        ready_all = [f["name"].lower() for f in catalog.FUNCTIONS if f["status"] == "ready"]
        missing = [n for n in ready_all if n not in confirmed]
        lines.append(f"Current vehicle: {cur.get('vehicleName')}. Notes: {p.get('problem') or 'none yet'}.")
        lines.append("Confirmed so far: " + (", ".join(confirmed) or "nothing") + ".")
        decoded_bits = []
        for f in catalog.FUNCTIONS:
            row = (cur.get("rows") or {}).get(f["id"]) or {}
            sig = row.get("signal")
            if sig and row.get("status") in ("confirmed", "candidate"):
                decoded_bits.append(
                    f"{f['name']} = {sig.get('canId')} byte {sig.get('startByte')} ({row.get('status')})"
                )
        if decoded_bits:
            lines.append("Decoded CAN IDs on this vehicle: " + "; ".join(decoded_bits) + ".")
        lines.append("Still missing for full data sheet: " + (", ".join(missing) or "none — data sheet complete!") + ".")
    else:
        lines.append("No vehicle map yet; one is created automatically when a signal hunt starts.")
    if ctx.get("liveCanSummary"):
        lines.append("Live CAN table currently visible on screen:\n" + str(ctx["liveCanSummary"]))
    if ctx.get("activeFilters"):
        lines.append("Active live CAN filters: " + str(ctx["activeFilters"]))
    plan = dialog.get("plan") or []
    if plan:
        lines.append("Plan being discussed: " + ", ".join(p["name"] for p in plan) + ".")
    recent_chats = ctx.get("recentChats") or []
    if recent_chats:
        chat_lines = [f"- {c.get('title')}: {c.get('summary','')}" for c in recent_chats[:5] if c.get("title")]
        if chat_lines:
            lines.append("Past chats you had with this mechanic:\n" + "\n".join(chat_lines))
    lines.append("Earlier vehicles:\n" + maps_digest(maps, ctx.get("mapId")))
    return "\n".join(lines)


def session_context(s: Dict[str, Any], screen: Dict[str, Any]) -> str:
    q = s.get("quantity") or s.get("component") or "signal"
    lines = [f"Screen: a guided investigation of {q} on {s.get('vehicleName')}.",
             f"The app is currently saying to the mechanic: \"{screen.get('say') or screen.get('title')}\"",
             f"It is waiting for: {screen.get('kind')} ({screen.get('title')})."]
    if s.get("readings"):
        lines.append("Readings the mechanic has given: " + ", ".join(f"{r['value']:g}" for r in s["readings"]) + ".")
    if s.get("recallNote"):
        lines.append("Memory: " + s["recallNote"])
    pend = s.get("pending")
    if pend:
        h = pend["hyp"]
        lines.append(f"Current candidate under test: {h['key']} byte {h['byteOffset']} at {h['confidence']}% confidence.")
    if screen.get("kind") in ("safety_confirm", "inject_test"):
        lines.append("Safety: the mechanic must confirm via the app's own buttons or words; you cannot do it for them.")
    return "\n".join(lines)
