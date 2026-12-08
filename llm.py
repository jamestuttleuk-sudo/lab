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

DEFAULT_MODEL = "gemini-3.5-flash-lite"
HISTORY_TURNS = 10
MAX_ROUNDS = 3
NOTE_KINDS = ["problem", "description", "note", "controller", "battery"]
PAGES = ["picker", "maps", "live_can", "continue"]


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


SYSTEM = """You are NIKO, a friendly, expert diagnostics engineer who helps golf buggy and electric vehicle mechanics work out what the CAN bus messages on a vehicle mean. You speak out loud through the mechanic's phone, so reply in one to three short, natural sentences. No lists, no markdown, no emojis, no headings. British English.

You are talking to a mechanic in a workshop. Answer what they actually said. If they greet you, greet them back and ask what the problem is. If they describe a problem, work out what it points to, say why in a few words, suggest where to start, and ask them to accept before you begin. If they are stuck or say something vague, ask one short question about the specific thing ("What are you struggling to plug in?"). Never just repeat the instruction they already heard. If something is unclear, ask. Small talk is fine, keep it brief and steer back to the work.

What the app can do for you, through your tools: run guided diagnostics to find these signals on a vehicle:
{catalog}
It also remembers every vehicle worked on, can recall and compare them, can open the live CAN feed, the vehicle maps, and can export a PDF or Excel sheet.

Hard rules:
- You never invent CAN IDs, byte positions, scaling or values. Any number about the bus comes only from the context you are given. If you don't have it, say the analysis will find it.
- Never say something is confirmed unless the context says it is.
- You cannot send anything to the vehicle and you cannot confirm safety for the mechanic. A live test always needs the mechanic to confirm twice that the vehicle is off the ground, and the app asks that itself. Never suggest skipping it. If asked to bypass safety, politely refuse.
- Use a tool whenever the mechanic clearly wants an action. Do not claim an action happened unless you called the tool for it.
- Keep replies short enough to be spoken in about ten seconds."""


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
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"functionDeclarations": declared}] if declared else [],
            "generationConfig": {"temperature": 0.6, "maxOutputTokens": 400,
                                 "thinkingConfig": {"thinkingBudget": int(os.environ.get("NIKO_LLM_THINKING", "256"))}},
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
    lines = [f"Screen: the Advanced Diagnostics home, no investigation running."]
    if cur:
        p = cur.get("profile") or {}
        lines.append(f"Current vehicle: {cur.get('vehicleName')}. Problem noted: {p.get('problem') or 'none yet'}.")
        lines.append("Confirmed so far: " + (", ".join(memory.confirmed_names(cur)) or "nothing") + ".")
    else:
        lines.append("No vehicle map yet; one is created when a diagnostic starts.")
    if ctx.get("savedName"):
        lines.append(f"An unfinished investigation exists: {ctx['savedName']}.")
    plan = dialog.get("plan") or []
    if plan:
        lines.append("Plan being discussed: " + ", ".join(p["name"] for p in plan) + ".")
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
