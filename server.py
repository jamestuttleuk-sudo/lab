"""
NIKO Lab — headless server-side brain (Render Free Web Service)
---------------------------------------------------------------
No web interface. The phone app is the only UI; this server thinks.

Durable data lives on the PHONE. Render's free tier wipes local files whenever it
sleeps or redeploys, so every session/map response carries its state and the phone
sends it back to resume. Server memory is only a cache.

  /api/diagnostics/*   menu and keyword routing from the function catalog
  /api/session*        guided investigations (battery, speed, current, temperature, pedals, switches)
  /api/map/*           vehicle map: apply results, tables, voice edits, PDF / Excel export
  /api/safety/*        two-step off-the-ground arming
  /api/actuate/*       frames and throttle commands, refused unless armed
  /api/detect, /api/analyze, /api/isolate, /api/vehicles   engine and library
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

import catalog
import dialogue
import engineer
import exporter
import coach
import hunt
import llm
import memory
import prober
import safety
import session as battery
import tts
import vehiclemap
import voice
from can_ai_brain import generate_dbc, isolate_battery_ids
from detective import ENGINE_NAME, QUANTITIES, detect
from session import SessionStore

APP_DIR = Path(__file__).resolve().parent
TEAM_PASSCODE = os.environ.get("NIKO_LAB_PASSCODE", "2026")
DATA_FILE = Path(os.environ.get("NIKO_DB_PATH", str(APP_DIR / "vehicle_library.json")))
SESSION_DIR = Path(os.environ.get("NIKO_SESSION_DIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "niko_sessions")))
sessions = SessionStore(SESSION_DIR)

app = FastAPI(title="NIKO Lab Headless AI", version="3.0.0", docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

VALUE_MODES = {"battery": "soc", "speed": "speed", "current": "current", "temperature": "temperature"}


def require_auth(x_niko_passcode: Optional[str]) -> None:
    if (x_niko_passcode or "").strip() != TEAM_PASSCODE:
        raise HTTPException(status_code=401, detail="Invalid team passcode")


# ---------------------------------------------------------------- models

class IsolateRequest(BaseModel):
    vehicleBaseline: Dict[str, Any] = {}
    batteryConnected: Dict[str, Any]


class Reading(BaseModel):
    map: Dict[str, Any]
    soc: Optional[float] = None
    socTol: float = 2.0
    volt: Optional[float] = None
    voltTol: float = 0.5


class FeedbackItem(BaseModel):
    sig: str
    mode: str = "soc"
    result: str
    observed: Optional[float] = None


class DetectRequest(BaseModel):
    vehicleName: str = "Unknown EV"
    baudKbps: int = 250
    readings: List[Reading]
    feedback: List[FeedbackItem] = []


class SnapshotItem(BaseModel):
    map: Dict[str, Any]
    target: float
    tolerance: float = 2.0


class AnalyzeRequest(BaseModel):
    vehicleName: str = "Unknown EV"
    baudKbps: int = 250
    socSnapshots: List[SnapshotItem] = []
    voltageSnapshots: List[SnapshotItem] = []


class SaveVehicleRequest(BaseModel):
    vehicleName: str
    baudKbps: int = 250
    createdAt: str
    soc: Optional[Dict[str, Any]] = None
    voltage: Optional[Dict[str, Any]] = None


class SessionCreate(BaseModel):
    vehicleName: str = "Unknown EV"
    baudKbps: int = 250
    mode: str = "battery"      # battery | speed | current | temperature | throttle | brake | horn | lights
    hints: List[Dict[str, Any]] = []


class ChatRequest(BaseModel):
    text: str
    dialog: Optional[Dict[str, Any]] = None
    ctx: Optional[Dict[str, Any]] = None
    includeAudio: bool = False


class RecallRequest(BaseModel):
    text: str
    maps: List[Dict[str, Any]] = []
    currentId: Optional[str] = None
    related: bool = False


class HintsRequest(BaseModel):
    functionId: str
    map: Dict[str, Any]
    maps: List[Dict[str, Any]] = []


class CarryRequest(BaseModel):
    map: Dict[str, Any]
    source: Dict[str, Any]


class TtsRequest(BaseModel):
    text: str
    voice: str = ""
    rate: str = ""


class DriveDeltasRequest(BaseModel):
    before: Dict[str, Any]
    after: Dict[str, Any]


class ProbePlanRequest(BaseModel):
    snapshot: Dict[str, Any]
    knownIds: List[str] = []
    maxProbes: int = 24


class ProbeNextRequest(BaseModel):
    sweep: Dict[str, Any]
    token: Optional[str] = None


class SessionResume(BaseModel):
    state: Dict[str, Any]


class SayRequest(BaseModel):
    text: str
    state: Optional[Dict[str, Any]] = None
    map: Optional[Dict[str, Any]] = None
    token: Optional[str] = None


class MapNew(BaseModel):
    vehicleName: str = "Unknown EV"
    baudKbps: int = 250


class MapApply(BaseModel):
    map: Dict[str, Any]
    result: Dict[str, Any]


class MapCursor(BaseModel):
    map: Dict[str, Any]
    functionId: Optional[str] = None
    state: Optional[Dict[str, Any]] = None


class MapOnly(BaseModel):
    map: Dict[str, Any]


class MapSay(BaseModel):
    map: Dict[str, Any]
    text: str


class MapResolve(BaseModel):
    text: str
    names: List[str]


class MapExport(BaseModel):
    map: Dict[str, Any]
    format: str = "pdf"


class RouteRequest(BaseModel):
    text: str


class SafetyRequest(BaseModel):
    token: Optional[str] = None


class FrameRequest(BaseModel):
    token: Optional[str] = None
    canIdInt: int
    data: List[int]
    extended: bool = True
    rateHz: int = 10
    durationMs: int = 3000


class ThrottleRequest(BaseModel):
    token: Optional[str] = None
    map: Dict[str, Any]
    percent: float


# ---------------------------------------------------------------- helpers

def _engine(s: Dict[str, Any]) -> Any:
    return hunt if s.get("type") == "hunt" else battery


def _save_to_library(entry: Dict[str, Any]) -> None:
    try:
        items = json.loads(DATA_FILE.read_text(encoding="utf-8")) if DATA_FILE.exists() else []
        items.insert(0, entry)
        DATA_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")
    except OSError:
        pass


def _packed(s: Dict[str, Any], screen: Dict[str, Any]) -> Dict[str, Any]:
    """Every session response carries the full state so the phone can resume after a server sleep."""
    screen["state"] = s
    return screen


def _load(sid: str, state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    s = sessions.get(sid)
    if s is None and state and state.get("id") == sid and state.get("type") in ("value", "hunt"):
        s = state
        sessions.save(s)
    if s is None:
        raise HTTPException(status_code=404, detail="Session expired")
    return s


def _with_dbc(result: Dict[str, Any], name: str, baud: int) -> Dict[str, Any]:
    soc = result["socCandidates"][0] if result["socCandidates"] else None
    volt = result["voltageCandidates"][0] if result["voltageCandidates"] else None
    result["dbc"] = generate_dbc(name, baud, soc, volt)
    return result


def _current_hyp(s: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    p = s.get("pending")
    return p["hyp"] if p else None


# ---------------------------------------------------------------- basics

@app.get("/")
def root() -> Dict[str, Any]:
    return {"service": "niko-lab", "engine": ENGINE_NAME, "ui": False}


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "engine": ENGINE_NAME, "tokensUsed": 0,
            "quantities": sorted(QUANTITIES), "components": sorted(hunt.PROTOCOLS),
            "llm": {"enabled": llm.enabled(), "model": llm.model_name()}}


@app.post("/api/auth")
def check_auth(x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, bool]:
    require_auth(x_niko_passcode)
    return {"authorized": True}


@app.get("/privacy-policy.html")
def serve_privacy() -> FileResponse:
    return FileResponse(APP_DIR / "privacy-policy.html")


# ---------------------------------------------------------------- diagnostics menu

@app.get("/api/diagnostics/menu")
def diagnostics_menu(x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    return catalog.menu()


@app.post("/api/diagnostics/route")
def diagnostics_route(req: RouteRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    f = catalog.route(req.text)
    if f is None:
        return {"match": None, "reply": "I'm not sure which function you mean. Try battery, speed, throttle or brake."}
    ready = f["status"] == "ready"
    return {"match": f, "agent": catalog.agent_for(f["id"]), "ready": ready,
            "reply": (f"Okay, let's find the {f['name'].lower()}." if ready
                      else f"{f['name']} isn't supported yet.")}


# ---------------------------------------------------------------- sessions

@app.post("/api/session")
def create_session(req: SessionCreate, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    if req.mode in VALUE_MODES:
        s = battery.new_session(req.vehicleName, req.baudKbps, VALUE_MODES[req.mode], req.hints)
    elif req.mode in hunt.PROTOCOLS:
        s = hunt.new_hunt(req.vehicleName, req.mode, req.baudKbps, req.hints)
    else:
        raise HTTPException(status_code=400, detail=f"Unknown mode '{req.mode}'")
    sessions.save(s)
    return _packed(s, _engine(s).screen_for(s))


@app.post("/api/session/resume")
def resume_session(req: SessionResume, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    st = req.state
    if st.get("type") not in ("value", "hunt") or "id" not in st or "phase" not in st:
        raise HTTPException(status_code=400, detail="Not a session state")
    sessions.save(st)
    return _packed(st, _engine(st).screen_for(st))


@app.get("/api/session/{sid}")
def get_session(sid: str, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    s = _load(sid, None)
    return _packed(s, _engine(s).screen_for(s))


@app.post("/api/session/{sid}/event")
def session_event(sid: str, event: Dict[str, Any], x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    s = _load(sid, event.pop("state", None))
    screen = _engine(s).handle_event(s, event, _save_to_library)
    sessions.save(s)
    return _packed(s, screen)


@app.post("/api/session/{sid}/say")
def session_say(sid: str, req: SayRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    """Hands-free: the phone sends what it heard; the server turns it into an event or an engineer action."""
    require_auth(x_niko_passcode)
    s = _load(sid, req.state)
    engine = _engine(s)
    current = engine.screen_for(s)
    intent = voice.parse(req.text, current)
    reply = voice.reply_for(intent)
    action: Optional[Dict[str, Any]] = None
    chatted = False
    sess_intent: Optional[str] = None

    if intent["type"] in ("unknown", "repeat"):
        eng = engineer.parse(req.text)
        if eng is None:
            conv = _session_conversation(req.text, s, current)
            reply, chatted = conv["reply"], True
            if conv.get("event"):
                screen = engine.handle_event(s, dict(conv["event"]), _save_to_library)
                sessions.save(s)
                intent = {"type": conv["event"]["type"]}
                chatted = False
            else:
                intent = {"type": "capture_now" if conv.get("intent") == "capture_now" else "chat"}
            if conv.get("action"):
                action = conv["action"]
        if eng is not None:
            intent, reply = eng, ""
            kind = eng["type"]
            if kind == "explain":
                hyp = _current_hyp(s)
                reply = engineer.explain_hypothesis(hyp) if hyp else "I don't have a candidate to explain yet."
            elif kind == "send_frame":
                if "error" in eng:
                    reply = eng["error"]
                else:
                    armed_ctx = s if safety.is_armed(s) else safety.session_from_token(req.token)
                    try:
                        action = safety.plan_frame(armed_ctx, eng["canIdInt"], eng["data"], eng["extended"],
                                                   eng["rateHz"], eng["durationMs"])
                        reply = f"Sending {action['canId']} for {action['durationMs'] / 1000:g} seconds."
                    except safety.SafetyError as exc:
                        reply = f"I can't send that yet. {exc}."
                        action = {"refused": str(exc), "needsSafety": True}
            elif kind == "throttle":
                row = ((req.map or {}).get("rows") or {}).get("throttle_pedal") or {}
                sig = row.get("signal")
                if not sig or sig.get("rest") is None:
                    reply = "I haven't mapped the throttle yet, so I can't drive it."
                else:
                    armed_ctx = s if safety.is_armed(s) else safety.session_from_token(req.token)
                    try:
                        action = safety.plan_throttle(armed_ctx, _throttle_signal(sig), eng["percent"])
                        reply = f"Throttle at {eng['percent']:g} percent."
                    except safety.SafetyError as exc:
                        reply = f"I can't do that yet. {exc}."
                        action = {"refused": str(exc), "needsSafety": True}
            elif kind == "export":
                reply = f"Preparing the {'Excel sheet' if eng['format'] == 'xlsx' else 'PDF'}."
            elif kind in ("recall", "carry_over"):
                reply = "One moment, let me think back."
            elif kind == "open_page":
                reply = {"live_can": "Opening the live CAN feed.", "map": "Opening the map."}.get(eng["page"], "Opening.")
        if intent["type"] in ("chat", "capture_now") or eng is not None:
            screen = current
        else:
            screen = engine.screen_for(s)
    elif intent["type"] in ("capture_now",):
        screen = current
    else:
        event = dict(intent)
        screen = engine.handle_event(s, event, _save_to_library)
        sessions.save(s)
        if intent["type"] == "stop":
            reply = "Stopped."

    say = (reply + " " + (screen.get("say", "") if intent["type"] not in ("capture_now", "explain", "open_page",
                                                                          "send_frame", "throttle", "export",
                                                                          "recall", "carry_over", "chat")
                          else "")).strip()
    out = {"heard": req.text, "intent": intent, "reply": reply, "action": action,
           "screen": _packed(s, screen), "say": say}
    return out


def _session_conversation(text: str, s: Dict[str, Any], screen: Dict[str, Any]) -> Dict[str, Any]:
    """Free talk during a guided investigation: LLM if available, else rules. Never raises."""
    chat_hist = s.setdefault("chat", [])
    result: Optional[Dict[str, Any]] = None
    if llm.enabled():
        try:
            got = llm.converse(text, chat_hist, llm.session_context(s, screen), scope="session",
                               screen_kind=screen.get("kind", ""))
            result = {"reply": got["reply"], "event": got.get("event"), "intent": got.get("intent"),
                      "action": got.get("action")}
        except llm.LLMError:
            result = None
    if result is None and s.get("quantity") in QUANTITIES:
        c = coach.answer(text, s, screen)
        if c:
            result = {"reply": c["reply"], "event": c.get("event"), "intent": c.get("intent"), "action": None}
    if result is None:
        result = {**dialogue.session_fallback(text, screen), "event": None, "intent": None, "action": None}
    s["chat"] = (chat_hist + [{"u": text[:200], "a": result["reply"][:300]}])[-12:]
    return result


def _throttle_signal(sig: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": sig["canIdInt"], "extd": sig["extended"], "byteOffset": sig["startByte"],
            "byteLen": sig["byteLen"], "endian": sig["endian"], "restValue": sig["rest"],
            "activeValue": sig["active"], "dlc": sig.get("dlc", 8),
            "frames": {"rest": sig.get("frameRest"), "active": sig.get("frameActive")}}


# ---------------------------------------------------------------- vehicle map (stateless)

@app.post("/api/map/new")
def map_new(req: MapNew, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    return vehiclemap.new_map(req.vehicleName, req.baudKbps)


@app.post("/api/map/apply")
def map_apply(req: MapApply, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    return vehiclemap.apply_result(req.map, req.result)


@app.post("/api/map/cursor")
def map_cursor(req: MapCursor, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    return vehiclemap.set_cursor(req.map, req.functionId, req.state)


@app.post("/api/map/next")
def map_next(req: MapOnly, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    nxt = vehiclemap.next_function(req.map)
    cur = req.map.get("cursor")
    return {"next": nxt, "resumeState": cur.get("state") if cur else None,
            "progress": vehiclemap.progress(req.map), "summary": vehiclemap.summary_text(req.map)}


@app.post("/api/map/table")
def map_table(req: MapOnly, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    return {"standard": vehiclemap.standard_table(req.map), "found": vehiclemap.found_table(req.map),
            "progress": vehiclemap.progress(req.map), "bridgeRules": vehiclemap.bridge_rules(req.map),
            "dbc": vehiclemap.dbc_text(req.map)}


@app.post("/api/map/say")
def map_say(req: MapSay, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    doc, reply, intent = vehiclemap.edit_by_voice(req.map, req.text)
    if intent["type"] == "unknown":
        eng = engineer.parse(req.text)
        if eng and eng["type"] in ("export", "open_page", "recall", "carry_over"):
            intent, reply = eng, ("Preparing the Excel sheet." if eng.get("format") == "xlsx" else
                                  "Preparing the PDF." if eng["type"] == "export" else "Opening that.")
    return {"map": doc, "reply": reply, "intent": intent}


@app.post("/api/chat")
async def chat_endpoint(req: ChatRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    """Home voice chat. Phone keeps `dialog` (with turns) and sends it back each time."""
    require_auth(x_niko_passcode)
    ctx = dict(req.ctx or {})
    maps = ctx.pop("maps", None) or []
    out: Optional[Dict[str, Any]] = None
    if llm.enabled():
        d = dialogue._norm(req.dialog)
        try:
            def _recall(a: Dict[str, Any]) -> Any:
                return memory.recall(str(a.get("query", "")), maps, None, ctx.get("mapId"))
            cur = next((m for m in maps if m.get("id") == ctx.get("mapId")), None)
            got = llm.converse(req.text, d["turns"], llm.home_context(ctx, maps, d), scope="home",
                               executors={"recall_vehicles": _recall,
                                          "related_vehicles": lambda a: memory.related(cur, maps) if cur else "no current vehicle"})
            d["turns"] = (d["turns"] + [{"u": req.text[:200], "a": got["reply"][:300]}])[-10:]
            out = {"reply": got["reply"], "say": got["reply"], "dialog": d, "action": got.get("action"),
                   "profile": got.get("profile") or {}, "chips": [], "llm": True}
        except llm.LLMError:
            pass
    if out is None:
        out = dialogue.chat(req.text, req.dialog, ctx)
        out["chips"] = []
        out["llm"] = False
    if req.includeAudio and out.get("say"):
        try:
            mp3 = await tts.synthesize(str(out["say"]))
            out["audioB64"] = base64.b64encode(mp3).decode("ascii")
        except tts.TTSError:
            pass
    return out


@app.post("/api/memory/recall")
def memory_recall(req: RecallRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    if req.related:
        cur = next((m for m in req.maps if m.get("id") == req.currentId), None)
        return memory.related(cur, req.maps) if cur else {"matches": [], "say": "I don't have a current vehicle to compare."}
    return memory.recall(req.text, req.maps, None, req.currentId)


@app.post("/api/memory/hints")
def memory_hints(req: HintsRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    return {"hints": memory.hints_for(req.functionId, req.map, req.maps)}


@app.post("/api/memory/carryover")
def memory_carryover(req: CarryRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    doc, names = vehiclemap.carry_over(req.map, req.source)
    return {"map": doc, "carried": names}


@app.post("/api/tts")
async def tts_endpoint(req: TtsRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Response:
    require_auth(x_niko_passcode)
    try:
        audio = await tts.synthesize(req.text, req.voice, req.rate)
    except tts.TTSError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return Response(content=audio, media_type="audio/mpeg")


@app.post("/api/drive/deltas")
def drive_deltas(req: DriveDeltasRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    """Passive read-only live drive watcher. Never transmits CAN frames."""
    require_auth(x_niko_passcode)
    return prober.passive_deltas(req.before, req.after)


@app.post("/api/probe/plan")
def probe_plan(req: ProbePlanRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    return prober.plan_sweep(req.snapshot, req.knownIds, req.maxProbes)


@app.post("/api/probe/next")
def probe_next(req: ProbeNextRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    try:
        return prober.next_probe(req.sweep, req.token)
    except safety.SafetyError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


@app.post("/api/map/resolve")
def map_resolve(req: MapResolve, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    idx = vehiclemap.match_map_name(req.text, req.names)
    return {"index": idx, "name": req.names[idx] if idx is not None else None}


@app.post("/api/map/export")
def map_export(req: MapExport, x_niko_passcode: Optional[str] = Header(default=None)) -> Response:
    require_auth(x_niko_passcode)
    safe = "".join(c if c.isalnum() else "_" for c in req.map.get("vehicleName", "vehicle"))
    if req.format == "xlsx":
        return Response(exporter.to_xlsx(req.map),
                        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": f'attachment; filename="NIKO_{safe}_map.xlsx"'})
    if req.format == "pdf":
        return Response(exporter.to_pdf(req.map), media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="NIKO_{safe}_map.pdf"'})
    raise HTTPException(status_code=400, detail="format must be pdf or xlsx")


# ---------------------------------------------------------------- safety and actuation

@app.post("/api/safety/confirm")
def safety_confirm(req: SafetyRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    """Call once for the first confirmation, again (with the returned token) for the second."""
    require_auth(x_niko_passcode)
    out = safety.advance_token(req.token)
    out["prompt"] = ("Confirm again: wheels off the ground, nothing touching them, everyone clear."
                     if out["stage"] == 1 else "Armed.")
    return out


@app.post("/api/safety/revoke")
def safety_revoke(req: SafetyRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    safety.revoke_token(req.token)
    return {"armed": False, "stop": True}


@app.post("/api/actuate/frame")
def actuate_frame(req: FrameRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    try:
        return safety.plan_frame(safety.session_from_token(req.token), req.canIdInt, req.data, req.extended,
                                 req.rateHz, req.durationMs)
    except safety.SafetyError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


@app.post("/api/actuate/throttle")
def actuate_throttle(req: ThrottleRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    sig = ((req.map.get("rows") or {}).get("throttle_pedal") or {}).get("signal")
    if not sig or sig.get("rest") is None:
        raise HTTPException(status_code=409, detail="The throttle has not been mapped yet")
    try:
        return safety.plan_throttle(safety.session_from_token(req.token), _throttle_signal(sig), req.percent)
    except safety.SafetyError as exc:
        raise HTTPException(status_code=403, detail=str(exc))


# ---------------------------------------------------------------- engine and library

@app.post("/api/isolate")
def api_isolate(req: IsolateRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    return isolate_battery_ids(req.vehicleBaseline, req.batteryConnected)


@app.post("/api/detect")
def api_detect(req: DetectRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    soc_snaps = [{"map": r.map, "target": r.soc, "tolerance": r.socTol} for r in req.readings if r.soc is not None]
    volt_snaps = [{"map": r.map, "target": r.volt, "tolerance": r.voltTol} for r in req.readings if r.volt is not None]
    result = detect(soc_snaps, volt_snaps, [f.model_dump() for f in req.feedback])
    return _with_dbc(result, req.vehicleName, req.baudKbps)


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    """Legacy endpoint: same ensemble, older request shape."""
    require_auth(x_niko_passcode)
    result = detect([s.model_dump() for s in req.socSnapshots], [s.model_dump() for s in req.voltageSnapshots])
    return _with_dbc(result, req.vehicleName, req.baudKbps)


@app.get("/api/vehicles")
def list_vehicles(x_niko_passcode: Optional[str] = Header(default=None)) -> List[Dict[str, Any]]:
    require_auth(x_niko_passcode)
    if not DATA_FILE.exists():
        return []
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


@app.post("/api/vehicles")
def save_vehicle(req: SaveVehicleRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    _save_to_library(req.model_dump())
    return {"saved": True}
