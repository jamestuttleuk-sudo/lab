"""
NIKO CAN Lab — Server-Side Python API (Render Free Web Service Ready)
---------------------------------------------------------------------
All AI reverse-engineering logic & team passcode verification run strictly
server-side in Python (<50 MB RAM, 0 API tokens, 0 client-side AI exposure).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from can_ai_brain import generate_dbc, infer_signal_candidates, isolate_battery_ids

APP_DIR = Path(__file__).resolve().parent
TEAM_PASSCODE = os.environ.get("NIKO_LAB_PASSCODE", "2026")
DATA_FILE = Path(os.environ.get("NIKO_DB_PATH", str(APP_DIR / "vehicle_library.json")))

app = FastAPI(title="NIKO CAN Lab Server-Side AI", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_auth(x_niko_passcode: Optional[str]) -> None:
    if (x_niko_passcode or "").strip() != TEAM_PASSCODE:
        raise HTTPException(status_code=401, detail="Invalid team passcode")


class IsolateRequest(BaseModel):
    vehicleBaseline: Dict[str, Any] = {}
    batteryConnected: Dict[str, Any]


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


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "engine": "niko-can-ai-server-v1", "tokensUsed": 0}


@app.post("/api/auth")
def check_auth(x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, bool]:
    require_auth(x_niko_passcode)
    return {"authorized": True}


@app.post("/api/isolate")
def api_isolate(req: IsolateRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    return isolate_battery_ids(req.vehicleBaseline, req.batteryConnected)


@app.post("/api/analyze")
def api_analyze(req: AnalyzeRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    soc_snaps = [s.model_dump() for s in req.socSnapshots]
    volt_snaps = [s.model_dump() for s in req.voltageSnapshots]

    soc_cands = infer_signal_candidates(soc_snaps, mode="soc") if soc_snaps else []
    volt_cands = infer_signal_candidates(volt_snaps, mode="voltage") if volt_snaps else []

    top_soc = soc_cands[0] if soc_cands else None
    top_volt = volt_cands[0] if volt_cands else None
    dbc = generate_dbc(req.vehicleName, req.baudKbps, top_soc, top_volt)

    return {
        "socCandidates": soc_cands,
        "voltageCandidates": volt_cands,
        "dbc": dbc,
        "engine": "server-side-bayesian-v1",
    }


@app.get("/api/vehicles")
def list_vehicles(x_niko_passcode: Optional[str] = Header(default=None)) -> List[Dict[str, Any]]:
    require_auth(x_niko_passcode)
    if not DATA_FILE.exists():
        return []
    return json.loads(DATA_FILE.read_text(encoding="utf-8"))


@app.post("/api/vehicles")
def save_vehicle(req: SaveVehicleRequest, x_niko_passcode: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    require_auth(x_niko_passcode)
    items = json.loads(DATA_FILE.read_text(encoding="utf-8")) if DATA_FILE.exists() else []
    items.insert(0, req.model_dump())
    DATA_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")
    return {"saved": True, "count": len(items)}


@app.get("/privacy-policy.html")
def serve_privacy() -> FileResponse:
    return FileResponse(APP_DIR / "privacy-policy.html")


@app.get("/bridge_ble_web.js")
def serve_ble_js() -> FileResponse:
    return FileResponse(APP_DIR / "bridge_ble_web.js", media_type="application/javascript")


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(APP_DIR / "index.html")
