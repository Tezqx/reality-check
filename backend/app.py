"""Reality Check API.  Run:  python -m uvicorn app:app --port 8000   (from backend/)"""
import json
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import base64
import time

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from reality_check.checker import check_plan
from reality_check.config import DEFAULT
from reality_check.evaluation import evaluate
from reality_check.explain import rephrase_with_ollama
from reality_check.export import to_krl, to_robot_frame
from reality_check.models import CheckRequest, CheckResult, Plan, Scene
from reality_check.sample import default_plan
from reality_check.tape import TapeLayout, TapeVision, sample_color
from reality_check.vision import Layout, TableVision, draw

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT.parent / "frontend"
LOG_FILE = ROOT / "logs" / "checks.jsonl"
LOG_FILE.parent.mkdir(exist_ok=True)

app = FastAPI(title="Reality Check")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_lock = threading.Lock()
STATE = {"plan": default_plan(), "sim": None}  # active plan; last cycle reported by iiQWorks.Sim


def write_log(plan: Plan, scene: Scene, res: CheckResult) -> dict:
    entry = {
        "id": uuid.uuid4().hex[:8],
        "time": datetime.now().isoformat(timespec="milliseconds"),
        "plan": plan.name,
        "source": scene.source,
        "decision": res.decision,
        "headline": res.headline,
        "notifications": res.notifications,
        "check_ms": res.check_ms,
        "checks": [{"assumption": c.assumption, "expected": c.expected, "observed": c.observed,
                    "decision": c.status, "reason": c.reason} for c in res.checks],
    }
    with _lock, LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def run_check(plan: Plan, scene: Scene, explain_llm=False, log=True, allow_reroute=True) -> dict:
    res = check_plan(plan, scene, DEFAULT, allow_reroute=allow_reroute)
    if explain_llm:
        msg = rephrase_with_ollama(res.headline, res.explanation)
        if msg:
            res.operator_action = msg
    out = res.model_dump()
    out["log_entry"] = write_log(plan, scene, res) if log else None
    return out


@app.get("/api/config")
def get_config():
    return DEFAULT.as_dict()


@app.get("/api/plan")
def get_plan() -> Plan:
    return STATE["plan"]


@app.put("/api/plan")
def put_plan(plan: Plan) -> Plan:
    STATE["plan"] = plan
    return plan


@app.post("/api/plan/reset")
def reset_plan() -> Plan:
    STATE["plan"] = default_plan()
    return STATE["plan"]


@app.post("/api/check")
def check(req: CheckRequest):
    return run_check(req.plan, req.scene, req.explain_llm, req.log, req.allow_reroute)


@app.get("/api/log")
def get_log(limit: int = Query(50, ge=1, le=1000)):
    if not LOG_FILE.exists():
        return []
    lines = LOG_FILE.read_text(encoding="utf-8").splitlines()[-limit:]
    return [json.loads(x) for x in reversed(lines)]


@app.delete("/api/log")
def clear_log():
    LOG_FILE.write_text("", encoding="utf-8")
    return {"cleared": True}


@app.get("/api/metrics")
def metrics(n: int = 20, seed: int = 7, noise_mm: float = 1.0):
    return evaluate(n=n, seed=seed, noise_mm=noise_mm)


class ExportRequest(BaseModel):
    plan: Plan
    decision: str = "GO"


@app.post("/api/export/krl", response_class=PlainTextResponse)
def export_krl(req: ExportRequest):
    return to_krl(req.plan, req.decision)


@app.post("/api/export/json")
def export_json(req: ExportRequest):
    return to_robot_frame(req.plan)


# ---- iiQWorks.Sim bridge --------------------------------------------------------------
# The bridge script inside Sim posts the scene it sees (component positions, table frame)
# before every motion. Sim plays the role of camera + robot.

class SimCycle(BaseModel):
    scene: Scene
    phase: str = "start"      # start | monitor | step:<id> | done
    log: bool = True
    plan: Optional[Plan] = None   # while moving: the plan being executed (checked as-is, no reroute)
    allow_reroute: bool = True


@app.post("/api/sim/cycle")
def sim_cycle(req: SimCycle):
    if req.scene.source in ("sim", "browser", ""):
        req.scene.source = "iiqworks-sim"
    plan = req.plan or STATE["plan"]
    out = run_check(plan, req.scene, log=req.log, allow_reroute=req.allow_reroute)
    out["robot_frame_plan"] = to_robot_frame(Plan(**out["corrected_plan"])) if out["corrected_plan"] else None
    STATE["sim"] = {"time": datetime.now().isoformat(timespec="milliseconds"), "phase": req.phase,
                    "scene": req.scene.model_dump(), "result": out}
    return out


@app.get("/api/sim/state")
def sim_state():
    return STATE["sim"] or {}


# ---- camera ---------------------------------------------------------------------------
# camera/rc_camera.py posts the scene it sees (ArUco markers -> table mm) a few times a second.

class CameraScene(BaseModel):
    scene: Scene
    log: bool = False


@app.post("/api/camera/scene")
def camera_scene(req: CameraScene):
    req.scene.source = "camera"
    out = run_check(STATE["plan"], req.scene, log=req.log)
    _publish_camera(req.scene, out)
    return out


def _publish_camera(scene: Scene, out: dict):
    now = datetime.now()
    STATE["camera"] = {"time": now.isoformat(timespec="milliseconds"), "scene": scene.model_dump(),
                       "result": out}
    sim = STATE.get("sim")
    sim_age = (now - datetime.fromisoformat(sim["time"])).total_seconds() if sim else 1e9
    if sim_age > 2.0 or sim.get("phase") == "camera":   # no simulator running -> the web UI shows the camera
        STATE["sim"] = {**STATE["camera"], "phase": "camera"}


@app.get("/api/camera/scene")
def camera_state():
    return STATE.get("camera") or {}


# ---- phone camera (browser page /phone sends JPEG frames; vision runs here) -------------
CAM_DIR = ROOT.parent / "camera"
HAND_MODEL = CAM_DIR / "hand_landmarker.task"
_VISION: dict = {}
_CAM = {"frame": None, "key": None}
_cam_lock = threading.Lock()


def _vision(mode: str):
    if mode not in _VISION:
        if mode == "tape":
            v = TapeVision(TapeLayout.load(CAM_DIR / "tape_layout.json"), hand_model=str(HAND_MODEL))
            v.blob_corners = False      # a real room has lots of white: only the 4 tape crosses make the table
            v.use_colours = False       # automatic mode (empty table + plan); manual colours via ?colours
            _VISION[mode] = v
        else:
            _VISION[mode] = TableVision(Layout.load(CAM_DIR / "layout.json"), hand_model=str(HAND_MODEL))
    return _VISION[mode]


@app.post("/api/camera/frame")
async def camera_frame(request: Request, mode: str = "tape", colours: bool = False):
    frame = cv2.imdecode(np.frombuffer(await request.body(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "not an image")
    with _cam_lock:
        v = _vision(mode)
        if mode == "tape":       # automatic mode matches what it finds to where the plan expects things
            v.use_colours = colours
            exp = {n: (o.x, o.y) for n, o in STATE["plan"].objects.items()}
            vf = v.process(frame, time.monotonic(), expected=exp)
        else:
            vf = v.process(frame, time.monotonic())
        _CAM["frame"], _CAM["mode"] = frame, mode
        out = None
        hint = None
        if vf.calibrated and mode == "tape" and v.empty is None and not colours:
            hint = "Table found. Clear the table and press 2. Table is empty"
        elif vf.calibrated:
            out = run_check(STATE["plan"], vf.scene, log=False)
            key = (out["decision"], out["headline"])
            if key != _CAM["key"]:                       # log only when the decision changes
                out = run_check(STATE["plan"], vf.scene, log=True)
                _CAM["key"] = key
            _publish_camera(vf.scene, out)
        img = draw(frame.copy(), vf, out, STATE["plan"])
        for k, (tx, ty) in enumerate(_CAM.get("taps") or []):          # corners found/tapped so far
            cv2.circle(img, (int(tx), int(ty)), 22, (0, 230, 255), 3)
            cv2.putText(img, str(k + 1), (int(tx) + 24, int(ty) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 230, 255), 2)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    _CAM["overlay"], _CAM["overlay_t"] = jpg.tobytes(), time.time()
    _CAM["calibrated"] = vf.calibrated
    _CAM["hint"] = (out["headline"] if out else hint or ("Table lost - point the camera back at the table"
                    if getattr(v, "locked", None) is not None else "Looking for the 4 tape crosses"))
    return {"calibrated": vf.calibrated, "corners_seen": vf.corners_seen, "hands": v.hand_status,
            "decision": out["decision"] if out else None, "headline": out["headline"] if out else hint or
            ("Table lost - point the camera back at the table" if getattr(v, "locked", None) is not None
             else "Looking for the 4 tape crosses - show the whole table (or press 1. Find corners)"),
            "tracking": getattr(v, "track_info", ""),
            "auto": getattr(v, "empty", None) is not None,
            "notifications": out["notifications"] if out else [], "scene": vf.scene.model_dump(),
            "overlay": "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()}


class Teach(BaseModel):
    name: str          # corner | part | tray | box
    x: int             # pixel in the last frame
    y: int


@app.post("/api/camera/teach")
def camera_teach(req: Teach):
    with _cam_lock:
        frame = _CAM["frame"]
        if frame is None:
            raise HTTPException(400, "no frame yet")
        v = _vision("tape")
        if req.name not in v.tape.colors:
            raise HTTPException(400, f"unknown colour slot {req.name}")
        v.tape.colors[req.name] = sample_color(frame, req.x, req.y)
        v.tape.save(CAM_DIR / "tape_layout.json")
        if req.name == v.tape.corner_color:
            v.H = None
        return {"name": req.name, "hsv": v.tape.colors[req.name]}


class Tap(BaseModel):
    x: int
    y: int


@app.post("/api/camera/corner_tap")
def corner_tap(req: Tap):
    """Tap the 4 corner marks one after another (busy tablecloth: no automatic search)."""
    with _cam_lock:
        if _CAM["frame"] is None:
            raise HTTPException(400, "no frame yet")
        taps = _CAM.setdefault("taps", [])
        taps.append((req.x, req.y))
        if len(taps) < 4:
            return {"taps": len(taps), "locked": False}
        v = _vision("tape")
        pts = v.lock_corners(_CAM["frame"], taps)
        _CAM["taps"] = []
        return {"taps": 4, "locked": True, "corners_px": pts.round(1).tolist()}


@app.post("/api/camera/auto_corners")
def auto_corners():
    """Find the tape crosses automatically; the confident ones count as taps, the user taps the rest."""
    with _cam_lock:
        if _CAM["frame"] is None:
            raise HTTPException(400, "no frame yet")
        v = _vision("tape")
        v.locked, v.H = None, None
        locked, pts = v.auto_corners(_CAM["frame"])
        _CAM["taps"] = [] if locked else [(float(p[0]), float(p[1])) for p in pts]
        return {"locked": locked, "found": 4 if locked else len(pts)}


@app.post("/api/camera/empty")
def camera_empty():
    """Automatic mode, step 1: the table is empty now - remember it. Afterwards everything new is found alone."""
    with _cam_lock:
        if _CAM["frame"] is None:
            raise HTTPException(400, "no frame yet")
        v = _vision("tape")
        if v.H is None:
            raise HTTPException(400, "find the table corners first")
        v.set_empty(_CAM["frame"])
        _CAM["key"] = None
    return {"ok": True}


@app.delete("/api/camera/empty")
def camera_empty_clear():
    with _cam_lock:
        _vision("tape").clear_empty()
    return {"ok": True}


@app.post("/api/camera/corners/reset")
def corners_reset():
    with _cam_lock:
        _CAM["taps"] = []
        v = _vision("tape")
        v.locked, v.H = None, None
    return {"ok": True}


@app.get("/live")
def live_page():
    return FileResponse(Path(__file__).resolve().parent.parent / "frontend" / "live.html")


@app.get("/api/camera/raw.jpg")
def camera_raw():
    """Last frame exactly as the phone sent it (for tuning the cross finder)."""
    if _CAM.get("frame") is None:
        raise HTTPException(404, "no camera frame yet")
    ok, jpg = cv2.imencode(".jpg", _CAM["frame"], [cv2.IMWRITE_JPEG_QUALITY, 92])
    return Response(jpg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/camera/overlay.jpg")
def camera_overlay():
    """Last annotated camera frame (for the laptop dashboard)."""
    if not _CAM.get("overlay"):
        raise HTTPException(404, "no camera frame yet")
    return Response(_CAM["overlay"], media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/sim/frame")
async def sim_frame_put(request: Request):
    """The simulator posts a rendered JPEG of the 3D cell a few times a second."""
    _CAM["sim_frame"], _CAM["sim_frame_t"] = await request.body(), time.time()
    return {"ok": True}


@app.get("/api/sim/frame.jpg")
def sim_frame_get():
    if not _CAM.get("sim_frame"):
        raise HTTPException(404, "no simulator frame yet")
    return Response(_CAM["sim_frame"], media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/live/status")
def live_status():
    now = time.time()
    age = lambda k: round(now - _CAM[k], 1) if _CAM.get(k) else None
    v = _VISION.get("tape")
    return {"camera_age_s": age("overlay_t"), "sim_age_s": age("sim_frame_t"),
            "calibrated": bool(_CAM.get("calibrated")), "auto": bool(v is not None and v.empty is not None),
            "camera_says": _CAM.get("hint", "")}


@app.get("/phone")
def phone_page():
    return FileResponse(FRONTEND / "camera.html")


# ---- frontend -------------------------------------------------------------------------
if FRONTEND.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @app.get("/")
    def index():
        return FileResponse(FRONTEND / "index.html")
