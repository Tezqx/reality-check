"""Reality Check API.  Run:  python -m uvicorn app:app --port 8000   (from backend/)"""
import json
import math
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

from reality_check.checker import check_plan, check_reach, correct_plan
from reality_check.config import DEFAULT
from reality_check.evaluation import evaluate
from reality_check.explain import rephrase_with_ollama
from reality_check.export import to_krl, to_robot_frame
from reality_check.models import XY, CheckRequest, CheckResult, Plan, Scene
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


def _append_log_note(text: str):
    """A plain event in the decision log (e.g. 'start positions learned')."""
    entry = {"id": uuid.uuid4().hex[:8], "time": datetime.now().isoformat(timespec="milliseconds"),
             "plan": "plan", "source": "camera", "decision": "PLAN", "headline": text, "notifications": [],
             "checks": []}
    with _lock, LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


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
EMPTY_FILE = CAM_DIR / "empty_table_top.npy"
EMPTY_PX_FILE = CAM_DIR / "empty_table_corners_px.npy"
_VISION: dict = {}
_CAM = {"frame": None, "key": None}
_cam_lock = threading.Lock()


def _vision(mode: str):
    if mode not in _VISION:
        if mode == "tape":
            v = TapeVision(TapeLayout.load(CAM_DIR / "tape_layout.json"), hand_model=str(HAND_MODEL))
            v.blob_corners = False      # a real room has lots of white: only the 4 tape crosses make the table
            v.use_colours = False       # automatic mode (empty table + plan); manual colours via ?colours
            if EMPTY_FILE.exists():     # the empty-table photo survives a server restart
                try:
                    v.empty = np.load(EMPTY_FILE)
                    v.empty_px = np.load(EMPTY_PX_FILE) if EMPTY_PX_FILE.exists() else None
                except Exception:
                    v.empty = None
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
        auto = mode == "tape" and not colours
        if vf.calibrated and auto and v.empty is None:
            hint = "Table found. Clear the table and press 2. Table is empty"
        elif vf.calibrated and auto and getattr(v, "stale", False):
            hint = "The phone moved since the empty-table photo. Clear the table and press 2 again"
        elif vf.calibrated and auto and not STATE.get("learned"):
            hint = _learn_step(v, vf)
        elif vf.calibrated:
            out = run_check(STATE["plan"], vf.scene, log=False)
            key = (out["decision"], out["headline"])
            if key != _CAM["key"]:                       # log only when the decision changes
                out = run_check(STATE["plan"], vf.scene, log=True)
                _CAM["key"] = key
            _publish_camera(vf.scene, out)
            if auto and STATE.get("learned"):
                _plan_follows(vf)
        img = draw(frame.copy(), vf, out, STATE["plan"] if (STATE.get("learned") or not auto) else None)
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


LEARN_S = 2.0          # things must lie still this long (and no hand over the table) to become the plan


def _plan_follows(vf):
    """The plan follows the things. While a thing is being moved the check says FIX (small move: the robot
    corrects its path) or STOP (big move); once it has lain still for LEARN_S with no hand over the table,
    its new place becomes the plan (logged) and the check is GO again."""
    plan, now = STATE["plan"], time.time()
    rest = _CAM.setdefault("rest", {})
    moved = {}
    for name, o in vf.scene.objects.items():
        r = rest.get(name)
        if r is None or math.dist((o.x, o.y), r[:2]) > 15:
            rest[name] = (o.x, o.y, now)                  # (re)started moving
            continue
        p = plan.objects.get(name)
        if p is None or vf.scene.hands or now - r[2] < LEARN_S:
            continue
        off = math.dist((o.x, o.y), (p.x, p.y))
        if off > DEFAULT.go_mm:                     # any real move: the marks go with the thing
            moved[name] = (XY(x=o.x - p.x, y=o.y - p.y), off)
    if moved:
        STATE["plan"], _ = correct_plan(plan, {n: d for n, (d, _) in moved.items()})
        _CAM["key"] = None
        for n, (d, off) in moved.items():
            o = vf.scene.objects[n]
            _append_log_note(f"{n} now lies {off:.0f} mm from its old place, at ({o.x:.0f}, {o.y:.0f}) mm - "
                             f"new plan")


def _learn_step(v, vf) -> str:
    """No plan yet: the first stable arrangement on the table IS the plan. Smallest thing = part (it is
    picked up), largest = tray (it is placed into); anything else stays an obstacle."""
    things, now = v.last_things, time.time()
    if vf.scene.hands:
        _CAM["stable_since"] = None
        return "Hand over the table - waiting until it is gone to learn the start positions"
    if len(things) < 2:
        _CAM["stable_since"], _CAM["learn_prev"] = None, None
        return f"Put the part and the tray on the table (seen: {len(things)})"
    prev = _CAM.get("learn_prev")
    still = prev is not None and len(prev) == len(things) and all(
        min(math.dist(t[:2], p[:2]) for p in prev) < 15 for t in things)
    _CAM["learn_prev"] = things
    if not still or not _CAM.get("stable_since"):
        _CAM["stable_since"] = now
    left = LEARN_S - (now - _CAM["stable_since"])
    if left > 0:
        return f"Learning the start positions - keep still {left:.1f} s"
    by_size = sorted(things, key=lambda t: t[4])
    found = {"part": by_size[0], "tray": by_size[-1]}
    plan = STATE["plan"]
    deltas = {n: XY(x=found[n][0] - plan.objects[n].x, y=found[n][1] - plan.objects[n].y)
              for n in plan.objects if n in found}
    STATE["plan"], _ = correct_plan(plan, deltas)
    STATE["learned"] = True
    v.tracks = {k: t for k, t in v.tracks.items() if k[0] == "hand"}
    v.ident = {n: (f[0], f[1], v.last_t, f[4]) for n, f in found.items()}     # who is who, and how big
    _CAM["key"], _CAM["stable_since"], _CAM["learn_prev"] = None, None, None
    part, tray = found["part"], found["tray"]
    _append_log_note(f"start positions learned: part ({part[0]:.0f}, {part[1]:.0f}), "
                     f"tray ({tray[0]:.0f}, {tray[1]:.0f}) mm - this is the plan now")
    return "Start positions learned - this is the plan now"


@app.post("/api/plan/relearn")
def plan_relearn():
    """Forget the learned start positions; the next still arrangement on the table becomes the plan."""
    with _cam_lock:
        STATE["learned"] = False
        _CAM["stable_since"], _CAM["learn_prev"], _CAM["key"], _CAM["rest"] = None, None, None, {}
        if "tape" in _VISION:
            _VISION["tape"].ident = {}
    return {"ok": True}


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
        np.save(EMPTY_FILE, v.empty)
        np.save(EMPTY_PX_FILE, v.empty_px)
        STATE["learned"] = False
        _CAM["key"] = None
    return {"ok": True}


@app.post("/api/plan/from_camera")
def plan_from_camera():
    """'Teach by showing': whatever lies on the table now becomes the plan. The things are given the plan's
    object names by nearness (closest pairs first); every pick/place point taught on an object moves with it.
    Refused if a new point would be outside the robot's reach."""
    cam = STATE.get("camera")
    if not cam or (datetime.now() - datetime.fromisoformat(cam["time"])).total_seconds() > 3:
        raise HTTPException(400, "no fresh camera picture - is the phone running and the table found?")
    sc = cam["scene"]
    things = [(n, o["x"], o["y"]) for n, o in sc.get("objects", {}).items()] + \
             [(o["id"], o["x"], o["y"]) for o in sc.get("obstacles", [])]
    plan = STATE["plan"]
    if len(things) < len(plan.objects):
        raise HTTPException(400, f"put {len(plan.objects)} things on the table ({', '.join(plan.objects)}); "
                                 f"the camera sees {len(things)}")
    pairs = sorted((math.dist((x, y), (o.x, o.y)), name, i)
                   for name, o in plan.objects.items() for i, (_, x, y) in enumerate(things))
    chosen, used = {}, set()
    for _, name, i in pairs:
        if name not in chosen and i not in used:
            chosen[name], _ = i, used.add(i)
    deltas = {n: XY(x=things[i][1] - plan.objects[n].x, y=things[i][2] - plan.objects[n].y) for n, i in chosen.items()}
    new, _ = correct_plan(plan, deltas)
    bad = [c for c in check_reach(new, DEFAULT, set(deltas)) if c.status == "STOP"]
    if bad:
        raise HTTPException(400, "not reachable: " + bad[0].reason)
    STATE["plan"] = new
    with _cam_lock:                                  # re-match from scratch against the new plan
        v = _VISION.get("tape")
        if v is not None:
            v.tracks = {k: t for k, t in v.tracks.items() if k[0] == "hand"}
        _CAM["key"] = None
    return {"plan": new, "assigned": {n: things[i][0] for n, i in chosen.items()}}


@app.post("/api/plan/reset_default")
def plan_reset_default():
    STATE["plan"] = default_plan()
    return STATE["plan"]


@app.delete("/api/camera/empty")
def camera_empty_clear():
    with _cam_lock:
        _vision("tape").clear_empty()
        EMPTY_FILE.unlink(missing_ok=True)
        EMPTY_PX_FILE.unlink(missing_ok=True)
    return {"ok": True}


@app.post("/api/camera/corners/reset")
def corners_reset():
    with _cam_lock:
        _CAM["taps"] = []
        v = _vision("tape")
        v.locked, v.H = None, None
    return {"ok": True}


# ---- one-click demo: the server runs the 3D twin itself; the phone gets a QR code -------------------
ROOT = Path(__file__).resolve().parent.parent
_SIM = {"proc": None}


def start_sim(port: int = 8001) -> bool:
    """Start the MuJoCo twin (headless, streaming its picture to /live) unless it is already running."""
    import subprocess
    import sys as _sys
    p = _SIM["proc"]
    if p is not None and p.poll() is None:
        return False
    log = (ROOT / "backend" / "logs")
    log.mkdir(exist_ok=True)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    _SIM["proc"] = subprocess.Popen(
        [_sys.executable, str(ROOT / "sim" / "mujoco_cell.py"), "--follow-camera", "--headless", "--stream",
         "--backend", f"http://127.0.0.1:{port}"],
        cwd=str(ROOT), stdout=open(log / "sim.log", "w", encoding="utf-8"), stderr=subprocess.STDOUT,
        creationflags=flags)
    return True


def stop_sim():
    p = _SIM["proc"]
    if p is not None and p.poll() is None:
        p.terminate()


@app.post("/api/sim/start")
def sim_start():
    return {"started": start_sim(), "running": True}


def _lan_ip() -> str:
    import socket
    s_ = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s_.connect(("10.255.255.255", 1))          # no packet is sent: only picks the Wi-Fi interface
        return s_.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s_.close()


@app.get("/api/phone_url")
def phone_url():
    return {"url": f"https://{_lan_ip()}:8443/phone?live=1"}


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
    p = _SIM["proc"]
    return {"camera_age_s": age("overlay_t"), "sim_age_s": age("sim_frame_t"),
            "sim_process": None if p is None else ("running" if p.poll() is None else f"stopped ({p.returncode})"),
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
