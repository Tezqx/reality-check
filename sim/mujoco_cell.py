"""Reality Check in a free simulator: MuJoCo (pip install mujoco). No licence needed.

A 6-axis LBR-iisy-style arm (built from primitives, ~R930 reach) on a table with a part, a tray,
an obstacle box and a "hand". Before every motion the cell sends what it sees to the Reality Check
backend (POST /api/sim/cycle) and obeys: GO / FIX -> run the (corrected) plan, STOP -> hold.

Run (backend on :8000 first):
  python sim/mujoco_cell.py              interactive: double-click an object, Ctrl+Right-drag to move it
  python sim/mujoco_cell.py --demo       scripted demo: normal, tray +80 mm (FIX), box on path (detour +
                                         operator message), hand (STOP, resume)
  python sim/mujoco_cell.py --demo --headless --snapshots sim/export/shots   no window; saves PNGs

Frames: backend works in the TABLE frame (mm). Robot base = table (0, 350) = world origin.
  world_x = tx/1000, world_y = (ty-350)/1000, world_z = tz/1000 (table top at z=0).
"""
import argparse
import json
import math
import time
import ssl
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

BACKEND = "http://127.0.0.1:8000"
SPEED = 0.30          # m/s TCP speed
APPROACH = 0.12       # m above pick/place points
HOME_Z = 0.30
MONITOR_S = 0.2       # re-check period during motion
IDLE_CHECK_S = 0.5
# Cell geometry (table frame, mm). Replaced at start-up by the backend's /api/config, so a camera on a
# 1550x800 table and the simulator use the same table.
GEO = {"table_w": 1200.0, "table_h": 700.0, "base_x": 0.0, "base_y": 350.0}
PARK = {"box1": (1.40, 0.25), "hand": (1.40, -0.20), "part": (1.40, 0.0), "tray": (1.40, -0.1)}  # off-table

XML = """
<mujoco model="reality_check_cell">
  <option timestep="0.005" gravity="0 0 0"/>
  <visual><global offwidth="1280" offheight="720"/><headlight ambient=".45 .45 .45" diffuse=".6 .6 .6"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".16 .18 .21" rgb2=".2 .22 .25" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
    <material name="white" rgba=".93 .93 .92 1"/>
    <material name="orange" rgba="1 .42 .07 1"/>
    <material name="dark" rgba=".2 .21 .23 1"/>
  </asset>
  <worldbody>
    <light pos="0.5 -0.6 2.2" dir="0 0.3 -1" diffuse=".7 .7 .7"/>
    <geom name="floor" type="plane" size="4 4 .1" pos="0 0 -0.76" material="grid"/>
    <geom name="table" type="box" pos="0.6 0 -0.02" size="0.6 0.35 0.02" rgba=".33 .36 .4 1"/>
    <geom name="table_leg" type="box" pos="0.6 0 -0.39" size="0.5 0.28 0.35" rgba=".24 .26 .29 1"/>
    <geom name="staging" type="box" pos="1.40 0 -0.02" size="0.12 0.35 0.02" rgba=".22 .24 .27 1"/>
    <geom name="pole" type="cylinder" pos="-0.18 0.30 0.25" size="0.012 0.25" material="dark"/>
    <geom name="lamp" type="sphere" pos="-0.18 0.30 0.53" size="0.05" rgba=".5 .5 .5 1"/>

    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="0.095 0.06" pos="0 0 0.06" material="white"/>
      <body name="l1" pos="0 0 0.12">
        <joint name="j1" type="hinge" axis="0 0 1" damping="1"/>
        <geom type="cylinder" size="0.075 0.065" pos="0 0 0.065" material="orange"/>
        <body name="l2" pos="0 0 0.13">
          <joint name="j2" type="hinge" axis="0 1 0" damping="1"/>
          <geom type="sphere" size="0.07" material="orange"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.45" size="0.055" material="white"/>
          <body name="l3" pos="0 0 0.45">
            <joint name="j3" type="hinge" axis="0 1 0" damping="1"/>
            <geom type="sphere" size="0.06" material="orange"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.40" size="0.047" material="white"/>
            <body name="l4" pos="0 0 0.40">
              <joint name="j4" type="hinge" axis="0 0 1" damping="1"/>
              <geom type="sphere" size="0.05" material="orange"/>
              <body name="l5" pos="0 0 0">
                <joint name="j5" type="hinge" axis="0 1 0" damping="1"/>
                <geom type="capsule" fromto="0 0 0 0 0 0.08" size="0.04" material="white"/>
                <body name="l6" pos="0 0 0.08">
                  <joint name="j6" type="hinge" axis="0 0 1" damping="1"/>
                  <geom type="cylinder" size="0.042 0.012" pos="0 0 0.012" material="dark"/>
                  <geom type="box" size="0.008 0.03 0.03" pos="0.025 0 0.05" material="dark"/>
                  <geom type="box" size="0.008 0.03 0.03" pos="-0.025 0 0.05" material="dark"/>
                  <site name="tcp" pos="0 0 0.08" size="0.006" rgba="0 1 1 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <body name="part" mocap="true" pos="0.4 -0.15 0.02">
      <geom type="box" size="0.03 0.02 0.02" rgba=".8 .83 .86 1"/>
    </body>
    <body name="tray" mocap="true" pos="0.7 -0.2 0.01">
      <geom type="box" size="0.085 0.06 0.004" pos="0 0 -0.006" rgba=".25 .5 .85 1"/>
      <geom type="box" size="0.085 0.004 0.014" pos="0 0.058 0.008" rgba=".25 .5 .85 1"/>
      <geom type="box" size="0.085 0.004 0.014" pos="0 -0.058 0.008" rgba=".25 .5 .85 1"/>
      <geom type="box" size="0.004 0.06 0.014" pos="0.083 0 0.008" rgba=".25 .5 .85 1"/>
      <geom type="box" size="0.004 0.06 0.014" pos="-0.083 0 0.008" rgba=".25 .5 .85 1"/>
    </body>
    <body name="box1" mocap="true" pos="1.40 0.25 0.1">
      <geom type="box" size="0.045 0.045 0.1" rgba=".62 .42 .25 1"/>
    </body>
    <!-- operator's hand in a blue work glove, palm down, fingers spread (+y) -->
    <body name="hand" mocap="true" pos="1.40 -0.20 0.12">
      <geom type="box" size="0.045 0.05 0.012" pos="0 0 0" rgba=".2 .45 .85 1"/>
      <geom type="capsule" fromto="-0.033 0.05 0 -0.042 0.115 0" size="0.0095" rgba=".2 .45 .85 1"/>
      <geom type="capsule" fromto="-0.011 0.05 0 -0.012 0.13 0" size="0.0100" rgba=".2 .45 .85 1"/>
      <geom type="capsule" fromto="0.011 0.05 0 0.013 0.125 0" size="0.0100" rgba=".2 .45 .85 1"/>
      <geom type="capsule" fromto="0.033 0.05 0 0.045 0.105 0" size="0.0090" rgba=".2 .45 .85 1"/>
      <geom type="capsule" fromto="0.045 -0.01 0 0.085 0.04 0" size="0.0110" rgba=".2 .45 .85 1"/>
      <geom type="box" size="0.035 0.04 0.02" pos="0 -0.085 0" rgba=".85 .88 .9 1"/>
      <geom type="capsule" fromto="0 -0.12 0 0 -0.30 0.05" size="0.03" rgba=".85 .88 .9 1"/>
    </body>
  </worldbody>
</mujoco>
"""

COLORS = {"GO": (0.18, 0.75, 0.44, 1), "FIX": (0.94, 0.63, 0.13, 1), "STOP": (0.9, 0.28, 0.3, 1)}


# ---------------------------------------------------------------- frames
def to_table(p):
    return {"x": round(p[0] * 1000 + GEO["base_x"], 1), "y": round(p[1] * 1000 + GEO["base_y"], 1)}


def to_world(tx, ty, tz=0.0):
    return np.array([(tx - GEO["base_x"]) / 1000.0, (ty - GEO["base_y"]) / 1000.0, tz / 1000.0])


# ---------------------------------------------------------------- backend
def _ctx():
    """The phone server (https://127.0.0.1:8443) uses a self-signed certificate made for this laptop."""
    if BACKEND.startswith("https://127.0.0.1") or BACKEND.startswith("https://localhost"):
        c = ssl.create_default_context()
        c.check_hostname, c.verify_mode = False, ssl.CERT_NONE
        return c
    return None


def get(path):
    try:
        with urllib.request.urlopen(BACKEND + path, timeout=1.0, context=_ctx()) as r:
            return json.loads(r.read())
    except Exception:
        return None


def load_geometry():
    cfg = get("/api/config")
    if cfg:
        for k in GEO:
            GEO[k] = float(cfg[k])
    w, h = GEO["table_w"] / 1000, GEO["table_h"] / 1000
    off = (w - GEO["base_x"] / 1000) + 0.25                    # parking strip beyond the far table edge
    PARK.update({"box1": (off, 0.25), "hand": (off, -0.20), "part": (off, 0.05), "tray": (off, -0.05)})


def build_xml():
    """Table geom sized to the backend's table; robot base stays at the world origin."""
    w, h = GEO["table_w"] / 1000, GEO["table_h"] / 1000
    cx, cy = w / 2 - GEO["base_x"] / 1000, h / 2 - GEO["base_y"] / 1000
    px = PARK["box1"][0]
    x = XML.replace('<geom name="table" type="box" pos="0.6 0 -0.02" size="0.6 0.35 0.02"',
                    f'<geom name="table" type="box" pos="{cx} {cy} -0.02" size="{w / 2} {h / 2} 0.02"')
    x = x.replace('<geom name="table_leg" type="box" pos="0.6 0 -0.39" size="0.5 0.28 0.35"',
                  f'<geom name="table_leg" type="box" pos="{cx} {cy} -0.39" size="{w / 2 - 0.1} {h / 2 - 0.07} 0.35"')
    x = x.replace('<geom name="staging" type="box" pos="1.40 0 -0.02"', f'<geom name="staging" type="box" pos="{px} 0 -0.02"')
    for n, (bx, by) in PARK.items():                       # objects start in the parking strip
        if n in ("box1", "hand"):
            x = x.replace({"box1": 'name="box1" mocap="true" pos="1.40 0.25', "hand": 'name="hand" mocap="true" pos="1.40 -0.20'}[n],
                          f'name="{n}" mocap="true" pos="{bx} {by}')
    return x


def post(path, body):
    req = urllib.request.Request(BACKEND + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1.0, context=_ctx()) as r:
            return json.loads(r.read())
    except Exception as e:  # backend down -> treat as STOP (fail safe)
        return {"decision": "STOP", "headline": f"STOP — backend not reachable ({e})", "corrected_plan": None}


class Cell:
    def __init__(self):
        self.m = mujoco.MjModel.from_xml_string(build_xml())
        self.hidden = {"box1", "hand"}   # parked off the table: not reported to the backend
        self.d = mujoco.MjData(self.m)
        self.tcp = self.m.site("tcp").id
        self.lamp = self.m.geom("lamp").id
        self.mocap = {n: self.m.body(n).mocapid[0] for n in ("part", "tray", "box1", "hand")}
        self.box_half = self.m.geom_size[self.m.body("box1").geomadr[0]].copy()
        self.d.qpos[:] = [0.0, 0.5, 1.5, 0.0, 1.1, 0.0]
        mujoco.mj_forward(self.m, self.d)
        self.part_start = self.d.mocap_pos[self.mocap["part"]].copy()
        self.held = False
        self.decision, self.headline, self.result = None, "", None
        self.cycle_result = None  # the check that started the running cycle
        self._logged = None
        self.events = []   # (sim_time, decision, headline) for the test summary

    # ------------------------------------------------------------ perception (the "camera")
    def scene(self, frozen=None):
        mp = self.d.mocap_pos
        objs = frozen or {n: {**to_table(mp[self.mocap[n]]), "confidence": 1.0} for n in ("part", "tray")
                          if n not in self.hidden or (n == "part" and self.held)}
        b = mp[self.mocap["box1"]]
        obstacles = [] if "box1" in self.hidden else \
            [{"id": "box1", **to_table(b), "w": self.box_half[0] * 2000, "h": self.box_half[1] * 2000}]
        hands = [] if "hand" in self.hidden else [{**to_table(mp[self.mocap["hand"]]), "confidence": 1.0}]
        return {"objects": objs, "obstacles": obstacles, "hands": hands, "source": "mujoco"}

    def check(self, phase, frozen=None, plan=None):
        """plan=None: check the active plan (detours allowed). plan=<executing plan>: check it as-is while
        moving, so anything new on the route stops the robot instead of silently changing the route."""
        sc = self.scene(frozen)
        body = {"scene": sc, "phase": phase, "log": False}
        if plan is not None:
            body.update(plan=plan, allow_reroute=False)
        res = post("/api/sim/cycle", body)
        if plan is not None and res["decision"] != "STOP" and self.cycle_result:
            res = self.cycle_result  # executing plan still valid: keep showing the decision that started it
        key = (res["decision"], res["headline"])
        if key != self._logged and "backend not reachable" not in res["headline"]:
            post("/api/sim/cycle", {**body, "log": True})
            self._logged = key
            print(f"[{self.d.time:6.1f}s] {res['headline']}")
            for n in res.get("notifications") or []:
                print(f"           📣 to operator: {n}")
            self.events.append((round(self.d.time, 1), res["decision"], res["headline"]))
        self.decision, self.headline, self.result = res["decision"], res["headline"], res
        self.m.geom_rgba[self.lamp] = COLORS.get(res["decision"], (0.5, 0.5, 0.5, 1))
        return res

    # ------------------------------------------------------------ kinematics
    def ik(self, target, iters=60):
        jacp, jacr = np.zeros((3, self.m.nv)), np.zeros((3, self.m.nv))
        down = np.array([0.0, 0.0, -1.0])
        for _ in range(iters):
            mujoco.mj_forward(self.m, self.d)
            ep = target - self.d.site_xpos[self.tcp]
            z = self.d.site_xmat[self.tcp].reshape(3, 3)[:, 2]
            er = np.cross(z, down)
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
                break
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.tcp)
            J = np.vstack([jacp, 0.3 * jacr])
            e = np.hstack([ep, 0.3 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            self.d.qpos[:6] += np.clip(dq, -0.2, 0.2)
        mujoco.mj_forward(self.m, self.d)
        if self.held:
            self.d.mocap_pos[self.mocap["part"]] = self.d.site_xpos[self.tcp] - [0, 0, 0.0]

    def tcp_pos(self):
        return self.d.site_xpos[self.tcp].copy()

    def place(self, name, tx, ty):
        p = self.d.mocap_pos[self.mocap[name]]
        p[0], p[1] = to_world(tx, ty)[:2]
        self.hidden.discard(name)

    def park(self, name):
        p = self.d.mocap_pos[self.mocap[name]]
        p[0], p[1] = PARK[name]
        self.hidden.add(name)


# ---------------------------------------------------------------- robot program (generator, one yield per frame)
class Runner:
    def __init__(self, cell: Cell):
        self.c = cell
        self.paused = False
        self.running = False
        self.cycles = 0
        self.cycle_started = 0.0
        self.plan = None
        self.follow = False

    def move(self, target, dt):
        best, stalled = 1e9, 0.0
        while True:
            if not self.paused:
                p = self.c.tcp_pos()
                delta = target - p
                dist = np.linalg.norm(delta)
                if dist < 1e-3:
                    return
                # the simplified arm cannot always reach a point exactly (edge of its reach): when it stops getting
                # closer for 0.6 s, it goes on from where it is instead of freezing mid-cycle
                if dist < best - 5e-4:
                    best, stalled = dist, 0.0
                else:
                    stalled += dt
                    if stalled > 0.6:
                        if dist > 0.02:
                            print(f"[{self.c.d.time:6.1f}s] sim arm stops {dist * 1000:.0f} mm short of the target")
                        return
                step = min(dist, SPEED * dt)
                self.c.ik(p + delta / dist * step)
            yield

    def wait(self, s, dt):
        t = 0.0
        while t < s:
            if not self.paused:
                t += dt
            yield

    def cycle(self, res, dt):
        plan = res["corrected_plan"]
        self.plan = plan
        self.running, self.cycle_started = True, self.c.d.time
        for st in plan["steps"]:
            at = to_world(st["x"], st["y"], st["z"])
            if st["action"] == "move":          # detour via-point: pass through at transit height
                yield from self.move(at, dt)
                continue
            above = at + [0, 0, APPROACH]
            yield from self.move(above, dt)
            yield from self.move(at, dt)
            yield from self.wait(0.3, dt)
            if st["action"] == "pick":
                self.c.held = True
            elif st["action"] == "place":
                self.c.held = False
            yield from self.move(above, dt)
        h = plan["home"]
        yield from self.move(to_world(h["x"], h["y"]) + [0, 0, HOME_Z], dt)
        self.running = False
        self.cycles += 1
        print(f"[{self.c.d.time:6.1f}s] cycle {self.cycles} done")
        yield from self.wait(1.0, dt)
        if not self.follow:                     # twin mode: the camera says where the next part is
            self.c.d.mocap_pos[self.c.mocap["part"]] = self.c.part_start  # a new part arrives
        yield from self.wait(0.5, dt)


# ---------------------------------------------------------------- digital twin: mirror the real table
class CameraFollower:
    """Every FOLLOW_S, read what the real camera sees (GET /api/camera/scene) and put the simulated part,
    tray, box and hand in the same places. The simulated robot then checks and acts exactly as it would
    on the real table. No camera data for STALE_S -> everything is taken off the table -> STOP."""
    FOLLOW_S, STALE_S = 0.2, 1.5

    def __init__(self, cell: Cell, run: "Runner"):
        self.c, self.run = cell, run
        self.next, self.status = 0.0, "waiting for camera"

    def tick(self, t):
        if t < self.next:
            return
        self.next = t + self.FOLLOW_S
        st = get("/api/camera/scene") or {}
        sc = st.get("scene") or {}
        age = (datetime.now() - datetime.fromisoformat(st["time"])).total_seconds() if st.get("time") else 1e9
        if age > self.STALE_S:
            sc = {}
            self.status = "camera: no data" if not st else f"camera: last frame {age:.0f}s ago"
        else:
            self.status = (f"camera: {len(sc.get('objects', {}))} objects, {len(sc.get('obstacles', []))} obstacles, "
                           f"{len(sc.get('hands', []))} hands")
        objs = sc.get("objects", {})
        c = self.c
        if "tray" in objs:
            c.place("tray", objs["tray"]["x"], objs["tray"]["y"])
        else:
            c.park("tray")
        if not self.run.running and not c.held:          # the part only moves while the robot is not holding it
            if "part" in objs:
                c.place("part", objs["part"]["x"], objs["part"]["y"])
            else:
                c.park("part")
        obs = sc.get("obstacles") or []
        if obs:
            c.place("box1", obs[0]["x"], obs[0]["y"])
        else:
            c.park("box1")
        hands = sc.get("hands") or []
        if hands:
            c.place("hand", hands[0]["x"], hands[0]["y"])
        else:
            c.park("hand")


# ---------------------------------------------------------------- scripted demo (the 2.5-min pitch script)
def demo_script(cell: Cell, run: Runner):
    """Yields once per frame; changes the world at the right moments."""
    def until(cond):
        while not cond():
            yield

    yield from until(lambda: run.cycles >= 1)                    # 0:00 normal cycle -> GO
    cell.place("tray", 780, 150)                                  # 0:30 tray moved 80 mm -> FIX
    print("--- demo: tray moved 80 mm")
    yield from until(lambda: run.cycles >= 2)
    cell.place("box1", 590, 175)                                  # 1:15 box on path -> detour + operator msg
    print("--- demo: box dropped on the path")
    yield from until(lambda: run.cycles >= 3)
    cell.park("box1")
    print("--- demo: employee removed the box")
    yield from until(lambda: run.running)
    t0 = cell.d.time
    yield from until(lambda: cell.d.time - t0 > 1.2)
    cell.place("hand", 560, 330)                                  # 1:45 hand over table -> STOP, resume
    print("--- demo: hand over the table")
    t0 = cell.d.time
    yield from until(lambda: cell.d.time - t0 > 3.0)
    cell.park("hand")
    print("--- demo: hand left")
    yield from until(lambda: run.cycles >= 4)
    print("--- demo: finished")
    while True:
        yield "done"


# ---------------------------------------------------------------- main loop
def main():
    global BACKEND
    for stream in (sys.stdout, sys.stderr):      # any console: never crash on an emoji
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="run the scripted demo timeline")
    ap.add_argument("--headless", action="store_true", help="no window (for tests / CI)")
    ap.add_argument("--snapshots", type=str, default="", help="folder for PNG snapshots at key moments")
    ap.add_argument("--max-time", type=float, default=0, help="stop after this many sim seconds")
    ap.add_argument("--backend", default=BACKEND, help="e.g. https://127.0.0.1:8443 for the phone camera server")
    ap.add_argument("--stream", action="store_true",
                    help="send rendered 3D frames to the backend (shown in the web dashboard); use with --headless")
    ap.add_argument("--follow-camera", action="store_true",
                    help="digital twin: put part/tray/box/hand where the real camera sees them")
    a = ap.parse_args()
    BACKEND = a.backend.rstrip("/")
    load_geometry()
    print(f"backend {BACKEND}; table {GEO['table_w']:.0f}x{GEO['table_h']:.0f} mm, robot base at "
          f"({GEO['base_x']:.0f}, {GEO['base_y']:.0f})")

    cell, dt = Cell(), 1 / 60
    run = Runner(cell)
    follower = None
    if a.follow_camera:
        follower, run.follow = CameraFollower(cell, run), True
        cell.park("part")
        cell.park("tray")
    prog = None
    script = demo_script(cell, run) if a.demo else None
    next_check = 0.0
    shots = Path(a.snapshots) if a.snapshots else None
    renderer = None
    if shots:
        shots.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(cell.m, 720, 1280)
    shot_keys = set()
    streamer = {"r": mujoco.Renderer(cell.m, 450, 800), "next": 0.0} if a.stream else None

    def view_cam():
        cam = mujoco.MjvCamera()
        w = GEO["table_w"] / 1000
        cam.lookat[:] = [w / 2 - 0.15, 0.0, 0.1]
        cam.distance, cam.azimuth, cam.elevation = 1.1 + w, 140, -35
        return cam

    def stream():
        """POST a JPEG of the cell to /api/sim/frame ~7 times a second (real time)."""
        now = time.time()
        if not streamer or now < streamer["next"]:
            return
        streamer["next"] = now + 0.15
        import cv2
        mujoco.mj_forward(cell.m, cell.d)
        streamer["r"].update_scene(cell.d, camera=view_cam())
        img = cv2.cvtColor(streamer["r"].render(), cv2.COLOR_RGB2BGR)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        try:
            urllib.request.urlopen(urllib.request.Request(BACKEND + "/api/sim/frame", data=jpg.tobytes(),
                                   headers={"Content-Type": "image/jpeg"}), timeout=1.0, context=_ctx()).read()
        except Exception:
            pass

    def snapshot(tag):
        if not renderer or tag in shot_keys:
            return
        shot_keys.add(tag)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.5, -0.05, 0.1]
        cam.distance, cam.azimuth, cam.elevation = 2.1, 135, -32
        mujoco.mj_forward(cell.m, cell.d)        # moved mocap bodies (camera twin) need their poses updated
        renderer.update_scene(cell.d, camera=cam)
        img = renderer.render()
        try:
            from PIL import Image
            Image.fromarray(img).save(shots / f"{len(shot_keys):02d}_{tag}.png")
        except ImportError:
            np.save(shots / f"{len(shot_keys):02d}_{tag}.npy", img)

    def tick():
        nonlocal prog, next_check
        t = cell.d.time
        frozen = None
        if run.running:                 # objects as they were when the cycle started (the part may be in the gripper)
            frozen = run_frozen[0]
        if t >= next_check:
            if run.running:
                res = cell.check("monitor", frozen, plan=run.plan)
                run.paused = res["decision"] == "STOP"
                next_check = t + MONITOR_S
            elif prog is None:
                res = cell.check("start")
                if res["decision"] in ("GO", "FIX") and res.get("corrected_plan"):
                    run_frozen[0] = cell.scene()["objects"]
                    cell.cycle_result = res
                    prog = run.cycle(res, dt)
                next_check = t + IDLE_CHECK_S
        if prog is not None:
            try:
                next(prog)
            except StopIteration:
                prog = None
        if follower is not None:
            follower.tick(t)
        if script is not None:
            if next(script) == "done":
                return False
        detour = bool(run.running and run.plan and any(s["action"] == "move" for s in run.plan["steps"]))
        tag = f"{cell.decision}_{'paused' if run.paused else 'run'}_c{run.cycles}{'_detour' if detour else ''}"
        if detour and run.c.held:
            tag += "_carrying"
        snapshot(tag)
        stream()
        cell.d.time += dt
        return True

    run_frozen = [None]
    cam_setup = dict(lookat=[0.5, -0.05, 0.1], distance=2.1, azimuth=135, elevation=-32)

    if a.headless:
        while tick():
            if follower is not None or streamer:   # real time: the camera and the viewer live in real time
                time.sleep(dt)
            if a.max_time and cell.d.time > a.max_time:
                break
    else:
        with mujoco.viewer.launch_passive(cell.m, cell.d) as v:
            v.cam.lookat[:] = cam_setup["lookat"]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = (cam_setup["distance"], cam_setup["azimuth"],
                                                              cam_setup["elevation"])
            while v.is_running():
                t0 = time.time()
                with v.lock():
                    alive = tick()
                    mujoco.mj_forward(cell.m, cell.d)
                if hasattr(v, "set_texts"):
                    try:
                        v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                     "REALITY CHECK", f"{cell.decision or '...'}  {cell.headline[:90]}"
                                     + (f"\n{follower.status}" if follower else "")))
                    except Exception:
                        pass
                v.sync()
                if not alive:
                    script = None  # demo finished: keep the window open, stay interactive
                if a.max_time and cell.d.time > a.max_time:
                    break
                time.sleep(max(0.0, dt - (time.time() - t0)))

    print("\nSUMMARY: decisions seen in the simulator")
    for t, dec, head in cell.events:
        print(f"  {t:6.1f}s  {dec:4s}  {head}")
    print(f"  cycles completed: {run.cycles}")


if __name__ == "__main__":
    main()
