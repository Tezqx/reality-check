"""Reality Check bridge for KUKA iiQWorks.Sim 1.4 (Visual Components Revolution, Python 3).

HOW TO USE
  1. Start the backend:  python -m uvicorn app:app --app-dir backend --port 8000
  2. In iiQWorks.Sim build the cell (see sim/README.md): a robot (LBR iisy) at the world origin,
     components named  part, tray  (and optionally box1, box2 ... and hand).
  3. Select the robot -> Component Graph -> add Behavior "Python Script", paste this file, compile.
  4. Press Play. Before every motion the script sends the scene to Reality Check:
       GO / FIX -> the robot runs the (corrected) plan;  STOP -> the robot holds and re-checks.
     Drag the tray, drop a block named "box1" on the path, or a block named "hand" into the cell
     while it runs, and watch the decision change (also mirrored at http://127.0.0.1:8000,
     "Live from iiQWorks.Sim").

COORDINATES
  The backend works in a TABLE frame (mm, top-down). The robot base sits at table (0, 350).
  table (x, y) = world (x, y) - TABLE_ORIGIN. With the robot at the world origin,
  TABLE_ORIGIN = (0, -350) and the default plan (part at table (400,200), tray at (700,150))
  becomes part at world (400,-150), tray at world (700,-200).
"""
import json
import urllib.request

import vcCore as vc
import vcBehaviors as vc_beh
from vcHelpers.Robot import getRobot

# ---- settings ---------------------------------------------------------------------------
BACKEND_URL = "http://127.0.0.1:8000"
TABLE_ORIGIN = (0.0, -350.0)  # world XY (mm) of the table frame origin
TABLE_Z = 0.0                 # world Z of the work surface (top of the table)
APPROACH_MM = 150.0           # approach / retract height above each point
HOME_Z = 300.0                # Z above the table for the home pose
CYCLE_PAUSE_S = 2.0           # pause between cycles
RETRY_S = 0.4                 # re-check period while STOPped
DEFAULT_SIZE = 100.0          # obstacle size if the component has no Length/Width property
# -----------------------------------------------------------------------------------------

comp = vc.getComponent()
app = vc.getApplication()
world = vc.getWorld()
ms = app.MessageService

_last_said = None


def say(text):
  """Print only when the message changes (the loop re-checks often)."""
  global _last_said
  if text != _last_said:
    print("[RealityCheck] " + text)
    _last_said = text


def post(path, body):
  req = urllib.request.Request(BACKEND_URL + path, data=json.dumps(body).encode("utf-8"),
                               headers={"Content-Type": "application/json"})
  try:
    with urllib.request.urlopen(req, timeout=1.5) as r:
      return json.loads(r.read().decode("utf-8"))
  except Exception as e:
    say("backend not reachable at %s (%s) - holding" % (BACKEND_URL, e))
    return None


def to_table(x, y):
  return x - TABLE_ORIGIN[0], y - TABLE_ORIGIN[1]


def to_world(x, y):
  return x + TABLE_ORIGIN[0], y + TABLE_ORIGIN[1]


def prop(c, *names):
  for n in names:
    try:
      p = c.Properties[n]
      if p is not None:
        return float(p.Value)
    except Exception:
      pass
  return None


def find(prefix):
  for c in world.Components:
    if c.Name.lower() == prefix:
      return c
  for c in world.Components:
    if c.Name.lower().startswith(prefix):
      return c
  return None


def read_scene():
  """What the 'camera' sees: positions of the named components, in the table frame."""
  objects, obstacles, hands = {}, [], []
  for c in world.Components:
    if c == comp:
      continue
    name = c.Name.lower()
    p = c.WorldPositionMatrix.P
    x, y = to_table(p.X, p.Y)
    if name in ("part", "tray") or (name.startswith("part") and "part" not in objects) \
        or (name.startswith("tray") and "tray" not in objects):
      key = "part" if name.startswith("part") else "tray"
      objects[key] = {"x": round(x, 1), "y": round(y, 1), "confidence": 1.0}
    elif name.startswith("box") or name.startswith("obstacle"):
      w = prop(c, "Length", "SizeX", "Width") or DEFAULT_SIZE
      h = prop(c, "Width", "SizeY", "Length") or DEFAULT_SIZE
      obstacles.append({"id": c.Name, "x": round(x, 1), "y": round(y, 1), "w": w, "h": h})
    elif name.startswith("hand") or name.startswith("human"):
      hands.append({"x": round(x, 1), "y": round(y, 1), "confidence": 1.0})
  return {"objects": objects, "obstacles": obstacles, "hands": hands, "source": "iiqworks-sim"}


_last_logged = None


def check(phase, frozen_objects=None):
  """Send the scene; log to the backend only when the decision/reason changes."""
  global _last_logged
  scene = read_scene()
  if frozen_objects is not None:
    scene["objects"] = frozen_objects  # during motion the part is in the gripper
  res = post("/api/sim/cycle", {"scene": scene, "phase": phase, "log": False})
  if res is None:
    return None, scene
  key = (res["decision"], res["headline"])
  if key != _last_logged:
    post("/api/sim/cycle", {"scene": scene, "phase": phase, "log": True})
    _last_logged = key
  say(res["headline"])
  return res, scene


async def hold_until_clear(phase, frozen):
  """Monitor between motions: hands / obstacles pause the robot until the zone is clear."""
  while True:
    res, _ = check(phase, frozen)
    if res is not None and res["decision"] != "STOP":
      return
    await vc.delay(RETRY_S)


def world_container():
  return world.findBehavior(vc_beh.vcBehaviorType.COMPONENT_CONTAINER) if hasattr(world, "findBehavior") else None


async def OnRun():
  robot = getRobot()  # the robot component that owns this script
  if robot is None:
    ms.addError("Reality Check: add this script to the robot component (it needs a robot executor).")
    return
  part = find("part")
  part_start = part.PositionMatrix if part else None

  while True:
    res, scene = check("start")
    if res is None or res["decision"] == "STOP":
      await vc.delay(RETRY_S)
      continue

    plan = res["corrected_plan"]  # table frame; FIX already applied
    frozen = scene["objects"]
    print("[RealityCheck] %s -> running %s plan" % (res["decision"], "corrected" if res["decision"] == "FIX" else "original"))

    for step in plan["steps"]:
      x, y = to_world(step["x"], step["y"])
      z = TABLE_Z + step["z"]
      await hold_until_clear("step:%s approach" % step["id"], frozen)
      await robot.jointMoveToPosition(x, y, z + APPROACH_MM)
      await hold_until_clear("step:%s down" % step["id"], frozen)
      await robot.linearMoveToPosition(x, y, z)
      if step["action"] == "pick" and part:
        robot.graspComponent(part)
      elif step["action"] == "place" and part:
        cont = world_container()
        tray = find("tray")
        robot.releaseComponent(cont if cont else tray)
      await vc.delay(0.3)
      await robot.linearMoveToPosition(x, y, z + APPROACH_MM)

    hx, hy = to_world(plan["home"]["x"], plan["home"]["y"])
    await hold_until_clear("home", frozen)
    await robot.jointMoveToPosition(hx, hy, TABLE_Z + HOME_Z)
    print("[RealityCheck] cycle done")
    await vc.delay(CYCLE_PAUSE_S)

    # a new part arrives where the program expects it
    if part and part_start is not None:
      part.PositionMatrix = part_start
      part.update() if hasattr(part, "update") else None
