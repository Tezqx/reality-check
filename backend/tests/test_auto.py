"""Automatic mode: nothing is taught. Empty table first, then things appear; they are matched to the plan."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np

from reality_check.checker import check_plan
from reality_check.sample import default_plan
from reality_check.tape import TapeLayout, TapeVision
from test_tape import CORNERS, IMG_PTS, TABLE_PTS, _busy_table, render

PLAN = default_plan()
EXPECTED = {n: (o.x, o.y) for n, o in PLAN.objects.items()}      # part (400, 200), tray (700, 150)


def _ready(seed=41):
    """Calibrated (4 taps) + empty table remembered. Returns vision, the cloth, the corner taps."""
    cloth = _busy_table(seed)
    v = TapeVision(TapeLayout(colors={"corner": [0, 0, 240], "part": None, "tray": None, "box": None}))
    M = cv2.getPerspectiveTransform(TABLE_PTS, IMG_PTS)
    empty = render(CORNERS + cloth, seed=seed)
    v.lock_corners(empty, [cv2.perspectiveTransform(np.float32([[[x, y]]]), M)[0, 0] for x, y in v.tape.corners])
    assert v.process(empty, 0.0, EXPECTED).calibrated
    assert v.set_empty(empty)
    return v, cloth


def _run(v, frame, t0, n=4):
    for i in range(n):                         # a few video frames, like the phone sends
        vf = v.process(frame, t0 + 0.15 * i, EXPECTED)
    return vf


def test_empty_table_has_nothing_on_it():
    v, cloth = _ready()
    vf = _run(v, render(CORNERS + cloth, seed=41), 1.0)
    assert vf.scene.objects == {} and vf.scene.obstacles == []


def test_things_found_without_teaching_and_matched_to_plan():
    v, cloth = _ready()
    things = [("blue", 430, 220, 50, 50, 15),          # 36 mm from where the plan wants the part
              ("green", 700, 150, 120, 80, 0),         # tray exactly in place
              ("yellow", 900, 480, 70, 60, 0)]         # something nobody told us about
    vf = _run(v, render(CORNERS + cloth + things, seed=41), 1.0)
    sc = vf.scene
    assert set(sc.objects) == {"part", "tray"}, sc
    ep = math.dist((sc.objects["part"].x, sc.objects["part"].y), (430, 220))
    et = math.dist((sc.objects["tray"].x, sc.objects["tray"].y), (700, 150))
    print(f"auto mode: part error {ep:.1f} mm, tray error {et:.1f} mm, obstacles {[(o.id, round(o.x), round(o.y), o.w, o.h) for o in sc.obstacles]}")
    assert ep < 6 and et < 6
    assert len(sc.obstacles) == 1 and math.dist((sc.obstacles[0].x, sc.obstacles[0].y), (900, 480)) < 8
    assert 50 < sc.obstacles[0].w < 100
    assert check_plan(PLAN, sc).decision == "FIX"         # part moved 36 mm -> corrected plan


def test_part_moved_too_far_is_not_guessed():
    """The part lies 250 mm away: we do not pretend it is the part -> part missing + an unknown thing -> STOP."""
    v, cloth = _ready()
    things = [("blue", 650, 400, 50, 50, 0), ("green", 700, 150, 120, 80, 0)]
    sc = _run(v, render(CORNERS + cloth + things, seed=41), 1.0).scene
    assert "part" not in sc.objects and len(sc.obstacles) == 1
    assert check_plan(PLAN, sc).decision == "STOP"


def test_light_change_is_not_an_object():
    """Phone auto-exposure makes the whole picture 12% brighter: no fake things."""
    v, cloth = _ready()
    f = render(CORNERS + cloth + [("blue", 400, 200, 50, 50, 0), ("green", 700, 150, 120, 80, 0)], seed=41)
    f = np.clip(f.astype(np.float32) * 1.12 + 6, 0, 255).astype(np.uint8)
    sc = _run(v, f, 1.0).scene
    assert set(sc.objects) == {"part", "tray"} and sc.obstacles == [], sc
    assert check_plan(PLAN, sc).decision == "GO"


def test_handheld_camera_auto_mode():
    """The phone moves after the empty photo: the table is tracked, nothing fake appears, the part is still right."""
    v, cloth = _ready()
    things = [("blue", 400, 200, 50, 50, 0), ("green", 700, 150, 120, 80, 0)]
    for k, (dx, dy, tilt) in enumerate([(20, -12, 8), (-35, 18, -15)]):
        moved = IMG_PTS + np.float32([[dx, dy], [dx, dy + tilt], [dx, dy - tilt], [dx, dy]])
        vf = _run(v, render(CORNERS + cloth + things, seed=41, img_pts=moved), 1.0 + k)
        assert vf.calibrated, v.track_info
        sc = vf.scene
        assert set(sc.objects) == {"part", "tray"} and sc.obstacles == [], (k, sc)
        assert math.dist((sc.objects["part"].x, sc.objects["part"].y), (400, 200)) < 6


def test_plan_from_camera_endpoint():
    """Things put anywhere -> 'use the table as the plan' -> the plan moves to them -> GO; then moving one -> FIX."""
    from datetime import datetime
    from fastapi.testclient import TestClient
    import app as server
    from reality_check.models import Scene
    cl = TestClient(server.app)
    saved = server.STATE["plan"]
    try:
        server.STATE["plan"] = default_plan()
        scene = {"objects": {}, "obstacles": [{"id": "thing9", "x": 262, "y": 152, "w": 60, "h": 60},
                                              {"id": "thing7", "x": 781, "y": 215, "w": 120, "h": 90}],
                 "hands": [], "source": "camera"}
        server.STATE["camera"] = {"time": datetime.now().isoformat(), "scene": scene, "result": {}}
        r = cl.post("/api/plan/from_camera")
        assert r.status_code == 200, r.text
        assert r.json()["assigned"] == {"part": "thing9", "tray": "thing7"}
        p = server.STATE["plan"]
        assert (p.objects["part"].x, p.objects["part"].y) == (262, 152)
        pick = [s for s in p.steps if s.action == "pick"][0]
        assert (pick.x, pick.y) == (262, 152)
        sc = Scene(objects={"part": {"x": 262, "y": 152}, "tray": {"x": 781, "y": 215}})
        assert check_plan(p, sc).decision == "GO"
        sc.objects["tray"].x += 40
        assert check_plan(p, sc).decision == "FIX"
        server.STATE["camera"]["scene"]["obstacles"] = scene["obstacles"][:1]
        assert cl.post("/api/plan/from_camera").status_code == 400       # only one thing on the table
    finally:
        server.STATE["plan"] = saved


def test_start_positions_become_the_plan():
    """No plan positions to aim at: the first still arrangement on the table is learned as the plan
    (smallest thing = part, largest = tray); then moving the part 40 mm -> FIX."""
    from types import SimpleNamespace
    import app as server
    from reality_check.models import Scene
    saved = server.STATE["plan"], server.STATE.get("learned")
    try:
        server.STATE["plan"], server.STATE["learned"] = default_plan(), False
        v = SimpleNamespace(last_things=[(262, 152, 60, 60, 3600), (781, 215, 150, 110, 16500)], tracks={})
        vf = SimpleNamespace(scene=Scene())
        server._CAM.update(stable_since=None, learn_prev=None)
        assert "keep still" in server._learn_step(v, vf)
        server._CAM["stable_since"] -= 3                     # 3 s later, nothing moved
        assert "learned" in server._learn_step(v, vf)
        p = server.STATE["plan"]
        assert server.STATE["learned"]
        assert (p.objects["part"].x, p.objects["part"].y) == (262, 152)
        assert (p.objects["tray"].x, p.objects["tray"].y) == (781, 215)
        sc = Scene(objects={"part": {"x": 302, "y": 152}, "tray": {"x": 781, "y": 215}})
        assert check_plan(p, sc).decision == "FIX"
        hand = SimpleNamespace(scene=Scene(hands=[{"x": 500, "y": 300}]))
        server.STATE["learned"] = False
        assert "Hand" in server._learn_step(v, hand)          # never learns while a hand is over the table
    finally:
        server.STATE["plan"], server.STATE["learned"] = saved
