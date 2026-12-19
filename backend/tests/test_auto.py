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
        v = SimpleNamespace(last_things=[(262, 152, 60, 60, 3600), (781, 215, 150, 110, 16500)], tracks={}, last_t=0.0)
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


def test_part_and_tray_are_followed_when_moved():
    """After learning, the tray is pushed 300 mm in small steps: it stays 'tray' all the way. The part is
    lifted (gone 2 s) and put down 350 mm away: recognised again by its size."""
    v, cloth = _ready()
    part, tray = ("blue", 400, 200, 50, 50, 0), ("green", 700, 150, 120, 80, 0)
    _run(v, render(CORNERS + cloth + [part, tray], seed=41), 1.0)
    v.ident = {"part": (400, 200, v.last_t, 2500), "tray": (700, 150, v.last_t, 9600)}
    t = 2.0
    for k in range(1, 6):                                   # tray pushed 60 mm per frame
        tr = ("green", 700 + 60 * k, 150 + 20 * k, 120, 80, 0)
        sc = v.process(render(CORNERS + cloth + [part, tr], seed=41), t, EXPECTED).scene
        t += 0.15
        assert "tray" in v.ident and abs(v.ident["tray"][0] - (700 + 60 * k)) < 8, (k, v.ident)
    tr = ("green", 1000, 250, 120, 80, 0)
    sc = _run(v, render(CORNERS + cloth + [tr], seed=41), t).scene      # part lifted off the table
    assert "part" not in sc.objects
    t += 2.0
    sc = _run(v, render(CORNERS + cloth + [("blue", 650, 520, 50, 50, 0), tr], seed=41), t).scene
    assert "part" in sc.objects and math.dist((sc.objects["part"].x, sc.objects["part"].y), (650, 520)) < 8
    assert math.dist((sc.objects["tray"].x, sc.objects["tray"].y), (1000, 250)) < 8
    assert sc.obstacles == []


def test_plan_follows_a_thing_that_came_to_rest():
    """Moved 250 mm and left there: STOP while it is fresh, new plan after 2 s at rest (logged); a 40 mm move
    at rest follows as well; a 3 mm wobble does not."""
    from types import SimpleNamespace
    import app as server
    from reality_check.models import Scene
    saved = server.STATE["plan"], server.STATE.get("learned")
    try:
        server.STATE["plan"], server.STATE["learned"] = default_plan(), True
        server._CAM["rest"] = {}
        vf = SimpleNamespace(scene=Scene(objects={"part": {"x": 400, "y": 200}, "tray": {"x": 950, "y": 150}}))
        server._plan_follows(vf)
        assert server.STATE["plan"].objects["tray"].x == 700             # just moved: not yet
        server._CAM["rest"] = {n: (x, y, t - 3) for n, (x, y, t) in server._CAM["rest"].items()}
        server._plan_follows(vf)
        assert server.STATE["plan"].objects["tray"].x == 950             # at rest 2 s+: the plan follows
        place = [s for s in server.STATE["plan"].steps if s.action == "place"][0]
        assert place.x == 950 + (default_plan().steps[1].x - 700)
        vf2 = SimpleNamespace(scene=Scene(objects={"part": {"x": 440, "y": 200}, "tray": {"x": 950, "y": 150}}))
        server._CAM["rest"] = {"part": (440, 200, 0.0), "tray": (950, 150, 0.0)}
        server._plan_follows(vf2)
        assert server.STATE["plan"].objects["part"].x == 440             # 40 mm at rest: follows too
        server._CAM["rest"] = {"part": (443, 200, 0.0), "tray": (950, 150, 0.0)}
        vf3 = SimpleNamespace(scene=Scene(objects={"part": {"x": 443, "y": 200}, "tray": {"x": 950, "y": 150}}))
        server._plan_follows(vf3)
        assert server.STATE["plan"].objects["part"].x == 440             # 3 mm: inside GO, plan unchanged
    finally:
        server.STATE["plan"], server.STATE["learned"] = saved


def test_glare_on_a_plastic_cover_is_not_a_thing():
    """A soft white reflection appears (lamp on a plastic cover): no thing. A coloured part is still found."""
    v, cloth = _ready()
    f = render(CORNERS + cloth + [("blue", 400, 200, 50, 50, 0)], seed=41).astype(np.float32)
    yy, xx = np.mgrid[0:f.shape[0], 0:f.shape[1]]
    glow = np.exp(-(((xx - 850) / 160.0) ** 2 + ((yy - 470) / 110.0) ** 2))[..., None] * 0.75
    f = (f * (1 - glow) + 250 * glow).clip(0, 255).astype(np.uint8)
    sc = _run(v, f, 1.0).scene
    assert sc.obstacles == [], sc.obstacles
    assert "part" in sc.objects


def test_phone_moved_since_the_empty_photo_asks_for_a_new_one():
    v, cloth = _ready()
    assert not v.empty_is_stale((720, 1280))
    c = IMG_PTS.mean(axis=0)
    moved = (c + (IMG_PTS - c) * 0.78).astype(np.float32)          # phone lifted higher: table looks smaller
    f = render(CORNERS + cloth, seed=41, img_pts=moved)
    M = cv2.getPerspectiveTransform(TABLE_PTS, moved)
    v.locked = None
    v.lock_corners(f, [cv2.perspectiveTransform(np.float32([[[x, y]]]), M)[0, 0] for x, y in v.tape.corners])
    vf = v.process(f, 5.0, EXPECTED)
    assert v.stale and vf.scene.obstacles == [] and vf.scene.objects == {}
    assert v.set_empty(f) and not v.empty_is_stale(f.shape)
