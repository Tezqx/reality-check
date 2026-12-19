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
