"""Camera pipeline on synthetic images: markers drawn on a top-down table, warped into a tilted camera view
with blur and noise. We know the true positions, so we can measure the error in mm."""
import math

import cv2
import numpy as np
import pytest

from reality_check.checker import check_plan
from reality_check.sample import default_plan
from reality_check.vision import DICTS, Layout, TableVision, draw

LAY = Layout()
ARU = cv2.aruco.getPredefinedDictionary(DICTS[LAY.dictionary])
# where the 4 table corners land in a 1280x720 camera image (camera looking down at an angle)
IMG_PTS = np.float32([[170, 110], [1140, 80], [1240, 660], [50, 690]])
TABLE_PTS = np.float32([[0, 0], [1200, 0], [1200, 700], [0, 700]])


def render(things, size_mm=60.0, noise=4.0, seed=0):
    """things: list of (marker_id, x_mm, y_mm, angle_deg). Returns a 1280x720 BGR camera frame."""
    s = 2.0                                                   # px per mm in the top-down image
    top = np.full((int(700 * s), int(1200 * s)), 200, np.uint8)
    rng = np.random.default_rng(seed)
    top = cv2.add(top, rng.integers(0, 25, top.shape, dtype=np.uint8))   # table texture
    for mid, x, y, ang in things:
        side = int(size_mm * s)
        pad = int(8 * s)
        m = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(ARU, mid, side), pad, pad, pad, pad,
                               cv2.BORDER_CONSTANT, value=255)
        c = (m.shape[1] / 2, m.shape[0] / 2)
        A = cv2.getRotationMatrix2D(c, ang, 1.0)
        A[:, 2] += [x * s - c[0], y * s - c[1]]
        cv2.warpAffine(m, A, (top.shape[1], top.shape[0]), dst=top, flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_TRANSPARENT)
    M = cv2.getPerspectiveTransform(TABLE_PTS * s, IMG_PTS)
    cam = cv2.warpPerspective(top, M, (1280, 720), borderValue=90)
    cam = cv2.GaussianBlur(cam, (3, 3), 0.8)
    cam = np.clip(cam + rng.normal(0, noise, cam.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cam, cv2.COLOR_GRAY2BGR)


CORNERS = [(i, *p, 0) for i, p in LAY.corners.items()]


def run(vision, things, t=0.0, **kw):
    frame = render(CORNERS + things, **kw)
    return vision.process(frame, t), frame


def test_positions_within_3mm():
    truth = {"part": (430, 215), "tray": (712, 160)}
    things = [(10, *truth["part"], 30), (11, *truth["tray"], -15)]
    v = TableVision(LAY)
    vf, _ = run(v, things)
    assert vf.calibrated and vf.corners_seen == 4
    errs = {n: math.dist((vf.scene.objects[n].x, vf.scene.objects[n].y), truth[n]) for n in truth}
    print("camera position error mm:", {k: round(e, 2) for k, e in errs.items()})
    assert max(errs.values()) < 3.0
    assert all(o.confidence == 1.0 for o in vf.scene.objects.values())


def test_many_positions_accuracy():
    """30 random placements: mean and worst error in mm (the number for the pitch)."""
    rng = np.random.default_rng(1)
    errs = []
    for k in range(30):
        x, y, a = rng.uniform(150, 1050), rng.uniform(130, 570), rng.uniform(-180, 180)
        v = TableVision(LAY)
        vf, _ = run(v, [(10, x, y, a)], seed=k)
        o = vf.scene.objects["part"]
        errs.append(math.dist((o.x, o.y), (x, y)))
    print(f"camera error over 30 placements: mean {np.mean(errs):.2f} mm, max {np.max(errs):.2f} mm")
    assert np.mean(errs) < 2.0 and np.max(errs) < 4.0


def test_obstacles_hands_and_unknown():
    v = TableVision(LAY)
    vf, _ = run(v, [(10, 400, 200, 0), (11, 700, 150, 0), (20, 580, 180, 10), (30, 300, 500, 0), (7, 900, 500, 0)])
    sc = vf.scene
    assert [o.id for o in sc.obstacles] == ["box1"] and sc.obstacles[0].w == 120
    assert abs(sc.obstacles[0].x - 580) < 3 and abs(sc.obstacles[0].y - 180) < 3
    assert len(sc.hands) == 1 and abs(sc.hands[0].x - 300) < 3
    assert any(d.kind == "unknown" for d in vf.detections)      # id 7 is seen but ignored


def test_lost_marker_decays_then_disappears():
    v = TableVision(LAY)
    run(v, [(10, 400, 200, 0), (11, 700, 150, 0)], t=0.0)
    vf, _ = run(v, [(11, 700, 150, 0)], t=0.2)                    # part hidden for 0.2 s
    assert 0 < vf.scene.objects["part"].confidence < 0.6           # remembered, but not trusted for FIX
    vf, _ = run(v, [(11, 700, 150, 0)], t=1.0)
    assert "part" not in vf.scene.objects                         # gone -> checker will STOP (missing)


def test_tiny_marker_is_low_confidence():
    lay = Layout(min_marker_px=200)                               # pretend every marker is too far away
    vf, _ = run(TableVision(lay), [(10, 400, 200, 0)])
    assert vf.scene.objects["part"].confidence == 0.5


def test_no_corners_no_scene():
    v = TableVision(LAY)
    frame = render([(10, 400, 200, 0)])
    vf = v.process(frame, 0.0)
    assert not vf.calibrated and vf.scene.objects == {}


def test_camera_scene_drives_the_checker():
    """End to end: image -> scene -> decision. Tray moved 15 mm -> FIX with the tray corrected."""
    v = TableVision(LAY)
    vf, frame = run(v, [(10, 400, 200, 0), (11, 712, 160, 20)])
    res = check_plan(default_plan(), vf.scene)
    assert res.decision == "FIX"
    tray = res.corrected_plan.objects["tray"]
    assert math.dist((tray.x, tray.y), (712, 160)) < 3.0
    # with a hand on the table it must STOP
    vf, frame = run(v, [(10, 400, 200, 0), (11, 712, 160, 20), (30, 550, 300, 0)], t=0.05)
    res2 = check_plan(default_plan(), vf.scene)
    assert res2.decision == "STOP"
    draw(frame, vf, res2.model_dump(), default_plan())            # overlay must not crash
