"""Tape mode on synthetic images: white tape corners on a brown table, coloured objects."""
import math

import cv2
import numpy as np

from reality_check.checker import check_plan
from reality_check.sample import default_plan
from reality_check.tape import TapeLayout, TapeVision, find_crosses, sample_color

IMG_PTS = np.float32([[170, 110], [1140, 80], [1240, 660], [50, 690]])
TABLE_PTS = np.float32([[0, 0], [1200, 0], [1200, 700], [0, 700]])
BGR = {"white": (240, 240, 240), "blue": (200, 90, 30), "green": (60, 170, 40), "yellow": (30, 200, 230)}


def render(things, seed=0, noise=4.0, img_pts=None):
    """things: (colour, x_mm, y_mm, w_mm, h_mm, angle). Brown wooden table, 1280x720 camera view."""
    s = 2.0
    top = np.zeros((int(700 * s), int(1200 * s), 3), np.uint8)
    top[:] = (60, 95, 140)
    rng = np.random.default_rng(seed)
    top = cv2.add(top, rng.integers(0, 20, top.shape, dtype=np.uint8))
    for col, x, y, w, h, ang in things:
        box = cv2.boxPoints(((x * s, y * s), (w * s, h * s), ang)).astype(np.int32)
        cv2.fillPoly(top, [box], BGR[col])
    M = cv2.getPerspectiveTransform(TABLE_PTS * s, IMG_PTS if img_pts is None else img_pts)
    cam = cv2.warpPerspective(top, M, (1280, 720), borderValue=(40, 40, 40))
    cam = cv2.GaussianBlur(cam, (3, 3), 0.8)
    return np.clip(cam + rng.normal(0, noise, cam.shape), 0, 255).astype(np.uint8)


TAPE = TapeLayout(colors={"corner": [0, 0, 240], "part": [0, 0, 0], "tray": [0, 0, 0], "box": [0, 0, 0]})
CORNERS = [("white", x, y, 30, 30, 0) for x, y in TAPE.corners]


def teach(frame, things):
    """Teach colours by 'clicking' on the centre of one thing of each colour, like the user would."""
    M = cv2.getPerspectiveTransform(TABLE_PTS, IMG_PTS)
    for name, (x, y) in things.items():
        px = cv2.perspectiveTransform(np.float32([[[x, y]]]), M)[0, 0]
        TAPE.colors[name] = sample_color(frame, int(px[0]), int(px[1]))


def test_tape_positions_and_decision():
    things = [("blue", 430, 215, 50, 50, 20), ("green", 712, 160, 120, 80, -10), ("yellow", 570, 185, 60, 60, 0)]
    frame = render(CORNERS + things)
    teach(frame, {"part": (430, 215), "tray": (712, 160), "box": (570, 185)})
    v = TapeVision(TAPE)
    vf = v.process(frame, 0.0)
    assert vf.calibrated and vf.corners_seen == 4
    sc = vf.scene
    e_part = math.dist((sc.objects["part"].x, sc.objects["part"].y), (430, 215))
    e_tray = math.dist((sc.objects["tray"].x, sc.objects["tray"].y), (712, 160))
    print(f"tape mode error: part {e_part:.2f} mm, tray {e_tray:.2f} mm")
    assert e_part < 4 and e_tray < 4
    assert len(sc.obstacles) == 1 and abs(sc.obstacles[0].x - 570) < 4
    res = check_plan(default_plan(), sc)
    assert res.decision == "FIX"                  # tray moved + detour around the yellow box


def test_two_same_colour_things_are_low_confidence():
    things = [("blue", 430, 215, 50, 50, 0), ("blue", 900, 500, 50, 50, 0), ("green", 700, 150, 120, 80, 0)]
    frame = render(CORNERS + things, seed=3)
    teach(frame, {"part": (430, 215), "tray": (700, 150)})
    TAPE.colors["box"] = [90, 255, 255]           # nothing cyan on the table
    vf = TapeVision(TAPE).process(frame, 0.0)
    assert vf.scene.objects["part"].confidence == 0.5
    assert check_plan(default_plan(), vf.scene).decision == "STOP"


def test_phone_frame_endpoint():
    """The phone page posts JPEG frames; the server runs vision + checker and returns an overlay."""
    from fastapi.testclient import TestClient
    import app as server
    server._VISION.clear()
    things = [("blue", 400, 200, 50, 50, 0), ("green", 700, 150, 120, 80, 0)]   # exactly where the plan expects
    frame = render(CORNERS + things, seed=7)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cl = TestClient(server.app)
    # teach colours the way the phone does: first a frame, then taps
    cl.post("/api/camera/frame?mode=tape", content=jpg.tobytes())
    M = cv2.getPerspectiveTransform(TABLE_PTS, IMG_PTS)
    tape = server._vision("tape").tape
    saved, saved_corners = dict(tape.colors), list(tape.corners)
    tape.corners = [list(p) for p in TAPE.corners]     # this test uses the 1200x700 synthetic table
    server._vision("tape").H = None
    server._vision("tape").tracks.clear()            # positions from the first (1550-frame) pass are not ours
    server._vision("tape").empty = None
    server._vision("tape").blob_corners = True       # plain synthetic table: simple corner blobs are fine here
    try:
        for name, (x, y) in {"corner": TAPE.corners[0], "part": (400, 200), "tray": (700, 150)}.items():
            px = cv2.perspectiveTransform(np.float32([[[x, y]]]), M)[0, 0]
            assert cl.post("/api/camera/teach", json={"name": name, "x": int(px[0]), "y": int(px[1])}).status_code == 200
        tape.colors["box"] = [90, 255, 255]
        j = cl.post("/api/camera/frame?mode=tape&colours=1", content=jpg.tobytes()).json()
        assert j["calibrated"] and j["corners_seen"] == 4
        assert j["decision"] == "GO", j["headline"]
        assert j["overlay"].startswith("data:image/jpeg;base64,")
        assert cl.get("/phone").status_code == 200
    finally:
        tape.colors.update(saved)
        tape.corners = saved_corners
        server._VISION.clear()
        tape.save(server.CAM_DIR / "tape_layout.json")


def test_tap_corners_on_busy_tablecloth():
    """White specks and a big white glare patch everywhere: automatic search is hopeless, but 4 rough taps
    snapped to the tape give the table frame."""
    rng = np.random.default_rng(11)
    specks = [("white", float(rng.uniform(80, 1120)), float(rng.uniform(80, 620)), 12, 9, 0) for _ in range(250)]
    glare = [("white", 950, 500, 250, 160, 0)]
    things = specks + glare + [("blue", 400, 200, 50, 50, 0), ("green", 700, 150, 120, 80, 0)]
    frame = render(CORNERS + things, seed=11)
    M = cv2.getPerspectiveTransform(TABLE_PTS, IMG_PTS)
    tl = TapeLayout(colors={"corner": [0, 0, 240], "part": [0, 0, 0], "tray": [0, 0, 0], "box": [90, 255, 255]})
    v = TapeVision(tl)
    taps = []
    for (x, y), (dx, dy) in zip(tl.corners, [(9, -7), (-8, 6), (7, 8), (-6, -9)]):   # sloppy fingers
        px = cv2.perspectiveTransform(np.float32([[[x, y]]]), M)[0, 0]
        taps.append((px[0] + dx, px[1] + dy))
    v.lock_corners(frame, [taps[2], taps[0], taps[3], taps[1]])                      # any order
    for name, (x, y) in {"part": (400, 200), "tray": (700, 150)}.items():
        px = cv2.perspectiveTransform(np.float32([[[x, y]]]), M)[0, 0]
        tl.colors[name] = sample_color(frame, int(px[0]), int(px[1]))
    vf = v.process(frame, 0.0)
    assert vf.calibrated
    e = math.dist((vf.scene.objects["part"].x, vf.scene.objects["part"].y), (400, 200))
    print(f"tap-calibrated error on busy cloth: {e:.2f} mm")
    assert e < 4
    assert check_plan(default_plan(), vf.scene).decision == "GO"


def test_missing_corner_tape_not_calibrated():
    frame = render(CORNERS[:3] + [("blue", 430, 215, 50, 50, 0)], seed=5)
    vf = TapeVision(TapeLayout()).process(frame, 0.0)
    assert not vf.calibrated and vf.scene.objects == {}



def test_handheld_camera_is_tracked():
    """Tap the corners once, then the camera moves (shift + tilt): the table texture is tracked and the part is
    still measured in the right place. Pointing away from the table -> not calibrated (robot does not move)."""
    rng = np.random.default_rng(21)
    specks = [("white", float(rng.uniform(60, 1140)), float(rng.uniform(60, 640)), float(rng.uniform(6, 16)),
               float(rng.uniform(5, 12)), float(rng.uniform(0, 180))) for _ in range(500)]
    tl = TapeLayout(colors={"corner": [0, 0, 240], "part": None, "tray": None, "box": None})
    v = TapeVision(tl)
    f0 = render(CORNERS + specks + [("blue", 400, 200, 50, 50, 0)], seed=21)
    M0 = cv2.getPerspectiveTransform(TABLE_PTS, IMG_PTS)
    taps = [cv2.perspectiveTransform(np.float32([[[x, y]]]), M0)[0, 0] for x, y in tl.corners]
    v.lock_corners(f0, taps)
    px = cv2.perspectiveTransform(np.float32([[[400, 200]]]), M0)[0, 0]
    tl.colors["part"] = sample_color(f0, int(px[0]), int(px[1]))
    assert v.process(f0, 0.0).calibrated
    errs = []
    for k, (dx, dy, tilt) in enumerate([(25, -15, 10), (-40, 20, -20), (60, 35, 25)]):
        moved = IMG_PTS + np.float32([[dx, dy], [dx, dy + tilt], [dx, dy - tilt], [dx, dy]])
        f = render(CORNERS + specks + [("blue", 430, 260, 50, 50, 0)], seed=21, img_pts=moved)
        for i in range(3):                                            # live video: a few frames per pose
            vf = v.process(f, 0.2 * (k + 1) + 0.05 * i)
        assert vf.calibrated, v.track_info
        o = vf.scene.objects["part"]
        errs.append(math.dist((o.x, o.y), (430, 260)))
    print(f"hand-held camera: part error {max(errs):.2f} mm max after 3 camera moves; {v.track_info}")
    assert max(errs) < 5
    away = np.full_like(f0, 90)                                       # pointing at the floor
    assert not v.process(away, 1.0).calibrated

def _busy_table(seed):
    rng = np.random.default_rng(seed)
    return [("white", float(rng.uniform(60, 1140)), float(rng.uniform(60, 640)), float(rng.uniform(6, 16)),
             float(rng.uniform(5, 12)), float(rng.uniform(0, 180))) for _ in range(500)]


def test_recalibrating_from_the_other_side_keeps_the_axes():
    """Second calibration with the phone turned round (the table appears upside down): the corners are numbered
    as before, so the part keeps its coordinates instead of jumping to the mirrored place."""
    specks = _busy_table(31)
    tl = TapeLayout(colors={"corner": [0, 0, 240], "part": None, "tray": None, "box": None})
    v = TapeVision(tl)
    scene = CORNERS + specks + [("blue", 300, 180, 50, 50, 0)]
    f0 = render(scene, seed=31)
    M0 = cv2.getPerspectiveTransform(TABLE_PTS, IMG_PTS)
    v.lock_corners(f0, [cv2.perspectiveTransform(np.float32([[[x, y]]]), M0)[0, 0] for x, y in tl.corners])
    px = cv2.perspectiveTransform(np.float32([[[300, 180]]]), M0)[0, 0]
    tl.colors["part"] = sample_color(f0, int(px[0]), int(px[1]))
    turned = np.roll(IMG_PTS, 2, axis=0) + np.float32([[15, 10]] * 4)     # same table seen rotated 180 deg
    f1 = render(scene, seed=31, img_pts=turned)
    M1 = cv2.getPerspectiveTransform(TABLE_PTS, turned)
    v.lock_corners(f1, [cv2.perspectiveTransform(np.float32([[[x, y]]]), M1)[0, 0] for x, y in tl.corners])
    v.tracks.clear()
    o = v.process(f1, 1.0).scene.objects["part"]
    print(f"after re-calibrating from the other side: part at ({o.x:.0f}, {o.y:.0f})")
    assert math.dist((o.x, o.y), (300, 180)) < 5


def test_shaky_frames_do_not_move_objects():
    """One badly tracked frame (a jolt) is ignored; a real move shows up within 3 frames."""
    from reality_check.vision import TableVision
    tv = TableVision()
    for i, x in enumerate([400, 401, 399, 400, 470, 400, 401]):          # 470 = one glitch frame
        tv._see(("object", "part"), x, 200, i * 0.15, 1.0)
        assert abs(tv.tracks[("object", "part")].x - 400) < 3, (i, tv.tracks[("object", "part")].x)
    for i in range(3):                                                    # the part really moved 60 mm
        tv._see(("object", "part"), 460, 200, 1.2 + i * 0.15, 1.0)
    assert abs(tv.tracks[("object", "part")].x - 460) < 3


def _x_cross(x, y, arm=60, width=16):
    return [("white", x, y, arm, width, 45), ("white", x, y, arm, width, -45)]


def test_auto_finds_tape_crosses_on_busy_cloth():
    """4 white X crosses + 400 white specks + a glare patch: the crosses are found without any tap."""
    rng = np.random.default_rng(5)
    specks = [("white", float(rng.uniform(60, 1140)), float(rng.uniform(60, 640)), float(rng.uniform(6, 18)),
               float(rng.uniform(5, 14)), float(rng.uniform(0, 180))) for _ in range(400)]
    crosses = [t for x, y in TAPE.corners for t in _x_cross(x, y)]
    frame = render(crosses + specks + [("white", 950, 520, 230, 150, 20), ("blue", 400, 200, 50, 50, 0)], seed=5)
    tl = TapeLayout(colors={"corner": [0, 0, 240], "part": None, "tray": None, "box": None})
    v = TapeVision(tl)
    locked, P = v.auto_corners(frame)
    assert locked, "should find all 4 crosses"
    M = cv2.getPerspectiveTransform(TABLE_PTS, IMG_PTS)
    px = cv2.perspectiveTransform(np.float32([[[400, 200]]]), M)[0, 0]
    tl.colors["part"] = sample_color(frame, int(px[0]), int(px[1]))
    vf = v.process(frame, 0.0)
    e = math.dist((vf.scene.objects["part"].x, vf.scene.objects["part"].y), (400, 200))
    print(f"auto-found crosses: part error {e:.2f} mm")
    assert e < 4


def test_auto_completes_a_hidden_fourth_cross():
    """4th cross lost in glare (or merged with a white slipper): the 3 others form the table corner, the 4th is
    the parallelogram completion. Seen nearly from above -> a few mm error."""
    crosses = [t for x, y in TAPE.corners[:3] for t in _x_cross(x, y)]
    top_down = np.float32([[160, 90], [1120, 90], [1120, 650], [160, 650]])
    frame = render(crosses + [("white", 170, 560, 200, 140, 0)], seed=6, img_pts=top_down)
    v = TapeVision(TapeLayout())
    locked, P = v.auto_corners(frame)
    assert locked
    Mi = cv2.getPerspectiveTransform(top_down, TABLE_PTS)
    err = max(min(math.dist(cv2.perspectiveTransform(np.float32([[p]]), Mi)[0, 0], c) for c in TAPE.corners) for p in P)
    print(f"3 crosses + completed 4th: worst corner error {err:.1f} mm")
    assert err < 15


def test_auto_never_guesses_with_two_crosses():
    crosses = [t for x, y in TAPE.corners[:2] for t in _x_cross(x, y)]
    locked, P = TapeVision(TapeLayout()).auto_corners(render(crosses, seed=6))
    assert not locked