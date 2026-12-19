"""Camera -> Scene.

Four ArUco markers at known spots on the table give the table frame (a homography from image pixels to
table millimetres). Every other marker is a thing on the table: the part, the tray, obstacles. Hands come
from MediaPipe (if its model file is present) or from a marker worn on a glove.

The output is the same `Scene` the simulator sends, so the checker does not know or care that it came
from a camera.

Limits worth saying out loud:
  * the homography maps the TABLE PLANE. A marker on top of a 40 mm box is seen a little off (parallax);
    with the camera ~1 m above the table that is a few mm toward the image edge.
  * confidence is earned: seen this frame = 1.0, a few missed frames decays it, a tiny/far marker is
    capped at 0.5 (below the 0.6 FIX threshold -> the checker stops instead of correcting).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .config import DEFAULT, Config
from .models import Hand, ObservedObject, Obstacle, Plan, Scene

DICTS = {"4x4_50": cv2.aruco.DICT_4X4_50, "5x5_50": cv2.aruco.DICT_5X5_50, "6x6_50": cv2.aruco.DICT_6X6_50}


@dataclass
class Layout:
    """Which marker is what. Positions are in the TABLE frame (mm) the plan is written in.
    For a mini desk demo you may put the 4 corner markers on an A3 sheet and still declare them at the
    table corners: the homography absorbs the scale."""
    dictionary: str = "4x4_50"
    marker_mm: float = 60.0                       # printed side of the black square
    corners: dict = field(default_factory=lambda: {0: (40, 40), 1: (1160, 40), 2: (1160, 660), 3: (40, 660)})
    objects: dict = field(default_factory=lambda: {10: "part", 11: "tray"})
    obstacles: dict = field(default_factory=lambda: {20: ("box1", 120, 100), 21: ("box2", 120, 100),
                                                     22: ("box3", 200, 150)})
    hand_markers: list = field(default_factory=lambda: [30, 31])
    min_marker_px: float = 14.0                   # smaller than this -> low confidence

    @staticmethod
    def load(path: str | Path | None) -> "Layout":
        if not path or not Path(path).exists():
            return Layout()
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        lay = Layout()
        lay.dictionary = raw.get("dictionary", lay.dictionary)
        lay.marker_mm = raw.get("marker_mm", lay.marker_mm)
        lay.min_marker_px = raw.get("min_marker_px", lay.min_marker_px)
        if "corners" in raw:
            lay.corners = {int(k): tuple(v) for k, v in raw["corners"].items()}
        if "objects" in raw:
            lay.objects = {int(k): v for k, v in raw["objects"].items()}
        if "obstacles" in raw:
            lay.obstacles = {int(k): tuple(v) for k, v in raw["obstacles"].items()}
        if "hand_markers" in raw:
            lay.hand_markers = [int(i) for i in raw["hand_markers"]]
        return lay

    def to_json(self) -> dict:
        return {"dictionary": self.dictionary, "marker_mm": self.marker_mm, "min_marker_px": self.min_marker_px,
                "corners": {str(k): list(v) for k, v in self.corners.items()},
                "objects": {str(k): v for k, v in self.objects.items()},
                "obstacles": {str(k): list(v) for k, v in self.obstacles.items()},
                "hand_markers": self.hand_markers}


@dataclass
class Detection:
    marker_id: int
    kind: str          # corner | object | obstacle | hand | unknown
    name: str
    px: np.ndarray     # 4x2 corner pixels
    table: Optional[tuple] = None


@dataclass
class VisionFrame:
    scene: Scene
    calibrated: bool
    corners_seen: int
    detections: list
    hands_px: list     # [(x, y, score)]
    H: Optional[np.ndarray]


def _apply(H, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


class _Track:
    __slots__ = ("x", "y", "t", "conf", "extra", "hist")

    def __init__(self, x, y, t, conf, extra=None, hist=None):
        self.x, self.y, self.t, self.conf, self.extra = x, y, t, conf, extra
        self.hist = hist if hist is not None else []


class TableVision:
    HOLD_S = {"object": 0.5, "obstacle": 1.5, "hand": 1.0}   # how long a lost thing is remembered
    SMOOTH_MM = 8.0                                          # jitter below this is averaged out
    MEDIAN_N = 5          # position = median of the last N sightings: a hand-held camera wobbles; one bad
                          # frame never moves an object, a real move shows after N//2+1 frames (~0.5 s)

    def __init__(self, layout: Layout | None = None, hand_model: str | None = None, cfg: Config = DEFAULT):
        self.layout = layout or Layout()
        self.cfg = cfg
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICTS[self.layout.dictionary]),
                                                params)
        self.H: Optional[np.ndarray] = None
        self.tracks: dict[tuple, _Track] = {}
        self.hands = None
        self.hand_status = "off (no model)"
        self._last_ms = -1
        if hand_model and Path(hand_model).exists():
            self._init_hands(hand_model)

    # ------------------------------------------------------------------ hands (optional)
    def _init_hands(self, path):
        try:
            import mediapipe as mp
            v = mp.tasks.vision
            opts = v.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
                                           running_mode=v.RunningMode.VIDEO, num_hands=2,
                                           min_hand_detection_confidence=0.5)
            self.hands = v.HandLandmarker.create_from_options(opts)
            self._mp = mp
            self.hand_status = "MediaPipe"
        except Exception as e:  # never let the optional part kill the camera
            self.hand_status = f"off ({e.__class__.__name__})"

    def _detect_hands(self, frame, t):
        if self.hands is None:
            return []
        ms = max(int(t * 1000), self._last_ms + 1)
        self._last_ms = ms
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.hands.detect_for_video(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb), ms)
        h, w = frame.shape[:2]
        out = []
        for lms, hd in zip(res.hand_landmarks, res.handedness):
            palm = [lms[i] for i in (0, 5, 9, 13, 17)]           # wrist + finger bases = palm centre
            out.append((sum(p.x for p in palm) / 5 * w, sum(p.y for p in palm) / 5 * h, float(hd[0].score)))
        return out

    # ------------------------------------------------------------------ calibration
    def _update_homography(self, centres):
        ids = [i for i in self.layout.corners if i in centres]
        if len(ids) < 4:
            return
        self._fit_h(np.array([centres[i] for i in ids], dtype=np.float64),
                    np.array([self.layout.corners[i] for i in ids], dtype=np.float64))

    def _fit_h(self, src, dst, smooth=True):
        Hn, _ = cv2.findHomography(src, dst, 0)
        if Hn is None:
            return
        Hn /= Hn[2, 2]
        if smooth and self.H is not None:
            moved = np.abs(_apply(self.H, src) - dst).max()
            if moved < 10.0:                 # same camera pose: average out corner jitter
                Hn = 0.8 * self.H + 0.2 * Hn
        self.H = Hn

    # ------------------------------------------------------------------ tracking
    def _see(self, key, x, y, t, conf, extra=None):
        tr = self.tracks.get(key)
        hist = ((tr.hist if tr else []) + [(x, y)])[-self.MEDIAN_N:]
        x, y = float(np.median([h[0] for h in hist])), float(np.median([h[1] for h in hist]))
        if tr and math.hypot(x - tr.x, y - tr.y) < self.SMOOTH_MM:
            x, y = 0.5 * (tr.x + x), 0.5 * (tr.y + y)
        self.tracks[key] = _Track(x, y, t, conf, extra, hist)

    def _alive(self, kind, t):
        """Tracks of one kind, with confidence decayed for the time they were not seen."""
        hold = self.HOLD_S[kind]
        out = []
        for key, tr in list(self.tracks.items()):
            if key[0] != kind:
                continue
            age = t - tr.t
            if age > hold:
                del self.tracks[key]
                continue
            conf = tr.conf if age < 0.08 else tr.conf * 0.9 * (1 - age / hold)
            out.append((key[1], tr, conf))
        return out

    # ------------------------------------------------------------------ main
    def process(self, frame, t: float) -> VisionFrame:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids, _ = self.detector.detectMarkers(gray)
        dets: list[Detection] = []
        centres = {}
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                i = int(i)
                px = c.reshape(4, 2)
                centres[i] = px.mean(axis=0)
                lay = self.layout
                if i in lay.corners:
                    dets.append(Detection(i, "corner", f"C{i}", px))
                elif i in lay.objects:
                    dets.append(Detection(i, "object", lay.objects[i], px))
                elif i in lay.obstacles:
                    dets.append(Detection(i, "obstacle", lay.obstacles[i][0], px))
                elif i in lay.hand_markers:
                    dets.append(Detection(i, "hand", f"hand{i}", px))
                else:
                    dets.append(Detection(i, "unknown", f"#{i}", px))
        self._update_homography(centres)
        corners_seen = sum(1 for i in self.layout.corners if i in centres)
        hands_px = self._detect_hands(frame, t) if frame.ndim == 3 else []

        if self.H is None:
            return VisionFrame(Scene(source="camera"), False, corners_seen, dets, hands_px, None)

        for d in dets:
            if d.kind in ("corner", "unknown"):
                continue
            x, y = _apply(self.H, d.px.mean(axis=0, keepdims=True))[0]
            d.table = (float(x), float(y))
            side = float(np.mean([np.linalg.norm(d.px[k] - d.px[(k + 1) % 4]) for k in range(4)]))
            conf = 1.0 if side >= self.layout.min_marker_px else 0.5
            if d.kind == "obstacle":
                _, w, h = self.layout.obstacles[d.marker_id]
                self._see(("obstacle", d.name), x, y, t, conf, (w, h))
            else:
                self._see((d.kind, d.name), x, y, t, conf)
        for k, (hx, hy, score) in enumerate(hands_px):
            x, y = _apply(self.H, [[hx, hy]])[0]
            self._see(("hand", f"mp{k}"), float(x), float(y), t, score)

        return VisionFrame(self._build_scene(t), True, corners_seen, dets, hands_px, self.H)

    def _build_scene(self, t) -> Scene:
        r = lambda v: round(float(v), 1)
        return Scene(
            objects={n: ObservedObject(x=r(tr.x), y=r(tr.y), confidence=round(c, 2))
                     for n, tr, c in self._alive("object", t)},
            obstacles=[Obstacle(id=n, x=r(tr.x), y=r(tr.y), w=tr.extra[0], h=tr.extra[1])
                       for n, tr, c in self._alive("obstacle", t)],
            hands=[Hand(x=r(tr.x), y=r(tr.y), confidence=round(c, 2)) for n, tr, c in self._alive("hand", t)],
            source="camera",
        )


# ---------------------------------------------------------------------- overlay
COL = {"GO": (90, 190, 60), "FIX": (30, 160, 240), "STOP": (60, 60, 230), None: (160, 160, 160)}
KIND_COL = {"corner": (200, 200, 200), "object": (230, 160, 40), "obstacle": (30, 160, 240),
            "hand": (60, 60, 230), "unknown": (150, 150, 150)}


def _label(img, text, org, color, scale=0.5):
    """Text on a dark box, readable on any background."""
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 2, y - h - 3), (x + w + 2, y + b), (25, 25, 25), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _ascii(s: str) -> str:
    return (s.replace("\u2014", "-").replace("\u2013", "-").replace("\u2192", "->").replace("\u2264", "<=")
            .replace("\u2265", ">=")
            .encode("ascii", "replace").decode())


def draw(frame, vf: VisionFrame, result: dict | None = None, plan: Plan | None = None, cfg: Config = DEFAULT):
    """Draw the table frame, what was seen and the plan/decision on top of the camera image."""
    img = frame
    for d in vf.detections:
        cv2.polylines(img, [d.px.astype(np.int32)], True, KIND_COL[d.kind], 2)
        lbl = d.name if d.table is None else f"{d.name} {d.table[0]:.0f},{d.table[1]:.0f}"
        org = tuple(int(v) for v in d.px[0])
        _label(img, lbl, (org[0], org[1] - 6), KIND_COL[d.kind])
    for hx, hy, s in vf.hands_px:
        cv2.circle(img, (int(hx), int(hy)), 22, KIND_COL["hand"], 3)
        cv2.putText(img, f"HAND {s:.2f}", (int(hx) + 25, int(hy)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, KIND_COL["hand"], 2)

    if vf.H is not None:
        Hi = np.linalg.inv(vf.H)
        P = lambda pts: _apply(Hi, pts).astype(np.int32)
        W, Hh = cfg.table_w, cfg.table_h
        for gx in range(100, int(W), 100):
            cv2.polylines(img, [P([[gx, 0], [gx, Hh]])], False, (90, 90, 90), 1)
        for gy in range(100, int(Hh), 100):
            cv2.polylines(img, [P([[0, gy], [W, gy]])], False, (90, 90, 90), 1)
        cv2.polylines(img, [P([[0, 0], [W, 0], [W, Hh], [0, Hh]])], True, (230, 230, 230), 2)
        bx, by = cfg.base_x, cfg.base_y
        arc = [[bx + cfg.reach_max_mm * math.cos(a), by + cfg.reach_max_mm * math.sin(a)]
               for a in np.linspace(-math.pi / 2, math.pi / 2, 40)]
        cv2.polylines(img, [P(arc)], False, (120, 120, 120), 1)
        cv2.circle(img, tuple(P([[bx, by]])[0]), 10, (230, 230, 230), -1)
        for o in vf.scene.obstacles:
            cv2.polylines(img, [P([[o.x - o.w / 2, o.y - o.h / 2], [o.x + o.w / 2, o.y - o.h / 2],
                                   [o.x + o.w / 2, o.y + o.h / 2], [o.x - o.w / 2, o.y + o.h / 2]])],
                          True, KIND_COL["obstacle"], 2)
        dec = result.get("decision") if result else None
        if plan is not None:                       # where the program THINKS things are
            for n, p in plan.objects.items():          # where the plan wants each thing: big, easy to see
                c = tuple(int(v) for v in P([[p.x, p.y]])[0])
                r100 = int(np.linalg.norm(P([[p.x + cfg.fix_mm, p.y]])[0] - np.array(c)))   # FIX radius
                col = (255, 200, 0) if n == "part" else (255, 0, 255)
                cv2.circle(img, c, max(r100, 12), col, 2)
                cv2.drawMarker(img, c, col, cv2.MARKER_CROSS, 22, 3)
                _label(img, f"{n.upper()} HERE", (c[0] - 40, c[1] - max(r100, 12) - 8), col)
        cp = (result or {}).get("corrected_plan")
        if cp:                                     # the path the robot would actually take
            pts = [[cp["home"]["x"], cp["home"]["y"]]] + [[s["x"], s["y"]] for s in cp["steps"]] + \
                  [[cp["home"]["x"], cp["home"]["y"]]]
            cv2.polylines(img, [P(pts)], False, COL[dec], 3)
            for s in cp["steps"]:
                c = tuple(P([[s["x"], s["y"]]])[0])
                cv2.circle(img, c, 6, COL[dec], -1 if s["action"] != "move" else 2)

    # banner
    dec = result.get("decision") if result else None
    head = result.get("headline", "") if result else ("waiting for 4 corner markers" if vf.H is None else "")
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), COL[dec], -1)
    cv2.putText(img, _ascii(head)[:110], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    y = 56
    for n in (result or {}).get("notifications") or []:
        _label(img, _ascii("> " + n)[:110], (10, y), (80, 220, 255))
        y += 20
    st = f"corners {vf.corners_seen}/4{'' if vf.calibrated else ' - NOT CALIBRATED'}"
    cv2.putText(img, st, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img



