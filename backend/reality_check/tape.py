"""Tape mode: no printed markers.

* 4 pieces of tape (e.g. white tape on a darker table) mark the table corners. You MEASURE where their
  centres are in the table frame (mm) and write that into tape_layout.json - that is the calibration.
* Objects are found by colour: their own colour (a blue part, a green tray) or a bit of coloured tape.
  Colours are taught by clicking on the thing in the camera window (key c), so any colour works.

Weaker than ArUco: lighting changes colours, a colour is not an identity (two blue things -> the checker
gets a low-confidence part and refuses to FIX), and white tape is invisible on a white table.
"""
from __future__ import annotations

import json
from itertools import combinations
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT, Config
from .vision import Detection, Layout, TableVision, VisionFrame, _apply
from .models import Scene


@dataclass
class TapeLayout:
    corner_color: str = "corner"
    # measured centres of the 4 corner tapes, in this order AS SEEN IN THE CAMERA IMAGE:
    # top-left, top-right, bottom-right, bottom-left
    corners: list = field(default_factory=lambda: [[40, 40], [1160, 40], [1160, 660], [40, 660]])
    colors: dict = field(default_factory=lambda: {"corner": [0, 0, 235], "part": None, "tray": None,
                                                  "box": None})   # None = not taught yet (tap it)
    objects: dict = field(default_factory=lambda: {"part": "part", "tray": "tray"})   # object -> colour name
    obstacles: dict = field(default_factory=lambda: {"box": [120, 100]})              # colour -> footprint mm
    min_area_px: int = 60

    @staticmethod
    def load(path) -> "TapeLayout":
        t = TapeLayout()
        if path and Path(path).exists():
            raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            for k, v in raw.items():
                if hasattr(t, k):
                    setattr(t, k, v)
        return t

    def save(self, path):
        Path(path).write_text(json.dumps(self.__dict__, indent=2), encoding="utf-8")


def sample_color(frame_bgr, x, y, r=4):
    """Median HSV around a clicked pixel."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    patch = hsv[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3)
    return [int(v) for v in np.median(patch, axis=0)]


def color_mask(hsv, hsv0):
    h0, s0, v0 = hsv0
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    if s0 < 50:                                    # white / grey / black: hue means nothing
        m = (s <= s0 + 45) & (np.abs(v - v0) <= 45)
    else:
        dh = np.minimum(np.abs(h - h0), 180 - np.abs(h - h0))   # hue wraps (red)
        m = (dh <= 9) & (s >= max(60, s0 * 0.6)) & (v >= max(50, v0 * 0.6))
    m = m.astype(np.uint8) * 255
    k = np.ones((3, 3), np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def blobs(mask, min_area):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            pts = np.column_stack(np.where(lab == i))[:, ::-1].astype(np.float32)
            box = cv2.boxPoints(cv2.minAreaRect(pts))
            out.append((float(stats[i, cv2.CC_STAT_AREA]), cent[i].astype(np.float64), box))
    return sorted(out, key=lambda b: -b[0])


# ---------------------------------------------------------------------- automatic tape-cross finder
def _bright_mask(bgr):
    """White tape: low saturation and clearly brighter than its surroundings (works on any table colour)."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (3, 3), 0), cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    k = max(31, (bgr.shape[1] // 16) | 1)
    loc = cv2.blur(hsv[..., 2], (k, k)).astype(int)
    m = ((s < 60) & (v > 150) & (v > loc + 35)).astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _ring(comp, c, r, n=96):
    """White runs on a circle around c: a cross shows 4 runs ~90 deg apart."""
    vals = []
    for k in range(n):
        a = 2 * np.pi * k / n
        x, y = int(round(c[0] + r * np.cos(a))), int(round(c[1] + r * np.sin(a)))
        vals.append(1 if 0 <= y < comp.shape[0] and 0 <= x < comp.shape[1] and comp[y, x] else 0)
    starts = [k for k in range(n) if vals[k] and not vals[k - 1]]
    centres = []
    for s0 in starts:
        L = 0
        while vals[(s0 + L) % n] and L < n:
            L += 1
        centres.append(((s0 + L / 2) * 360 / n) % 360)
    return len(starts), sum(vals) / n, sorted(centres)


def find_crosses(frame):
    """Candidate tape crosses: [(votes 0..5, centre_xy, size_px)], best first.
    votes: how many of 4 rings show 4 evenly spaced arms (+1 for 3+ deep notches between arms)."""
    m = _bright_mask(frame)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    H, W = m.shape
    out = []
    for i in range(1, n):
        x0, y0, w, h, a = st[i]
        if a < 60 or a > 0.005 * H * W or not (0.5 < w / h < 2.0):
            continue
        comp = (lab[y0:y0 + h, x0:x0 + w] == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(cnts, key=cv2.contourArea)
        sol = a / max(1.0, cv2.contourArea(cv2.convexHull(cnt)))
        if not 0.3 < sol < 0.9:                      # pebbles/blobs are ~solid, crosses are not
            continue
        size, c = max(w, h), cen[i] - [x0, y0]
        votes = 0
        for f in (0.36, 0.42, 0.47, 0.52):
            nr, frac, cs = _ring(comp, c, f * size)
            if nr == 4 and 0.2 < frac < 0.75:
                if all(55 < (cs[(j + 1) % 4] - cs[j]) % 360 < 125 for j in range(4)):
                    votes += 1
        try:
            d = cv2.convexityDefects(cnt, cv2.convexHull(cnt, returnPoints=False))
            deep = 0 if d is None else int(sum(1 for q in d.reshape(-1, 4) if q[3] / 256.0 > 0.12 * size))
        except cv2.error:
            deep = 0
        votes += deep >= 3
        if votes:
            out.append((votes, cen[i].astype(np.float64), float(size)))
    return sorted(out, key=lambda o: (-o[0], -o[2]))


def _good_quad(P, min_area):
    """Convex, plausible perspective view of a rectangle."""
    hull = cv2.convexHull(P.astype(np.float32))
    if len(hull) != 4 or cv2.contourArea(hull) < min_area:
        return False
    Q = hull.reshape(4, 2)
    for i in range(4):
        u, v = Q[i - 1] - Q[i], Q[(i + 1) % 4] - Q[i]
        ang = np.degrees(np.arccos(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1)))
        if not 35 < ang < 145:
            return False
    return True


class TapeVision(TableVision):
    def __init__(self, tape: TapeLayout | None = None, hand_model: str | None = None, cfg: Config = DEFAULT):
        super().__init__(Layout(), hand_model=hand_model, cfg=cfg)
        self.tape = tape or TapeLayout()
        self.locked = None        # 4 corner pixels set by tapping (busy tablecloths: no auto search)

    def lock_corners(self, frame, taps, radius=45):
        """Corners from 4 taps (any order around the table). Each tap is snapped to the centre of the
        small tape blob under it; big bright areas (glare, paper) are ignored and the tap is kept as is.
        The longer edge becomes the table x axis. The camera must not move afterwards."""
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        pts = []
        for x, y in taps:
            x0, y0 = max(0, int(x) - radius), max(0, int(y) - radius)
            roi = hsv[y0:int(y) + radius + 1, x0:int(x) + radius + 1]
            p = np.array([x, y], dtype=np.float64)
            near = [(np.linalg.norm(c + [x0, y0] - p), c) for a, c, _ in
                    blobs(color_mask(roi, self.tape.colors[self.tape.corner_color]), 15)
                    if a < (2 * radius) ** 2 * 0.6]
            near = [n for n in near if n[0] < radius * 0.7]
            if near:                                  # the tape blob closest to the finger
                p = min(near, key=lambda n: n[0])[1] + [x0, y0]
            pts.append(p)
        P = np.array(pts)
        # order: clockwise around the centre as seen in the image, starting top-left
        ctr = P.mean(axis=0)
        ang = np.arctan2(P[:, 1] - ctr[1], P[:, 0] - ctr[0])
        P = P[np.argsort(ang)]                       # clockwise in image coords (y down)
        P = np.roll(P, -int(np.argmin(P.sum(axis=1))), axis=0)
        e = [np.linalg.norm(P[i] - P[(i + 1) % 4]) for i in range(4)]
        if e[0] + e[2] < e[1] + e[3]:                # long side of the table -> x axis
            P = np.roll(P, -1, axis=0)
        self.locked = P
        self.H = None
        self._fit_h(P, np.array(self.tape.corners, dtype=np.float64))
        self._make_ref(frame, P)
        return P

    # ------------------------------------------------------------------ hand-held camera
    # After the corners are tapped we remember the table's own texture. Every new frame is matched to it
    # (ORB features + RANSAC homography), so the 4 corners follow the camera when it moves a bit.
    # Too few matches -> "table lost" -> no scene -> the robot does not move.
    TRACK_W = 800          # work on a downscaled copy for speed
    MIN_INLIERS = 25

    def _small(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        s = min(1.0, self.TRACK_W / g.shape[1])
        return (cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g), s

    def _make_ref(self, frame, P):
        if not hasattr(self, "orb"):
            self.orb = cv2.ORB_create(2000, fastThreshold=12)
            self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)
        g, s = self._small(frame)
        mask = np.zeros_like(g)
        cv2.fillConvexPoly(mask, (P * s).astype(np.int32), 255)     # the table only, not chairs/floor
        kp, des = self.orb.detectAndCompute(g, mask)
        self.ref = (np.float32([k.pt for k in kp]), des, s, P.copy()) if des is not None and len(kp) >= 30 else None
        self.track_info = f"ref {len(kp)} pts" if self.ref else "no texture to track (camera must stay still)"

    def _track(self, frame):
        """Where the locked corners are in this frame, or None if the table cannot be found."""
        ref_pts, ref_des, s_r, P = self.ref
        g, s = self._small(frame)
        kp, des = self.orb.detectAndCompute(g, None)
        if des is None or len(kp) < self.MIN_INLIERS:
            return None
        good = [m[0] for m in self.bf.knnMatch(ref_des, des, k=2)
                if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
        if len(good) < self.MIN_INLIERS:
            self.track_info = f"table lost ({len(good)} matches)"
            return None
        src = ref_pts[[m.queryIdx for m in good]].reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        M, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        n = int(inl.sum()) if inl is not None else 0
        if M is None or n < self.MIN_INLIERS:
            self.track_info = f"table lost ({n} inliers)"
            return None
        self.track_info = f"tracking {n} pts"
        return _apply(M, P * s_r) / s

    STRONG_VOTES = 3

    def auto_corners(self, frame):
        """Find the 4 tape crosses by themselves. Only confident crosses are used, and the 4 must form one
        clearly best rectangle-like quad; otherwise nothing is locked and the confident crosses found so far
        are returned, so the user taps only the missing ones. Returns (locked, points)."""
        strong = [c for c in find_crosses(frame) if c[0] >= self.STRONG_VOTES][:8]
        H, W = frame.shape[:2]
        if len(strong) >= 4:
            scored = []
            for combo in combinations(range(len(strong)), 4):
                P = np.array([strong[i][1] for i in combo])
                sizes = [strong[i][2] for i in combo]
                if max(sizes) > 3 * min(sizes) or not _good_quad(P, 0.04 * H * W):
                    continue
                area = cv2.contourArea(cv2.convexHull(P.astype(np.float32)))
                scored.append((sum(strong[i][0] for i in combo) + 4 * area / (H * W), P))
            scored.sort(key=lambda s: -s[0])
            if scored and (len(scored) == 1 or scored[0][0] - scored[1][0] > 1.0):
                return True, self.lock_corners(frame, scored[0][1])
            return False, []                       # several possible tables: let the user tap
        return False, [c[1] for c in strong]

    def _inside(self, xy, margin=60):
        return -margin <= xy[0] <= self.cfg.table_w + margin and -margin <= xy[1] <= self.cfg.table_h + margin

    def process(self, frame, t: float) -> VisionFrame:
        tp = self.tape
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        dets: list[Detection] = []

        if self.locked is not None:
            P = self.locked
            if getattr(self, "ref", None) is not None:
                P = self._track(frame)
                if P is None:                         # camera moved too far / table not visible
                    self.H = None
                    return VisionFrame(Scene(source="camera"), False, 0, dets, [], None)
                self._fit_h(P, np.array(tp.corners, dtype=np.float64), smooth=False)
            cb = [(0.0, p, cv2.boxPoints(((p[0], p[1]), (24, 24), 45))) for p in P]
        else:
            cb = blobs(color_mask(hsv, tp.colors[tp.corner_color]), tp.min_area_px)
        if self.locked is None and self.H is not None:     # once calibrated, ignore same-coloured things away from the 4 corners
            want = np.array(tp.corners, dtype=np.float64)
            cb = [b for b in cb if np.min(np.linalg.norm(want - _apply(self.H, [b[1]])[0], axis=1)) < 120]
        cb = cb[:4]
        for k, (_, c, box) in enumerate(cb):
            dets.append(Detection(-1, "corner", "tape", box))
        if len(cb) == 4 and self.locked is None:
            pts = sorted((b[1] for b in cb), key=lambda p: p[1])
            top, bot = sorted(pts[:2], key=lambda p: p[0]), sorted(pts[2:], key=lambda p: p[0])
            src = np.array([top[0], top[1], bot[1], bot[0]])        # TL, TR, BR, BL
            self._fit_h(src, np.array(tp.corners, dtype=np.float64))

        hands_px = self._detect_hands(frame, t)
        if self.H is None:
            return VisionFrame(Scene(source="camera"), False, len(cb), dets, hands_px, None)

        for name, cname in tp.objects.items():
            if not tp.colors.get(cname):          # colour not taught yet -> look for nothing
                continue
            found = [(a, c, box) for a, c, box in blobs(color_mask(hsv, tp.colors[cname]), tp.min_area_px)
                     if self._inside(_apply(self.H, [c])[0])]
            if not found:
                continue
            a, c, box = found[0]
            # a second blob of the same colour, nearly as big -> we cannot tell which one is the object
            conf = 0.5 if len(found) > 1 and found[1][0] > 0.5 * a else 1.0
            x, y = _apply(self.H, [c])[0]
            self._see(("object", name), float(x), float(y), t, conf)
            dets.append(Detection(-1, "object", name, box, (float(x), float(y))))
        for cname, (w, h) in tp.obstacles.items():
            if not tp.colors.get(cname):
                continue
            found = [(c, box) for a, c, box in blobs(color_mask(hsv, tp.colors[cname]), tp.min_area_px)]
            found = sorted(((_apply(self.H, [c])[0], box) for c, box in found), key=lambda f: f[0][0])
            k = 0
            for (x, y), box in found:
                if self._inside((x, y)):
                    k += 1
                    self._see(("obstacle", f"{cname}{k}"), float(x), float(y), t, 1.0, (w, h))
                    dets.append(Detection(-1, "obstacle", f"{cname}{k}", box, (float(x), float(y))))
        for k, (hx, hy, score) in enumerate(hands_px):
            x, y = _apply(self.H, [[hx, hy]])[0]
            self._see(("hand", f"mp{k}"), float(x), float(y), t, score)
        return VisionFrame(self._build_scene(t), True, len(cb), dets, hands_px, self.H)


