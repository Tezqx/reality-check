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
import math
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
        self.empty = None         # top view of the empty table -> automatic mode
        self.empty_px = None      # table corners (pixels) when that photo was taken
        self.last_things = []
        self.stale = False
        self.ident = {}           # name -> (x, y, t last seen, area mm2): who is who on the table
        self.last_t = 0.0
        # Real phone (app): corners ONLY from the 4 tape crosses (auto search every AUTO_S, or taps); colour
        # teaching off. Synthetic tests on plain tables may still use the simple "4 biggest white blobs".
        self.blob_corners = True
        self.use_colours = True
        self._last_auto = -1e9

    def lock_corners(self, frame, taps, radius=45, snap=True):
        """Corners from 4 taps (any order around the table). Each tap is snapped to the centre of the
        small tape blob under it; big bright areas (glare, paper) are ignored and the tap is kept as is.
        The longer edge becomes the table x axis. The camera must not move afterwards."""
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        pts = []
        for x, y in (taps if snap else []):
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
        P = np.array(pts) if snap else np.array(taps, dtype=np.float64)
        # order: clockwise around the centre as seen in the image, starting top-left
        ctr = P.mean(axis=0)
        ang = np.arctan2(P[:, 1] - ctr[1], P[:, 0] - ctr[0])
        P = P[np.argsort(ang)]                       # clockwise in image coords (y down)
        P = np.roll(P, -int(np.argmin(P.sum(axis=1))), axis=0)
        e = [np.linalg.norm(P[i] - P[(i + 1) % 4]) for i in range(4)]
        if e[0] + e[2] < e[1] + e[3]:                # long side of the table -> x axis
            P = np.roll(P, -1, axis=0)
        P = self._keep_orientation(frame, P)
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

    def _keep_orientation(self, frame, P):
        """Re-calibrating with the phone held differently (rotated, from the other side) must not flip the
        table axes, or every object would seem to jump across the table. If the table from the previous
        calibration can be found in this frame, number the new corners the same way as the old ones."""
        if getattr(self, "ref", None) is None:
            return P
        old = self._track(frame)
        if old is None:
            return P
        best = min(range(4), key=lambda k: np.linalg.norm(np.roll(P, -k, axis=0) - old, axis=1).sum())
        Pk = np.roll(P, -best, axis=0)
        size = np.linalg.norm(P[0] - P[2])
        if np.linalg.norm(Pk - old, axis=1).max() < 0.25 * size:   # clearly the same 4 corners
            e = [np.linalg.norm(Pk[i] - Pk[(i + 1) % 4]) for i in range(4)]
            if e[0] + e[2] >= e[1] + e[3]:                             # still long edge = x axis
                return Pk
        return P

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
        P = self._three_plus_one(frame)
        if P is not None:
            return True, self.lock_corners(frame, P, snap=False)
        return False, [c[1] for c in strong]

    def _three_plus_one(self, frame):
        """One cross hidden or merged with something white next to it (a slipper, a sleeve): 3 good crosses
        that make a table-shaped corner give the 4th by completing the parallelogram (a phone looking down
        sees the table nearly without perspective). A weak cross found near that spot refines it.
        Only used when exactly one 3-cross corner fits clearly better than any other."""
        all_c = find_crosses(frame)
        cands = [c for c in all_c if c[0] >= 2][:8]
        if len(cands) < 3:
            return None
        h, w = frame.shape[:2]
        tw, th = self._table_size()
        ratio = max(tw, th) / min(tw, th)
        best = []
        for tri in combinations(range(len(cands)), 3):
            for mid in tri:                                   # mid = the corner between the two others
                a, c = [cands[i][1] for i in tri if i != mid]
                b = cands[mid][1]
                d = a + c - b
                if not (-10 <= d[0] <= w + 10 and -10 <= d[1] <= h + 10):
                    continue
                sides = sorted([np.linalg.norm(a - b), np.linalg.norm(c - b)])
                if sides[0] < 0.08 * min(h, w) or not (0.65 * ratio < sides[1] / sides[0] < 1.5 * ratio):
                    continue
                cosang = abs(np.dot(a - b, c - b)) / (sides[0] * sides[1])
                if cosang > 0.35:                             # must be close to a right angle
                    continue
                sizes = [cands[i][2] for i in tri]
                if max(sizes) > 2.5 * min(sizes):
                    continue
                near = [cc for cc in all_c if np.linalg.norm(cc[1] - d) < 0.06 * min(h, w)]
                if near:                                      # a weak cross right there: use its centre
                    d = min(near, key=lambda cc: np.linalg.norm(cc[1] - d))[1]
                quad = np.array([b, a, d, c])
                if not _good_quad(quad, 0.04 * h * w):
                    continue
                score = sum(cands[i][0] for i in tri) - 2 * cosang + (1 if near else 0)
                best.append((score, quad))
        best.sort(key=lambda s: -s[0])
        if not best:
            return None
        if len(best) == 1 or best[0][0] - best[1][0] > 1.0:
            return best[0][1]

        def same(p, q):                    # the same 4 corners (in any order), up to a few pixels
            return max(np.linalg.norm(q - x, axis=1).min() for x in p) < 0.04 * min(h, w)
        if all(same(best[0][1], b[1]) for b in best[1:3]):
            return best[0][1]              # all 4 crosses seen: every 3 of them agree on the table -> sure
        return None

    AUTO_S = 1.0           # how often to look for the tape crosses while the table is not found

    def _inside(self, xy, margin=-10):         # default: strictly ON the table, nothing from the floor or walls
        return -margin <= xy[0] <= self.cfg.table_w + margin and -margin <= xy[1] <= self.cfg.table_h + margin

    def process(self, frame, t: float, expected: dict | None = None) -> VisionFrame:
        """expected: {name: (x, y)} where the plan wants the objects (used by the automatic mode)."""
        self.last_t = t
        tp = self.tape
        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
        dets: list[Detection] = []

        if self.locked is None and not self.blob_corners and t - self._last_auto >= self.AUTO_S:
            self._last_auto = t                        # look for the 4 crosses by itself, once a second
            ok, pts = self.auto_corners(frame)
            self.track_info = "table found by its 4 crosses" if ok else f"looking for the 4 tape crosses ({len(pts)} found)"
        if self.locked is not None:
            P = self.locked
            if getattr(self, "ref", None) is not None:
                P = self._track(frame)
                if P is None:                         # camera moved too far / table not visible
                    self.H = None
                    return VisionFrame(Scene(source="camera"), False, 0, dets, [], None)
                self._fit_h(P, np.array(tp.corners, dtype=np.float64), smooth=False)
            cb = [(0.0, p, cv2.boxPoints(((p[0], p[1]), (24, 24), 45))) for p in P]
        elif self.blob_corners:
            cb = blobs(color_mask(hsv, tp.colors[tp.corner_color]), tp.min_area_px)
        else:
            cb = []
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

        hands_mm = [tuple(_apply(self.H, [[hx, hy]])[0]) for hx, hy, _ in hands_px]
        k = 0
        for (x, y), (_, _, score) in zip(hands_mm, hands_px):
            if self._inside((x, y), margin=80):            # a hand over the table (or reaching in at the edge)
                self._see(("hand", f"mp{k}"), float(x), float(y), t, score)
                k += 1
        self.stale = self.empty_is_stale(frame.shape)
        if self.empty is not None and self.stale:       # photo from another phone position: do not guess
            return VisionFrame(self._build_scene(t), True, len(cb), dets, hands_px, self.H)
        if self.empty is not None:                    # automatic mode: what changed since the empty table
            self._auto_scene(frame, t, expected or {}, hands_mm, dets)
            return VisionFrame(self._build_scene(t), True, len(cb), dets, hands_px, self.H)

        if not self.use_colours:                      # automatic mode not started yet: nothing is guessed
            return VisionFrame(self._build_scene(t), True, len(cb), dets, hands_px, self.H)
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
        return VisionFrame(self._build_scene(t), True, len(cb), dets, hands_px, self.H)

    # ------------------------------------------------------------------ automatic mode (no teaching)
    # 1. A photo of the EMPTY table is kept as a top view (mm grid). 2. Every frame is warped to the same top
    # view and compared: whatever is new on the table is a thing. 3. Things are matched to the plan: the thing
    # nearest to where the plan expects the part (within the FIX limit) IS the part, same for the tray. Every
    # other thing is an obstacle - an unknown object is never invisible to the robot.
    TOP_S = 0.5            # top-view pixels per mm
    EDGE_MM = 35           # ignore a strip along the table edge (corner tape, edge misalignment)
    MIN_MM2 = 500          # smaller changes are noise (a 22x22 mm thing is still found)
    D_AB, D_L = 16.0, 42.0  # colour change / brightness change that counts as "something is here"
    GLARE_CHROMA = 10      # LAB: below this a colour counts as white/grey
    MOVE_MM = 250           # a followed thing can move this far between two frames (pushed by hand)

    def _table_size(self):
        c = np.array(self.tape.corners, dtype=np.float64)
        return float(c[:, 0].max()), float(c[:, 1].max())

    def _top(self, frame):
        W, Hh = self._table_size()
        S = np.diag([self.TOP_S, self.TOP_S, 1.0])
        top = cv2.warpPerspective(frame, S @ self.H, (int(W * self.TOP_S), int(Hh * self.TOP_S)),
                                  flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        lab = cv2.cvtColor(cv2.GaussianBlur(top, (9, 9), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        return lab

    STALE_MOVE = 0.08      # phone moved by more than this share of the picture since the empty photo

    def _corners_px(self):
        return _apply(np.linalg.inv(self.H), np.array(self.tape.corners, dtype=np.float64))

    def empty_is_stale(self, frame_shape) -> bool:
        """Reflections on a plastic cover, wrinkles and shadows look different from another phone position:
        an empty-table photo from elsewhere would show 'things' that are not there."""
        if self.empty is None or self.H is None:
            return False
        if self.empty_px is None:
            return True
        diag = math.hypot(frame_shape[0], frame_shape[1])
        return float(np.linalg.norm(self._corners_px() - self.empty_px, axis=1).max()) > self.STALE_MOVE * diag

    def set_empty(self, frame) -> bool:
        """Remember the empty table (needs the table corners first)."""
        if self.H is None:
            return False
        self.empty = self._top(frame)
        self.empty_px = self._corners_px()           # where the phone was looking from
        self.tracks = {k: v for k, v in self.tracks.items() if k[0] == "hand"}
        self.ident = {}
        self._ob_ids = 0
        return True

    def clear_empty(self):
        self.empty = None

    def _changes(self, frame):
        """Things on the table that were not there when it was empty: (x, y, w, h, area) in mm."""
        cur = self._top(frame)
        if cur.shape != self.empty.shape:
            return []
        d = cur - self.empty
        d -= np.median(d.reshape(-1, 3), axis=0)          # phone auto-exposure / white balance drift
        dab = np.hypot(d[..., 1], d[..., 2])
        mask = (dab > self.D_AB) | (np.abs(d[..., 0]) > self.D_L)
        # glare on a plastic cover / shiny table: the colour only moves TOWARD WHITE (brighter, less colourful,
        # same hue) -> a reflection, not a thing. Coloured or darker things still count.
        ab_e, ab_c = self.empty[..., 1:] - 128, cur[..., 1:] - 128
        ce, cc = np.hypot(ab_e[..., 0], ab_e[..., 1]), np.hypot(ab_c[..., 0], ab_c[..., 1])
        same_hue = (ab_e * ab_c).sum(axis=-1) > 0.8 * ce * cc
        whiter = (cur[..., 0] > self.empty[..., 0] + 8) & (cc <= ce + 3) & ((cc < self.GLARE_CHROMA) | same_hue)
        mask &= ~whiter
        mask = mask.astype(np.uint8)
        e = int(self.EDGE_MM * self.TOP_S)
        mask[:e, :], mask[-e:, :], mask[:, :e], mask[:, -e:] = 0, 0, 0, 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask)
        out = []
        for i in range(1, n):
            area = stats[i, cv2.CC_STAT_AREA] / self.TOP_S ** 2
            if area < self.MIN_MM2:
                continue
            pts = np.column_stack(np.nonzero(lab == i)[::-1]).astype(np.float32)
            (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
            box = cv2.boxPoints(((cx, cy), (w, h), ang)) / self.TOP_S        # mm
            out.append((cx / self.TOP_S, cy / self.TOP_S, max(w, h) / self.TOP_S, min(w, h) / self.TOP_S,
                        area, box))
        return sorted(out, key=lambda o: -o[4])

    def _auto_scene(self, frame, t, expected, hands_mm, dets):
        Hinv = np.linalg.inv(self.H)
        things = [o for o in self._changes(frame)
                  if all(math.dist(o[:2], hm) > 220 for hm in hands_mm)]      # the hand/arm itself -> hands STOP
        self.last_things = [o[:5] for o in things]          # (x, y, w, h, area): used to learn start positions
        free = list(range(len(things)))
        # Who is who. Each named thing (part, tray) is FOLLOWED from frame to frame: seen a moment ago -> the
        # nearest thing within MOVE_MM is it, wherever it goes. Lost for a while (picked up, carried, put down
        # elsewhere) -> a thing of about its size anywhere on the table is it. Never seen yet -> it must lie
        # within the FIX limit of where the plan expects it. Closest/cheapest pairs first, each used once.
        pairs = []
        for name, xy in expected.items():
            ax, ay, at, area = self.ident.get(name, (xy[0], xy[1], -1e9, None))
            recent = t - at < 1.0
            for i in free:
                d = math.dist(things[i][:2], (ax, ay))
                if recent and d <= self.MOVE_MM:
                    cost = d
                elif not recent and area:
                    ratio = things[i][4] / area
                    if not 0.4 < ratio < 2.5:
                        continue
                    cost = 400 + 0.2 * d + 300 * abs(math.log(ratio))
                elif not recent and d <= self.cfg.fix_mm:
                    cost = 400 + d
                else:
                    continue
                pairs.append((cost, name, i))
        used_names = set()
        for _, name, i in sorted(pairs):
            if name in used_names or i not in free:
                continue
            used_names.add(name)
            free.remove(i)
            x, y = things[i][:2]
            old = self.ident.get(name)
            self.ident[name] = (x, y, t, old[3] if old and old[3] else None)
            self._see(("object", name), x, y, t, 1.0)
            dets.append(Detection(-1, "object", name, _apply(Hinv, things[i][5]), (x, y)))
        for i in free:                                                       # everything else: obstacle
            x, y, w, h, _, box = things[i]
            prev = [(math.dist((tr.x, tr.y), (x, y)), k[1]) for k, tr in self.tracks.items() if k[0] == "obstacle"]
            prev = [p for p in prev if p[0] < 80]
            if prev:
                oid = min(prev)[1]
            else:
                self._ob_ids = getattr(self, "_ob_ids", 0) + 1
                oid = f"thing{self._ob_ids}"
            self._see(("obstacle", oid), x, y, t, 1.0, (round(w), round(h)))
            dets.append(Detection(-1, "obstacle", oid, _apply(Hinv, box), (x, y)))


