"""Reality Check - live camera.

    python camera/rc_camera.py                      # webcam 0, backend on http://127.0.0.1:8000
    python camera/rc_camera.py --cam 1 --hand-model camera/hand_landmarker.task
    python camera/rc_camera.py --video test.mp4     # replay a recording
    python camera/rc_camera.py --no-backend         # only see what the camera detects

Keys in the window:  q quit В· s save snapshot В· space freeze/unfreeze

The camera only SEES; the decision comes from the same backend checker the simulator uses
(POST /api/camera/scene). If the backend is down, the window says STOP (fail safe).
"""
import argparse
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backend"))
from reality_check.models import Plan  # noqa: E402
from reality_check.tape import TapeLayout, TapeVision, sample_color  # noqa: E402
from reality_check.vision import Layout, TableVision, draw  # noqa: E402


def http(url, body=None, timeout=1.0):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Poster(threading.Thread):
    """Sends the latest scene to the backend at `rate` Hz without blocking the video."""

    def __init__(self, backend, rate):
        super().__init__(daemon=True)
        self.backend, self.period = backend, 1.0 / rate
        self.scene, self.result, self.plan = None, None, None
        self._last_key = None
        self.lock = threading.Lock()

    def run(self):
        next_plan = 0
        while True:
            t0 = time.time()
            try:
                if t0 > next_plan:                                     # the plan can change in the UI
                    self.plan = Plan(**http(self.backend + "/api/plan"))
                    next_plan = t0 + 2
                with self.lock:
                    sc = self.scene
                if sc is not None:
                    res = http(self.backend + "/api/camera/scene", {"scene": sc, "log": False})
                    key = (res["decision"], res["headline"])
                    if key != self._last_key:                          # log only when the decision changes
                        http(self.backend + "/api/camera/scene", {"scene": sc, "log": True})
                        self._last_key = key
                        print(time.strftime("%H:%M:%S"), res["headline"])
                        for n in res.get("notifications") or []:
                            print("          to operator:", n)
                    self.result = res
            except Exception as e:
                self.result = {"decision": "STOP", "headline": f"STOP - backend not reachable ({e.__class__.__name__})"}
            time.sleep(max(0.0, self.period - (time.time() - t0)))


def open_camera(index, w, h):
    """Some Windows webcams give black frames through DirectShow - try Media Foundation first."""
    for api in (cv2.CAP_MSMF, cv2.CAP_DSHOW):
        cap = cv2.VideoCapture(index, api)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        t = time.time()
        while time.time() - t < 3:
            ok, f = cap.read()
            if ok and f.mean() > 3:
                return cap
        cap.release()
    return cv2.VideoCapture(index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--video", default="")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--layout", default=str(HERE / "layout.json"))
    ap.add_argument("--hand-model", default=str(HERE / "hand_landmarker.task"))
    ap.add_argument("--backend", default="http://127.0.0.1:8000")
    ap.add_argument("--rate", type=float, default=5.0, help="checks per second")
    ap.add_argument("--no-backend", action="store_true")
    ap.add_argument("--tape", action="store_true", help="no ArUco: tape corners + colours (camera/tape_layout.json)")
    ap.add_argument("--tape-layout", default=str(HERE / "tape_layout.json"))
    a = ap.parse_args()

    if a.video:
        cap = cv2.VideoCapture(a.video)
    else:
        cap = open_camera(a.cam, a.width, a.height)
    if not cap.isOpened():
        sys.exit(f"cannot open camera {a.cam or a.video}")

    if a.tape:
        tape = TapeLayout.load(a.tape_layout)
        vision = TapeVision(tape, hand_model=a.hand_model)
        targets = list(tape.colors)            # what a click teaches: corner, part, tray, box ...
        teach = {"i": None, "click": None}
        cv2.namedWindow("Reality Check - camera")
        cv2.setMouseCallback("Reality Check - camera",
                             lambda ev, x, y, *_: teach.update(click=(x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
        print("tape mode: press c, then click on the corner tape / part / tray / box to teach its colour")
    else:
        vision = TableVision(Layout.load(a.layout), hand_model=a.hand_model)
    print(f"camera open; hands: {vision.hand_status}")
    poster = None
    if not a.no_backend:
        poster = Poster(a.backend, a.rate)
        poster.start()

    shots = HERE / "shots"
    frozen, frame, t0 = False, None, time.time()
    while True:
        if not frozen:
            ok, frame = cap.read()
            if not ok:
                if a.video:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
        vf = vision.process(frame, time.time() - t0)
        if poster:
            with poster.lock:
                poster.scene = vf.scene.model_dump() if vf.calibrated else None
        result = poster.result if poster else None
        if poster and not vf.calibrated:
            result = None
        out = draw(frame.copy(), vf, result, poster.plan if poster else None)
        cv2.putText(out, f"hands: {vision.hand_status}" + ("  [FROZEN]" if frozen else ""),
                    (out.shape[1] - 330, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if a.tape:
            if teach["click"] and teach["i"] is not None:
                name = targets[teach["i"]]
                tape.colors[name] = sample_color(frame, *teach["click"])
                tape.save(a.tape_layout)
                print(f"colour of {name} = HSV {tape.colors[name]} (saved)")
                vision.H = None if name == tape.corner_color else vision.H
                teach["i"] = (teach["i"] + 1) % len(targets)
            teach["click"] = None
            if teach["i"] is not None:
                cv2.putText(out, f"CLICK ON: {targets[teach['i']]}  (c = next, x = done)", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("Reality Check - camera", out)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q") or cv2.getWindowProperty("Reality Check - camera", cv2.WND_PROP_VISIBLE) < 1:
            break
        if k == ord("s"):
            shots.mkdir(exist_ok=True)
            p = shots / time.strftime("cam_%H%M%S.png")
            cv2.imwrite(str(p), out)
            print("saved", p)
        if a.tape and k == ord("c"):
            teach["i"] = 0 if teach["i"] is None else (teach["i"] + 1) % len(targets)
        if a.tape and k == ord("x"):
            teach["i"] = None
        if k == ord(" "):
            frozen = not frozen
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()


