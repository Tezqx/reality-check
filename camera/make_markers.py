"""Printable ArUco markers for Reality Check (A4 PDF, true size at 100 % print scale).

    python camera/make_markers.py                 # 60 mm markers -> camera/markers.pdf
    python camera/make_markers.py --mm 35         # small markers for a desk demo

Page 1: the 4 table-corner markers (tape them at the positions in camera/layout.json).
Page 2: part, tray, boxes.   Page 3: two "hand" markers (fallback when MediaPipe is not used).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from reality_check.vision import DICTS, Layout  # noqa: E402

DPI = 300
A4 = (2480, 3508)  # px at 300 dpi
MM = DPI / 25.4


def font(size):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def page(items, side_mm, dictionary, title):
    img = Image.new("L", A4, 255)
    d = ImageDraw.Draw(img)
    d.text((int(15 * MM), int(10 * MM)), title, fill=0, font=font(55))
    d.text((int(15 * MM), int(20 * MM)), f"Print at 100 % (no 'fit to page'). Black square must measure "
                                         f"{side_mm:.0f} mm.", fill=0, font=font(38))
    side = int(round(side_mm * MM))
    quiet = int(round(6 * MM))                     # white border so the detector sees the edge
    cell_w, cell_h = side + 2 * quiet + int(8 * MM), side + 2 * quiet + int(14 * MM)
    cols = max(1, (A4[0] - int(20 * MM)) // cell_w)
    x0, y0 = int(15 * MM), int(28 * MM)
    aru = cv2.aruco.getPredefinedDictionary(DICTS[dictionary])
    for k, (mid, label) in enumerate(items):
        cx, cy = x0 + (k % cols) * cell_w, y0 + (k // cols) * cell_h
        m = cv2.aruco.generateImageMarker(aru, mid, side)
        d.rectangle([cx, cy, cx + side + 2 * quiet, cy + side + 2 * quiet], outline=160, width=3)  # cut line
        img.paste(Image.fromarray(m), (cx + quiet, cy + quiet))
        d.text((cx + quiet, cy + side + 2 * quiet + 10), f"id {mid} - {label}", fill=0, font=font(42))
        # arrow showing which edge points to the robot (not required by the software, just tidy)
    return img.convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", default=str(Path(__file__).with_name("layout.json")))
    ap.add_argument("--mm", type=float, default=None, help="marker side in mm (default: layout marker_mm)")
    ap.add_argument("--out", default=str(Path(__file__).with_name("markers.pdf")))
    a = ap.parse_args()
    lay = Layout.load(a.layout)
    mm = a.mm or lay.marker_mm
    corners = [(i, f"corner at table ({p[0]:.0f}, {p[1]:.0f}) mm") for i, p in lay.corners.items()]
    things = [(i, n) for i, n in lay.objects.items()] + \
             [(i, f"{n} ({w}x{h} mm)") for i, (n, w, h) in lay.obstacles.items()]
    hands = [(i, "hand / glove") for i in lay.hand_markers]
    pages = [page(corners, mm, lay.dictionary, "Reality Check - table corner markers"),
             page(things, mm, lay.dictionary, "Reality Check - objects and obstacles"),
             page(hands, mm, lay.dictionary, "Reality Check - hand markers (fallback)")]
    pages[0].save(a.out, save_all=True, append_images=pages[1:], resolution=DPI)
    for k, p in enumerate(pages):
        p.save(Path(a.out).with_name(f"{Path(a.out).stem}_p{k + 1}.png"))
    print(f"wrote {a.out} ({len(pages)} pages, {mm:.0f} mm markers)")


if __name__ == "__main__":
    main()

