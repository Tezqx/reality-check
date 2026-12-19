from math import hypot


def dist(ax: float, ay: float, bx: float, by: float) -> float:
    return hypot(bx - ax, by - ay)


def segment_hits_rect(x0, y0, x1, y1, cx, cy, w, h, margin=0.0) -> bool:
    """True if segment (x0,y0)-(x1,y1) passes through the axis-aligned rect centred at (cx,cy),
    inflated by `margin` on every side (slab / Liang-Barsky test)."""
    xmin, xmax = cx - w / 2 - margin, cx + w / 2 + margin
    ymin, ymax = cy - h / 2 - margin, cy + h / 2 + margin
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if p == 0:
            if q < 0:
                return False
        else:
            t = q / p
            if p < 0:
                if t > t1:
                    return False
                t0 = max(t0, t)
            else:
                if t < t0:
                    return False
                t1 = min(t1, t)
    return t0 <= t1


def point_in_rect(x, y, xmin, ymin, xmax, ymax) -> bool:
    return xmin <= x <= xmax and ymin <= y <= ymax
