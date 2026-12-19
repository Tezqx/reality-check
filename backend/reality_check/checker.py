"""Deterministic plan-vs-reality checker. Pure functions: same inputs -> same decision.

Pipeline:
  1. objects  — every object the plan assumes is compared with what was observed
  2. correct  — plan points taught relative to a moved object are shifted (FIX candidates)
  3. reach    — every (corrected) point must be inside the robot's reach annulus
  4. path     — the TCP path home -> steps -> home must keep clearance from every obstacle
  5. human    — no hand may be inside the work zone
Overall decision = the most severe single check (GO < FIX < STOP).
"""
from math import hypot
from time import perf_counter

from .config import DEFAULT, Config
from .explain import explain
from .geometry import dist, point_in_rect, segment_hits_rect
from .models import SEVERITY, XY, Check, CheckResult, Plan, Scene, Step


def _xy(x, y) -> dict:
    return {"x": round(x, 1), "y": round(y, 1)}


def check_objects(plan: Plan, scene: Scene, cfg: Config) -> tuple[list[Check], dict[str, XY]]:
    checks: list[Check] = []
    deltas: dict[str, XY] = {}
    for name, exp in plan.objects.items():
        assumption = f"{name} at ({exp.x:.0f}, {exp.y:.0f})"
        obs = scene.objects.get(name)
        if obs is None:
            checks.append(Check(assumption=assumption, kind="object", subject=name, status="STOP",
                                reason=f"{name} not found in the scene", expected=_xy(exp.x, exp.y)))
            continue
        dx, dy = obs.x - exp.x, obs.y - exp.y
        off = hypot(dx, dy)
        common = dict(assumption=assumption, kind="object", subject=name, expected=_xy(exp.x, exp.y),
                      observed={**_xy(obs.x, obs.y), "confidence": round(obs.confidence, 2)},
                      offset_mm=round(off, 1))
        if obs.confidence < cfg.min_confidence:
            checks.append(Check(**common, status="STOP",
                                reason=f"{name} not seen confidently (confidence {obs.confidence:.2f} "
                                       f"< {cfg.min_confidence:.2f}); cannot verify its position"))
        elif off <= cfg.go_mm:
            checks.append(Check(**common, status="GO",
                                reason=f"{name} within tolerance ({off:.1f} mm <= {cfg.go_mm:.0f} mm)"))
        elif off <= cfg.fix_mm:
            deltas[name] = XY(x=dx, y=dy)
            checks.append(Check(**common, status="FIX",
                                reason=f"{name} moved {off:.0f} mm (dx {dx:+.0f}, dy {dy:+.0f}); "
                                       f"points taught on {name} shifted to match"))
        else:
            checks.append(Check(**common, status="STOP",
                                reason=f"{name} moved {off:.0f} mm, more than the {cfg.fix_mm:.0f} mm "
                                       f"auto-correct limit; the plan's assumption is broken"))
    return checks, deltas


def correct_plan(plan: Plan, deltas: dict[str, XY]) -> tuple[Plan, list[Check]]:
    checks: list[Check] = []
    steps = []
    for s in plan.steps:
        if s.object and s.object not in plan.objects:
            checks.append(Check(assumption=f"step {s.id} refers to known object", kind="plan", subject=s.id,
                                status="STOP", reason=f"step {s.id} refers to unknown object '{s.object}'"))
        d = deltas.get(s.object) if s.object else None
        steps.append(s.model_copy(update={"x": s.x + d.x, "y": s.y + d.y}) if d else s.model_copy())
    # the corrected plan's assumptions are the observed positions, so re-checking it gives GO for objects
    objects = {k: (XY(x=v.x + deltas[k].x, y=v.y + deltas[k].y) if k in deltas else v)
               for k, v in plan.objects.items()}
    return plan.model_copy(update={"steps": steps, "objects": objects}), checks


def check_reach(plan: Plan, cfg: Config, moved: set[str]) -> list[Check]:
    bad: list[Check] = []
    points = [("home", plan.home.x, plan.home.y, None)] + [(s.id, s.x, s.y, s.object) for s in plan.steps]
    for pid, x, y, obj in points:
        r = dist(cfg.base_x, cfg.base_y, x, y)
        if not (cfg.reach_min_mm <= r <= cfg.reach_max_mm):
            after = " after correction" if obj in moved else ""
            bad.append(Check(assumption=f"{pid} reachable", kind="reach", subject=pid, status="STOP",
                             observed={**_xy(x, y), "distance_mm": round(r, 1)},
                             reason=f"{pid} at ({x:.0f}, {y:.0f}) is {r:.0f} mm from the base{after}, outside "
                                    f"reach {cfg.reach_min_mm:.0f}-{cfg.reach_max_mm:.0f} mm"))
    if bad:
        return bad
    return [Check(assumption="all points reachable", kind="reach", status="GO",
                  reason=f"all {len(points)} points inside reach {cfg.reach_min_mm:.0f}-{cfg.reach_max_mm:.0f} mm")]


def waypoints(plan: Plan) -> list[tuple[str, float, float]]:
    return ([("home", plan.home.x, plan.home.y)] + [(s.id, s.x, s.y) for s in plan.steps]
            + [("home", plan.home.x, plan.home.y)])


def _blocks(x0, y0, x1, y1, ob, cfg) -> bool:
    return segment_hits_rect(x0, y0, x1, y1, ob.x, ob.y, ob.w, ob.h, cfg.clearance_mm)


def _inside(x, y, ob, margin) -> bool:
    return abs(x - ob.x) <= ob.w / 2 + margin and abs(y - ob.y) <= ob.h / 2 + margin


def _point_ok(x, y, cfg: Config) -> bool:
    m = cfg.zone_margin_mm
    r = dist(cfg.base_x, cfg.base_y, x, y)
    return (cfg.reach_min_mm <= r <= cfg.reach_max_mm
            and -m <= x <= cfg.table_w + m and -m <= y <= cfg.table_h + m)


def _find_detour(a, b, obstacles, blockers, cfg: Config):
    """Shortest list of 1-2 via points (x, y) so that a -> via... -> b keeps clearance from every obstacle."""
    cands = []
    for ob in blockers:
        for off in (cfg.clearance_mm + 30, cfg.clearance_mm + 90):
            hx, hy = ob.w / 2 + off, ob.h / 2 + off
            cands += [(ob.x + sx * hx, ob.y + sy * hy) for sx in (-1, 1) for sy in (-1, 1)]
            cands += [(ob.x, ob.y + hy), (ob.x, ob.y - hy), (ob.x + hx, ob.y), (ob.x - hx, ob.y)]
    cands = [c for c in cands if _point_ok(*c, cfg)]

    def free(p, q):
        return not any(_blocks(p[0], p[1], q[0], q[1], ob, cfg) for ob in obstacles)

    def length(pts):
        return sum(hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(pts, pts[1:]))

    best = None
    for c in cands:
        if free(a, c) and free(c, b):
            route = [a, c, b]
            if best is None or length(route) < length(best):
                best = route
    if best is None:
        for c1 in cands:
            if not free(a, c1):
                continue
            for c2 in cands:
                if c2 != c1 and free(c1, c2) and free(c2, b):
                    route = [a, c1, c2, b]
                    if best is None or length(route) < length(best):
                        best = route
    if best is None:
        return None, 0.0
    return best[1:-1], length(best) - hypot(b[0] - a[0], b[1] - a[1])


def check_path(plan: Plan, scene: Scene, cfg: Config, allow_reroute: bool = True) -> tuple[list[Check], Plan]:
    """Every segment home -> steps -> home must keep clearance. A blocked segment gets a detour (FIX)
    when one exists and rerouting is allowed; otherwise STOP. Returns the checks and the routed plan."""
    obstacles = scene.obstacles
    wps = waypoints(plan)
    checks: list[Check] = []
    new_steps = []
    via_n = 0
    step_iter = iter(plan.steps)
    for i, ((a, x0, y0), (b, x1, y1)) in enumerate(zip(wps, wps[1:])):
        blockers = [ob for ob in obstacles if _blocks(x0, y0, x1, y1, ob, cfg)]
        if blockers:
            names = ", ".join(f"'{ob.id}' at ({ob.x:.0f}, {ob.y:.0f})" for ob in blockers)
            observed = {**_xy(blockers[0].x, blockers[0].y), "w": blockers[0].w, "h": blockers[0].h}
            covering = [ob for ob in blockers
                        if _inside(x0, y0, ob, cfg.clearance_mm) or _inside(x1, y1, ob, cfg.clearance_mm)]
            vias, extra = (None, 0.0)
            if allow_reroute and cfg.reroute_enabled and not covering:
                vias, extra = _find_detour((x0, y0), (x1, y1), obstacles, blockers, cfg)
            if vias:
                via_ids = []
                for vx, vy in vias:
                    via_n += 1
                    vid = f"via{via_n}"
                    via_ids.append(f"({vx:.0f}, {vy:.0f})")
                    new_steps.append(Step(id=vid, action="move", x=round(vx, 1), y=round(vy, 1),
                                          z=cfg.transit_z_mm))
                checks.append(Check(assumption=f"path {a} -> {b} is free", kind="path", subject=blockers[0].id,
                                    status="FIX", observed=observed,
                                    reason=f"obstacle {names} blocks {a} -> {b}; rerouted via "
                                           f"{' -> '.join(via_ids)} (+{extra:.0f} mm), clearance "
                                           f"{cfg.clearance_mm:.0f} mm kept"))
            else:
                why = ("it sits on a target point" if covering else
                       "rerouting is disabled while moving" if not allow_reroute else
                       "rerouting is disabled" if not cfg.reroute_enabled else "no safe detour found")
                checks.append(Check(assumption=f"path {a} -> {b} is free", kind="path", subject=blockers[0].id,
                                    status="STOP", observed=observed,
                                    reason=f"obstacle {names} blocks {a} -> {b} and {why} "
                                           f"(needs {cfg.clearance_mm:.0f} mm clearance)"))
        if i < len(plan.steps):
            new_steps.append(next(step_iter))
    routed = plan.model_copy(update={"steps": new_steps})
    if checks:
        return checks, routed
    return [Check(assumption="path is free", kind="path", status="GO",
                  reason=f"path clear of {len(obstacles)} obstacle(s) with {cfg.clearance_mm:.0f} mm clearance")], routed


def check_humans(scene: Scene, cfg: Config) -> list[Check]:
    m = cfg.zone_margin_mm
    inside = [h for h in scene.hands if point_in_rect(h.x, h.y, -m, -m, cfg.table_w + m, cfg.table_h + m)]
    if inside:
        h = inside[0]
        return [Check(assumption="no human in zone", kind="human", status="STOP",
                      observed={**_xy(h.x, h.y), "count": len(inside)},
                      reason=f"human hand in the work zone at ({h.x:.0f}, {h.y:.0f}); "
                             f"robot holds until the zone is clear")]
    return [Check(assumption="no human in zone", kind="human", status="GO", reason="no hand in the work zone")]


def check_plan(plan: Plan, scene: Scene, cfg: Config = DEFAULT, allow_reroute: bool = True) -> CheckResult:
    """allow_reroute=False is used while the robot is already moving: then the plan being executed is
    checked as-is, and anything on its path stops the robot instead of producing a new route."""
    t0 = perf_counter()
    checks, deltas = check_objects(plan, scene, cfg)
    corrected, plan_checks = correct_plan(plan, deltas)
    checks += plan_checks
    checks += check_reach(corrected, cfg, set(deltas))
    path_checks, corrected = check_path(corrected, scene, cfg, allow_reroute)
    checks += path_checks
    checks += check_humans(scene, cfg)

    decision = max((c.status for c in checks), key=SEVERITY.__getitem__)
    result = CheckResult(
        decision=decision,
        checks=checks,
        corrections=deltas,
        corrected_plan=corrected if decision != "STOP" else None,
    )
    result.headline, result.explanation, result.operator_action = explain(result)
    result.check_ms = round((perf_counter() - t0) * 1000, 3)
    return result
