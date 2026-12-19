"""Synthetic evaluation: no-change, random shifts, obstacles on the path, hands in the zone.

Ground truth = the decision policy applied to the TRUE scene. The checker only sees the scene
through simulated camera noise (gaussian, per axis), so the metrics measure how robust the
decisions are to perception error — mismatches cluster near the 5 mm / 100 mm boundaries.
"""
import math
import random
import statistics

from .checker import check_plan, waypoints
from .config import DEFAULT, Config
from .models import Hand, ObservedObject, Obstacle, Plan, Scene
from .sample import default_plan, nominal_scene


def _noisy(scene: Scene, rng: random.Random, noise_mm: float) -> Scene:
    objs = {k: ObservedObject(x=o.x + rng.gauss(0, noise_mm), y=o.y + rng.gauss(0, noise_mm),
                              confidence=o.confidence) for k, o in scene.objects.items()}
    return scene.model_copy(update={"objects": objs})


def make_cases(plan: Plan, n: int, rng: random.Random, cfg: Config) -> list[tuple[str, Scene]]:
    cases: list[tuple[str, Scene]] = []
    base = nominal_scene(plan)

    for _ in range(n):  # no change
        cases.append(("no_change", base.model_copy(deep=True)))

    for _ in range(n):  # random shift of one object, 0..150 mm in a random direction
        s = base.model_copy(deep=True)
        name = rng.choice(list(plan.objects))
        mag, ang = rng.uniform(0, 150), rng.uniform(0, 2 * math.pi)
        o = s.objects[name]
        s.objects[name] = ObservedObject(x=o.x + mag * math.cos(ang), y=o.y + mag * math.sin(ang))
        cases.append(("shift", s))

    wps = waypoints(plan)
    for i in range(n):  # box dropped somewhere on the path
        s = base.model_copy(deep=True)
        (_, x0, y0), (_, x1, y1) = rng.choice(list(zip(wps, wps[1:])))
        t = rng.uniform(0.25, 0.75)
        size = rng.uniform(60, 150)
        s.obstacles = [Obstacle(id=f"box{i}", x=x0 + t * (x1 - x0) + rng.uniform(-20, 20),
                                y=y0 + t * (y1 - y0) + rng.uniform(-20, 20), w=size, h=size)]
        cases.append(("obstacle", s))

    for _ in range(n):  # hand over the table
        s = base.model_copy(deep=True)
        s.hands = [Hand(x=rng.uniform(0, cfg.table_w), y=rng.uniform(0, cfg.table_h))]
        cases.append(("hand", s))
    return cases


def evaluate(n: int = 20, seed: int = 7, noise_mm: float = 1.0, cfg: Config = DEFAULT) -> dict:
    rng = random.Random(seed)
    plan = default_plan()
    rows = []
    for category, true_scene in make_cases(plan, n, rng, cfg):
        expected = check_plan(plan, true_scene, cfg).decision
        res = check_plan(plan, _noisy(true_scene, rng, noise_mm), cfg)
        # safe = robot stops, or the plan it would run keeps clearance from the TRUE obstacles and no hand is in
        safe = res.decision == "STOP" or (
            not true_scene.hands
            and check_plan(res.corrected_plan, true_scene, cfg, allow_reroute=False).decision != "STOP")
        rerouted = res.decision != "STOP" and any(c.kind == "path" and c.status == "FIX" for c in res.checks)
        rows.append({"category": category, "expected": expected, "got": res.decision, "ms": res.check_ms,
                     "safe": safe, "rerouted": rerouted})

    def cat(c):
        return [r for r in rows if r["category"] == c]

    times = sorted(r["ms"] for r in rows)
    confusion = {e: {g: sum(1 for r in rows if r["expected"] == e and r["got"] == g) for g in ("GO", "FIX", "STOP")}
                 for e in ("GO", "FIX", "STOP")}
    unsafe = sum(1 for r in rows if r["expected"] == "STOP" and r["got"] != "STOP" and not r["safe"])
    return {
        "cases": len(rows),
        "noise_mm": noise_mm,
        "seed": seed,
        "accuracy": round(sum(r["expected"] == r["got"] for r in rows) / len(rows), 3),
        "shift_accuracy": round(sum(r["expected"] == r["got"] for r in cat("shift")) / n, 3),
        # obstacle handled safely = stopped, or rerouted with clearance verified against the true scene
        "obstacle_catch_rate": round(sum(r["safe"] for r in cat("obstacle")) / n, 3),
        "obstacle_rerouted": sum(r["rerouted"] for r in cat("obstacle")),
        "obstacle_stopped": sum(r["got"] == "STOP" for r in cat("obstacle")),
        "unsafe_runs": sum(not r["safe"] for r in rows),
        "hand_catch_rate": round(sum(r["got"] == "STOP" for r in cat("hand")) / n, 3),
        "false_stops": sum(r["got"] == "STOP" for r in cat("no_change")),
        "false_stop_rate": round(sum(r["got"] == "STOP" for r in cat("no_change")) / n, 3),
        "missed_stops": unsafe,
        "check_ms_mean": round(statistics.mean(times), 3),
        "check_ms_p95": round(times[int(0.95 * (len(times) - 1))], 3),
        "confusion_expected_vs_got": confusion,
    }
