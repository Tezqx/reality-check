"""Export a checked plan in the robot base frame (mm): JSON for scripts, KRL for KUKA tools.
Table frame -> robot base frame is a pure translation by the base position (top-down, same axes)."""
from datetime import datetime

from .config import DEFAULT, Config
from .models import Plan

APPROACH_MM = 100.0


def to_robot_frame(plan: Plan, cfg: Config = DEFAULT) -> dict:
    bx, by = cfg.base_x, cfg.base_y
    return {
        "name": plan.name,
        "frame": "robot_base",
        "units": "mm",
        "home": {"x": plan.home.x - bx, "y": plan.home.y - by, "z": 300.0},
        "steps": [{"id": s.id, "action": s.action, "x": round(s.x - bx, 1), "y": round(s.y - by, 1),
                   "z": s.z, "approach_mm": APPROACH_MM} for s in plan.steps],
    }


def to_krl(plan: Plan, decision: str, cfg: Config = DEFAULT) -> str:
    rf = to_robot_frame(plan, cfg)
    h = rf["home"]
    # SPTP/SLIN: the spline motions KSS 9.x (LBR iisy) uses; verified to parse in iiQWorks.Sim 1.4's KRL view.
    out = [
        "DEF rc_plan( )",
        f"  ; Reality Check export {datetime.now().isoformat(timespec='seconds')}  decision: {decision}",
        "  ; coordinates in robot BASE frame, mm. Gripper I/O are placeholders ($OUT[1]).",
        f"  SPTP {{X {h['x']:.1f}, Y {h['y']:.1f}, Z {h['z']:.1f}, A 0, B 0, C 180}}",
    ]
    for s in rf["steps"]:
        x, y, z, a = s["x"], s["y"], s["z"], s["approach_mm"]
        out += [
            f"  ; {s['id']} ({s['action']})",
            f"  SPTP {{X {x:.1f}, Y {y:.1f}, Z {z + a:.1f}, A 0, B 0, C 180}}",
            f"  SLIN {{X {x:.1f}, Y {y:.1f}, Z {z:.1f}, A 0, B 0, C 180}}",
            f"  $OUT[1] = {'TRUE' if s['action'] == 'pick' else 'FALSE'}",
            "  WAIT SEC 0.3",
            f"  SLIN {{X {x:.1f}, Y {y:.1f}, Z {z + a:.1f}, A 0, B 0, C 180}}",
        ]
    out += [f"  SPTP {{X {h['x']:.1f}, Y {h['y']:.1f}, Z {h['z']:.1f}, A 0, B 0, C 180}}", "END", ""]
    return "\n".join(out)
