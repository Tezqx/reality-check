"""Thresholds and cell geometry. Starting values from the brief — tune on site."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    # Decision thresholds (mm)
    go_mm: float = 5.0            # offset <= go_mm            -> GO
    fix_mm: float = 100.0         # go_mm < offset <= fix_mm   -> FIX (if safe), else STOP
    min_confidence: float = 0.6   # below this an object is "not seen confidently" -> STOP

    # Path check: the TCP corridor must keep this clearance from every obstacle (mm)
    clearance_mm: float = 40.0
    # Static obstacles on the path: plan a detour (FIX) and notify the operator instead of stopping.
    # Hands never get a detour. RC_REROUTE_ENABLED=0 restores the strict "obstacle -> STOP" policy.
    reroute_enabled: float = 1.0
    transit_z_mm: float = 150.0   # height of detour via-points above the table

    # Robot (top-down, table frame, mm). LBR iisy R930-ish reach, with margin.
    base_x: float = 0.0
    base_y: float = 350.0
    reach_min_mm: float = 150.0
    reach_max_mm: float = 900.0
    link1_mm: float = 450.0       # only used by the frontend 2-link animation
    link2_mm: float = 480.0

    # Table / human zone (table frame, mm): any hand inside this rect stops the robot
    table_w: float = 1200.0
    table_h: float = 700.0
    zone_margin_mm: float = 50.0

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def from_env() -> Config:
    """Override any field with an env var RC_<FIELD>, e.g. RC_REACH_MAX_MM=760 for an iisy R760."""
    import os
    kw = {}
    for name in Config.__dataclass_fields__:
        v = os.environ.get("RC_" + name.upper())
        if v is not None:
            kw[name] = float(v)
    return Config(**kw)


DEFAULT = from_env()
