import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

from app import app  # noqa: E402
from reality_check.checker import check_plan  # noqa: E402
from reality_check.evaluation import evaluate  # noqa: E402
from reality_check.export import to_krl  # noqa: E402
from reality_check.geometry import segment_hits_rect  # noqa: E402
from reality_check.models import Hand, ObservedObject, Obstacle  # noqa: E402
from reality_check.sample import default_plan, nominal_scene  # noqa: E402

PLAN = default_plan()


def scene(**moves):
    s = nominal_scene(PLAN)
    for name, (dx, dy) in moves.items():
        o = s.objects[name]
        s.objects[name] = ObservedObject(x=o.x + dx, y=o.y + dy)
    return s


def test_nominal_is_go():
    r = check_plan(PLAN, scene())
    assert r.decision == "GO"
    assert r.corrected_plan is not None


def test_small_offset_is_go():
    assert check_plan(PLAN, scene(tray=(3, -3))).decision == "GO"


def test_tray_moved_80mm_is_fix_and_point_shifted():
    r = check_plan(PLAN, scene(tray=(80, 0)))
    assert r.decision == "FIX"
    place = next(s for s in r.corrected_plan.steps if s.id == "place1")
    assert (place.x, place.y) == (780, 150)
    pick = next(s for s in r.corrected_plan.steps if s.id == "pick1")
    assert (pick.x, pick.y) == (400, 200)  # untouched


def test_moved_more_than_100mm_is_stop():
    r = check_plan(PLAN, scene(part=(0, 120)))
    assert r.decision == "STOP"
    assert r.corrected_plan is None


def test_missing_object_is_stop():
    s = scene()
    del s.objects["part"]
    assert check_plan(PLAN, s).decision == "STOP"


def test_low_confidence_is_stop():
    s = scene()
    s.objects["tray"] = ObservedObject(x=760, y=150, confidence=0.3)
    assert check_plan(PLAN, s).decision == "STOP"


def test_fix_that_becomes_unreachable_is_stop():
    # tray at (700,150) is 728 mm from base (0,350); +100 in x -> 825 mm ok; push tray far
    plan = PLAN.model_copy(deep=True)
    plan.objects["tray"].x = 850
    plan.steps[1].x = 850
    s = nominal_scene(plan)
    s.objects["tray"] = ObservedObject(x=940, y=150)  # 90 mm move -> 961 mm from base
    r = check_plan(plan, s)
    assert r.decision == "STOP"
    assert any(c.kind == "reach" and c.status == "STOP" for c in r.checks)


def _path_clear(plan, obstacles, clearance=40):
    pts = [(plan.home.x, plan.home.y)] + [(s.x, s.y) for s in plan.steps] + [(plan.home.x, plan.home.y)]
    return not any(segment_hits_rect(a[0], a[1], b[0], b[1], o.x, o.y, o.w, o.h, clearance)
                   for a, b in zip(pts, pts[1:]) for o in obstacles)


def test_box_on_path_is_rerouted_and_operator_notified():
    s = scene()
    s.obstacles = [Obstacle(id="box", x=550, y=175, w=80, h=80)]
    r = check_plan(PLAN, s)
    assert r.decision == "FIX"
    assert any(c.kind == "path" and c.status == "FIX" for c in r.checks)
    vias = [st for st in r.corrected_plan.steps if st.id.startswith("via")]
    assert vias and all(v.action == "move" for v in vias)
    ids = [st.id for st in r.corrected_plan.steps]
    assert ids.index("pick1") < ids.index(vias[0].id) < ids.index("place1")  # detour between pick and place
    assert _path_clear(r.corrected_plan, s.obstacles)
    assert r.notifications and "box" in r.notifications[0]


def test_box_on_target_is_stop():
    s = scene()
    s.obstacles = [Obstacle(id="box", x=700, y=150, w=80, h=80)]  # sits on the tray / place point
    r = check_plan(PLAN, s)
    assert r.decision == "STOP" and "target point" in r.headline


def test_reroute_disabled_while_moving_is_stop():
    s = scene()
    s.obstacles = [Obstacle(id="box", x=550, y=175, w=80, h=80)]
    assert check_plan(PLAN, s, allow_reroute=False).decision == "STOP"


def test_executing_rerouted_plan_rechecks_as_go():
    s = scene(tray=(80, 0))
    s.obstacles = [Obstacle(id="box", x=590, y=175, w=80, h=80)]
    r = check_plan(PLAN, s)
    assert r.decision == "FIX"
    again = check_plan(r.corrected_plan, s, allow_reroute=False)  # monitor during motion
    assert again.decision == "GO", again.headline


def test_no_detour_possible_is_stop():
    s = scene()
    s.obstacles = [Obstacle(id="wall", x=550, y=350, w=60, h=800)]  # wall across the whole table
    assert check_plan(PLAN, s).decision == "STOP"


def test_box_off_path_is_go():
    s = scene()
    s.obstacles = [Obstacle(id="box", x=1000, y=600, w=80, h=80)]
    assert check_plan(PLAN, s).decision == "GO"


def test_fix_checks_path_of_corrected_plan():
    # obstacle sits where the tray moved to: the original path is free, the corrected one is not
    s = scene(tray=(0, -90))
    s.obstacles = [Obstacle(id="box", x=700, y=40, w=40, h=40)]
    assert check_plan(PLAN, s).decision == "STOP"


def test_hand_in_zone_stops_and_resumes():
    s = scene()
    s.hands = [Hand(x=500, y=300)]
    assert check_plan(PLAN, s).decision == "STOP"
    s.hands = [Hand(x=1500, y=300)]  # left the zone
    assert check_plan(PLAN, s).decision == "GO"


def test_segment_rect():
    assert segment_hits_rect(0, 0, 10, 0, 5, 0, 2, 2)
    assert not segment_hits_rect(0, 0, 10, 0, 5, 5, 2, 2)
    assert segment_hits_rect(0, 0, 10, 0, 5, 5, 2, 2, margin=5)


def test_krl_export_in_base_frame():
    krl = to_krl(PLAN, "GO")
    assert "DEF rc_plan( )" in krl and "END" in krl
    assert "X 400.0, Y -150.0" in krl  # part (400,200) - base (0,350)


def test_evaluation_targets():
    m = evaluate(n=20, seed=7, noise_mm=1.0)
    assert m["cases"] == 80
    assert m["obstacle_catch_rate"] == 1.0
    assert m["obstacle_rerouted"] > 0
    assert m["hand_catch_rate"] == 1.0
    assert m["false_stops"] == 0
    assert m["missed_stops"] == 0
    assert m["unsafe_runs"] == 0


def test_api_check_and_sim_cycle():
    c = TestClient(app)
    body = {"plan": PLAN.model_dump(), "scene": scene(tray=(80, 0)).model_dump(), "log": False}
    r = c.post("/api/check", json=body).json()
    assert r["decision"] == "FIX" and r["log_entry"] is None
    r = c.post("/api/sim/cycle", json={"scene": scene().model_dump(), "log": False}).json()
    assert r["decision"] == "GO"
    assert r["robot_frame_plan"]["steps"][0]["x"] == 400.0
    assert c.get("/api/sim/state").json()["result"]["decision"] == "GO"
