"""Default pick-and-place plan and the scene where everything is where the plan expects it."""
from .models import XY, ObservedObject, Plan, Scene, Step


def default_plan() -> Plan:
    return Plan(
        name="pick_part_to_tray",
        home=XY(x=250, y=450),
        objects={"part": XY(x=400, y=200), "tray": XY(x=700, y=150)},
        steps=[
            Step(id="pick1", action="pick", x=400, y=200, z=20, object="part"),
            Step(id="place1", action="place", x=700, y=150, z=40, object="tray"),
        ],
    )


def nominal_scene(plan: Plan | None = None) -> Scene:
    plan = plan or default_plan()
    return Scene(objects={k: ObservedObject(x=v.x, y=v.y) for k, v in plan.objects.items()})
