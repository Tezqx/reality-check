from typing import Literal, Optional

from pydantic import BaseModel, Field

Decision = Literal["GO", "FIX", "STOP"]
SEVERITY = {"GO": 0, "FIX": 1, "STOP": 2}


class XY(BaseModel):
    x: float
    y: float


class Step(BaseModel):
    id: str
    action: Literal["move", "pick", "place"] = "move"
    x: float
    y: float
    z: float = 0.0
    object: Optional[str] = Field(
        default=None, description="Object this point is taught relative to; it moves with the object on FIX."
    )


class Plan(BaseModel):
    name: str = "plan"
    home: XY
    objects: dict[str, XY] = Field(description="Where the program assumes each object is (table frame, mm).")
    steps: list[Step]


class ObservedObject(BaseModel):
    x: float
    y: float
    confidence: float = 1.0


class Obstacle(BaseModel):
    id: str
    x: float  # centre
    y: float
    w: float = 100.0
    h: float = 100.0


class Hand(BaseModel):
    x: float
    y: float
    confidence: float = 1.0


class Scene(BaseModel):
    objects: dict[str, ObservedObject] = {}
    obstacles: list[Obstacle] = []
    hands: list[Hand] = []
    source: str = "sim"


class Check(BaseModel):
    assumption: str
    kind: Literal["object", "reach", "path", "human", "plan"]
    status: Decision
    reason: str
    subject: Optional[str] = None
    expected: Optional[dict] = None
    observed: Optional[dict] = None
    offset_mm: Optional[float] = None


class CheckResult(BaseModel):
    decision: Decision
    checks: list[Check]
    corrections: dict[str, XY] = {}
    corrected_plan: Optional[Plan] = None
    headline: str = ""
    explanation: list[str] = []
    operator_action: str = ""
    notifications: list[str] = []   # messages for the employee (e.g. "remove box1 ...")
    check_ms: float = 0.0


class CheckRequest(BaseModel):
    plan: Plan
    scene: Scene
    explain_llm: bool = False
    log: bool = True
    allow_reroute: bool = True  # False while the robot is executing this plan
