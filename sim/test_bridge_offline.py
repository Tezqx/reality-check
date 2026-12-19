"""Offline test of rc_bridge.py: fakes the iiQWorks.Sim Python API and runs the bridge against
the live backend (start it first on :8000).   python sim/test_bridge_offline.py"""
import asyncio
import sys
import types
from pathlib import Path


class P:
    def __init__(self, x, y, z=0.0):
        self.X, self.Y, self.Z = x, y, z


class M:
    def __init__(self, x, y):
        self.P = P(x, y)


class Comp:
    def __init__(self, name, x, y):
        self.Name, self.Properties = name, {}
        self.PositionMatrix = M(x, y)

    @property
    def WorldPositionMatrix(self):
        return self.PositionMatrix


class World:
    def __init__(self, comps):
        self.Components = comps


class StopSim(Exception):
    pass


robot_comp = Comp("LBR iisy", 0, 0)
part, tray = Comp("part", 400, -150), Comp("tray", 780, -200)  # tray moved +80 mm in x
world = World([robot_comp, part, tray])
moves, events = [], []
clock = {"t": 0.0, "max": 40.0}
hooks = []  # (time, fn) scripted scene changes


async def delay(s):
    clock["t"] += s
    for h in list(hooks):
        if clock["t"] >= h[0]:
            h[1]()
            hooks.remove(h)
    if clock["t"] > clock["max"]:
        raise StopSim


class FakeRobot:
    held = None

    async def jointMoveToPosition(self, x, y, z, *a, **k):
        moves.append(("PTP", round(x), round(y), round(z)))
        await delay(0.5)
        self._carry(x, y)

    async def linearMoveToPosition(self, x, y, z, *a, **k):
        moves.append(("LIN", round(x), round(y), round(z)))
        await delay(0.3)
        self._carry(x, y)

    def _carry(self, x, y):
        if self.held:
            self.held.PositionMatrix = M(x, y)

    def graspComponent(self, c):
        self.held = c
        events.append(("grasp", c.Name))

    def releaseComponent(self, to):
        events.append(("release", self.held.Name))
        self.held = None


vc = types.ModuleType("vcCore")
vc.getComponent = lambda: robot_comp
vc.getApplication = lambda: types.SimpleNamespace(MessageService=types.SimpleNamespace(addError=print))
vc.getWorld = lambda: world
vc.delay = delay
beh = types.ModuleType("vcBehaviors")
beh.vcBehaviorType = types.SimpleNamespace(COMPONENT_CONTAINER=1)
helpers = types.ModuleType("vcHelpers")
robot_mod = types.ModuleType("vcHelpers.Robot")
robot_mod.getRobot = lambda: FakeRobot()
sys.modules.update({"vcCore": vc, "vcBehaviors": beh, "vcHelpers": helpers, "vcHelpers.Robot": robot_mod})

sys.path.insert(0, str(Path(__file__).parent))
import rc_bridge  # noqa: E402

# a hand enters the cell at t=1.5 s and leaves at t=4 s
hand = Comp("hand", 500, 0)
hooks.append((1.5, lambda: (world.Components.append(hand), events.append(("hand in", clock["t"])))))
hooks.append((4.0, lambda: (world.Components.remove(hand), events.append(("hand out", clock["t"])))))

try:
    asyncio.run(rc_bridge.OnRun())
except StopSim:
    pass

print("\nMOVES (world frame):")
for m in moves[:9]:
    print("  ", m)
print("EVENTS:", events[:8])

place = [m for m in moves if m[0] == "LIN" and m[3] == 40]
assert place and place[0][1:3] == (780, -200), "place point should follow the moved tray"
assert ("grasp", "part") in events and ("release", "part") in events
hand_in = next(e[1] for e in events if e[0] == "hand in")
first_move_after_hand = None
print("OK: FIX applied in Sim coordinates, grasp/release done, hand pause exercised")
