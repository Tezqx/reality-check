# Free 3D simulator: MuJoCo (works now, no licence)

`pip install mujoco pillow`, start the backend, then:

```
python sim/mujoco_cell.py --demo      # scripted demo: GO, then FIX (tray +80 mm), STOP (box), STOP (hand), resume
python sim/mujoco_cell.py             # interactive: double-click an object, Ctrl+Right-drag to move it
python sim/mujoco_cell.py --demo --headless --snapshots sim/export/shots   # no window, saves PNGs
```

- **Cell:** an iisy-style 6-axis arm, built from simple shapes with about 930 mm reach (not KUKA's CAD model).
  It sits on a table with a `part`, a `tray`, an obstacle `box1` and a `hand`.
- **Checks:** before every motion, and every 0.2 s while moving, the cell posts what it sees to `/api/sim/cycle`.
  GO and FIX run the corrected plan; STOP holds the arm and it resumes when the scene is clear.
- **Status light:** the lamp on the pole turns green, amber or red.
- **Web view:** the web UI ("Live from simulator") mirrors it, and the log marks these checks as `mujoco`.
- **Obstacles get a detour.** A box on the path makes the checker plan a way around it with 1–2 via
  points at 150 mm, keeping 40 mm clearance. The decision is **FIX**, and the operator gets a message:
  "Please remove 'box1' …". It's still **STOP** when the box sits on the part or the tray, when no safe
  detour exists, or when something lands on the route while the arm is already moving.
- **Hands always STOP.** The robot resumes when the hand is gone.
- To turn detours off and go back to "obstacle → STOP": `$env:RC_REROUTE_ENABLED=0`.
- **Tested 19 Dec:** the demo gave GO → FIX (tray) → FIX with a detour around the box plus an operator message
  → STOP (hand) → resume, and 4 cycles completed.

# Running Reality Check in iiQWorks.Sim 1.4

## With Sim Lite (no licence): load the corrected program
Lite can't run motion ("Simulation execution is not available with the current license"), but it
does parse KRL. Tested on 19 Dec:
1. In the web UI, run a check that gives FIX, then click **Export KRL**. The motion lines use SPTP/SLIN.
2. In Sim Lite, open `sim/export/reality_check_lite.vcmx`, or add an *LBR iisy 15 R930* from the
   eCatalog by double-clicking it.
3. In the left program panel, click the **KRL view** icon (Ctrl+Alt+K) and paste the motion lines
   above the last `SPTP HOME`.
4. Toggle KRL view off: the lines appear as real SPTP/SLIN motion statements in KUKA's tool.

## With full Sim (licence): run the closed loop

> **Needs an activated Sim.** If you choose "Continue without Activation", you get *iiQWorks.Sim Lite*,
> which only has the CONFIGURATION tab (controllers and devices). It has no 3D layout, no simulation
> and no Python scripting, so the bridge cannot run there. Activate with a my.KUKA account, or ask
> the KUKA team at the hackathon for a licensed seat. The eCatalog includes LBR iisy 3 R760,
> 6 R1300, 11 R1300 and 15 R930. Use 15 R930 to match the default 900 mm reach.

1. Start the backend (from the project root):
   `python -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000`
   The UI is at http://127.0.0.1:8000. Switch it to "Live from iiQWorks.Sim".
2. In iiQWorks.Sim, build the cell (world frame, mm):
   - LBR iisy robot at the world origin, with a gripper tool if you have one.
   - A small block named `part` at (400, -150, 0).
   - A tray or block named `tray` at (700, -200, 0).
   - Optional: blocks named `box1`, `box2` … for obstacles, and one named `hand`.
3. Select the robot, then in the Component Graph add a Behavior "Python Script". Paste `rc_bridge.py`, then compile.
4. Press Play. Then try these:
   - Move `tray` about 80 mm: the result should be FIX and the robot places at the new spot.
   - Put `box1` between the part and the tray: STOP.
   - Move `hand` onto the table: STOP. Move it off the table and the robot resumes.

If the robot isn't at the world origin, change `TABLE_ORIGIN` in `rc_bridge.py`.
If the iisy variant has a different reach, start the backend with
`$env:RC_REACH_MAX_MM=760`, for example.

Offline check without Sim: `python sim/test_bridge_offline.py` (the backend must be running).


## Digital twin: the simulator follows the real camera
The phone (or webcam) films the real table. The simulator places the part, tray, box and hand where the camera sees them, and the simulated robot checks and acts on that.
```
python -m uvicorn app:app --app-dir backend --host 0.0.0.0 --port 8443 --ssl-keyfile backend/certs/key.pem --ssl-certfile backend/certs/cert.pem   # with RC_TABLE_W/RC_TABLE_H set for your table
python sim/mujoco_cell.py --follow-camera --backend https://127.0.0.1:8443
```
- The table size and robot base come from the backend's `/api/config`.
- No camera frame for 1.5 s: everything is taken off the table and the robot stops.
- A new obstacle or hand during a motion stops the robot. It continues when the path is clear again.