# Reality Check

Hack the Future · Robotics & Physical AI (KUKA), Track 8 "Checking the Plan".

Before every robot motion, Reality Check compares what the robot program **assumes** with what is **really** on the table and decides:
- **GO**: offset ≤ 5 mm.
- **FIX**: offset 5–100 mm. Allowed only if the corrected plan is reachable, keeps clearance and the object was seen with confidence. Obstacles on the path get a detour plus a message for the operator.
- **STOP**: offset > 100 mm, object missing, obstacle on a target, or a hand in the work zone.

Every decision is logged with its reason.

```
camera / simulator ─► Scene (table mm) ─► deterministic checker ─► GO / FIX / STOP + corrected plan + explanation
```

| Folder | What |
|---|---|
| `backend/` | FastAPI + checker (`reality_check/`), camera vision (`vision.py` ArUco, `tape.py` tape + colours, hand-held tracking), 34 tests |
| `frontend/` | Vue web UI (`/`) and phone camera page (`/phone`) |
| `sim/` | MuJoCo robot cell that runs against the backend; iiQWorks.Sim bridge + KRL export |
| `camera/` | Webcam app, printable ArUco markers, layouts |

## Run
```
pip install -r requirements.txt opencv-python mediapipe cryptography
python -m uvicorn app:app --app-dir backend --port 8000        # web UI  http://127.0.0.1:8000
python sim/mujoco_cell.py --demo                                 # 3D robot cell
python -m pytest backend/tests -q
```

**Phone as the camera** (same Wi-Fi as the laptop):
1. Run `python backend/make_cert.py`.
2. Start uvicorn with `--host 0.0.0.0 --port 8443 --ssl-keyfile backend/certs/key.pem --ssl-certfile backend/certs/cert.pem`.
3. Open `https://<laptop-ip>:8443/phone`.

## Measured on synthetic data
| Test | Result |
|---|---|
| Checker, 80 random cases | 100 % correct decisions, 0 unsafe runs, 0 false stops |
| Camera, ArUco | mean 0.5 mm error, max 0.9 mm |
| Camera, tape | < 1 mm error |
| Camera, hand-held | < 0.5 mm after camera moves |
