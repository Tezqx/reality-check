# Reality Check — camera

The camera turns what it sees into the same `Scene` the simulator sends. The decision itself comes from the same checker.

```
webcam ─► ArUco markers ─► pixel → table-mm (homography from the 4 corner markers) ─► Scene ─► POST /api/camera/scene ─► GO / FIX / STOP
```

| Marker id | Meaning |
|---|---|
| 0–3 | Table corners. Positions are set in `layout.json`, in table mm. |
| 10 / 11 | part / tray |
| 20–22 | obstacles box1–box3 (footprint size is set in `layout.json`) |
| 30–31 | hand (fallback, a marker on a glove). Real hands are detected by MediaPipe if `hand_landmarker.task` is in this folder. |

## Home test (desk + laptop webcam, ~15 min)
1. Print `markers_small.pdf` (35 mm) at **100 %**. Cut out the markers.
2. Tape markers 0–3 to the corners of a rectangle on the desk, about 50×30 cm:
   - 0 top-left, 1 top-right, 2 bottom-right, 3 bottom-left, as seen from the camera.
   - The homography stretches this rectangle onto the 1200×700 table, so on a 50 cm rectangle 1 cm on the desk ≈ 2.4 table-mm.
3. Point the webcam down at the rectangle so all 4 corners are visible.
4. Start the backend (`python -m uvicorn app:app --app-dir backend --port 8000`), then run:
   `python camera/rc_camera.py` (use `--cam 1` for an external webcam).
5. Bottom-left of the window should read `corners 4/4`.
6. Put part (10) and tray (11) where the plan expects them: part ≈ 1/3 across and 1/4 down, tray ≈ 0.58 across and 0.2 down. Then check each case:
   - Everything in place → **GO** (green).
   - Slide the tray a little → **FIX** (amber). The corrected path follows the tray.
   - Put box (20) between part and tray → **FIX** with a detour, plus the message for the operator.
   - Cover a marker with your hand or take it away → **STOP** (missing).
   - Show the hand marker (30), or a real hand with MediaPipe → **STOP**.
7. Open http://127.0.0.1:8000 and turn on "Live". The web UI shows the same scene and decision, and every decision change is logged.

## Tape mode (no printer)
1. Stick 4 squares of tape (~3×3 cm) at the corners of a rectangle of about 54×30 cm.
   - White tape works on a non-white table. Clear tape does not work.
2. Measure the centres of the squares. Write them into `tape_layout.json` → `corners`, in this order **as seen in the camera image**: top-left, top-right, bottom-right, bottom-left.
3. Run `python camera/rc_camera.py --tape`.
4. Teach the colours: press `c`, then click the corner tape, the part, the tray and the box in turn. They are saved to `tape_layout.json`.
5. Done when the window shows `corners 4/4`. Synthetic error < 1 mm.
   - In practice it depends on the light.
   - If there are two objects of the same colour, the part gets low confidence, so the result is STOP and never a wrong FIX.

## Real cell (at the hackathon)
- Mount the camera ~1 m above the table, looking down. Use 60 mm markers (`markers.pdf`).
- Measure where the 4 corner markers sit in the robot's table frame and write that into `layout.json`.
- **Calibration check:** put marker 10 on 3–4 known points (e.g. touch them with the robot tool) and compare with the camera. If the error is > 5 mm, re-measure the corners.
- Markers on top of tall objects show parallax: a few mm toward the image edge.

Synthetic accuracy (tests/test_vision.py): mean error 0.5 mm, max 0.9 mm over 30 random placements.
