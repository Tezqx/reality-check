# Reality Check — Technical jury review

**Hack the Future · Robotics & Physical AI · Track 8, Checking the Plan · 19 December 2026**

**Provisional score — 17/25 (68%)**

The hardest question for your team is simple. **If a misplaced part stays still for two seconds, why should the robot trust its new position?** Resolve that before adding features.

This review uses the documented demo flow and source code. The exact spoken script and official five-category rubric were unavailable. The five criteria below are my judging estimates. I did not run the prototype or independently verify test results.

## Scorecard

| Criterion | Score | Main deduction |
|---|---:|---|
| Problem relevance | 4.5/5 | Industrial benefit remains unquantified |
| Technical execution | 3.5/5 | Projection error can exceed the GO threshold |
| Innovation | 3/5 | The advantage over a stop-only checker needs demonstration |
| Validation and reliability | 2.5/5 | A critical deviation can become the new reference |
| Live demo and presentation | 3.5/5 | A transient decision can disappear before judges understand it |
| **Total** | **17/25** | **Fix reference handling first** |

## 1. Problem relevance — 4.5/5

**Judge’s objection:** “Why would a factory add this to its existing vision-guided pick-and-place system?”

A shifted object demonstrates detection. The industrial benefit comes from distinguishing recoverable shifts from cases that need operator intervention.

1. Open with one failed pick and its operational consequence.
2. Run the same recoverable shift through a stop-only policy and your checker. Count operator interventions. Avoid financial claims without field data.

**Suggested opening**

> A robot can follow its program perfectly and still miss the part. Someone moved the tray after the pick was programmed. Reality Check compares the approved plan with the scene and decides whether to proceed, correct the motion or call the operator.

## 2. Technical execution — 3.5/5

**Judge’s objection:** “How can you defend a 5 mm tolerance when the camera can introduce 10–20 mm of error?”

| Decision | Displacement rule | Other conditions |
|---|---|---|
| GO | Up to and including 5 mm | All other checks pass |
| FIX | Over 5 mm through 100 mm | Sufficient confidence, reach and clearance |
| STOP | Over 100 mm | Other failures can also trigger STOP at any displacement |

Your status report acknowledges 10–20 mm of projection error for tall objects. That is two to four times the GO threshold. The simplified radial reach check also leaves robot-specific joint limits and full-arm collision checking unproven.

1. Fix the camera overhead and use low-profile, matte, contrasting objects. Verify a marked displacement against a ruler before pitching.
2. Describe 5 mm as a configurable decision threshold. Report measurement error separately and only if you measured it.

**Suggested line**

> We use a calibrated planar workspace. Five millimetres is the configured tolerance. We still need to measure uncertainty across object heights and validate the geometry against a specific robot.

## 3. Innovation — 3/5

**Judge’s objection:** “What did your team contribute beyond OpenCV, MediaPipe, MuJoCo and a set of rules?”

1. Show how a measured displacement changes only the relevant waypoints. Keep the approved position and proposed correction visible together.
2. Compare the decisions below. Label this as a conceptual comparison unless you ran each baseline.

| Scene | Fixed program | Stop-only checker | Reality Check |
|---|---|---|---|
| Unchanged | Executes | Executes | GO |
| Recoverable shift | May miss the pick | Stops | FIX |
| Avoidable obstacle | May intersect obstacle | Stops | Proposes a detour if checks pass |
| Missing part | May attempt an empty pick | Stops | STOP with a reason |

**Suggested line**

> Our contribution is the decision between correction and escalation. We calculate a candidate motion, check its reach and clearance, and show the operator why it was accepted or rejected.

## 4. Validation and reliability — 2.5/5

**Judge’s objection:** “Does waiting long enough make the wrong position correct?”

In [the automatic plan update](https://github.com/Tezqx/reality-check/blob/main/backend/app.py#L288-L315), a tracked object that remains still for about two seconds with no detected hand can update the reference position. The update checks the lower displacement threshold without enforcing the 100 mm upper limit. This creates a failure mode worth testing immediately.

1. Establish the initial position and move the part 150 mm within the reachable workspace.
2. Remove your hand and leave the part still for at least five seconds.
3. Watch the original coordinates, PLAN events and decision history. A STOP can become GO if the reference moves and the remaining checks pass.

**Two fixes**

1. Preserve the approved plan. Keep corrections separate and require explicit approval for a new baseline after a critical shift.
2. Repeat the 150 mm test. Verify that the reference remains unchanged and STOP persists until the scene is restored or a new plan is explicitly approved and rechecked. If this is unresolved, disclose it and avoid claiming persistent protection.

### Evidence to collect

The README reports 34 tests and the status report reports 48 passing tests. Confirm the count on the exact build you demonstrate. Automated tests alone cannot establish camera accuracy.

| Physical scene with simulated execution | Suggested trials | Record |
|---|---:|---|
| Unchanged table | 10 | False alarms |
| Marked 50 mm shift | 10 | Correct FIX decisions and offset error |
| Marked 150 mm shift | 10 | STOP decisions still active after five seconds |
| Missing part | 10 | Correct STOP decisions |
| Hand enters the camera view | 10 | Missed detections and response time |

Report the actual denominator and failures. If time is short, prioritize the persistent STOP test. Keep human-intrusion demonstrations confined to the camera table and simulation.

## 5. Live demo and presentation — 3.5/5

**Judge’s objection:** “How do I know the robot corrected its motion instead of simply following a new target?”

1. Show the original target, observed target, displacement, decision and reason together. Keep the decision log visible after the scene changes.
2. Start with the camera calibrated and simulator running. Prepare a 30-second recording of a successful run. If the live feed fails, identify the recording and switch promptly.

### Five-minute run of show

| Time | Stage action | What the jury should see |
|---|---|---|
| 0:00–0:25 | Explain the failed pick | The cost of an outdated plan |
| 0:25–0:50 | Introduce GO, FIX and STOP | Three possible outcomes |
| 0:50–1:15 | Trace one camera observation through the checker | Real input and simulated execution clearly labelled |
| 1:15–1:40 | Run the unchanged scene | GO and original coordinates |
| 1:40–2:15 | Move the part about 50 mm | FIX, measured offset and revised waypoint |
| 2:15–2:50 | Place an obstacle across the route | Original path and proposed detour |
| 2:50–3:20 | Remove the part | STOP and the missing-part explanation |
| 3:20–3:45 | Show hand detection on the camera table | Simulated motion pauses if detection succeeds |
| 3:45–4:15 | Show measured results and failures | Trial counts and limitations |
| 4:15–4:40 | Show KRL export and explain integration | Clear distinction between export and hardware execution |
| 4:40–5:00 | Close and leave a buffer | One takeaway |

**Suggested closing**

> We showed how a camera observation can change a simulated robot’s next move. The next test is whether those decisions stay reliable across lighting, object heights and a specific industrial robot.

## Questions to rehearse

| Judge’s question | Evidence to have ready |
|---|---|
| Can a critical shift become the new plan? | Five-second test and reference history |
| What proves 5 mm accuracy? | Ruler measurements or an explicit statement that accuracy remains unverified |
| What happens when the camera disconnects? | Observed timeout behavior or a clear statement that it is untested |
| What if MediaPipe misses a hand? | Limitations and separation from certified safety controls |
| Do you check every robot link? | Exact scope of the path and clearance calculations |
| Has the KRL run on a physical KUKA? | Separate code generation, simulation and hardware testing |
| What if two parts look identical? | Size-based assignment and identity-tracking limitations |
| What is end-to-end latency? | Camera-to-decision timing, separate from checker runtime |
| Where does AI contribute? | Identify learned perception and deterministic decision logic separately |
| Why would an integrator buy it? | A measured reduction in unnecessary interventions, if available |

## Last 30 minutes

| Time budget | Priority |
|---|---|
| 8 minutes | Check the 150 mm case. Disable automatic baseline changes if you can verify the fix. |
| 10 minutes | Run as many repeatable physical trials as time permits. Record failures. |
| 4 minutes | Capture the backup demo. |
| 3 minutes | Check projected text, camera stability and network connectivity. |
| 5 minutes | Rehearse the full pitch with a timer. |

**Final verdict:** An estimated 22/25 is plausible if you demonstrate persistent STOP behavior, provide measured evidence and make the correction visible. The central credibility test is whether the approved plan remains independent of the scene it is supposed to verify.

## Review sources

- [KVA event and tracks](https://www.kakashi.ventures/en/hackathon#tracks)
- [Official event rules](https://github.com/kakashi-ventures/hackathon/blob/main/RULES.md)
- [Project status and documented limitations](https://github.com/Tezqx/reality-check/blob/main/PROJECT_STATUS.md)
- [Project README](https://github.com/Tezqx/reality-check/blob/main/README.md)
- [Decision logic](https://github.com/Tezqx/reality-check/blob/main/backend/reality_check/checker.py)
- [Live plan updates](https://github.com/Tezqx/reality-check/blob/main/backend/app.py#L288-L315)

The project links require repository access.