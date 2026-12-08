# Implementation guide

This directory reproduces Benders, Wenz & Johansen (2018), *Adaptive Path Planning for Unmanned Aircraft Using In-flight Wind Velocity Estimation*, on the PyFly Skywalker X8 simulator. This guide explains how the code is organised and how a flight runs. [PLAN.md](PLAN.md) holds the detailed history: results, deviations from the paper and the reasons for them.

## Layout

```
bendersetal/
  sim/          aircraft and sensors: PaperPyFly (PyFly + fixes), Sensors (paper's noise model)
  autopilot/    course, altitude/airspeed and inner loops -> actuator commands
  guidance/     path manager (waypoint switching) and path following (LOS, vertical law)
  planner/      wind-aware path planning: corner routes, roadmap + A* search, envelope, trochoids
  estimator/    wind EKF ([26]) and an oracle stand-in
  gnc/          the paper's Fig. 3 loop (GNC) and the one flight runner (fly_mission)
  tests/        unit tests (pytest), ~100, about 15 s
  phase0/       tests of PyFly as shipped; common.py has trim and logging helpers
  phase1/       acceptance checks for the autopilot and guidance (P2-P7, V1-V5)
  phase2/       scenarios: level flight (Fig. 7), climbing (Fig. 9-12)
  phase3/       scenario: in-flight re-planning with the estimated wind (Fig. 5, 7, 8)
  phase4/       scenarios: obstacles and turbulence (Fig. 13-16), roadmap planner
  refs/         reference papers (gitignored)
  run_all.py    runs every check and compares results with the committed ones
  PLAN.md       plan, results log, decisions, deviations
```

## The paper's Fig. 3, in code

| Block | Module | Entry point |
|---|---|---|
| Wind velocity estimation | `estimator/ekf.py` | `WindEKF.step(...)` → `steady_wind` |
| Path planning | `planner/route.py`, `planner/roadmap.py` | `plan(corners, wind)`, `plan_route(start, heading, goal, ...)` |
| Path manager | `guidance/path_manager.py` | `PathManager.update(p)`, `chi_d(p, Vg)` |
| Path following | `guidance/path_following.py`, `guidance/guidance.py` | `Guidance.command(state)` → (χ_c, h_c, V_a,c) |
| Autopilot | `autopilot/autopilot.py` (+ `course_loop`, `longitudinal`, `inner_loops`) | `Autopilot.action(state, chi_c, h_c, va_c)` |
| Aircraft | `sim/pyfly_paper.py` | `PaperPyFly.step([elevator, aileron, throttle])` |
| State estimation | `sim/sensors.py` | `Sensors.measure(sim)` |

A longer version with links is in [PLAN.md, "Module map"](PLAN.md#module-map-the-papers-fig-3-p-3-in-code).

## How a flight runs

`gnc.fly_mission(mission, duration, wind, estimator, ...)` ([gnc/runner.py](gnc/runner.py)) builds a `PaperPyFly`, trims it at 15 m/s, places it at the start of the first planned path and steps it at 100 Hz. Each step:

1. `Sensors.measure(sim)` returns the measured state (noisy v_g, V_a, f_z; true attitude and position), with the same `.value` interface as PyFly's state.
2. `GNC.step(measurement, t)` ([gnc/system.py](gnc/system.py)):
   - updates the wind estimator (every 10th step, 10 Hz);
   - if the current segment's path is finished, **plans the next segment** with its wind source (the paper's re-planning at Pos. B);
   - runs `Guidance.command` → (χ_c, h_c, V_a,c), then `Autopilot.action` → actuator commands.
3. `PaperPyFly.step(commands)` integrates the 6-DOF model.

A **Mission** is a list of **Segments**. Each segment is either a corner route or a roadmap search, and says which wind to plan it with:

```python
from gnc import Mission, Segment, fly_mission
mission = Mission([
    Segment(corners=[(30, -167, 100), ..., (0, -150, 100)], wind_source="zero"),      # plan without wind
    Segment(corners=[(0, -150, 100), ..., (350, -150, 100)], wind_source="estimate"),  # re-plan with the EKF
])
log, gnc = fly_mission(mission, 240.0, wind=(-5.0, 0.0, 0.0), estimator="ekf")
# log: per-step arrays (position_n, roll, e_py, segment, wind_estimate, ...); gnc.plans: each segment's path
```

`wind_source` is `"zero"`, `"fixed"` (with `wind=(w_n, w_e)`) or `"estimate"`. Roadmap segments use `Segment(kind="roadmap", start=..., goal=..., distance=..., margin=..., bounds=...)`; see [phase4/s5_roadmap.py](phase4/s5_roadmap.py).

## Running things

All commands from the repository root, with the project venv:

```bash
.venv/bin/python -m pytest bendersetal/tests -q              # unit tests, ~15 s
.venv/bin/python bendersetal/phase3/s3_replanning.py         # one scenario, writes phase3/results/
.venv/bin/python bendersetal/run_all.py --phases 2 3 4       # scenario checks, ~40 min
.venv/bin/python bendersetal/run_all.py --phases 1           # autopilot/guidance checks, ~30 min
```

## Fixed-path RL follower

`rl/` provides a Gymnasium environment for episodes that follow one already-planned `PlannedPath`.
The environment never calls the planner or replans during an episode; training and paired
evaluation select paths before reset. Observations contain aircraft motion, cross-track and
altitude errors, route points previewed 1/3/5 seconds ahead, and the EKF steady horizontal
wind estimate expressed in aircraft-forward/right axes. The normalized action is
`(phi_c, theta_c, Va_c)`. The existing inner roll, pitch and airspeed loops still command
the actuators.

The classical guidance/autopilot can supply DAgger labels in the same setpoint action space.
The first training stage collects expert demonstrations and aggregates expert labels on
learner-visited states; the second stage loads that BC policy and fine-tunes it with PPO.
Actual steady wind is randomized per episode while each plan remains fixed. For a paired
comparison of the learned and classical followers on the same path, wind and seeds:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m bendersetal.rl.train dagger --initial-episodes 5 --iterations 5
.\.venv\Scripts\python.exe -m bendersetal.rl.train ppo --checkpoint bendersetal/rl/models/dagger_policy.pt --steps 100000
.\.venv\Scripts\python.exe -m bendersetal.rl.evaluate --checkpoint bendersetal/rl/models/ppo_policy.pt
```

Default plans use zero modeled wind and episodes sample steady N/E wind in `[-5, 5] m/s`.
Training checkpoints are written under the ignored `bendersetal/rl/models/` directory.
The evaluation JSON reports tracking, completion, wall-clock and controller-inference
metrics, and records offline planning time separately from flight time.

Every check and scenario script writes `results/<name>.json` (metrics, `checks`, `status`: PASS/FAIL) and a figure next to itself. `run_all.py` reruns them in fresh processes and reports any result that differs from the committed version, which makes the committed results the regression baseline.

| Script | What it shows |
|---|---|
| `phase1/p2_roll_loop.py` … `p5_crosswind.py` | each autopilot loop on its own |
| `phase1/verify_integration.py` | full autopilot with sensor noise: turns, ramps, reversals, 300 s flights |
| `phase1/p6_p7_fig7.py` | guidance + autopilot on the Fig. 7 path (fixed, not planned) |
| `phase2/s1_level_flight.py` | Fig. 7 route planned without / with wind |
| `phase2/s2_climbing.py` | climbing plans flown in no wind, headwind, tailwind |
| `phase3/s3_replanning.py` | re-planning at Pos. B with the EKF, oracle, no wind, true wind |
| `phase4/s4_obstacles.py` | the paper's obstacle routes, with and without turbulence |
| `phase4/s5_roadmap.py` | routes chosen by the roadmap planner for S = 10 m and 30 m |

## Conventions

- **Frames:** NED. Positions are (north, east, down) in metres; waypoint arrays are `(N, 3)` NED, so altitude is `-down`. Corner lists for the planner are `(north, east, altitude_up)`.
- **Angles** are radians in code. Course χ and heading ψ are measured clockwise from north.
- **Wind** vectors give the direction the air moves *towards*. The paper's "5 m/s from the north" (ψ_w = 180°) is `wind=(-5, 0, 0)`.
- **Crab angle** ζ = χ − ψ. **Cross-track error** e_py is positive when the aircraft is right of the path.
- **Rates:** simulation and autopilot 100 Hz (dt = 0.01 s); wind estimator 10 Hz.
- PyFly itself (`external/pyfly`) is never edited; all changes are in `sim/pyfly_paper.py`.

## Where the code departs from the paper

Each departure is a named constant or option, so it can be found and changed. Reasons are in PLAN.md.

| What | Where | Paper | Here |
|---|---|---|---|
| Printed sign errors, eq. 12–14 | `guidance/path_following.py` | as printed | Beard ch. 9–10 forms |
| Switching normal, eq. 10–11 | `guidance/path_manager.py` | q_AB − q_BC | bisector q_AB + q_BC |
| LOS distance ΔL | `LOS_DISTANCE` | 12 m | 30 m |
| Look-ahead time ΔT | `LOOK_AHEAD_TIME` | 0.5 s | 1.5 s |
| Roll command cap / rate limit | `PHI_CMD_MAX`, `PHI_RATE_MAX` (course loop) | 45° / none | 42° / 45°/s |
| Aileron reserve on elevons | `AILERON_RESERVE` (inner loops) | none | 10° |
| Planning bank angle | `PLAN_BANK` (planner) | 45° | 40° |
| Planning envelope | `planner/envelope.py` | Table I power | PyFly's measured 194.6 W, 85% margin |
| EKF tuning | `WindEKF(tuning=...)` | eq. 53–57 | `"retuned"` (default); `"paper"` kept |
| X8 inertia | `sim/pyfly_paper.py` | not given | PyFly's, kept (non-physical; `inertia_override` for tests) |

## Known gaps

Not implemented: bank-angle smoothing ([4] §IV-C2), the turn-straight-turn fallback for near-reversal corners, a 3D roadmap (the climbing detour is read from Fig. 12), turbulence-intensity estimation, and the MHE estimator. See PLAN.md, "The GNC system and system-level checks".

## Reading PLAN.md

PLAN.md is chronological. The sections most useful for understanding the code:

- **Paper specification gaps:** what the paper leaves out and the printed equation errors.
- **Phase 1 results:** autopilot design, including the PyFly inertia finding.
- **Phase 2, 3, 4:** planner, estimator and scenario results against the paper's tables.
- **Module map** and **The GNC system and system-level checks:** the structure described above.

## References

Fields marked † are unconfirmed (from memory, not a source seen during the work); check them against IEEE Xplore before citing. [1]–[6] and [9] were used directly; [8] informed the MHE notes; [7] and [10] were not obtained (embargoed); [11]–[13] are used through PyFly.

- [1] S. Benders, A. Wenz, and T. A. Johansen, "Adaptive path planning for unmanned aircraft using in-flight wind velocity estimation," in *Proc. Int. Conf. Unmanned Aircraft Systems (ICUAS)*, Dallas, TX, USA, 2018. (pages, DOI †)
- [2] R. W. Beard and T. W. McLain, *Small Unmanned Aircraft: Theory and Practice*. Princeton, NJ, USA: Princeton Univ. Press, 2012.
- [3] S. Benders, "Reconfigurable path planning for fixed-wing unmanned aircraft using free-space roadmaps," in *Proc. ICUAS*, Dallas, TX, USA, 2018, pp. 891–898.
- [4] S. Benders and S. Schopferer, "A line-graph path planner for performance constrained fixed-wing UAVs in wind fields," in *Proc. ICUAS*, Miami, FL, USA, 2017, pp. 79–86.
- [5] S. Schopferer and T. Pfeifer, "Performance-aware flight path planning for unmanned aircraft in uniform wind fields," in *Proc. ICUAS*, Denver, CO, USA, 2015, pp. 1138–1147.
- [6] A. Wenz, T. A. Johansen, and A. Cristofaro, "Combining model-free and model-based angle of attack estimation for small fixed-wing UAVs using a standard sensor suite," in *Proc. ICUAS*, Arlington, VA, USA†, 2016, pp. 624–632, doi: 10.1109/ICUAS.2016.7502583.
- [7] A. Wenz and T. A. Johansen, "Estimation of wind velocities and aerodynamic coefficients for UAVs using standard autopilot sensors and a moving horizon estimator," in *Proc. ICUAS*, Miami, FL, USA†, 2017, pp. 1267–1276, doi: 10.1109/ICUAS.2017.7991443.
- [8] A. Wenz and T. A. Johansen, "Moving horizon estimation of air data parameters for UAVs," *IEEE Trans. Aerosp. Electron. Syst.*† (journal, volume and pages †; the accepted manuscript was titled "AoA_MHE_JIRS").
- [9] L. Techy and C. A. Woolsey, "Minimum-time path planning for unmanned aerial vehicles in steady uniform winds," *J. Guid., Control, Dyn.*, vol. 32, no. 6, pp. 1736–1746, 2009.
- [10] A. Wenz, "Inflight estimation of airflow variables, wind velocities and aerodynamic coefficients for unmanned aerial vehicles," Ph.D. dissertation, Dept. Eng. Cybern., NTNU, Trondheim, Norway, 2018.
- [11] K. Gryte, R. Hann, M. Alam, J. Roháč, T. A. Johansen, and T. I. Fossen, "Aerodynamic modeling of the Skywalker X8 fixed-wing unmanned aerial vehicle," in *Proc. ICUAS*, Dallas, TX, USA, 2018. (authors, pages †)
- [12] *Military Specification: Flying Qualities of Piloted Airplanes*, MIL-F-8785C, U.S. Dept. of Defense, Nov. 1980.
- [13] E. Bøhn, "PyFly: Python fixed-wing flight simulator," GitHub repository. (URL, access date †)
