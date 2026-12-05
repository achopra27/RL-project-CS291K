"""Phase 4, step 2: routes chosen by the roadmap planner (planner/roadmap.py), then flown.

The obstacle scenario of Fig. 13-16 with the route chosen automatically by roadmap + A* +
shortcutting for each safety margin (S = 10 m and 30 m), planned in the 10 m/s wind from
the north, flown without and with Dryden turbulence (W20 = 8 m/s, seed 0).

The paper's sequence (§VI-D, eq. 21): with S = 10 m the turbulent flight leaves its
corridor; the needed margin is S >= max(e_py); re-planning with S = 30 m makes the planner
detour around the obstacle. Here the planner makes that route choice itself.

Flown through the GNC loop (gnc/): each mission is one roadmap segment, so the GNC
plans the route itself at start-up.

Checks:
  P1  the planner goes through the gap at S = 10 m and around the obstacle at S = 30 m
  P2  both planned paths keep clearance >= S
  P3  S = 30 m: never outside the corridor
  P4  eq. 21 from the S = 10 m turbulent flight asks for 10 m < S <= 30 m
  P5  every flight completes without termination

Usage: .venv/bin/python bendersetal/phase4/s5_roadmap.py
Writes results/s5_roadmap.json and .png next to this file.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "phase0", HERE):
    sys.path.insert(0, str(p))
from common import to_jsonable  # noqa: E402
from gnc import Mission, Segment, fly_mission  # noqa: E402
from obstacle_scenario import ALTITUDE, OBSTACLES, START_N, W20, WIND, distance_to_obstacles  # noqa: E402
from s4_obstacles import metrics  # noqa: E402

RESULTS = HERE / "results"
START, GOAL, HEADING = (START_N, 400.0), (-110.0, 300.0), np.pi
BOUNDS = (-250.0, 320.0, -480.0, 460.0)
TURB = dict(turbulence=True, turbulence_W20=W20, turbulence_altitude=ALTITUDE)


def main():
    res, routes, logs = {}, {}, {}
    for S, dur in ((10.0, 120.0), (30.0, 240.0)):
        seg = Segment(kind="roadmap", start=START, start_heading=HEADING, goal=GOAL, distance=distance_to_obstacles,
                      margin=S, bounds=BOUNDS, altitude=ALTITUDE, wind_source="fixed", wind=WIND, name=f"S{S:.0f}")
        t0 = time.perf_counter()
        path, rm = seg.plan(WIND)
        t_plan = time.perf_counter() - t0
        through_gap = bool(np.any((np.abs(path.waypoints[:, 0]) <= 52) & (np.abs(path.waypoints[:, 1]) <= 14)))
        key = f"S{S:.0f}"
        routes[key] = path
        res[f"{key}_plan"] = {"corners": [list(map(float, c)) for c in rm.corners], "n_raw_corners": len(rm.corners_raw),
                              "t_est": round(path.t_total, 1), "min_clearance_planned_m": round(rm.stats["min_clearance_m"], 1),
                              "through_gap": through_gap, "planning_time_s": round(t_plan, 1),
                              "nodes": rm.n_nodes, "edges": rm.n_edges, "expanded": rm.expanded}
        print(f"{key} plan: {res[f'{key}_plan']}", flush=True)
        for cname, cfg in (("no_turbulence", {}), ("turbulence_seed0", TURB)):
            lg, g = fly_mission(Mission([seg]), dur, wind=(*WIND, 0.0), estimator=None, seed=0, **cfg)
            path = g.plans[0]["path"]
            logs[(key, cname)] = lg
            res[f"{key}_{cname}"] = metrics(lg, path, S)
            print(f"{key} {cname}: {res[f'{key}_{cname}']}", flush=True)
    s_needed = res["S10_turbulence_seed0"]["max_e_py"]
    res["eq21"] = {"S_needed_from_S10_turbulent_flight_m": s_needed,
                   "S30_satisfies": 30.0 >= s_needed}

    checks = {
        "P1_gap_at_S10_detour_at_S30": res["S10_plan"]["through_gap"] and not res["S30_plan"]["through_gap"],
        "P2_planned_clearance_ge_S": res["S10_plan"]["min_clearance_planned_m"] >= 10.0
        and res["S30_plan"]["min_clearance_planned_m"] >= 30.0,
        "P3_S30_never_outside_corridor": all(res[f"S30_{c}"]["time_outside_corridor_s"] == 0
                                             for c in ("no_turbulence", "turbulence_seed0")),
        "P4_eq21_between_10_and_30": 10.0 < s_needed <= 30.0,
        "P5_all_complete": all(res[f"S{S}_{c}"]["finished"] and res[f"S{S}_{c}"]["terminated"] is None
                               for S in (10, 30) for c in ("no_turbulence", "turbulence_seed0")),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    print(f"[{status}] S5  checks={checks}")
    out = {"id": "S5", "status": status, "checks": checks,
           "scenario": "obstacle scenario, routes chosen by the roadmap planner", "results": res,
           "figures": ["s5_roadmap.png"]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "s5_roadmap.json").write_text(json.dumps(to_jsonable(out), indent=2, default=str))

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for ax, key in zip(axes, ("S10", "S30")):
        for n0, n1, e0, e1 in OBSTACLES:
            ax.fill([e0, min(e1, 460), min(e1, 460), e0], [n0, n0, n1, n1], color="k")
        p = routes[key]
        ax.plot(p.waypoints[:, 1], p.waypoints[:, 0], "k", lw=2.5, label="planned (roadmap + A*)")
        c = np.array(res[f"{key}_plan"]["corners"])
        ax.plot(c[:, 1], c[:, 0], "o--", color="0.5", ms=4, lw=0.8, label="route corners")
        for cname, col in (("no_turbulence", "C0"), ("turbulence_seed0", "C3")):
            lg = logs[(key, cname)]
            m = lg["t"] <= (lg["t_finished"] or lg["t"][-1])
            ax.plot(lg["position_e"][m], lg["position_n"][m], col, lw=1.2, label=cname)
        ax.set(xlim=(-480, 460), ylim=(-250, 320), xlabel="Position East [m]", ylabel="Position North [m]",
               title=f"S = {key[1:]} m, route chosen by the planner")
        ax.set_aspect("equal")
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS / "s5_roadmap.png", dpi=100)
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()
