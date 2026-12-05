"""Phase 2, scenario 2: the climbing flight of Fig. 9-12, planned by the planner.

Two plans (phase2/climb_routes.py), each flown in no wind, headwind and tailwind (6 m/s;
eq. 16, sensor noise, Va 15 m/s). This is the grid of the paper's Tables III-IV:
  headwind plan (Fig. 9-10): direct route, planned for 6 m/s from the north
  tailwind plan (Fig. 11-12): route with the paper's detour, planned for 6 m/s from the south
Reported per flight: t_est, t_sim, RMS and peak cross-track error, altitude tracking,
and the altitude reached at the end of the path (the target is 110 m). Flown through the
GNC loop (gnc/) as single-segment missions planned with the stated wind.

Checks (the paper's pattern, Tables III-IV and Fig. 9):
  C1  matching wind: |t_sim - t_est| <= 5% for both plans
  C2  the headwind plan reaches 110 m in headwind but misses it (by > 5 m) in tailwind
  C3  headwind plan: the matching (headwind) flight has the lowest RMS e_py of the three
  C4  the headwind route planned for tailwind is infeasible (why the paper detours)
  C5  every flight completes without termination
Not checked: the paper's error ordering for the detour plan, which we don't reproduce
(PLAN.md, "Scenario 2").

Usage: .venv/bin/python bendersetal/phase2/s2_climbing.py
Writes results/s2_climbing.json and .png next to this file.
"""
import json
import sys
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
from climb_routes import H1, HEADWIND, HEADWIND_ROUTE, TAILWIND, TAILWIND_ROUTE  # noqa: E402
from gnc import Mission, Segment, fly_mission  # noqa: E402
from planner import plan  # noqa: E402

RESULTS = HERE / "results"
DURATION = 150.0
WINDS = {"no wind": (0.0, 0.0), "headwind": HEADWIND, "tailwind": TAILWIND}
PLANS = {"headwind plan (Fig. 9-10)": (HEADWIND_ROUTE, HEADWIND, "headwind"),
         "tailwind plan (Fig. 11-12)": (TAILWIND_ROUTE, TAILWIND, "tailwind")}
PAPER = {  # Tables III-IV: t_est, t_sim, RMS e_py, max e_py
    ("headwind plan (Fig. 9-10)", "no wind"): (45, 28, 1.2, 2.0),
    ("headwind plan (Fig. 9-10)", "headwind"): (45, 46, 1.3, 2.5),
    ("headwind plan (Fig. 9-10)", "tailwind"): (45, 21, 2.2, 6.3),
    ("tailwind plan (Fig. 11-12)", "no wind"): (62, 64, 4.7, 21.8),
    ("tailwind plan (Fig. 11-12)", "headwind"): (62, 85, 8.3, 38.5),
    ("tailwind plan (Fig. 11-12)", "tailwind"): (62, 59, 3.2, 11.5),
}


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def flight_metrics(log, t_est):
    t = log["t"][1:]
    fin = log["t_finished"]
    act = t <= (fin if fin is not None else t[-1])
    e, eh = log["e_py"][act], log["e_h"][act]
    h = -log["position_d"][1:][act]
    t_sim = fin if fin is not None else None
    return {
        "t_est": round(t_est, 1), "t_sim": None if t_sim is None else round(t_sim, 1),
        "t_diff_pct": None if t_sim is None else round(100 * (t_sim - t_est) / t_est, 1),
        "rms_e_py": round(rms(e), 2), "max_e_py": round(float(np.abs(e).max()), 1),
        "rms_e_h": round(rms(eh), 2), "max_e_h": round(float(np.abs(eh).max()), 1),
        "altitude_at_end_m": round(float(h[-1]), 1), "reached_target": bool(h[-1] >= H1 - 2.0),
        "max_alpha_deg": round(float(np.degrees(log["alpha"][1:][act].max())), 1),
        "max_abs_bank_deg": round(float(np.degrees(np.abs(log["roll"][1:][act]).max())), 1),
        "altitude_modes": sorted(set(log["mode"][act].tolist())),
        "finished": fin is not None, "terminated": log["terminated"],
    }


def horizontal_distance(log):
    dn, de = np.diff(log["position_n"]), np.diff(log["position_e"])
    return np.r_[0.0, np.cumsum(np.hypot(dn, de))]


def main():
    plans, logs, res = {}, {}, {}
    for pname, (route, pwind, _) in PLANS.items():
        p = plan(route, wind=pwind)
        plans[pname] = p
        mission = Mission([Segment(corners=route, wind_source="fixed", wind=pwind, name=pname)])
        for wname, wind in WINDS.items():
            log, _ = fly_mission(mission, DURATION, wind=(*wind, 0.0), estimator=None)
            logs[(pname, wname)] = log
            m = flight_metrics(log, p.t_total)
            m["paper"] = dict(zip(("t_est", "t_sim", "rms_e_py", "max_e_py"), PAPER[(pname, wname)]))
            m["wind_matches_plan"] = wname == PLANS[pname][2]
            res[f"{pname} | {wname}"] = m
            print(f"{pname} | {wname}: {m}", flush=True)

    hp, tp = "headwind plan (Fig. 9-10)", "tailwind plan (Fig. 11-12)"
    F = lambda pl, w: res[f"{pl} | {w}"]  # noqa: E731
    infeasible = not plan(HEADWIND_ROUTE, wind=TAILWIND, auto_loops=False).legs[-1]["feasible"]
    checks = {
        "C1_matching_wind_time_within_5pct": abs(F(hp, "headwind")["t_diff_pct"]) <= 5 and abs(F(tp, "tailwind")["t_diff_pct"]) <= 5,
        "C2_headwind_plan_reaches_target_only_in_headwind": F(hp, "headwind")["reached_target"]
        and F(hp, "tailwind")["altitude_at_end_m"] < H1 - 5,
        "C3_headwind_plan_lowest_error_with_matching_wind": F(hp, "headwind")["rms_e_py"]
        <= min(F(hp, "no wind")["rms_e_py"], F(hp, "tailwind")["rms_e_py"]),
        "C4_headwind_route_infeasible_for_tailwind": infeasible,
        "C5_all_complete": all(m["finished"] and m["terminated"] is None for m in res.values()),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    print(f"[{status}] S2  checks={checks}")
    out = {"id": "S2", "status": status, "checks": checks, "scenario": "climbing flight (Fig. 9-12), planned",
           "plans": {k: {"t_est": round(p.t_total, 1), "legs": p.legs,
                         "length_m": float(np.sum(np.linalg.norm(np.diff(p.waypoints[:, :2], axis=0), axis=1)))}
                     for k, p in plans.items()},
           "flights": res, "figures": ["s2_climbing.png"]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "s2_climbing.json").write_text(json.dumps(to_jsonable(out), indent=2, default=str))

    colors = {"no wind": "C0", "headwind": "C3", "tailwind": "C1"}
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for row, pname in enumerate(PLANS):
        p = plans[pname]
        s_plan = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p.waypoints[:, :2], axis=0), axis=1))]
        ax = axes[row, 0]
        ax.plot(s_plan, -p.waypoints[:, 2], "k", lw=2.5, label="planned path")
        for wname in WINDS:
            lg = logs[(pname, wname)]
            m = lg["t"] <= (lg["t_finished"] or lg["t"][-1])
            ax.plot(horizontal_distance(lg)[m], -lg["position_d"][m], colors[wname], label=wname)
        ax.set(xlabel="Horizontal distance [m]", ylabel="Altitude [m]",
               title=f"{pname}: altitude (cf. Fig. {9 if row == 0 else 11})")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax = axes[row, 1]
        ax.plot(p.waypoints[:, 1], p.waypoints[:, 0], "k", lw=2.5, label="planned path")
        for wname in WINDS:
            lg = logs[(pname, wname)]
            m = lg["t"] <= (lg["t_finished"] or lg["t"][-1])
            ax.plot(lg["position_e"][m], lg["position_n"][m], colors[wname], label=wname)
        ax.set(xlabel="Position East [m]", ylabel="Position North [m]",
               title=f"{pname}: track (cf. Fig. {10 if row == 0 else 12})")
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "s2_climbing.png", dpi=105)
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()
