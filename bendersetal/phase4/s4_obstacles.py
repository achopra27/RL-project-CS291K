"""Phase 4, step 1: the obstacle scenario (Fig. 13-16), routes read off the figures.

The paper's two plans (phase4/obstacle_scenario.py), planned by our planner in the 10 m/s
wind from the north, flown with and without Dryden turbulence (W20 = 8 m/s; three seeds),
eq. 16, sensor noise, Va 15 m/s:
  S = 10 m: through the 28 m gap (Fig. 13)
  S = 30 m: around the west end (Fig. 16)
Reported: t_est vs t_sim, RMS / max cross-track error, closest approach to the obstacles,
time outside the +-S corridor, and the lateral-wind tolerance of eq. 20 against the actual
lateral wind (Fig. 14):
    |w_y| < | Va cos(gamma_max) / sqrt(dL^2 + e_py^2) (cos(zeta) dL - sin(zeta) e_py) |
with gamma_max = 20.27 deg (PyFly, T2; the paper's "w_y < 14 m/s" implies ~21 deg) and our
dL = 30 m (paper 12 m).

Flown through the GNC loop (gnc/) as single-segment missions planned with the true wind.

Checks:
  O1  both planned paths keep clearance >= S
  O2  S = 30 m: never outside the corridor (every flight), closest approach >= 15 m
  O3  S = 10 m: outside the corridor in at least one turbulent flight (10 m isn't enough)
  O4  eq. 21: the largest S = 10 m turbulent max e_py is <= 30 m (30 m is enough)
  O5  every flight completes without termination

Usage: .venv/bin/python bendersetal/phase4/s4_obstacles.py
Writes results/s4_obstacles.json and .png next to this file.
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
from gnc import Mission, Segment, fly_mission  # noqa: E402
from guidance import LOS_DISTANCE  # noqa: E402
from obstacle_scenario import ALTITUDE, OBSTACLES, PAPER, ROUTE_S10, ROUTE_S30, W20, WIND, distance_to_obstacles  # noqa: E402
from planner import plan  # noqa: E402

VA = 15.0
RESULTS = HERE / "results"
GAMMA_MAX = np.radians(20.27)
SEEDS = (0, 1, 2)
ROUTES = {"S10": (ROUTE_S10, 10.0, 120.0), "S30": (ROUTE_S30, 30.0, 240.0)}
TURB = dict(turbulence=True, turbulence_W20=W20, turbulence_altitude=ALTITUDE)


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def lateral_wind_and_tolerance(log, act):
    chi_p = log["chi_p"][act]
    w = np.column_stack([log["wind_n"][1:][act], log["wind_e"][1:][act]])
    r = np.column_stack([-np.sin(chi_p), np.cos(chi_p)])
    w_y = np.abs(np.sum(w * r, axis=1))
    e, zeta = log["e_py"][act], log["zeta"][act]
    dL = LOS_DISTANCE
    tol = np.abs(VA * np.cos(GAMMA_MAX) / np.sqrt(dL ** 2 + e ** 2) * (np.cos(zeta) * dL - np.sin(zeta) * e))
    return w_y, tol


def metrics(log, p, S):
    t = log["t"][1:]
    fin = log["t_finished"]
    act = t <= (fin if fin is not None else t[-1])
    e = log["e_py"][act]
    flown = np.column_stack([log["position_n"][1:][act], log["position_e"][1:][act]])
    w_y, tol = lateral_wind_and_tolerance(log, act)
    return {
        "t_est": round(p.t_total, 1), "t_sim": None if fin is None else round(fin, 1),
        "t_diff_pct": None if fin is None else round(100 * (fin - p.t_total) / p.t_total, 1),
        "rms_e_py": round(rms(e), 2), "max_e_py": round(float(np.abs(e).max()), 1),
        "min_clearance_flown_m": round(float(distance_to_obstacles(flown).min()), 1),
        "time_outside_corridor_s": round(float(np.sum(np.abs(e) > S) * 0.01), 2),
        "eq21_margin_needed_m": round(float(np.abs(e).max()), 1),
        "time_lateral_wind_above_tolerance_s": round(float(np.sum(w_y > tol) * 0.01), 2),
        "max_lateral_wind_mps": round(float(w_y.max()), 2),
        "max_abs_bank_deg": round(float(np.degrees(np.abs(log["roll"][1:][act]).max())), 1),
        "finished": fin is not None, "terminated": log["terminated"],
    }


def main():
    plans, logs, res = {}, {}, {}
    for rname, (route, S, dur) in ROUTES.items():
        p = plan(route, wind=WIND)
        plans[rname] = p
        res[f"{rname}_planned"] = {"t_est": round(p.t_total, 1),
                                   "min_clearance_planned_m": round(float(distance_to_obstacles(p.waypoints[:, :2]).min()), 1)}
        mission = Mission([Segment(corners=route, wind_source="fixed", wind=WIND, name=rname)])
        runs = [("no_turbulence", 0, {})] + [(f"turbulence_seed{s}", s, TURB) for s in SEEDS]
        for cname, seed, cfg in runs:
            lg, _ = fly_mission(mission, dur, wind=(*WIND, 0.0), estimator=None, seed=seed, **cfg)
            logs[(rname, cname)] = lg
            m = metrics(lg, p, S)
            res[f"{rname}_{cname}"] = m
            print(f"{rname} {cname}: {m}", flush=True)
        turb = [res[f"{rname}_turbulence_seed{s}"] for s in SEEDS]
        res[f"{rname}_turbulence_mean"] = {k: round(float(np.mean([r[k] for r in turb])), 2)
                                           for k in ("rms_e_py", "max_e_py", "min_clearance_flown_m", "time_outside_corridor_s",
                                                     "time_lateral_wind_above_tolerance_s") if all(r[k] is not None for r in turb)}

    flights = {k: v for k, v in res.items() if k.endswith(("no_turbulence",)) or "_seed" in k}
    s10_turb = [res[f"S10_turbulence_seed{s}"] for s in SEEDS]
    s30 = [v for k, v in flights.items() if k.startswith("S30")]
    checks = {
        "O1_planned_clearance_ge_S": res["S10_planned"]["min_clearance_planned_m"] >= 10.0
        and res["S30_planned"]["min_clearance_planned_m"] >= 30.0,
        "O2_S30_never_outside_corridor": all(m["time_outside_corridor_s"] == 0 and m["min_clearance_flown_m"] >= 15.0 for m in s30),
        "O3_S10_leaves_corridor_in_turbulence": any(m["time_outside_corridor_s"] > 0 for m in s10_turb),
        "O4_eq21_S30_enough": max(m["max_e_py"] for m in s10_turb) <= 30.0,
        "O5_all_complete": all(m["finished"] and m["terminated"] is None for m in flights.values()),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    print(f"[{status}] S4  checks={checks}")
    out = {"id": "S4", "status": status, "checks": checks,
           "scenario": "obstacle scenario (Fig. 13-16), routes from the figures", "obstacles": OBSTACLES,
           "results": res, "paper": PAPER, "figures": ["s4_obstacles.png"]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "s4_obstacles.json").write_text(json.dumps(to_jsonable(out), indent=2, default=str))

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    for ax, rname in zip(axes[0], ROUTES):
        S = ROUTES[rname][1]
        for n0, n1, e0, e1 in OBSTACLES:
            ax.fill([e0, min(e1, 450), min(e1, 450), e0], [n0, n0, n1, n1], color="k")
        p = plans[rname]
        ax.plot(p.waypoints[:, 1], p.waypoints[:, 0], "k", lw=2.5, label="planned path")
        for cname, col in (("no_turbulence", "C0"), ("turbulence_seed0", "C3")):
            lg = logs[(rname, cname)]
            m = lg["t"] <= (lg["t_finished"] or lg["t"][-1])
            ax.plot(lg["position_e"][m], lg["position_n"][m], col, lw=1.2, label=cname)
        ax.set(xlim=(-450, 450), ylim=(-250, 320), xlabel="Position East [m]", ylabel="Position North [m]",
               title=f"S = {S:.0f} m (cf. Fig. {13 if rname == 'S10' else 16}); wind 10 m/s from N")
        ax.set_aspect("equal")
        ax.legend(fontsize=8, loc="lower left")
    lg = logs[("S10", "turbulence_seed0")]
    t = lg["t"][1:]
    act = t <= (lg["t_finished"] or t[-1])
    w_y, tol = lateral_wind_and_tolerance(lg, act)
    ax = axes[1, 0]
    ax.plot(t[act], w_y, label="lateral wind")
    ax.plot(t[act], tol, label="lateral wind tolerance (eq. 20)")
    ax.set(xlabel="Time [s]", ylabel="Wind velocity [m/s]", title="S = 10 m, turbulence (cf. Fig. 14)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1, 1]
    ax.plot(t[act], lg["e_py"][act], label="cross-track error")
    ax.axhline(10, color="k", ls="--", lw=0.8)
    ax.axhline(-10, color="k", ls="--", lw=0.8, label="S = 10 m")
    ax.set(xlabel="Time [s]", ylabel="Cross-track error [m]", title="S = 10 m, turbulence (cf. Fig. 15)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS / "s4_obstacles.png", dpi=100)
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()
