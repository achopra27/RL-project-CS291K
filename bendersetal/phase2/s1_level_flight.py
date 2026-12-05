"""Phase 2, scenario 1: the level-flight route of Fig. 7, planned by the planner.

Route corners are the ones read off Fig. 7 (phase1/fig7_path.py). As in the paper:
  Part A (Pos. A -> Pos. B) is planned without wind knowledge,
  Part B (Pos. B -> end) is planned with the actual wind, 5 m/s from the north.
Here the Part B plan uses the true wind (known-wind Phase 2); the paper re-plans with the
estimated wind at Pos. B (Phase 3).

Flights (paper sensor noise, Va 15 m/s, 100 m): 5 m/s wind from the north with eq. 16
(the paper's configuration) and eq. 17, and calm air for reference.
Reported per part, alongside the paper's Tables III-IV: planned time t_est, simulated
time t_sim, RMS and peak cross-track error.

Usage: .venv/bin/python bendersetal/phase2/s1_level_flight.py
Writes results/s1_level_flight.json and .png next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase1"))
from harness import fly_guided  # noqa: E402  (also puts bendersetal/ and phase0/ on sys.path)
from common import to_jsonable  # noqa: E402
from fig7_path import ALTITUDE, END, PART_A, PART_B, POS_A, POS_B  # noqa: E402
from planner import plan  # noqa: E402

RESULTS = HERE / "results"
WIND_N = (-5.0, 0.0, 0.0)
DURATION = 240.0
PAPER = {"A": {"t_est": 94, "t_sim": 105, "rms": 5.0, "max": 19.6},
         "B": {"t_est": 93, "t_sim": 96, "rms": 1.43, "max": 7.9}}
RUNS = {"wind_eq16": dict(wind=WIND_N, crab_compensation=True),
        "wind_eq17": dict(wind=WIND_N, crab_compensation=False),
        "calm_eq16": dict(wind=(0.0, 0.0, 0.0), crab_compensation=True)}


def plan_route():
    corners_a = [(*POS_A, ALTITUDE)] + [(*c, ALTITUDE) for c in PART_A] + [(*POS_B, ALTITUDE)]
    corners_b = [(*POS_B, ALTITUDE)] + [(*c, ALTITUDE) for c in PART_B] + [(*END, ALTITUDE)]
    pa = plan(corners_a, wind=(0.0, 0.0))
    pb = plan(corners_b, wind=WIND_N[:2])
    wp = np.vstack([pa.waypoints, pb.waypoints[1:]])
    return wp, pa, pb, len(pa.waypoints) - 1  # index of Pos. B in wp


def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def part_metrics(log, i_b):
    t = log["t"][1:]
    fin = log["t_finished"]
    act = t <= (fin if fin is not None else t[-1])
    seg, e = log["segment"], log["e_py"]
    a, b = act & (seg < i_b), act & (seg >= i_b)
    t_b = float(t[np.argmax(seg >= i_b)]) if np.any(seg >= i_b) else None
    return {
        "finished": fin is not None, "terminated": log["terminated"],
        "A": {"t_sim": t_b, "rms": round(rms(e[a]), 2), "max": round(float(np.abs(e[a]).max()), 1)},
        "B": {"t_sim": None if (fin is None or t_b is None) else round(fin - t_b, 2),
              "rms": round(rms(e[b]), 2), "max": round(float(np.abs(e[b]).max()), 1)},
        "max_abs_bank_deg": round(float(np.degrees(np.abs(log["roll"][1:][act]).max())), 1),
        "max_alpha_deg": round(float(np.degrees(log["alpha"][1:][act].max())), 1),
    }


def main():
    wp, pa, pb, i_b = plan_route()
    t_est = {"A": round(pa.t_total, 1), "B": round(pb.t_total, 1)}
    logs, res = {}, {}
    for name, kw in RUNS.items():
        logs[name] = fly_guided(wp, DURATION, **kw)
        m = part_metrics(logs[name], i_b)
        for part in ("A", "B"):
            ts = m[part]["t_sim"]
            m[part]["t_est"] = t_est[part]
            m[part]["t_diff_pct"] = None if ts is None else round(100 * (ts - t_est[part]) / t_est[part], 1)
        res[name] = m
        print(f"{name}: {m}")

    out = {"scenario": "level flight (Fig. 7), planned", "t_est": t_est, "pos_b_index": i_b,
           "turns": {"A": pa.corners, "B": pb.corners}, "runs": res, "paper": PAPER,
           "figures": ["s1_level_flight.png"]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "s1_level_flight.json").write_text(json.dumps(to_jsonable(out), indent=2, default=str))
    np.savetxt(RESULTS / "s1_waypoints.csv", wp, delimiter=",", header="north_m,east_m,down_m", comments="")

    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    ax = axes[0]
    ax.plot(pa.waypoints[:, 1], pa.waypoints[:, 0], "k-", lw=2.5, label="planned A (no wind)")
    ax.plot(pb.waypoints[:, 1], pb.waypoints[:, 0], color="0.45", lw=2.5, label="planned B (5 m/s from N)")
    lg = logs["wind_eq16"]
    m = lg["t"] <= (lg["t_finished"] or lg["t"][-1])
    ax.plot(lg["position_e"][m], lg["position_n"][m], "C0", lw=1.2, label="flown, 5 m/s wind (eq. 16)")
    ax.plot(POS_B[1], POS_B[0], "ko")
    ax.annotate("Pos. B", (POS_B[1], POS_B[0]), (POS_B[1] + 40, POS_B[0] - 10))
    ax.set(xlabel="Position East [m]", ylabel="Position North [m]", title="Level flight, planned route (cf. Fig. 7)")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="lower right")
    ax = axes[1]
    for name in ("wind_eq17", "wind_eq16"):
        lg = logs[name]
        fin = lg["t_finished"] or lg["t"][-1]
        t = lg["t"][1:]
        ax.plot(t[t <= fin], lg["e_py"][t <= fin], label=name)
    tb = res["wind_eq16"]["A"]["t_sim"]
    if tb:
        ax.axvline(tb, color="k", ls="--", lw=0.8)
        ax.annotate("Pos. B", (tb, ax.get_ylim()[1] * 0.9))
    ax.set(xlabel="Time [s]", ylabel="Cross-track error [m]", title="Cross-track error, 5 m/s wind (cf. Fig. 5)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "s1_level_flight.png", dpi=110)
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()
