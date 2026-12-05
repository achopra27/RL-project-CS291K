"""Phase 2, scenario 1: the level-flight route of Fig. 7, planned, flown through the GNC loop.

Route corners as read off Fig. 7 (phase1/fig7_path.py). Mission of two segments:
  Part A (Pos. A -> Pos. B) planned without wind knowledge,
  Part B (Pos. B -> end) planned with the true 5 m/s wind from the north (known-wind
  Phase 2; Phase 3 re-plans with the estimate instead).
Flights (sensor noise, Va 15 m/s, 100 m): 5 m/s wind from the north with eq. 16 and eq. 17,
and calm air for reference.

Checks (the paper's pattern, Tables III-IV):
  L1  in wind, Part B (planned for the wind) |t_sim - t_est| <= 5% of t_est
  L2  in wind, Part A (planned without wind) takes >= 5% longer than planned
  L3  in wind, Part B RMS e_py <= 0.6 x Part A RMS e_py  (paper: 0.29)
  L4  eq. 16 RMS e_py <= eq. 17 RMS e_py in both parts
  L5  every flight completes without termination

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
ROOT = HERE.parent
for p in (ROOT, ROOT / "phase0", ROOT / "phase1"):
    sys.path.insert(0, str(p))
from common import to_jsonable  # noqa: E402
from fig7_path import ALTITUDE, END, PART_A, PART_B, POS_A, POS_B  # noqa: E402
from gnc import Mission, Segment, fly_mission  # noqa: E402

RESULTS = HERE / "results"
WIND_N = (-5.0, 0.0, 0.0)
DURATION = 240.0
CORNERS_A = [(*POS_A, ALTITUDE)] + [(*c, ALTITUDE) for c in PART_A] + [(*POS_B, ALTITUDE)]
CORNERS_B = [(*POS_B, ALTITUDE)] + [(*c, ALTITUDE) for c in PART_B] + [(*END, ALTITUDE)]
PAPER = {"A": {"t_est": 94, "t_sim": 105, "rms": 5.0, "max": 19.6},
         "B": {"t_est": 93, "t_sim": 96, "rms": 1.43, "max": 7.9}}
RUNS = {"wind_eq16": dict(wind=WIND_N, crab_compensation=True),
        "wind_eq17": dict(wind=WIND_N, crab_compensation=False),
        "calm_eq16": dict(wind=(0.0, 0.0, 0.0), crab_compensation=True)}


def mission(part_b_wind_source="fixed", part_b_wind=WIND_N[:2]):
    return Mission([Segment(corners=CORNERS_A, wind_source="zero", name="A"),
                    Segment(corners=CORNERS_B, wind_source=part_b_wind_source, wind=part_b_wind, name="B")])


def rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def part_metrics(log, gnc):
    """Per segment: t_est, t_sim, RMS and max e_py."""
    t = log["t"][1:]
    fin = log["t_finished"]
    act = t <= (fin if fin is not None else t[-1])
    out = {"finished": fin is not None, "terminated": log["terminated"]}
    for i, pl in enumerate(gnc.plans):
        m = act & (log["segment"] == i)
        t_end = gnc.plans[i + 1]["t_planned"] if i + 1 < len(gnc.plans) else fin
        t_sim = None if t_end is None else round(t_end - pl["t_planned"], 2)
        out[pl["name"]] = {"t_est": round(pl["t_est"], 1), "t_sim": t_sim,
                           "t_diff_pct": None if t_sim is None else round(100 * (t_sim - pl["t_est"]) / pl["t_est"], 1),
                           "rms": round(rms(log["e_py"][m]), 2),
                           "max": round(float(np.abs(log["e_py"][m]).max()), 1) if m.any() else None,
                           "wind_used": list(pl["wind_used"])}
    return out


def main():
    logs, gncs, res = {}, {}, {}
    for name, kw in RUNS.items():
        logs[name], gncs[name] = fly_mission(mission(), DURATION, estimator=None, **kw)
        res[name] = part_metrics(logs[name], gncs[name])
        print(f"{name}: {res[name]}", flush=True)

    w16, w17 = res["wind_eq16"], res["wind_eq17"]
    checks = {
        "L1_partB_time_within_5pct": w16["B"]["t_diff_pct"] is not None and abs(w16["B"]["t_diff_pct"]) <= 5.0,
        "L2_partA_takes_5pct_longer": w16["A"]["t_diff_pct"] is not None and w16["A"]["t_diff_pct"] >= 5.0,
        "L3_partB_rms_le_0.6_partA": w16["B"]["rms"] <= 0.6 * w16["A"]["rms"],
        "L4_eq16_le_eq17": w16["A"]["rms"] <= w17["A"]["rms"] and w16["B"]["rms"] <= w17["B"]["rms"],
        "L5_all_complete": all(r["finished"] and r["terminated"] is None for r in res.values()),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    out = {"id": "S1", "name": "level flight (Fig. 7), planned", "status": status, "checks": checks,
           "runs": res, "paper": PAPER, "figures": ["s1_level_flight.png"]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "s1_level_flight.json").write_text(json.dumps(to_jsonable(out), indent=2, default=str))

    g = gncs["wind_eq16"]
    pa, pb = g.plans[0]["path"], g.plans[1]["path"]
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
    ax.axvline(g.plans[1]["t_planned"], color="k", ls="--", lw=0.8)
    ax.set(xlabel="Time [s]", ylabel="Cross-track error [m]", title="Cross-track error, 5 m/s wind (cf. Fig. 5)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "s1_level_flight.png", dpi=110)
    plt.close(fig)
    print(f"[{status}] S1  checks={checks}")
    return out


if __name__ == "__main__":
    main()
