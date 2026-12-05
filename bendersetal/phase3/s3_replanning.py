"""Phase 3: in-flight re-planning at Pos. B with the estimated wind (paper Fig. 5, 7, 8).

The level-flight route of Fig. 7 as a two-segment GNC mission: Part A (Pos. A -> Pos. B)
planned without wind; Part B (Pos. B -> end) planned when the aircraft reaches Pos. B, with
the wind source under test. 5 m/s wind from the north, eq. 16, sensor noise, Va 15 m/s.

Runs:
  ekf_replan     Part B planned with the EKF estimate at Pos. B   (the paper's setup)
  oracle_replan  Part B planned with the oracle estimate
  no_replan      Part B planned without wind
  truth_replan   Part B planned with the true wind                (Phase 2 reference)

Checks (the paper's claim, §VI-B and Fig. 5):
  R1  EKF steady-wind error at Pos. B <= 0.5 m/s
  R2  EKF re-plan vs no re-plan, Part B: RMS e_py <= 0.75x and a lower peak
  R3  EKF re-plan Part B RMS within 10% of the true-wind re-plan
  R4  EKF re-plan: Part B |t_sim - t_est| <= 5%
  R5  every flight completes without termination

Usage: .venv/bin/python bendersetal/phase3/s3_replanning.py
Writes results/s3_replanning.json and .png next to this file.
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
for p in (ROOT, ROOT / "phase0", ROOT / "phase1", ROOT / "phase2"):
    sys.path.insert(0, str(p))
from common import to_jsonable  # noqa: E402
from fig7_path import POS_B  # noqa: E402
from gnc import fly_mission  # noqa: E402
from s1_level_flight import mission, part_metrics  # noqa: E402

RESULTS = HERE / "results"
WIND_N = (-5.0, 0.0, 0.0)
DURATION = 240.0
PAPER = {"t_replan_s": 105, "estimate_at_B_mps": 5.0,
         "A": {"rms": 5.0, "max": 19.6, "t_est": 94, "t_sim": 105},
         "B": {"rms": 1.43, "max": 7.9, "t_est": 93, "t_sim": 96}}
RUNS = {"ekf_replan": (dict(part_b_wind_source="estimate"), "ekf"),
        "oracle_replan": (dict(part_b_wind_source="estimate"), "oracle"),
        "no_replan": (dict(part_b_wind_source="zero"), None),
        "truth_replan": (dict(part_b_wind_source="fixed", part_b_wind=WIND_N[:2]), None)}


def main():
    logs, gncs, res = {}, {}, {}
    for name, (mkw, est) in RUNS.items():
        logs[name], gncs[name] = fly_mission(mission(**mkw), DURATION, wind=WIND_N, estimator=est)
        m = part_metrics(logs[name], gncs[name])
        m["t_replan_s"] = gncs[name].plans[1]["t_planned"]
        if est == "ekf":
            m["ekf_error_at_B_mps"] = round(float(np.linalg.norm(np.array(m["B"]["wind_used"]) - np.array(WIND_N[:2]))), 3)
        res[name] = m
        print(f"{name}: {m}", flush=True)

    e, n, tr = res["ekf_replan"], res["no_replan"], res["truth_replan"]
    checks = {
        "R1_ekf_error_at_B_le_0.5": e["ekf_error_at_B_mps"] <= 0.5,
        "R2_replan_beats_no_replan": e["B"]["rms"] <= 0.75 * n["B"]["rms"] and e["B"]["max"] < n["B"]["max"],
        "R3_ekf_within_10pct_of_truth": e["B"]["rms"] <= 1.10 * tr["B"]["rms"],
        "R4_partB_time_within_5pct": abs(e["B"]["t_diff_pct"]) <= 5.0,
        "R5_all_complete": all(r["finished"] and r["terminated"] is None for r in res.values()),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    out = {"id": "S3", "name": "in-flight re-planning at Pos. B (Fig. 5, 7, 8)", "status": status, "checks": checks,
           "runs": res, "paper": PAPER, "figures": ["s3_replanning.png"]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "s3_replanning.json").write_text(json.dumps(to_jsonable(out), indent=2, default=str))

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
    lg, g = logs["ekf_replan"], gncs["ekf_replan"]
    t = lg["t"][1:]
    ax = axes[0]
    ax.plot(t, lg["wind_estimate"][:, 0], label="Est. wind north (EKF)")
    ax.plot(t, lg["wind_n"][1:], label="Sim. wind north")
    ax.plot(t, lg["wind_estimate"][:, 1], label="Est. wind east (EKF)")
    ax.plot(t, lg["wind_e"][1:], label="Sim. wind east")
    ax.plot(logs["oracle_replan"]["t"][1:], logs["oracle_replan"]["wind_estimate"][:, 0], ":", label="oracle north")
    ax.axvline(g.plans[1]["t_planned"], color="k", ls="--", lw=0.8)
    ax.set(xlabel="Time [s]", ylabel="Wind [m/s]", title="Estimated and simulated wind (cf. Fig. 8)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    for name in ("no_replan", "ekf_replan"):
        lg2 = logs[name]
        t2 = lg2["t"][1:]
        m = t2 <= (lg2["t_finished"] or t2[-1])
        ax.plot(t2[m], lg2["e_py"][m], label=name)
    ax.axvline(g.plans[1]["t_planned"], color="k", ls="--", lw=0.8)
    ax.set(xlabel="Time [s]", ylabel="Cross-track error [m]", title="Cross-track error (cf. Fig. 5)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[2]
    pa, pb = g.plans[0]["path"], g.plans[1]["path"]
    ax.plot(pa.waypoints[:, 1], pa.waypoints[:, 0], "k", lw=2.5, label="planned A (no wind)")
    ax.plot(pb.waypoints[:, 1], pb.waypoints[:, 0], color="0.45", lw=2.5, label="re-planned B (EKF estimate)")
    m = lg["t"] <= (lg["t_finished"] or lg["t"][-1])
    ax.plot(lg["position_e"][m], lg["position_n"][m], "C0", lw=1.2, label="flown")
    ax.plot(POS_B[1], POS_B[0], "ko")
    ax.set(xlabel="Position East [m]", ylabel="Position North [m]", title="Track with re-planning at Pos. B (cf. Fig. 7)")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "s3_replanning.png", dpi=105)
    plt.close(fig)
    print(f"[{status}] S3  checks={checks}")
    return out


if __name__ == "__main__":
    main()
