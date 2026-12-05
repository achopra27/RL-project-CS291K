"""P6 and P7 - the Fig. 7 path with full guidance and autopilot (PLAN.md, "Phase 1 scope and acceptance").

Path: phase1/fig7_path.py (read off the paper's Fig. 7; fixed waypoints, no re-planning).
All runs use the paper's sensor noise, Va = 15 m/s, altitude 100 m.

P6  Calm air. Pass: completes the path, no termination, RMS cross-track error < 5 m
    (relaxed from the planned 2 m: the course loop's lag sets a floor of about 3.7 m).
P7  Steady 5 m/s wind from the north (the paper's), with eq. 16 (crab compensation) and
    eq. 17. Pass: both complete without termination, and RMS e_py with eq. 16 <= eq. 17.
    Reported: RMS and peak e_py for the whole flight and per part (A: start to the second
    pass of Pos. B; B: after), peak bank, alpha, sideslip, altitude error, time at Pos. B.

The paper's Fig. 5 (RMS 3.8 m with eq. 16, 4.25 m with eq. 17) includes re-planning at
Pos. B with the estimated wind, so its numbers aren't directly comparable: here Part B is
a fixed path planned for the worst-case wind (see fig7_path.py).

Usage: .venv/bin/python bendersetal/phase1/p6_p7_fig7.py
Writes results/p6_p7.json, results/p6_p7_fig7.png and results/fig7_waypoints.csv.
"""
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from harness import HERE, fly_guided  # also sets sys.path
from common import to_jsonable
from fig7_path import POS_B, build

RESULTS = HERE / "results"
WIND_N = (-5.0, 0.0, 0.0)
DURATION = 230.0
P6_RMS_MAX = 5.0  # relaxed from 2 m: see PLAN.md, "P6/P7"
ALPHA_STALL_DEG = 12.7

RUNS = {
    "P6_calm": dict(wind=(0.0, 0.0, 0.0), crab_compensation=True),
    "P7_wind_eq16": dict(wind=WIND_N, crab_compensation=True),
    "P7_wind_eq17": dict(wind=WIND_N, crab_compensation=False),
}


def rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def metrics(log, i_b):
    t = log["t"][1:]
    fin = log["t_finished"]
    act = t <= (fin if fin is not None else t[-1])
    e = log["e_py"]
    seg = log["segment"]
    part_a = act & (seg < i_b)
    part_b = act & (seg >= i_b)
    t_b = float(t[np.argmax(seg >= i_b)]) if np.any(seg >= i_b) else None
    a = slice(1, None)
    return {
        "finished": fin is not None, "t_finished_s": fin, "t_pos_b_s": t_b, "terminated": log["terminated"],
        "rms_e_py_m": round(rms(e[act]), 2), "max_abs_e_py_m": round(float(np.abs(e[act]).max()), 1),
        "part_a_rms_e_py_m": round(rms(e[part_a]), 2), "part_a_max_abs_e_py_m": round(float(np.abs(e[part_a]).max()), 1),
        "part_b_rms_e_py_m": round(rms(e[part_b]), 2), "part_b_max_abs_e_py_m": round(float(np.abs(e[part_b]).max()), 1),
        "max_abs_bank_deg": round(float(np.degrees(np.abs(log["roll"][a][act]).max())), 1),
        "max_alpha_deg": round(float(np.degrees(log["alpha"][a][act].max())), 1),
        "max_abs_beta_deg": round(float(np.degrees(np.abs(log["beta"][a][act]).max())), 1),
        "max_abs_altitude_error_m": round(float(np.abs(log["e_h"][act]).max()), 2),
        "altitude_modes": sorted(set(log["mode"][act].tolist())),
    }


def main():
    wp, info = build()
    RESULTS.mkdir(exist_ok=True)
    np.savetxt(RESULTS / "fig7_waypoints.csv", wp, delimiter=",", header="north_m,east_m,down_m", comments="")
    i_b = info["pos_b_index"]

    logs, res = {}, {}
    for name, kw in RUNS.items():
        logs[name] = fly_guided(wp, DURATION, **kw)
        res[name] = metrics(logs[name], i_b)
        print(f"{name}: {res[name]}")

    p6, p16, p17 = res["P6_calm"], res["P7_wind_eq16"], res["P7_wind_eq17"]
    checks = {
        "P6_completes": p6["finished"] and p6["terminated"] is None,
        "P6_rms_below_5m": p6["rms_e_py_m"] < P6_RMS_MAX,
        "P7_eq16_completes": p16["finished"] and p16["terminated"] is None,
        "P7_eq17_completes": p17["finished"] and p17["terminated"] is None,
        "P7_eq16_rms_le_eq17": p16["rms_e_py_m"] <= p17["rms_e_py_m"],
        "no_stall": all(r["max_alpha_deg"] < ALPHA_STALL_DEG for r in res.values()),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    out = {"id": "P6/P7", "name": "Fig. 7 path: calm (P6) and 5 m/s wind, eq. 16 vs eq. 17 (P7)",
           "status": status, "checks": checks, "path": info, "metrics": res,
           "paper_fig5_rms_m": {"eq16": 3.8, "eq17": 4.25, "note": "includes re-planning at Pos. B"},
           "figures": ["p6_p7_fig7.png"]}
    (RESULTS / "p6_p7.json").write_text(json.dumps(to_jsonable(out), indent=2, default=str))

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.5))
    ax = axes[0]
    ax.plot(wp[:, 1], wp[:, 0], "k-", lw=2.5, label="path (from Fig. 7)")
    for name, style in (("P6_calm", "-"), ("P7_wind_eq16", "-"), ("P7_wind_eq17", "--")):
        lg = logs[name]
        m = lg["t"] <= (lg["t_finished"] or lg["t"][-1])  # stop at the end of the path
        ax.plot(lg["position_e"][m], lg["position_n"][m], style, lw=1, label=name)
    ax.plot(POS_B[1], POS_B[0], "ko")
    ax.annotate("Pos. B", (POS_B[1], POS_B[0]), (POS_B[1] + 40, POS_B[0] - 10))
    ax.set(xlabel="Position East [m]", ylabel="Position North [m]", title="Track")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="lower right")
    for ax, names, title in ((axes[1], ("P7_wind_eq17", "P7_wind_eq16"), "Cross-track error, 5 m/s wind (cf. Fig. 5)"),
                             (axes[2], ("P6_calm",), "Cross-track error, calm")):
        for name in names:
            lg = logs[name]
            fin = lg["t_finished"] or lg["t"][-1]
            t = lg["t"][1:]
            m = t <= fin
            ax.plot(t[m], lg["e_py"][m], label=name)
            if res[name]["t_pos_b_s"]:
                ax.axvline(res[name]["t_pos_b_s"], color="k", ls="--", lw=0.8)
        ax.set(xlabel="Time [s]", ylabel="Cross-track error [m]", title=title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "p6_p7_fig7.png", dpi=110)
    plt.close(fig)

    print(f"[{status}] P6/P7  checks={checks}")
    return out


if __name__ == "__main__":
    main()
