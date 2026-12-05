"""P5 - Steady crab angle on a crosswind straight (PLAN.md, "Phase 1 scope and acceptance").

The full autopilot (eq. 16) holds a fixed course at 15 m/s and constant altitude in a
steady wind. In steady flight the air velocity cancels the wind component across the
track, so the crab angle between course and air-velocity direction is

    zeta_air = asin((w . r) / Va),    r = (-sin chi, cos chi): unit vector right of track.

The paper's crab angle is zeta = chi - psi (heading psi = body x-axis), which differs from
zeta_air by the sideslip beta: zeta ~ zeta_air + beta. Both are reported.

Pass: |zeta - asin(W_perp / Va)| <= 1 deg in every case (mean over the last 15 s).

Usage: .venv/bin/python bendersetal/phase1/p5_crosswind.py
Writes results/p5.json and results/p5_crosswind.png next to this file.
"""
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from harness import ALT, HERE, VA, fly_autopilot  # also sets sys.path
from common import to_jsonable

RESULTS = HERE / "results"
TOL_DEG = 1.0
DURATION, WINDOW = 60.0, 15.0
FROM_NORTH = lambda speed: (-speed, 0.0, 0.0)  # noqa: E731  (paper convention: psi_w = 180 deg)

CASES = {
    "E_5mps_from_N": (90.0, FROM_NORTH(5.0)),     # the paper's wind, full crosswind from the left
    "W_5mps_from_N": (-90.0, FROM_NORTH(5.0)),    # crosswind from the right
    "N_5mps_from_N": (0.0, FROM_NORTH(5.0)),      # pure headwind: no crab
    "NE_5mps_from_N": (45.0, FROM_NORTH(5.0)),    # oblique: W_perp = 3.54 m/s
    "E_3mps_from_N": (90.0, FROM_NORTH(3.0)),
    "E_8mps_from_N": (90.0, FROM_NORTH(8.0)),
}


def expected_crab(chi_deg, wind):
    chi = np.radians(chi_deg)
    w_perp = wind[0] * -np.sin(chi) + wind[1] * np.cos(chi)
    return float(np.degrees(np.arcsin(w_perp / VA))), float(w_perp)


def main():
    logs, metrics = {}, {}
    for name, (chi_deg, wind) in CASES.items():
        chi_c = np.radians(chi_deg)
        logs[name] = log = fly_autopilot(lambda t, s, c=chi_c: (c, ALT, VA), DURATION, wind=wind, yaw=chi_c)
        t = log["t"][1:]
        tail = t >= DURATION - WINDOW
        zeta = np.degrees(log["zeta"][tail])
        beta = np.degrees(log["beta"][1:][tail])
        exp_deg, w_perp = expected_crab(chi_deg, wind)
        chi_err = np.degrees(np.angle(np.exp(1j * (log["chi"][tail] - chi_c))))
        metrics[name] = {
            "course_deg": chi_deg, "wind_ned": list(wind), "w_perp_mps": round(w_perp, 3),
            "expected_crab_deg": round(exp_deg, 2),
            "crab_zeta_deg": round(float(zeta.mean()), 2),
            "error_deg": round(float(zeta.mean() - exp_deg), 2),
            "sideslip_beta_deg": round(float(beta.mean()), 2),
            "air_relative_crab_deg": round(float((zeta - beta).mean()), 2),
            "crab_ripple_deg": round(float(np.ptp(zeta)), 3),
            "course_error_deg": round(float(np.abs(chi_err).max()), 3),
            "altitude_error_m": round(float(np.abs(-log["position_d"][1:][tail] - ALT).max()), 2),
            "terminated": log["terminated"],
        }

    checks = {n: abs(m["error_deg"]) <= TOL_DEG and m["terminated"] is None for n, m in metrics.items()}
    status = "PASS" if all(checks.values()) else "FAIL"
    worst = max(metrics.items(), key=lambda kv: abs(kv[1]["error_deg"]))
    notes = [
        f"Worst case {worst[0]}: crab {worst[1]['crab_zeta_deg']} deg vs expected "
        f"{worst[1]['expected_crab_deg']} deg (error {worst[1]['error_deg']:+.2f} deg, steady sideslip "
        f"{worst[1]['sideslip_beta_deg']:+.2f} deg).",
        "zeta - beta (air-relative crab) isolates the wind-triangle geometry from the airframe's steady sideslip.",
    ]
    res = {"id": "P5", "name": "Steady crab angle in crosswind", "status": status,
           "criteria": {"tolerance_deg": TOL_DEG, "window_s": WINDOW}, "checks": checks,
           "metrics": metrics, "notes": notes, "figures": ["p5_crosswind.png"]}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, log in logs.items():
        axes[0].plot(log["t"][1:], np.degrees(log["zeta"]), label=name)
        axes[0].axhline(metrics[name]["expected_crab_deg"], color="k", lw=0.5, ls=":")
    axes[0].set(xlabel="t [s]", ylabel="crab zeta = chi - psi [deg]", title="Crab angle (dotted: asin(W_perp/Va))")
    axes[0].legend(fontsize=7)
    names = list(metrics)
    x = np.arange(len(names))
    axes[1].bar(x - 0.2, [metrics[n]["expected_crab_deg"] for n in names], 0.4, label="expected")
    axes[1].bar(x + 0.2, [metrics[n]["crab_zeta_deg"] for n in names], 0.4, label="measured")
    axes[1].set_xticks(x, names, rotation=30, ha="right", fontsize=8)
    axes[1].set(ylabel="deg", title="Steady crab angle")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "p5_crosswind.png", dpi=120)
    plt.close(fig)

    (RESULTS / "p5.json").write_text(json.dumps(to_jsonable(res), indent=2, default=str))
    print(f"[{status}] P5 Crosswind crab angle")
    for k, v in metrics.items():
        print(f"    {k}: {v}")
    for n in notes:
        print(f"    note: {n}")
    return res


if __name__ == "__main__":
    main()
