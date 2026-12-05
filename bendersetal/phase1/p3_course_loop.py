"""P3 - Course loop, paper eq. 15-17 (PLAN.md, "Phase 1 scope and acceptance").

Pass:
  - +90 and -90 deg course steps (calm air) settle within 5% of the step, and actual
    bank never exceeds the 45 deg limit (+0.5 deg tolerance);
  - bandwidth separation (Beard ch. 6): roll-loop bandwidth / course omega_n in [5, 10].
    The course loop's own -3 dB bandwidth isn't used: eq. 15's PI zero gives the
    closed loop a resonance peak that inflates it.

Also reported: 30 deg steps (the unsaturated regime, where the PI zero's overshoot
shows), a 150 deg step, linear margins, and a 90 deg step in 5 m/s wind from the north
with eq. 16 (crab compensation) and eq. 17 (without).

Usage: .venv/bin/python bendersetal/phase1/p3_course_loop.py
Writes results/p3.json and results/p3_course_loop.png next to this file.
"""
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import control as ct

from harness import HERE, VA, course_step_metrics, fly_course  # also sets sys.path
from common import to_jsonable
from sim import PaperPyFly
from autopilot import course_open_loop_tf, design_course_gains, design_roll_gains, roll_closed_loop_tf
from autopilot.course_loop import PHI_MAX

RESULTS = HERE / "results"
COURSE_OMEGA_N, COURSE_ZETA = 0.32, 1.0
T_STEP = 2.0
PHI_TOL_DEG = 0.5
WIND_FROM_NORTH = (-5.0, 0.0, 0.0)  # paper: psi_w = 180 deg, 5 m/s


def main():
    params = PaperPyFly().params
    roll_gains, (a1, a2) = design_roll_gains(params, VA)
    T_roll = roll_closed_loop_tf(roll_gains, a1, a2)
    bw_roll = float(ct.bandwidth(T_roll))
    gains = design_course_gains(COURSE_OMEGA_N, COURSE_ZETA)
    L = course_open_loop_tf(gains, T_roll)
    gm, pm, _, wc = ct.margin(L)
    T = ct.feedback(L, 1)
    info = ct.step_info(T)
    linear = {"roll_bandwidth_rad_s": round(bw_roll, 3), "course_omega_n": COURSE_OMEGA_N,
              "separation_ratio": round(bw_roll / COURSE_OMEGA_N, 2),
              "gain_margin_db": round(20 * np.log10(gm), 1), "phase_margin_deg": round(float(pm), 1),
              "crossover_rad_s": round(float(wc), 3), "course_bandwidth_rad_s": round(float(ct.bandwidth(T)), 3),
              "step_rise_s": round(info["RiseTime"], 2), "step_overshoot_pct": round(info["Overshoot"], 1)}

    runs = {
        "step_+90": dict(schedule=[(T_STEP, 90.0)], step=90.0),
        "step_-90": dict(schedule=[(T_STEP, -90.0)], step=-90.0),
        "step_+30": dict(schedule=[(T_STEP, 30.0)], step=30.0),
        "step_-30": dict(schedule=[(T_STEP, -30.0)], step=-30.0),
        "step_+150": dict(schedule=[(T_STEP, 150.0)], step=150.0, duration=50.0),
        # heading north into the wind, then turn east: crosswind from the left
        "wind_step_+90_eq16": dict(schedule=[(T_STEP, 90.0)], step=90.0, wind=WIND_FROM_NORTH, crab=True),
        "wind_step_+90_eq17": dict(schedule=[(T_STEP, 90.0)], step=90.0, wind=WIND_FROM_NORTH, crab=False),
    }
    logs, metrics = {}, {}
    for name, r in runs.items():
        logs[name] = fly_course(gains, r["schedule"], duration=r.get("duration", 40.0),
                                crab_compensation=r.get("crab", True), wind=r.get("wind", (0.0, 0.0, 0.0)))
        metrics[name] = course_step_metrics(logs[name], T_STEP, r["step"])

    phi_lim = np.degrees(PHI_MAX) + PHI_TOL_DEG
    checks = {name: (metrics[name]["settling_time_s"] is not None
                     and metrics[name]["max_abs_roll_deg"] <= phi_lim
                     and metrics[name]["terminated"] is None)
              for name in ("step_+90", "step_-90")}
    checks["separation_5_to_10"] = 5.0 <= linear["separation_ratio"] <= 10.0
    status = "PASS" if all(checks.values()) else "FAIL"

    m90, m30 = metrics["step_+90"], metrics["step_+30"]
    w16, w17 = metrics["wind_step_+90_eq16"], metrics["wind_step_+90_eq17"]
    notes = [
        f"Gains kp = {gains.kp:.3f} 1/s, ki = {gains.ki:.4f} 1/s^2 (omega_n = {COURSE_OMEGA_N}, zeta = "
        f"{COURSE_ZETA}); roll bandwidth {bw_roll:.2f} rad/s, separation {linear['separation_ratio']}x.",
        f"Linear margins: GM {linear['gain_margin_db']} dB, PM {linear['phase_margin_deg']} deg.",
        f"90 deg step: rise {m90['rise_time_s']} s, overshoot {m90['overshoot_pct']}%, settles in "
        f"{m90['settling_time_s']} s, peak bank {m90['max_abs_roll_deg']} deg (phi_c saturates).",
        f"30 deg step: overshoot {m30['overshoot_pct']}%, settles in {m30['settling_time_s']} s. Eq. 15 is a "
        "plain PI on course; its zero (ki/kp) causes the overshoot and the slow tail. Kept as the paper writes it.",
        f"In 5 m/s wind, 90 deg step: eq. 16 overshoot {w16['overshoot_pct']}%, settles {w16['settling_time_s']} s; "
        f"eq. 17 overshoot {w17['overshoot_pct']}%, settles {w17['settling_time_s']} s.",
    ]
    res = {"id": "P3", "name": "Course loop", "status": status,
           "criteria": {"settle_band_pct": 5, "max_bank_deg": phi_lim, "separation_range": [5, 10]},
           "checks": checks, "gains": vars(gains), "linear": linear, "metrics": metrics,
           "notes": notes, "figures": ["p3_course_loop.png"]}

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, names, title in [
        (axes[0, 0], ["step_+90", "step_-90", "step_+150"], "Course steps (calm)"),
        (axes[0, 1], ["step_+30", "step_-30"], "Small course steps (calm)"),
        (axes[1, 0], ["wind_step_+90_eq16", "wind_step_+90_eq17"], "90 deg step, 5 m/s wind from N"),
    ]:
        for n in names:
            lg = logs[n]
            ax.plot(lg["t"][1:], np.degrees(np.unwrap(lg["chi"]) - lg["chi0"]), label=n)
        ax.set(xlabel="t [s]", ylabel="course change [deg]", title=title)
        ax.legend(fontsize=8)
    ax = axes[1, 1]
    lg = logs["step_+90"]
    ax.plot(lg["t"], np.degrees(lg["roll"]), label="roll")
    ax.plot(lg["t"][1:], np.degrees(lg["phi_c"]), "--", label="phi_c")
    ax.plot(lg["t"], np.degrees(lg["beta"]), label="sideslip", alpha=0.7)
    ax.axhline(np.degrees(PHI_MAX), color="k", lw=0.8, ls=":")
    ax.set(xlabel="t [s]", ylabel="deg", title="+90 deg step: bank and sideslip")
    ax.legend(fontsize=8)
    fig.tight_layout()
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "p3_course_loop.png", dpi=120)
    plt.close(fig)

    (RESULTS / "p3.json").write_text(json.dumps(to_jsonable(res), indent=2, default=str))
    print(f"[{status}] P3 Course loop  checks={checks}")
    print(f"    linear: {linear}")
    for k, v in metrics.items():
        print(f"    {k}: {v}")
    for n in notes:
        print(f"    note: {n}")
    return res


if __name__ == "__main__":
    main()
