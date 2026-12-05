"""P4 - Altitude and airspeed: longitudinal state machine (PLAN.md, "Phase 1 scope and acceptance").

Pass:
  - +30 m step: no stall (alpha stays below the T2 stall angle, 12.7 deg), pitch within
    the command limits (+1 deg tolerance for the pitch loop's overshoot), throttle in [0, 1];
  - level hold, straight and calm, over the last 10 s of each step run: altitude within
    +-1 m and airspeed within +-0.5 m/s of the commands.

Also reported: -30 m and +5 m steps, altitude hold in sustained 30 and 45 deg banks, and
level hold in Dryden turbulence (W20 = 8 m/s).

Usage: .venv/bin/python bendersetal/phase1/p4_altitude_loop.py
Writes results/p4.json and results/p4_altitude_loop.png next to this file.
"""
import json

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from harness import ALT, HERE, VA, altitude_step_metrics, fly_longitudinal  # also sets sys.path
from common import to_jsonable
from autopilot import LongitudinalConfig, design_airspeed_pitch_gains, design_altitude_gains

RESULTS = HERE / "results"
ALT_OMEGA_N, ALT_ZETA = 0.3, 1.0
VA_PITCH_OMEGA_N, VA_PITCH_ZETA = 0.6, 1.0
CONFIG = LongitudinalConfig()  # hold zone 10 m, theta_c in [-20, 25] deg, throttle 1 / 0
ALPHA_STALL_DEG = 12.7  # phase-0 T2
PITCH_TOL_DEG = 1.0
HOLD_ALT_M, HOLD_VA_MPS = 1.0, 0.5
T_STEP = 2.0


def main():
    alt_gains = design_altitude_gains(VA, ALT_OMEGA_N, ALT_ZETA)
    va_gains = design_airspeed_pitch_gains(VA_PITCH_OMEGA_N, VA_PITCH_ZETA)

    runs = {
        "step_+30": dict(h=[(T_STEP, 30.0)], dh=30.0, duration=50.0),
        "step_-30": dict(h=[(T_STEP, -30.0)], dh=-30.0, duration=70.0),
        "step_+5": dict(h=[(T_STEP, 5.0)], dh=5.0, duration=40.0),
        "bank_30": dict(phi=[(T_STEP, 30.0)], dh=0.0, duration=40.0),
        "bank_45": dict(phi=[(T_STEP, 45.0)], dh=0.0, duration=40.0),
        "turbulence_W20_8": dict(dh=0.0, duration=60.0,
                                 cfg=dict(turbulence=True, turbulence_W20=8.0, turbulence_altitude=ALT)),
    }
    logs, metrics = {}, {}
    for name, r in runs.items():
        logs[name] = fly_longitudinal(alt_gains, va_gains, r.get("h", ()), r.get("phi", ()),
                                      duration=r["duration"], config=CONFIG, **r.get("cfg", {}))
        metrics[name] = altitude_step_metrics(logs[name], T_STEP, r["dh"])
        if r["dh"] == 0.0:  # holds: whole-run errors, not just the last 10 s
            lg = logs[name]
            after = lg["t"] >= T_STEP
            e_h = (-lg["position_d"] - ALT)[after]
            e_v = (lg["Va"] - VA)[after]
            metrics[name].update({
                "max_abs_altitude_error_m": round(float(np.abs(e_h).max()), 2),
                "rms_altitude_error_m": round(float(np.sqrt(np.mean(e_h ** 2))), 2),
                "max_abs_airspeed_error_mps": round(float(np.abs(e_v).max()), 2),
                "rms_airspeed_error_mps": round(float(np.sqrt(np.mean(e_v ** 2))), 2),
            })

    m = metrics["step_+30"]
    pitch_lo = np.degrees(CONFIG.theta_min) - PITCH_TOL_DEG
    pitch_hi = np.degrees(CONFIG.theta_max) + PITCH_TOL_DEG
    checks = {
        "step_+30_no_stall": m["max_alpha_deg"] < ALPHA_STALL_DEG,
        "step_+30_pitch_in_limits": pitch_lo <= m["pitch_range_deg"][0] and m["pitch_range_deg"][1] <= pitch_hi,
        "step_+30_throttle_in_limits": 0.0 <= m["throttle_range"][0] and m["throttle_range"][1] <= 1.0,
    }
    for name in ("step_+30", "step_-30", "step_+5"):
        mm = metrics[name]
        checks[f"{name}_level_hold"] = (mm["hold_altitude_error_m"] <= HOLD_ALT_M
                                        and mm["hold_airspeed_error_mps"] <= HOLD_VA_MPS
                                        and mm["terminated"] is None)
    status = "PASS" if all(checks.values()) else "FAIL"

    mm30, mm5, b45, tb = metrics["step_-30"], metrics["step_+5"], metrics["bank_45"], metrics["turbulence_W20_8"]
    notes = [
        f"Altitude gains kp = {alt_gains.kp:.4f} rad/m, ki = {alt_gains.ki:.4f} (omega_n = {ALT_OMEGA_N}); "
        f"airspeed-with-pitch kp = {va_gains.kp:.4f} rad/(m/s), ki = {va_gains.ki:.4f} (omega_n = "
        f"{VA_PITCH_OMEGA_N}). Hold zone {CONFIG.hold_zone} m, theta_c in "
        f"[{np.degrees(CONFIG.theta_min):.0f}, {np.degrees(CONFIG.theta_max):.0f}] deg.",
        f"+30 m: settles in {m['settling_time_s']} s, airspeed peaks {m['airspeed_range_mps'][1]} m/s at full "
        f"throttle, max alpha {m['max_alpha_deg']} deg (stall {ALPHA_STALL_DEG}).",
        f"-30 m: settles in {mm30['settling_time_s']} s: an idle-throttle glide holding 15 m/s is shallow.",
        f"+5 m (inside the hold zone): overshoot {mm5['overshoot_pct']}%, max alpha {mm5['max_alpha_deg']} deg; "
        "the altitude PI's zero causes the overshoot, as in the course loop.",
        f"Bank roll-in costs altitude: peak dip {metrics['bank_30']['max_abs_altitude_error_m']} m at 30 deg and "
        f"{b45['max_abs_altitude_error_m']} m at 45 deg, recovered in ~10 s; held to "
        f"{b45['hold_altitude_error_m']} m in the steady 45 deg turn, max alpha {b45['max_alpha_deg']} deg.",
        f"Turbulence W20 = 8 m/s over the whole run: altitude RMS {tb['rms_altitude_error_m']} m (peak "
        f"{tb['max_abs_altitude_error_m']} m), airspeed RMS {tb['rms_airspeed_error_mps']} m/s (peak "
        f"{tb['max_abs_airspeed_error_mps']} m/s).",
    ]
    res = {"id": "P4", "name": "Altitude and airspeed (longitudinal state machine)", "status": status,
           "criteria": {"alpha_stall_deg": ALPHA_STALL_DEG, "pitch_limits_deg": [pitch_lo, pitch_hi],
                        "hold_altitude_m": HOLD_ALT_M, "hold_airspeed_mps": HOLD_VA_MPS},
           "checks": checks, "gains": {"altitude": vars(alt_gains), "airspeed_pitch": vars(va_gains)},
           "config": {k: float(v) for k, v in vars(CONFIG).items()},
           "metrics": metrics, "notes": notes, "figures": ["p4_altitude_loop.png"]}

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax = axes[0, 0]
    for name in ("step_+30", "step_-30", "step_+5"):
        ax.plot(logs[name]["t"], -logs[name]["position_d"] - ALT, label=name)
    ax.set(xlabel="t [s]", ylabel="altitude change [m]", title="Altitude steps")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    lg = logs["step_+30"]
    ax.plot(lg["t"], lg["Va"], label="Va [m/s]")
    ax.plot(lg["t"][1:], 10 * lg["throttle"], label="10 x throttle")
    ax.plot(lg["t"], np.degrees(lg["pitch"]), label="pitch [deg]")
    ax.plot(lg["t"], np.degrees(lg["alpha"]), label="alpha [deg]")
    modes = lg["mode"]
    for i in np.where(modes[1:] != modes[:-1])[0]:
        ax.axvline(lg["t"][i + 1], color="k", lw=0.6, ls=":")
    ax.set(xlabel="t [s]", title="+30 m step (dotted: mode switches)")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    for name in ("bank_30", "bank_45"):
        ax.plot(logs[name]["t"], -logs[name]["position_d"] - ALT, label=name)
    ax.set(xlabel="t [s]", ylabel="altitude error [m]", title="Altitude hold in sustained banks")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    lg = logs["turbulence_W20_8"]
    ax.plot(lg["t"], -lg["position_d"] - ALT, label="altitude error [m]")
    ax.plot(lg["t"], lg["Va"] - VA, label="airspeed error [m/s]")
    ax.set(xlabel="t [s]", title="Level hold, turbulence W20 = 8 m/s")
    ax.legend(fontsize=8)
    fig.tight_layout()
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "p4_altitude_loop.png", dpi=120)
    plt.close(fig)

    (RESULTS / "p4.json").write_text(json.dumps(to_jsonable(res), indent=2, default=str))
    print(f"[{status}] P4 Altitude/airspeed  checks={checks}")
    for k, v in metrics.items():
        print(f"    {k}: {v}")
    for n in notes:
        print(f"    note: {n}")
    return res


if __name__ == "__main__":
    main()
