"""T3 - Coordinated turns.

Eq. 16-17 of the paper convert a course rate into a bank angle assuming a
coordinated turn: psi_dot = g tan(phi) / Va, with negligible sideslip. The X8 has
no rudder, so check this holds in PyFly at the paper's bank angles.

Flies sustained level turns (altitude held by the test harness) at 15, 30 and 45 deg
bank, no wind, Va = 15 m/s. Metrics over the last 15 s of each 40 s run.

Pass: turn-rate error < 5% of g tan(phi)/Va, mean |beta| < 2 deg, altitude held
(|error| < 2 m) without throttle saturation, at every bank angle.
"""
import numpy as np
import matplotlib.pyplot as plt

from .common import (AltitudeHoldHarness, G, RESULTS_DIR, VA_PAPER, full_trim, make_sim, print_result,
                    result, run, save_result, trim_state)

BANKS_DEG = [15, 30, 45]
DURATION, WINDOW = 40.0, 15.0
TOL_RATE, TOL_BETA_DEG, TOL_ALT = 0.05, 2.0, 2.0
K_I_PHI = 0.3  # harness-only roll integral: the bundled PID has k_i_phi = 0 and settles short of the reference


def main():
    trim = full_trim(make_sim())
    metrics, ok = {}, True
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for bank in BANKS_DEG:
        sim = make_sim(seed=0)
        sim.reset(trim_state(sim, trim, alt=100.0))
        ap = AltitudeHoldHarness(sim, trim, alt_ref=100.0)
        ap.pid.k_i_phi = K_I_PHI
        ap.roll_ref = np.radians(bank)
        log = run(sim, lambda s, k: ap.action(s), DURATION)
        i = log["t"] >= DURATION - WINDOW

        yaw_u = np.unwrap(log["yaw"])
        psi_dot = np.gradient(yaw_u, log["t"])[i]
        phi, va, beta = log["roll"][i], log["Va"][i], log["beta"][i]
        expected = G * np.tan(phi) / va
        rate_err = float(np.mean(psi_dot) / np.mean(expected) - 1)
        alt_err = 100.0 + log["position_d"][i]
        thr_sat = float(np.mean(log["throttle"][i] >= 0.999))
        m = {
            "roll_mean_deg": round(float(np.degrees(phi.mean())), 2),
            "Va_mean_mps": round(float(va.mean()), 3),
            "turn_rate_deg_s": round(float(np.degrees(psi_dot.mean())), 3),
            "turn_rate_expected_deg_s": round(float(np.degrees(expected.mean())), 3),
            "turn_rate_rel_err": round(rate_err, 4),
            "beta_mean_deg": round(float(np.degrees(beta.mean())), 3),
            "beta_max_abs_deg_steady": round(float(np.degrees(np.abs(beta).max())), 3),
            "beta_max_abs_deg_whole_run": round(float(np.degrees(np.abs(log["beta"]).max())), 3),
            "turn_radius_m": round(float(va.mean() / np.mean(psi_dot)), 1),
            "turn_radius_expected_m": round(float(va.mean() ** 2 / (G * np.tan(phi.mean()))), 1),
            "alt_err_max_m": round(float(np.abs(alt_err).max()), 3),
            "throttle_mean": round(float(log["throttle"][i].mean()), 3),
            "throttle_saturated_frac": thr_sat,
            "pitch_mean_deg": round(float(np.degrees(log["pitch"][i].mean())), 2),
            "terminated": log["terminated"],
        }
        passed = (abs(rate_err) < TOL_RATE and abs(np.degrees(beta.mean())) < TOL_BETA_DEG
                  and np.abs(alt_err).max() < TOL_ALT and thr_sat < 0.01 and log["terminated"] is None)
        m["pass"] = bool(passed)
        ok &= passed
        metrics[f"bank_{bank}deg"] = m

        label = f"{bank} deg"
        axes[0, 0].plot(log["position_e"], log["position_n"], label=label)
        axes[0, 1].plot(log["t"], np.degrees(log["beta"]), label=label)
        axes[1, 0].plot(log["t"], np.degrees(log["roll"]), label=label)
        axes[1, 1].plot(log["t"], -log["position_d"], label=label)
    axes[0, 0].set(xlabel="East [m]", ylabel="North [m]", title="Ground track")
    axes[0, 0].axis("equal")
    axes[0, 1].set(xlabel="t [s]", ylabel="beta [deg]", title="Sideslip")
    axes[1, 0].set(xlabel="t [s]", ylabel="roll [deg]", title="Bank angle")
    axes[1, 1].set(xlabel="t [s]", ylabel="altitude [m]", title="Altitude (harness hold)")
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.tight_layout()
    RESULTS_DIR.mkdir(exist_ok=True)
    fig_path = RESULTS_DIR / "t3_coordinated_turn.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    worst_rate = max(abs(m["turn_rate_rel_err"]) for m in metrics.values())
    worst_beta = max(abs(m["beta_mean_deg"]) for m in metrics.values())
    res = result(
        "T3", "Coordinated turns", "PASS" if ok else "FAIL",
        f"worst turn-rate error {worst_rate:.1%} (tol {TOL_RATE:.0%}), worst steady |beta| "
        f"{worst_beta:.2f} deg (tol {TOL_BETA_DEG}) at banks {BANKS_DEG} deg",
        metrics=metrics,
        notes=[f"Harness sets the bundled PID's roll integral gain to {K_I_PHI} so the bank reaches "
               "its reference (PyFly's default k_i_phi = 0 leaves a steady-state error; see T4)."],
        figures=[fig_path.name])
    save_result(res)
    print_result(res)
    return res


if __name__ == "__main__":
    main()
