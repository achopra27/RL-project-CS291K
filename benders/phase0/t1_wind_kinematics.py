"""T1 - Wind kinematics.

In a constant wind the air-relative dynamics do not depend on the wind (Galilean
invariance). So if two runs start with the same *air-relative* state and use a
controller that only sees air-relative quantities (attitude, rates, airspeed),
their positions must differ by exactly w * t. This checks PyFly's wind frames and
signs for wind from N, E, S, W and with a vertical component, during a manoeuvre
(so the NED -> body wind rotation is exercised at varying attitude).

Pass: |p_wind(t) - p_calm(t) - w t| < 0.5 m (0.5% of the 100 m+ drift) throughout,
and airspeed traces identical to < 0.01 m/s.
"""
import numpy as np
import matplotlib.pyplot as plt

from .common import (RESULTS_DIR, full_trim, make_sim, pid_action, preload_pid,
                    print_result, result, run, save_result, trim_state)
from pyfly.pid_controller import PIDController

DURATION = 30.0
# NED wind vectors (direction the air moves TOWARD). Paper "psi_w = 180 deg, from north" = (-5, 0, 0).
CASES = {
    "from N (toward S)": (-5.0, 0.0, 0.0),
    "from E (toward W)": (0.0, -5.0, 0.0),
    "from S (toward N)": (5.0, 0.0, 0.0),
    "from W (toward E)": (0.0, 5.0, 0.0),
    "oblique + downdraft": (3.0, -4.0, 1.0),
}
TOL_POS = 0.5
TOL_VA = 0.01


def fly(wind, trim):
    """Roll from 0 to 30 deg and back while holding trim pitch: air-relative commands only."""
    sim = make_sim(seed=0)
    sim.reset(trim_state(sim, trim, alt=200.0, wind=wind))
    pid = PIDController(sim.dt)
    preload_pid(pid, trim)

    def controller(s, k):
        t = k * s.dt
        phi_ref = np.radians(30) if 5 <= t < 20 else 0.0
        pid.set_reference(phi=phi_ref, theta=trim["pitch"], va=15.0)
        return pid_action(pid, s)

    return run(sim, controller, DURATION)


def main():
    trim = full_trim(make_sim())
    calm = fly((0.0, 0.0, 0.0), trim)
    p_calm = np.stack([calm["position_n"], calm["position_e"], calm["position_d"]], axis=1)

    metrics, worst_pos, worst_va = {}, 0.0, 0.0
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(calm["position_e"], calm["position_n"], "k", label="calm")
    for name, w in CASES.items():
        log = fly(w, trim)
        n = min(len(log["t"]), len(calm["t"]))
        p = np.stack([log["position_n"], log["position_e"], log["position_d"]], axis=1)[:n]
        expected = p_calm[:n] + np.outer(log["t"][:n], w)
        err = np.linalg.norm(p - expected, axis=1)
        va_err = np.abs(log["Va"][:n] - calm["Va"][:n]).max()
        drift = p[-1] - p_calm[n - 1]
        metrics[name] = {"wind_ned": w, "max_pos_err_m": round(float(err.max()), 4),
                         "max_Va_diff_mps": round(float(va_err), 5),
                         "drift_m": np.round(drift, 2).tolist(),
                         "expected_drift_m": np.round(np.array(w) * log["t"][n - 1], 2).tolist(),
                         "terminated": log["terminated"]}
        worst_pos, worst_va = max(worst_pos, err.max()), max(worst_va, va_err)
        axes[0].plot(log["position_e"], log["position_n"], label=name)
        axes[1].plot(log["t"][:n], err, label=name)
    axes[0].set(xlabel="East [m]", ylabel="North [m]", title="Ground tracks (same air-relative manoeuvre)")
    axes[0].axis("equal")
    axes[0].legend(fontsize=8)
    axes[1].axhline(TOL_POS, color="r", ls="--", label="tolerance")
    axes[1].set(xlabel="t [s]", ylabel="|p - p_calm - w t| [m]", title="Position error vs. pure wind drift")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig_path = RESULTS_DIR / "t1_wind_kinematics.png"
    RESULTS_DIR.mkdir(exist_ok=True)
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    ok = worst_pos < TOL_POS and worst_va < TOL_VA
    res = result(
        "T1", "Wind kinematics", "PASS" if ok else "FAIL",
        f"worst position error {worst_pos:.3f} m (tol {TOL_POS}), worst airspeed difference "
        f"{worst_va:.4f} m/s (tol {TOL_VA}) over {len(CASES)} wind cases",
        metrics=metrics,
        notes=["PyFly wind is the NED vector the air moves toward; paper's 'psi_w = 180 deg' "
               "(wind from north) is wind=[-5, 0, 0]."],
        figures=[fig_path.name])
    save_result(res)
    print_result(res)
    return res


if __name__ == "__main__":
    main()
