"""T5 - Can the paper's sensor/estimator inputs be derived from PyFly state?

The paper's guidance and wind estimator need (Fig. 3): NED ground velocity v_g,
course chi, attitude R_bn, airspeed V_a, and the specific force f_z from the
accelerometer. Flies a weaving manoeuvre in a 5.8 m/s wind and checks each signal
against an independent finite-difference reference:

  * v_g (NED) = R_nb(euler) * body velocity  vs. central difference of position
  * R_nb from Euler angles vs. from PyFly's quaternion
  * chi = atan2(v_g,E, v_g,N); crab angle chi - psi must be nonzero in crosswind
  * V_a = |v_b - R_bn w|  vs. PyFly's Va state
  * specific force via PyFly._forces minus gravity  vs.  dv/dt + omega x v - g_b

Pass: every derived signal matches its reference to within the tolerances below.
"""
import matplotlib.pyplot as plt
import numpy as np
from .common import (
    RESULTS_DIR,
    AltitudeHoldHarness,
    R_nb,
    forces_body,
    full_trim,
    gravity_body,
    make_sim,
    print_result,
    quat_to_R_nb,
    result,
    run,
    save_result,
    trim_state,
)

WIND = (-5.0, 3.0, 0.0)  # from roughly north-north-west, 5.8 m/s
DURATION = 30.0
TOL_VG, TOL_R, TOL_VA, TOL_FZ = 0.02, 1e-9, 1e-9, 0.05  # m/s, -, m/s, m/s^2 (RMS)


def main():
    trim = full_trim(make_sim())
    sim = make_sim(seed=0)
    sim.reset(trim_state(sim, trim, alt=150.0, wind=WIND))
    ap = AltitudeHoldHarness(sim, trim, alt_ref=150.0)

    def controller(s, k):
        ap.roll_ref = np.radians(30) * np.sin(2 * np.pi * k * s.dt / 20.0)
        return ap.action(s)

    log = run(sim, controller, DURATION)
    dt, n = sim.dt, len(log["t"])
    m = sim.params["mass"]

    # ground velocity
    vg = np.array([R_nb(r, p, y) @ np.array([u, v, w]) for r, p, y, u, v, w in zip(
        log["roll"], log["pitch"], log["yaw"], log["velocity_u"], log["velocity_v"], log["velocity_w"])])
    pos = np.stack([log["position_n"], log["position_e"], log["position_d"]], axis=1)
    vg_fd = (pos[2:] - pos[:-2]) / (2 * dt)
    vg_err = np.sqrt(np.mean(np.sum((vg[1:-1] - vg_fd) ** 2, axis=1)))

    # attitude
    R_err = max(np.abs(R_nb(r, p, y) - quat_to_R_nb(q)).max()
                for r, p, y, q in zip(log["roll"], log["pitch"], log["yaw"], log["quat"]))

    # course and crab
    chi = np.arctan2(vg[:, 1], vg[:, 0])
    crab = np.angle(np.exp(1j * (chi - log["yaw"])))

    # airspeed
    v_b = np.stack([log["velocity_u"], log["velocity_v"], log["velocity_w"]], axis=1)
    va = np.array([np.linalg.norm(vb - R_nb(r, p, y).T @ np.array(WIND))
                   for vb, r, p, y in zip(v_b, log["roll"], log["pitch"], log["yaw"])])
    va_err = np.abs(va - log["Va"]).max()

    # specific force: model (private PyFly._forces) vs finite-difference kinematics
    omega = np.stack([log["omega_p"], log["omega_q"], log["omega_r"]], axis=1)
    f_model = np.array([(forces_body(sim, q, w_, vb, de, da, th)[0] - gravity_body(sim, q)) / m
                        for q, w_, vb, de, da, th in zip(log["quat"], omega, v_b, log["elevator"],
                                                         log["aileron"], log["throttle"])])
    vdot = (v_b[2:] - v_b[:-2]) / (2 * dt)
    g_b = np.array([gravity_body(sim, q) / m for q in log["quat"]])
    f_kin = vdot + np.cross(omega[1:-1], v_b[1:-1]) - g_b[1:-1]
    fz_err = np.sqrt(np.mean((f_model[1:-1, 2] - f_kin[:, 2]) ** 2))
    f_err = np.sqrt(np.mean(np.sum((f_model[1:-1] - f_kin) ** 2, axis=1)))

    has_fz_state = any("accel" in k or "specific" in k or k in ("f_x", "f_y", "f_z") for k in sim.state)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    t = log["t"]
    axes[0, 0].plot(t, np.linalg.norm(vg, axis=1), label="|v_g| derived")
    axes[0, 0].plot(t[1:-1], np.linalg.norm(vg_fd, axis=1), "--", label="|v_g| finite diff")
    axes[0, 0].plot(t, log["Va"], label="Va (PyFly)")
    axes[0, 0].set(xlabel="t [s]", ylabel="m/s", title="Ground speed vs airspeed")
    axes[0, 1].plot(t, np.degrees(chi), label="course chi")
    axes[0, 1].plot(t, np.degrees(log["yaw"]), label="heading psi")
    axes[0, 1].plot(t, np.degrees(crab), label="crab chi - psi")
    axes[0, 1].set(xlabel="t [s]", ylabel="deg", title="Course, heading, crab")
    axes[1, 0].plot(t, f_model[:, 2], label="f_z model (_forces - g)")
    axes[1, 0].plot(t[1:-1], f_kin[:, 2], "--", label="f_z kinematic (FD)")
    axes[1, 0].set(xlabel="t [s]", ylabel="m/s^2", title="Specific force, body z")
    axes[1, 1].plot(log["position_e"], log["position_n"])
    axes[1, 1].set(xlabel="East [m]", ylabel="North [m]", title=f"Ground track, wind {WIND}")
    for ax in axes.flat[:3]:
        ax.legend(fontsize=8)
    fig.tight_layout()
    RESULTS_DIR.mkdir(exist_ok=True)
    fig_path = RESULTS_DIR / "t5_signals.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    checks = {"v_g NED": vg_err < TOL_VG, "R_bn": R_err < TOL_R, "Va": va_err < TOL_VA,
              "f_z": fz_err < TOL_FZ, "crab nonzero in crosswind": np.abs(crab).max() > np.radians(5)}
    ok = all(checks.values())
    res = result(
        "T5", "Available signals", "PASS" if ok else "FAIL",
        f"v_g RMS err {vg_err:.4f} m/s, R_bn max err {R_err:.1e}, Va max err {va_err:.1e} m/s, "
        f"f_z RMS err {fz_err:.4f} m/s^2; f_z only reachable through private PyFly._forces",
        metrics={
            "checks": checks,
            "vg_rms_err_mps": float(vg_err), "R_bn_max_err": float(R_err), "Va_max_err_mps": float(va_err),
            "fz_rms_err_mps2": float(fz_err), "f_rms_err_mps2": float(f_err),
            "fz_mean_mps2": round(float(f_model[:, 2].mean()), 3),
            "crab_max_abs_deg": round(float(np.degrees(np.abs(crab).max())), 2),
            "pyfly_exposes_specific_force_state": has_fz_state,
            "terminated": log["terminated"],
        },
        notes=[
            "v_g, chi, R_bn and V_a are derivable from public PyFly state.",
            "f_z (accelerometer) is NOT a PyFly state; it was obtained by calling the private "
            "PyFly._forces and subtracting gravity. Phase 1 needs a wrapper hook that records "
            "(f_aero + f_prop) / m after each step.",
            "Body velocity_u/v/w in PyFly is ground velocity in body axes, not airspeed.",
        ],
        figures=[fig_path.name])
    save_result(res)
    print_result(res)
    return res


if __name__ == "__main__":
    main()
