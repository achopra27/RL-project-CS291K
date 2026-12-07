"""T2 - Trim and flight envelope at Va = 15 m/s, compared with the paper's Table I.

Computed from PyFly's own force model (PyFly._forces), then checked in simulation:
  * level trim (alpha, elevator, throttle) and an open-loop hold of that trim;
  * steepest steady climb at full throttle (gamma_max) vs. airspeed;
  * max lift coefficient / stall angle of PyFly's nonlinear lift curve;
  * available propulsive power vs. Table I's eta * P_max.

Status: PASS if the airframe parameters match Table I and the trim holds open-loop.
WARN if PyFly's envelope (gamma_max, CL_max) differs from the Table I planner model by
more than 10%: the planner must then use PyFly-measured limits, not Table I.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq

from .common import (RESULTS_DIR, TABLE_I, VA_PAPER, euler_to_quat, forces_body, full_trim,
                    longitudinal_trim, make_sim, print_result, result, run, save_result, trim_state)

ENV_TOL = 0.10  # relative difference that triggers WARN


def thrust(sim, Va, throttle):
    p = sim.params
    Vd = Va + throttle * (p["k_motor"] - Va)
    return 0.5 * sim.rho * p["S_prop"] * p["C_prop"] * Vd * (Vd - Va)


def gamma_max_pyfly(sim, Va):
    """Largest steady climb angle with throttle = 1 (wings level, no wind)."""
    def f(gamma):
        return longitudinal_trim(sim, Va, gamma)["throttle"] - 1.0
    if f(0.0) > 0:
        return np.nan  # cannot even hold level flight
    # Scan up to the first crossing: the quadratic thrust model also has spurious
    # negative-throttle solutions at steep angles, so a wide bracket is unreliable.
    lo = 0.0
    for hi in np.radians(np.arange(1.0, 61.0, 1.0)):
        if f(hi) >= 0:
            return brentq(f, lo, hi, xtol=1e-6)
        lo = hi
    return np.nan


def gamma_max_table1(Va, rho=1.225, g=9.81):
    """Table I planner model: power-limited climb, parabolic polar."""
    t = TABLE_I
    W, q = t["mass"] * g, 0.5 * rho * Va ** 2
    T = t["eta_prop"] * t["P_max"] / Va
    gamma = 0.0
    for _ in range(100):
        CL = W * np.cos(gamma) / (q * t["S"])
        D = q * t["S"] * (t["CD0"] + CL ** 2 / (np.pi * t["e"] * t["AR"]))
        gamma = np.arcsin(np.clip((T - D) / W, -1, 1))
    return gamma


def lift_curve(sim, alphas):
    """PyFly's static lift coefficient C_L(alpha) (q = 0, elevator = 0)."""
    p = sim.params
    a0, M = p["a_0"], p["M"]
    out = []
    for a in alphas:
        sig = (1 + np.exp(-M * (a - a0)) + np.exp(M * (a + a0))) / ((1 + np.exp(-M * (a - a0))) * (1 + np.exp(M * (a + a0))))
        out.append((1 - sig) * (p["C_L_0"] + p["C_L_alpha"] * a) + sig * 2 * np.sign(a) * np.sin(a) ** 2 * np.cos(a))
    return np.array(out)


def main():
    sim = make_sim()
    p = sim.params
    W = p["mass"] * sim.g
    notes, warn = [], False

    # --- airframe parameters vs Table I
    params = {"mass": (p["mass"], TABLE_I["mass"]), "S": (p["S_wing"], TABLE_I["S"]),
              "AR": (p["b"] ** 2 / p["S_wing"], TABLE_I["AR"]), "CD0 (C_D_p)": (p["C_D_p"], TABLE_I["CD0"]),
              "e (Oswald)": (p["e"], TABLE_I["e"])}
    param_rows = {k: {"pyfly": round(float(a), 4), "table_I": b, "rel_diff": round(float(a / b - 1), 4)}
                  for k, (a, b) in params.items()}
    params_ok = all(abs(v["rel_diff"]) < 0.02 for k, v in param_rows.items() if k != "e (Oswald)")
    if abs(param_rows["e (Oswald)"]["rel_diff"]) > 0.02:
        notes.append(f"Oswald efficiency differs: PyFly {p['e']:.4f} vs Table I {TABLE_I['e']} "
                     "(affects induced drag in the planner model only).")

    # --- level trim and open-loop hold
    trim = full_trim(sim, VA_PAPER)
    sim.reset(trim_state(sim, trim, alt=100.0))
    act = np.array([trim["elevator"], trim["aileron"], trim["throttle"]])
    log = run(sim, lambda s, k: act.copy(), 20.0)
    drift = {"dVa_mps": float(log["Va"][-1] - log["Va"][0]),
             "dh_m": float(-(log["position_d"][-1] - log["position_d"][0])),
             "droll_deg": float(np.degrees(log["roll"][-1] - log["roll"][0])),
             "dpitch_deg": float(np.degrees(log["pitch"][-1] - log["pitch"][0]))}
    trim_ok = abs(drift["dVa_mps"]) < 0.1 and abs(drift["dh_m"]) < 1.0 and abs(drift["droll_deg"]) < 1.0

    # --- power
    T_full = thrust(sim, VA_PAPER, 1.0)
    P_pyfly = T_full * VA_PAPER
    P_table = TABLE_I["eta_prop"] * TABLE_I["P_max"]

    # --- climb envelope vs airspeed
    Vas = np.arange(11.0, 25.01, 1.0)
    g_py = np.array([gamma_max_pyfly(sim, V) for V in Vas])
    g_t1 = np.array([gamma_max_table1(V) for V in Vas])
    gmax_py, gmax_t1 = gamma_max_pyfly(sim, VA_PAPER), gamma_max_table1(VA_PAPER)
    climb_trim = longitudinal_trim(sim, VA_PAPER, gmax_py)

    # --- lift curve / stall
    alphas = np.radians(np.linspace(-5, 30, 701))
    CL = lift_curve(sim, alphas)
    i_max = int(np.argmax(CL))
    CL_max, alpha_stall = CL[i_max], alphas[i_max]
    V_stall = np.sqrt(2 * W / (sim.rho * p["S_wing"] * CL_max))
    n_max_aero_15 = 0.5 * sim.rho * VA_PAPER ** 2 * p["S_wing"] * CL_max / W

    rel_g = gmax_py / gmax_t1 - 1
    rel_cl = CL_max / TABLE_I["CL_max"] - 1
    if abs(rel_g) > ENV_TOL:
        warn = True
        notes.append(f"gamma_max at 15 m/s: PyFly {np.degrees(gmax_py):.1f} deg vs Table I model "
                     f"{np.degrees(gmax_t1):.1f} deg ({rel_g:+.0%}). Plan climbs with the PyFly value.")
    if abs(rel_cl) > ENV_TOL:
        warn = True
        notes.append(f"CL_max: PyFly {CL_max:.3f} vs Table I {TABLE_I['CL_max']} ({rel_cl:+.0%}).")
    notes.append(f"Full-throttle propulsive power at 15 m/s: PyFly {P_pyfly:.0f} W vs Table I "
                 f"eta*P_max = {P_table:.0f} W.")

    # --- figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(Vas, np.degrees(g_py), "o-", label="PyFly (throttle = 1)")
    axes[0].plot(Vas, np.degrees(g_t1), "s--", label="Table I model (eta*Pmax = 240 W)")
    axes[0].axvline(VA_PAPER, color="gray", ls=":")
    axes[0].set(xlabel="Va [m/s]", ylabel="gamma_max [deg]", title="Steepest steady climb")
    axes[0].legend()
    Ts = [thrust(sim, V, 1.0) * V for V in Vas]
    axes[1].plot(Vas, Ts, "o-", label="PyFly T*Va, throttle = 1")
    axes[1].axhline(P_table, color="r", ls="--", label="Table I eta*P_max")
    axes[1].set(xlabel="Va [m/s]", ylabel="power [W]", title="Available propulsive power")
    axes[1].legend()
    axes[2].plot(np.degrees(alphas), CL, label="PyFly C_L(alpha)")
    axes[2].axhline(TABLE_I["CL_max"], color="r", ls="--", label="Table I CL_max")
    axes[2].plot(np.degrees(alpha_stall), CL_max, "kx")
    axes[2].set(xlabel="alpha [deg]", ylabel="C_L", title="Lift curve")
    axes[2].legend()
    fig.tight_layout()
    RESULTS_DIR.mkdir(exist_ok=True)
    fig_path = RESULTS_DIR / "t2_trim_envelope.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    status = "FAIL" if not (params_ok and trim_ok) else ("WARN" if warn else "PASS")
    res = result(
        "T2", "Trim and flight envelope", status,
        f"level trim at 15 m/s: alpha {np.degrees(trim['alpha']):.2f} deg, throttle {trim['throttle']:.3f}; "
        f"gamma_max {np.degrees(gmax_py):.1f} deg (Table I model {np.degrees(gmax_t1):.1f}); "
        f"CL_max {CL_max:.3f} (Table I {TABLE_I['CL_max']})",
        metrics={
            "airframe_vs_table_I": param_rows,
            "level_trim_15mps": {"alpha_deg": round(float(np.degrees(trim["alpha"])), 3),
                                 "beta_deg": round(float(np.degrees(trim["beta"])), 4),
                                 "roll_deg": round(float(np.degrees(trim["roll"])), 4),
                                 "elevator_deg": round(float(np.degrees(trim["elevator"])), 3),
                                 "aileron_deg": round(float(np.degrees(trim["aileron"])), 4),
                                 "throttle": round(float(trim["throttle"]), 4),
                                 "solver_residual": trim["residual"]},
            "open_loop_trim_hold_20s": {k: round(v, 4) for k, v in drift.items()},
            "gamma_max_15mps_deg": {"pyfly": round(float(np.degrees(gmax_py)), 2),
                                    "table_I_model": round(float(np.degrees(gmax_t1)), 2),
                                    "climb_trim_alpha_deg": round(float(np.degrees(climb_trim["alpha"])), 2),
                                    "climb_trim_elevator_deg": round(float(np.degrees(climb_trim["elevator"])), 2)},
            "power_15mps_W": {"pyfly_full_throttle": round(float(P_pyfly), 1), "table_I_eta_Pmax": P_table},
            "lift": {"CL_max_pyfly": round(float(CL_max), 4), "CL_max_table_I": TABLE_I["CL_max"],
                     "alpha_stall_deg": round(float(np.degrees(alpha_stall)), 2),
                     "V_stall_mps": round(float(V_stall), 2),
                     "n_max_aero_at_15mps": round(float(n_max_aero_15), 2),
                     "n_at_45deg_bank": round(1 / np.cos(np.radians(45)), 3)},
            "gamma_max_vs_Va_deg": {f"{V:.0f}": [round(float(np.degrees(a)), 2), round(float(np.degrees(b)), 2)]
                                    for V, a, b in zip(Vas, g_py, g_t1)},
        },
        notes=notes, figures=[fig_path.name])
    save_result(res)
    print_result(res)
    return res


if __name__ == "__main__":
    main()
