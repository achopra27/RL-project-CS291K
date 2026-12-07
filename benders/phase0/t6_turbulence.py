"""T6 - Dryden turbulence.

(a) PyFly as shipped: generate the linear turbulence the aircraft would see
    (through PyFly.wind, exactly as the simulator queries it) for each intensity,
    and compare its standard deviations and time scales with MIL-F-8785C.
(b) The same DrydenGustModel class constructed with the intended arguments
    (dt = 0.01 s, b = 2.1 m, h = 100 m, Va = 15 m/s), standalone, unmodified.
    This shows whether fixing the call in PyFly's Wind is enough.
(c) Whether the logged wind_n/e/d states include turbulence.

Expected values (MIL-F-8785C low altitude, as implemented in dryden.py):
  sigma_w = 0.1 W20,  sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h_ft)^0.4
  L_u = L_v = h_ft / (0.177 + 0.000823 h_ft)^1.2,  L_w = h_ft;  tau_u = L_u / Va.

Pass (a): sigma within +-30% of expected. (b) is reported to validate the phase-1 fix.
"""
import inspect

import numpy as np
import matplotlib.pyplot as plt

from .common import RESULTS_DIR, VA_PAPER, initial_state, make_sim, print_result, result, save_result
from pyfly.dryden import DrydenGustModel

KTS = 0.5144
W20 = {"light": 15 * KTS, "moderate": 30 * KTS, "severe": 45 * KTS}
H, B, DT = 100.0, 2.1, 0.01
N_ASIS = 60_000          # 600 s through PyFly's Wind
N_FIXED = 120_000        # 1200 s per seed for the standalone model
SEEDS_FIXED = [0, 1, 2]
TOL_ASIS = 0.30


def expected_sigma(w20, h=H):
    h_ft = h * 3.281
    s_w = 0.1 * w20
    s_u = s_w / (0.177 + 0.000823 * h_ft) ** 0.4
    return np.array([s_u, s_u, s_w])


def expected_tau_u(h=H, va=VA_PAPER):
    h_ft = h * 3.281
    L_u_ft = h_ft / (0.177 + 0.000823 * h_ft) ** 1.2
    return L_u_ft / 3.281 / va


def decorrelation_time(x, dt):
    """Lag where the autocorrelation first drops below 1/e."""
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    ac /= ac[0]
    below = np.where(ac < np.exp(-1))[0]
    return float(below[0] * dt) if len(below) else np.nan


def as_is(intensity):
    sim = make_sim(seed=0, turbulence=True, turbulence_intensity=intensity)
    sim.reset(initial_state(alt=H))
    lin = np.array([sim.wind.get_turbulence_linear(k) for k in range(N_ASIS)]).T
    return sim, lin


def fixed(intensity):
    out = []
    for seed in SEEDS_FIXED:
        d = DrydenGustModel(dt=DT, b=B, h=H, V_a=VA_PAPER, intensity=intensity)
        d.seed(seed)
        d.reset()
        d.simulate(N_FIXED)
        out.append(d.vel_lin)
    return np.concatenate(out, axis=1)


def main():
    metrics, notes, ok_asis = {}, [], True

    # evidence of the argument mismatch
    sig = list(inspect.signature(DrydenGustModel.__init__).parameters)[1:]
    sim_probe, _ = as_is("light")
    dryden_dt = sim_probe.wind.dryden.dt
    metrics["call_signature"] = {
        "DrydenGustModel.__init__": sig,
        "pyfly_Wind_call": "DrydenGustModel(sim_length, dt, b, intensity=...)",
        "dryden.dt_used": dryden_dt,
        "implied_b_m": DT, "implied_h_m": B,
        "Va_used_mps": 25.0, "paper_Va_mps": VA_PAPER,
    }
    if dryden_dt != DT:
        notes.append(f"PyFly passes (sim_length, dt, b) into (dt, b, h): the Dryden model runs with "
                     f"dt = {dryden_dt}, wingspan = {DT} m and altitude = {B} m.")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    t_plot = np.arange(6000) * DT
    tau_exp = expected_tau_u()
    for intensity in ["light", "moderate", "severe"]:
        exp = expected_sigma(W20[intensity])
        _, lin_a = as_is(intensity)
        lin_f = fixed(intensity)
        s_a, s_f = lin_a.std(axis=1), lin_f.std(axis=1)
        ratio_a, ratio_f = s_a / exp, s_f / exp
        tau_a = decorrelation_time(lin_a[0], DT)
        tau_f = np.mean([decorrelation_time(lin_f[0, i * N_FIXED:(i + 1) * N_FIXED], DT)
                         for i in range(len(SEEDS_FIXED))])
        passed = bool(np.all(np.abs(ratio_a - 1) < TOL_ASIS))
        ok_asis &= passed
        metrics[intensity] = {
            "W20_mps": round(W20[intensity], 2),
            "sigma_expected_uvw": np.round(exp, 3).tolist(),
            "sigma_pyfly_as_is_uvw": np.round(s_a, 3).tolist(),
            "ratio_as_is": np.round(ratio_a, 3).tolist(),
            "sigma_fixed_args_uvw": np.round(s_f, 3).tolist(),
            "ratio_fixed_args": np.round(ratio_f, 3).tolist(),
            "tau_u_expected_s": round(tau_exp, 2),
            "tau_u_as_is_s": round(tau_a, 3),
            "tau_u_fixed_args_s": round(float(tau_f), 2),
            "as_is_pass": passed,
        }
        axes[0].plot(t_plot, lin_a[0, :6000], label=f"{intensity} as-is")
        axes[1].plot(t_plot, lin_f[0, :6000], label=f"{intensity} fixed args")
    for ax, title in zip(axes, ["PyFly as shipped: u_gust", "DrydenGustModel with intended args: u_gust"]):
        ax.set(xlabel="t [s]", ylabel="u gust [m/s]", title=title)
        ax.legend(fontsize=8)
    fig.tight_layout()
    RESULTS_DIR.mkdir(exist_ok=True)
    fig_path = RESULTS_DIR / "t6_turbulence.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    # (c) logged wind states
    sim = make_sim(seed=0, turbulence=True, turbulence_intensity="severe")
    sim.reset(initial_state(alt=H, wind=(5.0, 0.0, 0.0)))
    act = np.array([0.0, 0.0, 0.3])
    for _ in range(300):
        sim.step(act.copy())
    wind_hist = np.array([sim.state[k].history for k in ("wind_n", "wind_e", "wind_d")])
    turb = np.array([sim.wind.get_turbulence_linear(k) for k in range(300)]).T
    logged_includes_turb = bool(np.ptp(wind_hist, axis=1).max() > 1e-9)
    metrics["logged_wind_states"] = {"ptp_of_logged_wind_nde": np.ptp(wind_hist, axis=1).round(6).tolist(),
                                     "ptp_of_turbulence_uvw": np.ptp(turb, axis=1).round(4).tolist(),
                                     "includes_turbulence": logged_includes_turb}
    if logged_includes_turb:
        notes.append("Logged wind_n/e/d = steady wind (NED) + turbulence (body axes) added component-wise, "
                     "so the logged 'wind' mixes frames whenever the aircraft is not heading north wings-level. "
                     "For Fig. 8 / Fig. 14 log the NED total wind = steady + R_nb * turbulence instead.")
    else:
        notes.append("Logged wind_n/e/d stay at the steady wind; turbulence (body frame) is applied in the "
                     "dynamics but never logged. Log it separately for Fig. 8 / Fig. 14.")

    f = metrics["light"]
    notes.append(f"With the intended arguments, light turbulence gives sigma_u = "
                 f"{f['sigma_fixed_args_uvw'][0]} m/s (expected {f['sigma_expected_uvw'][0]}), "
                 f"tau_u = {f['tau_u_fixed_args_s']} s (expected {f['tau_u_expected_s']} s).")
    notes.append(f"Paper's turbulence uses a ground wind of 8 m/s; PyFly's 'light' preset is W20 = "
                 f"{W20['light']:.2f} m/s. Phase 1 should make W20 a parameter.")

    res = result(
        "T6", "Turbulence", "PASS" if ok_asis else "FAIL",
        "as shipped, sigma ratios to MIL-F-8785C: " + ", ".join(
            f"{k} {metrics[k]['ratio_as_is']}" for k in ["light", "moderate", "severe"])
        + "; with intended args: " + ", ".join(
            f"{k} {metrics[k]['ratio_fixed_args']}" for k in ["light", "moderate", "severe"]),
        metrics=metrics, notes=notes, figures=[fig_path.name])
    save_result(res)
    print_result(res)
    return res


if __name__ == "__main__":
    main()
