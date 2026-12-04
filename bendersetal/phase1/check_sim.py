"""Verify bendersetal/sim (PaperPyFly): the "Phase 1 sim wrapper" changes in PLAN.md.

C1  Turbulence strength and time scale vs MIL-F-8785C, through the simulator's wind
    path, for the presets and the paper's W20 = 8 m/s.          tol: sigma +-10%, tau +-25%
C2  Turbulence continuous across generation chunks: the chunked sequence the
    simulator uses equals a single-call sequence from the same noise.    tol: 1e-9
C3  Without turbulence, PaperPyFly flies exactly like stock PyFly.         tol: 0 (bit-identical)
C4  Specific force matches dv/dt + omega x v - g_b (finite differences).  tol: 0.05 m/s^2 RMS (calm)
C5  Logged wind_n/e/d = steady + R_nb * turbulence (NED) while turning.    tol: 1e-9
C6  A dive stops with termination "ground" at ground level.              tol: within 0.5 m

Usage: .venv/bin/python bendersetal/phase1/check_sim.py
Writes results/check_sim.json and results/check_sim.png next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))             # bendersetal/  -> sim
sys.path.insert(0, str(HERE.parent / "phase0"))  # phase0/common.py helpers (trim, initial states)

from common import AltitudeHoldHarness, R_nb, full_trim, pid_action, preload_pid, to_jsonable, trim_state  # noqa: E402
from pyfly.pid_controller import PIDController  # noqa: E402
from pyfly.pyfly import PyFly  # noqa: E402
from sim import PaperDryden, PaperPyFly  # noqa: E402

RESULTS = HERE / "results"
H, VA, DT = 100.0, 15.0, 0.01


def expected(W20, h=H, va=VA):
    h_ft = h * 3.281
    s_w = 0.1 * W20
    s_u = s_w / (0.177 + 0.000823 * h_ft) ** 0.4
    tau_u = h_ft / (0.177 + 0.000823 * h_ft) ** 1.2 / 3.281 / va
    return np.array([s_u, s_u, s_w]), tau_u


def decorrelation_time(x, dt=DT):
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * len(x))
    ac = np.fft.irfft(f * np.conj(f))[:len(x)]
    ac /= ac[0]
    return float(np.argmax(ac < np.exp(-1)) * dt)


def c1_turbulence_strength():
    out, ok = {}, True
    cases = {"light": dict(turbulence_intensity="light"), "moderate": dict(turbulence_intensity="moderate"),
             "severe": dict(turbulence_intensity="severe"), "paper W20=8": dict(turbulence_W20=8.0)}
    for name, kw in cases.items():
        sig, taus = [], []
        for seed in range(3):
            sim = PaperPyFly(config_kw={"turbulence": True, **kw})
            sim.seed(seed)
            sim.reset(trim_state(sim, TRIM, alt=H))
            lin = np.array([sim.wind.get_turbulence_linear(k) for k in range(60_000)]).T
            sig.append(lin)
            taus.append(decorrelation_time(lin[0]))
        lin = np.concatenate(sig, axis=1)
        exp_s, exp_tau = expected(sim.wind.dryden.W20)
        ratio = lin.std(axis=1) / exp_s
        tau = float(np.mean(taus))
        passed = bool(np.all(np.abs(ratio - 1) < 0.10) and abs(tau / exp_tau - 1) < 0.25)
        ok &= passed
        out[name] = {"W20": round(sim.wind.dryden.W20, 3), "sigma_uvw": lin.std(axis=1).round(3),
                     "expected_uvw": exp_s.round(3), "ratio": ratio.round(3), "tau_u_s": round(tau, 2),
                     "expected_tau_u_s": round(exp_tau, 2), "pass": passed}
    return ok, out


def c2_continuity():
    noise = np.random.RandomState(1).standard_normal((4, 6000))
    sim = PaperPyFly(config_kw={"turbulence": True, "turbulence_intensity": "severe"})  # chunks of 300 steps
    sim.seed(0)
    sim.reset(trim_state(sim, TRIM, alt=H), turbulence_noise=noise.copy())
    lin = np.array([sim.wind.get_turbulence_linear(k) for k in range(6000)]).T
    ang = np.array([sim.wind.get_turbulence_angular(k) for k in range(6000)]).T
    ref = PaperDryden(dt=DT, b=sim.params["b"], h=H, V_a=VA, intensity="severe")
    ref.reset(noise.copy())
    ref.simulate(6000)
    err = max(np.abs(lin - ref.vel_lin).max(), np.abs(ang - ref.vel_ang).max())
    jumps = np.abs(np.diff(lin[0]))
    return bool(err < 1e-9), {"chunk_length": sim.wind.turbulence_sim_length, "max_diff_vs_single_call": float(err),
                              "max_step_change_u_mps": round(float(jumps.max()), 4),
                              "step_change_at_chunk_boundaries_u_mps": round(float(jumps[299::300].max()), 4)}


def manoeuvre(sim_cls, wind=(-5.0, 3.0, 0.0), duration=10.0, **cfg):
    sim = sim_cls(config_kw={"turbulence": False, **cfg})
    sim.seed(0)
    sim.reset(trim_state(sim, TRIM, alt=H, wind=wind))
    pid = PIDController(sim.dt)
    preload_pid(pid, TRIM)
    rows = []
    for k in range(int(duration / sim.dt)):
        pid.set_reference(phi=np.radians(30) * np.sin(2 * np.pi * k * sim.dt / 8), theta=TRIM["pitch"], va=VA)
        ok, _ = sim.step(pid_action(pid, sim))
        rows.append([sim.state[s].value for s in ("position_n", "position_e", "position_d", "roll", "pitch",
                                                  "yaw", "Va", "velocity_u", "velocity_v", "velocity_w")])
    return sim, np.array(rows)


def c3_equivalence():
    _, a = manoeuvre(PyFly)
    _, b = manoeuvre(PaperPyFly)
    diff = float(np.abs(a - b).max())
    return diff == 0.0, {"max_abs_diff": diff}


def specific_force_check(turbulence):
    cfg = {"turbulence": turbulence, "turbulence_intensity": "moderate"}
    sim = PaperPyFly(config_kw=cfg)
    sim.seed(0)
    sim.reset(trim_state(sim, TRIM, alt=150.0, wind=(-5.0, 3.0, 0.0)))
    ap = AltitudeHoldHarness(sim, TRIM, alt_ref=150.0)
    v, w, q = [], [], []
    for k in range(2000):
        ap.roll_ref = np.radians(30) * np.sin(2 * np.pi * k * sim.dt / 20)
        sim.step(ap.action(sim))
        v.append(sim.get_states_vector(["velocity_u", "velocity_v", "velocity_w"]))
        w.append(sim.get_states_vector(["omega_p", "omega_q", "omega_r"]))
        q.append(np.asarray(sim.state["attitude"].value))
    v, w, q = map(np.array, (v, w, q))
    sf = np.array(sim.specific_force_history[1:])
    g_b = np.array([sim._gravity_body(qq) / sim.params["mass"] for qq in q])
    fd = (v[2:] - v[:-2]) / (2 * sim.dt) + np.cross(w[1:-1], v[1:-1]) - g_b[1:-1]
    rms = float(np.sqrt(np.mean(np.sum((sf[1:-1] - fd) ** 2, axis=1))))
    return rms, sf, fd


def c4_specific_force():
    rms_calm, sf, fd = specific_force_check(False)
    rms_turb, _, _ = specific_force_check(True)
    return rms_calm < 0.05, {"rms_err_calm_mps2": rms_calm, "rms_err_turbulent_mps2": round(rms_turb, 4),
                             "f_z_mean_mps2": round(float(sf[:, 2].mean()), 3),
                             "note": "with turbulence the gust is held per 0.01 s step, so finite "
                                     "differences across steps differ more; reported, not tested"}, (sf, fd)


def c5_wind_logging():
    steady = np.array([-5.0, 3.0, 0.0])
    sim = PaperPyFly(config_kw={"turbulence": True, "turbulence_intensity": "severe"})
    sim.seed(0)
    sim.reset(trim_state(sim, TRIM, alt=H, wind=steady))
    ap = AltitudeHoldHarness(sim, TRIM, alt_ref=H)
    ap.roll_ref = np.radians(30)
    err, logged, frame_mix = 0.0, [], 0.0
    for k in range(1500):
        sim.step(ap.action(sim))
        R = R_nb(sim.state["roll"].value, sim.state["pitch"].value, sim.state["yaw"].value)
        turb_b = sim.wind.get_turbulence_linear(k)
        expected_ned = steady + R @ turb_b
        err = max(err, float(np.abs(sim.wind_ned - expected_ned).max()))
        frame_mix = max(frame_mix, float(np.abs((steady + turb_b) - expected_ned).max()))
        logged.append(sim.wind_ned.copy())
    logged = np.array(logged)
    return err < 1e-9, {"max_err_vs_steady_plus_R_nb_turb": err,
                        "max_diff_stock_pyfly_logging_would_show_mps": round(frame_mix, 3),
                        "steady_wind_unchanged": bool(np.allclose(sim.wind.steady, steady))}, logged


def c6_ground():
    sim = PaperPyFly(config_kw={"turbulence": False})
    sim.seed(0)
    sim.reset(trim_state(sim, TRIM, alt=20.0))
    pid = PIDController(sim.dt)
    preload_pid(pid, TRIM)
    pid.set_reference(phi=0.0, theta=np.radians(-15), va=VA)
    info, h = {}, None
    for _ in range(3000):
        ok, info = sim.step(pid_action(pid, sim))
        if not ok:
            h = -sim.state["position_d"].value
            break
    passed = info.get("termination") == "ground" and h is not None and -0.5 < h <= 0.0
    return passed, {"termination": info.get("termination"), "altitude_at_stop_m": None if h is None else round(h, 3)}


def main():
    global TRIM
    TRIM = full_trim(PaperPyFly())
    checks = {}
    ok1, m1 = c1_turbulence_strength(); checks["C1 turbulence strength"] = (ok1, m1)
    ok2, m2 = c2_continuity(); checks["C2 turbulence continuity"] = (ok2, m2)
    ok3, m3 = c3_equivalence(); checks["C3 calm flight unchanged"] = (ok3, m3)
    ok4, m4, (sf, fd) = c4_specific_force(); checks["C4 specific force"] = (ok4, m4)
    ok5, m5, logged = c5_wind_logging(); checks["C5 NED wind logging"] = (ok5, m5)
    ok6, m6 = c6_ground(); checks["C6 ground termination"] = (ok6, m6)

    RESULTS.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    t = np.arange(len(fd)) * DT + DT
    axes[0].plot(t, sf[1:-1, 2], label="specific_force z (PaperPyFly)")
    axes[0].plot(t, fd[:, 2], "--", label="finite-difference reference")
    axes[0].set(xlabel="t [s]", ylabel="m/s^2", title="C4: accelerometer z, calm air")
    axes[0].legend()
    tt = np.arange(len(logged)) * DT
    for i, c in enumerate("NED"):
        axes[1].plot(tt, logged[:, i], label=f"wind {c}")
    axes[1].set(xlabel="t [s]", ylabel="m/s", title="C5: logged total wind (NED), severe turbulence, 30 deg turn")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "check_sim.png", dpi=120)
    plt.close(fig)

    (RESULTS / "check_sim.json").write_text(json.dumps(to_jsonable(
        {k: {"pass": ok, "metrics": m} for k, (ok, m) in checks.items()}), indent=2))
    for name, (ok, m) in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        for k, v in m.items():
            print(f"    {k}: {to_jsonable(v)}")
    all_ok = all(ok for ok, _ in checks.values())
    print("\nALL PASS" if all_ok else "\nSOME CHECKS FAILED")
    return all_ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
