"""P2 - Roll loop (PLAN.md, "Phase 1 scope and acceptance").

Pass: on +30 and -30 deg steps from level trim at 15 m/s, rise time (10-90%) <= 0.5 s
and steady-state error < 0.5 deg; every run stable with no early termination.

Also reported (not pass/fail): overshoot, settling time and peak sideslip; 45 deg and
+30 -> -30 deg reversal steps; the bundled PyFly roll loop for comparison; roll
regulation in Dryden turbulence (W20 = 8 m/s, the paper's); and a sensitivity run
with a physically plausible J_xz (inertia_override), to show how much of the sideslip
comes from PyFly's inertia tensor.

Usage: .venv/bin/python bendersetal/phase1/p2_roll_loop.py
Writes results/p2.json and results/p2_roll_loop.png next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import control as ct

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))             # bendersetal/ -> sim, control
sys.path.insert(0, str(HERE.parent / "phase0"))  # trim, initial states, logging, step metrics

from common import full_trim, run, to_jsonable, trim_state  # noqa: E402
from t4_inner_loop_steps import step_metrics  # noqa: E402
from sim import PaperPyFly  # noqa: E402
from autopilot import InnerLoops, design_roll_gains, roll_plant  # noqa: E402
from autopilot.inner_loops import BUNDLED_ROLL_GAINS, ROLL_CMD_TAU  # noqa: E402

RESULTS = HERE / "results"
VA, ALT, T_STEP = 15.0, 300.0, 1.0
RISE_MAX_S, SS_ERR_MAX_DEG = 0.5, 0.5
PLAUSIBLE_JXZ = 0.12  # sensitivity only; not a sourced value


def make_sim(**config_kw):
    sim = PaperPyFly(config_kw=config_kw or None)
    sim.seed(0)
    return sim


def fly(gains, schedule, duration=12.0, roll_cmd_tau=ROLL_CMD_TAU, **config_kw):
    """Fly a roll-command schedule [(t, deg), ...] from level trim; pitch and Va held at trim.

    Trim comes from a calm, default sim: it is solved at zero body rates, so it does not
    depend on turbulence or inertia (and a turbulent sim cannot be trimmed before reset).
    """
    trim = full_trim(make_sim())
    sim = make_sim(**config_kw)
    sim.reset(trim_state(sim, trim, alt=ALT))
    loops = InnerLoops(sim.dt, trim, gains, roll_cmd_tau=roll_cmd_tau)
    aileron = []

    def controller(s, k):
        phi_c = 0.0
        for t, deg in schedule:
            if k * s.dt >= t:
                phi_c = np.radians(deg)
        u = loops.action(s.state, phi_c, trim["pitch"], VA)
        aileron.append(u[1])
        return u

    log = run(sim, controller, duration)
    log["aileron_cmd"] = np.array(aileron)
    return log


def summarize(log, t_step, y0_deg, ref_deg):
    m = step_metrics(log["t"], np.degrees(log["roll"]), y0_deg, ref_deg, t_step=t_step)
    after = log["t"] >= t_step
    m["max_abs_beta_deg"] = round(float(np.degrees(np.abs(log["beta"][after]).max())), 1)
    m["terminated"] = log["terminated"]
    return m


def linear_prediction(gains, a1, a2, tau):
    """Closed-loop step of the Beard roll model with the PID and the command lag."""
    s = ct.tf("s")
    plant = a2 / (s * (s + a1))
    pid_pi = gains.kp + gains.ki / s
    inner = ct.feedback(plant, gains.kd * s)          # rate feedback on p ~ phi_dot
    loop = ct.feedback(pid_pi * inner, 1)
    if tau > 0:
        loop = loop / (tau * s + 1)
    t = np.linspace(0, 6, 3001)
    resp = ct.step_response(loop, t)
    t, y = np.asarray(resp.time), np.asarray(resp.outputs, dtype=float).squeeze()
    poles = np.sort_complex(ct.poles(ct.feedback(pid_pi * inner, 1)))
    t10, t90 = t[np.argmax(y >= 0.1)], t[np.argmax(y >= 0.9)]
    return {"rise_time_s": round(float(t90 - t10), 3), "overshoot_pct": round(100 * max(0.0, float(y.max()) - 1), 1),
            "closed_loop_poles": [complex(round(p.real, 2), round(p.imag, 2)) for p in poles]}


def main():
    sim = make_sim()
    a1, a2 = roll_plant(sim.params, VA)
    gains, _ = design_roll_gains(sim.params, VA)
    lin = linear_prediction(gains, a1, a2, ROLL_CMD_TAU)

    runs = {
        "step_+30": (gains, [(T_STEP, 30.0)], {}, (0.0, 30.0)),
        "step_-30": (gains, [(T_STEP, -30.0)], {}, (0.0, -30.0)),
        "step_+45": (gains, [(T_STEP, 45.0)], {}, (0.0, 45.0)),
        "bundled_+30": (BUNDLED_ROLL_GAINS, [(T_STEP, 30.0)], {"roll_cmd_tau": 0.0}, (0.0, 30.0)),
        "sensitivity_Jxz_0.12_+30": (gains, [(T_STEP, 30.0)], {"inertia_override": {"Jxz": PLAUSIBLE_JXZ}},
                                     (0.0, 30.0)),
    }
    logs, metrics = {}, {}
    for name, (g, sched, kw, (y0, ref)) in runs.items():
        tau = kw.pop("roll_cmd_tau", ROLL_CMD_TAU)
        logs[name] = fly(g, sched, roll_cmd_tau=tau, **kw)
        metrics[name] = summarize(logs[name], T_STEP, y0, ref)

    # reversal: settle at +30, then command -30 (a 60 deg change)
    logs["reversal_+30_-30"] = fly(gains, [(T_STEP, 30.0), (8.0, -30.0)], duration=16.0)
    metrics["reversal_+30_-30"] = summarize(logs["reversal_+30_-30"], 8.0, 30.0, -30.0)

    # regulation in turbulence: hold 0 then 30 deg with W20 = 8 m/s
    turb = fly(gains, [(15.0, 30.0)], duration=30.0, turbulence=True, turbulence_W20=8.0,
               turbulence_altitude=ALT)
    logs["turbulence_W20_8"] = turb
    t, phi = turb["t"], np.degrees(turb["roll"])
    hold0, hold30 = (t > 3) & (t < 15), t > 20
    metrics["turbulence_W20_8"] = {
        "rms_roll_error_hold_0_deg": round(float(np.sqrt(np.mean(phi[hold0] ** 2))), 2),
        "rms_roll_error_hold_30_deg": round(float(np.sqrt(np.mean((phi[hold30] - 30) ** 2))), 2),
        "max_abs_beta_deg": round(float(np.degrees(np.abs(turb["beta"]).max())), 1),
        "terminated": turb["terminated"],
    }

    # ---------------------------------------------------------------- verdict
    checks = {}
    for name in ("step_+30", "step_-30"):
        m = metrics[name]
        checks[name] = (m["rise_time_s"] is not None and m["rise_time_s"] <= RISE_MAX_S
                        and abs(m["steady_state_error"]) < SS_ERR_MAX_DEG)
    all_stable = all(m.get("stable", True) and m["terminated"] is None for m in metrics.values())
    status = "PASS" if all(checks.values()) and all_stable else "FAIL"

    m30, mb, ms = metrics["step_+30"], metrics["bundled_+30"], metrics["sensitivity_Jxz_0.12_+30"]
    notes = [
        f"Roll model at {VA} m/s: a_phi1 = {a1:.1f}, a_phi2 = {a2:.1f}. Gains kp = {gains.kp:.3f}, "
        f"ki = {gains.ki:.3f}, kd = {gains.kd:.3f}, command lag tau = {ROLL_CMD_TAU} s.",
        f"Linear model predicts rise {lin['rise_time_s']} s and overshoot {lin['overshoot_pct']}%; "
        f"the nonlinear sim gives {m30['rise_time_s']} s and {m30['overshoot_pct']}%. The gap is the "
        "dutch roll, which the 2nd-order roll model omits.",
        f"Bundled loop for comparison: rise {mb['rise_time_s']} s, overshoot {mb['overshoot_pct']}%, "
        f"steady-state error {mb['steady_state_error']:+.2f} deg.",
        f"Peak sideslip {m30['max_abs_beta_deg']} deg on the 30 deg step. With J_xz = {PLAUSIBLE_JXZ} "
        f"(sensitivity only) the same gains give {ms['max_abs_beta_deg']} deg and overshoot "
        f"{ms['overshoot_pct']}%: most of the sideslip comes from PyFly's non-physical inertia tensor.",
    ]
    res = {"id": "P2", "name": "Roll loop", "status": status,
           "criteria": {"rise_time_max_s": RISE_MAX_S, "steady_state_error_max_deg": SS_ERR_MAX_DEG},
           "checks": checks, "gains": vars(gains), "roll_cmd_tau_s": ROLL_CMD_TAU,
           "plant": {"a_phi1": a1, "a_phi2": a2}, "linear_prediction": lin,
           "metrics": metrics, "notes": notes, "figures": ["p2_roll_loop.png"]}

    # ---------------------------------------------------------------- figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax = axes[0, 0]
    for name, style in [("step_+30", "-"), ("step_-30", "-"), ("step_+45", "-"), ("bundled_+30", "--")]:
        ax.plot(logs[name]["t"], np.degrees(logs[name]["roll"]), style, label=name)
    ax.set(xlabel="t [s]", ylabel="roll [deg]", title="Roll steps (new loop; bundled dashed)")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for name in ("step_+30", "bundled_+30", "sensitivity_Jxz_0.12_+30"):
        ax.plot(logs[name]["t"], np.degrees(logs[name]["beta"]), label=name)
    ax.set(xlabel="t [s]", ylabel="sideslip [deg]", title="Sideslip during the 30 deg step")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    lr = logs["reversal_+30_-30"]
    ax.plot(lr["t"], np.degrees(lr["roll"]), label="roll")
    ax.plot(lr["t"][1:], np.degrees(lr["aileron_cmd"]), label="aileron cmd")
    ax.set(xlabel="t [s]", ylabel="deg", title="Reversal +30 -> -30 deg")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    ax.plot(turb["t"], np.degrees(turb["roll"]), label="roll")
    ax.plot(turb["t"], np.degrees(turb["beta"]), label="sideslip", alpha=0.7)
    ax.set(xlabel="t [s]", ylabel="deg", title="Turbulence W20 = 8 m/s: hold 0, then 30 deg")
    ax.legend(fontsize=8)
    fig.tight_layout()
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "p2_roll_loop.png", dpi=120)
    plt.close(fig)

    (RESULTS / "p2.json").write_text(json.dumps(to_jsonable(res), indent=2, default=str))
    print(f"[{status}] P2 Roll loop")
    for k, v in metrics.items():
        print(f"    {k}: {v}")
    for n in notes:
        print(f"    note: {n}")
    return res


if __name__ == "__main__":
    main()
