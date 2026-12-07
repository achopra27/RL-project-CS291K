"""T4 - Inner-loop step responses of PyFly's bundled PID (as shipped).

Roll, pitch and airspeed steps from level trim at 15 m/s. The rise times set the
bandwidth limits for the phase-1 course and altitude loops (successive loop
closure: each outer loop ~5-10x slower than the loop it commands).

Pass: every loop is stable (settles within the window). Steady-state errors are
reported, not failed, because the outer loops' integrators will absorb them.
"""
import numpy as np
import matplotlib.pyplot as plt

from .common import (RESULTS_DIR, full_trim, make_sim, pid_action, preload_pid, print_result, result,
                    run, save_result, trim_state)
from pyfly.pid_controller import PIDController

T_STEP, DURATION = 2.0, 17.0


def step_metrics(t, y, y0, ref, t_step=T_STEP, band=0.05):
    """Rise time (10-90%), overshoot, 5% settling time and steady-state error of a step."""
    after = t >= t_step
    tt, yy = t[after] - t_step, y[after]
    final = yy[tt >= tt[-1] - 2.0].mean()
    span = ref - y0
    frac = (yy - y0) / span
    try:
        t10 = tt[np.argmax(frac >= 0.1)]
        t90 = tt[np.argmax(frac >= 0.9)] if np.any(frac >= 0.9) else np.nan
    except ValueError:
        t10 = t90 = np.nan
    overshoot = max(0.0, (np.max(frac) - 1.0)) if np.any(frac >= 1.0) else 0.0
    outside = np.abs(yy - final) > band * abs(span)
    settle = tt[np.where(outside)[0][-1] + 1] if np.any(outside) and np.where(outside)[0][-1] + 1 < len(tt) else (0.0 if not np.any(outside) else np.nan)
    tail = yy[tt >= tt[-1] - 2.0]
    stable = bool(np.ptp(tail) < 0.05 * abs(span))
    return {"rise_time_s": None if np.isnan(t90) else round(float(t90 - t10), 3),
            "overshoot_pct": round(100 * float(overshoot), 1),
            "settling_time_5pct_s": None if np.isnan(settle) else round(float(settle), 3),
            "final_value": float(final), "reference": float(ref),
            "steady_state_error": float(ref - final),
            "steady_state_error_pct_of_step": round(100 * float((ref - final) / span), 1),
            "stable": stable}


def step_run(trim, which):
    sim = make_sim(seed=0)
    sim.reset(trim_state(sim, trim, alt=300.0))
    pid = PIDController(sim.dt)  # bundled gains, unchanged
    preload_pid(pid, trim)
    ref0 = {"roll": 0.0, "pitch": trim["pitch"], "Va": 15.0}
    step = {"roll": np.radians(30), "pitch": trim["pitch"] + np.radians(5), "Va": 18.0}

    def controller(s, k):
        r = dict(ref0)
        if k * s.dt >= T_STEP:
            r[which] = step[which]
        pid.set_reference(phi=r["roll"], theta=r["pitch"], va=r["Va"])
        return pid_action(pid, s)

    log = run(sim, controller, DURATION)
    return log, ref0[which], step[which]


def main():
    trim = full_trim(make_sim())
    metrics, figs_ok = {}, True
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    units = {"roll": ("deg", np.degrees), "pitch": ("deg", np.degrees), "Va": ("m/s", lambda x: x)}
    for ax, which in zip(axes, ["roll", "pitch", "Va"]):
        log, y0, ref = step_run(trim, which)
        m = step_metrics(log["t"], log[which], log[which][0], ref)
        unit, conv = units[which]
        m["final_value"] = round(float(conv(m["final_value"])), 3)
        m["reference"] = round(float(conv(m["reference"])), 3)
        m["steady_state_error"] = round(float(conv(m["steady_state_error"])), 3)
        m["unit"] = unit
        m["terminated"] = log["terminated"]
        metrics[which] = m
        figs_ok &= m["stable"] and log["terminated"] is None
        ax.plot(log["t"], conv(log[which]), label=which)
        ax.axhline(conv(ref), color="r", ls="--", label="reference")
        ax.set(xlabel="t [s]", ylabel=f"{which} [{unit}]", title=f"{which} step (bundled PID)")
        ax.legend()
    fig.tight_layout()
    RESULTS_DIR.mkdir(exist_ok=True)
    fig_path = RESULTS_DIR / "t4_inner_loop_steps.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    notes = []
    r = metrics["roll"]
    if abs(r["steady_state_error_pct_of_step"]) > 2:
        notes.append(f"Roll settles at {r['final_value']} deg for a {r['reference']} deg reference "
                     "(bundled k_i_phi = 0). The phase-1 course loop's integrator must absorb this.")
    if r["rise_time_s"]:
        notes.append(f"Roll rise time {r['rise_time_s']} s -> course loop rise time should be "
                     f"~{5 * r['rise_time_s']:.1f}-{10 * r['rise_time_s']:.1f} s.")
        if r["rise_time_s"] > 1.0:
            notes.append("The bundled roll loop is too slow for the paper's guidance timescales "
                         "(look-ahead dT = 0.5 s; LOS dL = 12 m is ~0.8 s at 15 m/s). Retune the roll "
                         "loop in phase 1 before closing the course loop.")
    if metrics["pitch"]["rise_time_s"]:
        p = metrics["pitch"]["rise_time_s"]
        notes.append(f"Pitch rise time {p} s -> altitude loop rise time should be ~{5 * p:.1f}-{10 * p:.1f} s.")
    res = result(
        "T4", "Inner-loop step responses", "PASS" if figs_ok else "FAIL",
        "; ".join(f"{k}: rise {v['rise_time_s']} s, overshoot {v['overshoot_pct']}%, "
                  f"SS error {v['steady_state_error']} {v['unit']}" for k, v in metrics.items()),
        metrics=metrics, notes=notes, figures=[fig_path.name])
    save_result(res)
    print_result(res)
    return res


if __name__ == "__main__":
    main()
