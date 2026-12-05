"""Phase-1 integration checks: the assembled Autopilot with the paper's sensor noise.

P2-P5 tested each loop on its own, mostly with true state. These checks fly the full
Autopilot (course loop + longitudinal state machine + inner loops) on noisy measurements
(sim/sensors.py) in the situations the path-following guidance will create.

V1  Turn and hold altitude together: +-90 deg course steps with the real state machine.
    Pass: course settles (5%), peak bank <= 45.5 deg, no altitude mode switch (the
    roll-in dip stays inside the 10 m hold zone), alpha below stall.
V2  Altitude ramps (eq. 14 commands h continuously along climbing segments): 60 m at
    gamma = +3, +6, +10, +15, +20 and -3, -6, -10 deg. Pass: no mode chatter (<= 2
    switches per ramp), final hold within 1 m, alpha below stall.
V3  Course-rate tracking (curved paths): chi_c ramps at Va / R for R = 60 and 100 m.
    Pass in calm air: RMS course error over the last 30 s < 1 deg (eq. 15 with the
    turn kinematics is type 2: zero steady error to a ramp). Wind cases reported.
V4  Course wrap: commands of +180 deg and +-179.9 deg. Pass: the turn direction does
    not flip-flop (phi_c changes sign at most once while |error| > 90 deg), course settles.
V5  Long flight: 300 s circling (R = 80 m, ~9 laps) in 5 m/s wind from the north.
    Drift, on a deterministic run (no turbulence): course and altitude RMS over 200-300 s
    within 1.1x of 100-200 s, integrator window means within 25% of their lap amplitude,
    no mode switch. Turbulence (W20 = 8 m/s), seeds 0-2: altitude RMS < 2 m, course RMS
    < 2 deg (after 50 s), no mode switch, no termination. Reported: memory (PyFly
    attitude history), wall time per simulated second.

Usage: .venv/bin/python bendersetal/phase1/verify_integration.py
Writes results/verify_integration.json and .png next to this file.
"""
import json
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from harness import ALT, HERE, VA, fly_autopilot  # also sets sys.path
from common import to_jsonable
from autopilot import wrap

RESULTS = HERE / "results"
ALPHA_STALL_DEG = 12.7
WIND_N = (-5.0, 0.0, 0.0)  # 5 m/s from the north (paper)
REC = ("chi", "chi_c", "phi_c", "zeta", "mode", "h_c", "course_integral", "altitude_integral",
       "roll_integral", "pitch_integral", "throttle_integral")


def fly(command, duration, **kw):
    return fly_autopilot(command, duration, sensors=True, record=REC, **kw)


def course_err_deg(log):
    return np.degrees(wrap(log["chi"] - log["chi_c"]))


def mode_switches(log):
    m = log["mode"]
    return int(np.sum(m[1:] != m[:-1]))


def settle_time(t, err, band, t0):
    a = t >= t0
    tt, e = t[a] - t0, np.abs(err[a])
    out = np.where(e > band)[0]
    if len(out) == 0:
        return 0.0
    return float(tt[out[-1] + 1]) if out[-1] + 1 < len(tt) else None


# -------------------------------------------------------------------------- V1
def v1():
    res, logs = {}, {}
    for step in (90.0, -90.0):
        def cmd(t, s, step=step):
            return (np.radians(step) if t >= 2.0 else 0.0), ALT, VA
        log = fly(cmd, 40.0)
        t = log["t"][1:]
        h_err = -log["position_d"][1:] - ALT
        m = {"settling_time_s": settle_time(t, course_err_deg(log), 0.05 * abs(step), 2.0),
             "max_abs_roll_deg": round(float(np.degrees(np.abs(log["roll"]).max())), 1),
             "max_altitude_dip_m": round(float(np.abs(h_err).max()), 2),
             "mode_switches": mode_switches(log),
             "max_alpha_deg": round(float(np.degrees(log["alpha"].max())), 1),
             "terminated": log["terminated"]}
        m["pass"] = (m["settling_time_s"] is not None and m["max_abs_roll_deg"] <= 45.5
                     and m["mode_switches"] == 0 and m["max_alpha_deg"] < ALPHA_STALL_DEG and m["terminated"] is None)
        res[f"step_{step:+.0f}"] = m
        logs[f"step_{step:+.0f}"] = log
    return res, logs


# -------------------------------------------------------------------------- V2
def v2():
    res, logs = {}, {}
    for gamma in (3, 6, 10, 15, 20, -3, -6, -10):
        rate = VA * np.sin(np.radians(gamma))
        dh = 60.0 * np.sign(gamma)
        t_ramp = abs(dh / rate)

        def cmd(t, s, rate=rate, dh=dh):
            if t < 2.0:
                return 0.0, ALT, VA
            return 0.0, ALT + float(np.clip(rate * (t - 2.0), min(0, dh), max(0, dh))), VA
        dur = 2.0 + t_ramp + 40.0
        log = fly(cmd, dur)
        t = log["t"][1:]
        h = -log["position_d"][1:]
        e = log["h_c"] - h
        mid = (t > 2.0 + 0.25 * t_ramp) & (t < 2.0 + 0.75 * t_ramp)
        tail = t > dur - 5.0
        m = {"gamma_deg": gamma, "climb_rate_mps": round(rate, 2),
             "mode_switches": mode_switches(log),
             "modes_used": sorted(set(log["mode"].tolist())),
             "ramp_tracking_error_m": round(float(np.median(e[mid])), 2),
             "final_hold_error_m": round(float(np.abs(e[tail]).max()), 2),
             "max_alpha_deg": round(float(np.degrees(log["alpha"].max())), 1),
             "min_airspeed_mps": round(float(log["Va"].min()), 2),
             "terminated": log["terminated"]}
        m["pass"] = (m["mode_switches"] <= 2 and m["final_hold_error_m"] <= 1.0
                     and m["max_alpha_deg"] < ALPHA_STALL_DEG and m["terminated"] is None)
        res[f"gamma_{gamma:+d}"] = m
        logs[f"gamma_{gamma:+d}"] = log
    return res, logs


# -------------------------------------------------------------------------- V3
def v3():
    res, logs = {}, {}
    for R in (60.0, 100.0):
        for wind_name, wind in (("calm", (0.0, 0.0, 0.0)), ("wind5N", WIND_N)):
            rate = VA / R

            def cmd(t, s, rate=rate):
                return float(wrap(rate * max(0.0, t - 2.0))), ALT, VA
            log = fly(cmd, 60.0, wind=wind)
            t = log["t"][1:]
            e = course_err_deg(log)
            tail = t > 30.0
            m = {"radius_m": R, "turn_rate_deg_s": round(float(np.degrees(rate)), 2), "wind": wind_name,
                 "rms_course_error_last30s_deg": round(float(np.sqrt(np.mean(e[tail] ** 2))), 3),
                 "max_abs_course_error_last30s_deg": round(float(np.abs(e[tail]).max()), 3),
                 "max_abs_roll_deg": round(float(np.degrees(np.abs(log["roll"]).max())), 1),
                 "max_altitude_error_m": round(float(np.abs(-log["position_d"] - ALT).max()), 2),
                 "terminated": log["terminated"]}
            m["pass"] = (m["rms_course_error_last30s_deg"] < 1.0 and m["terminated"] is None) \
                if wind_name == "calm" else m["terminated"] is None
            res[f"R{R:.0f}_{wind_name}"] = m
            logs[f"R{R:.0f}_{wind_name}"] = log
    return res, logs


# -------------------------------------------------------------------------- V4
def v4():
    res, logs = {}, {}
    for delta in (180.0, 179.9, -179.9):
        def cmd(t, s, delta=delta):
            return float(wrap(np.radians(delta))) if t >= 2.0 else 0.0, ALT, VA
        log = fly(cmd, 50.0)
        t = log["t"][1:]
        e = course_err_deg(log)
        big = (t >= 2.0) & (np.abs(e) > 90.0)
        sgn = np.sign(log["phi_c"][big])
        flips = int(np.sum(sgn[1:] != sgn[:-1])) if len(sgn) > 1 else 0
        m = {"delta_deg": delta, "phi_c_sign_flips_while_error_gt_90": flips,
             "turn_direction": "right" if np.mean(log["phi_c"][big]) > 0 else "left",
             "settling_time_s": settle_time(t, e, 0.05 * 180.0, 2.0),
             "max_abs_roll_deg": round(float(np.degrees(np.abs(log["roll"]).max())), 1),
             "terminated": log["terminated"]}
        m["pass"] = (flips <= 1 and m["settling_time_s"] is not None and m["max_abs_roll_deg"] <= 45.5
                     and m["terminated"] is None)
        res[f"delta_{delta:+.1f}"] = m
        logs[f"delta_{delta:+.1f}"] = log
    return res, logs


# -------------------------------------------------------------------------- V5
V5_SEEDS = (0, 1, 2)
V5_ALT_RMS_MAX, V5_COURSE_RMS_MAX = 2.0, 2.0  # turbulence runs: bounds [m], [deg]


def _circle(duration, **kw):
    R = 80.0
    rate = VA / R
    hold = {}

    def cmd(t, s):
        hold["sim"] = s
        return float(wrap(rate * max(0.0, t - 2.0))), ALT, VA

    t0 = time.perf_counter()
    log = fly(cmd, duration, wind=WIND_N, **kw)
    return log, time.perf_counter() - t0, hold["sim"], rate


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def v5():
    """Drift is judged on a deterministic run (steady wind, no turbulence): with the same
    periodic input, every lap should look the same. With turbulence, window-to-window RMS
    varies randomly (0.6-1.3 m altitude RMS per 50 s across seeds), so those runs are
    judged on bounds instead."""
    duration = 300.0
    res, logs = {}, {}

    log, wall, sim, rate = _circle(duration)
    t = log["t"][1:]
    e_chi, e_h = course_err_deg(log), -log["position_d"][1:] - ALT
    w1, w2 = (t >= 100) & (t < 200), (t >= 200) & (t <= 300)
    integ = {}
    for k in ("course_integral", "altitude_integral", "roll_integral", "pitch_integral", "throttle_integral"):
        x = log[k]
        integ[k] = {"mean_100_200": float(x[w1].mean()), "mean_200_300": float(x[w2].mean()),
                    "lap_amplitude": float(np.ptp(x[w1 | w2]))}
    # with a periodic input, window means differ only by where the windows cut the laps
    trending = [k for k, v in integ.items()
                if abs(v["mean_200_300"] - v["mean_100_200"]) > max(0.25 * v["lap_amplitude"], 1e-6)]
    m = {"laps": round(float(rate * (duration - 2.0) / (2 * np.pi)), 1),
         "course_rms_100_200_deg": round(_rms(e_chi[w1]), 3), "course_rms_200_300_deg": round(_rms(e_chi[w2]), 3),
         "altitude_rms_100_200_m": round(_rms(e_h[w1]), 3), "altitude_rms_200_300_m": round(_rms(e_h[w2]), 3),
         "mode_switches": mode_switches(log), "integrators": integ, "integrators_trending": trending,
         "terminated": log["terminated"]}
    m["pass"] = (m["terminated"] is None and m["mode_switches"] == 0 and not trending
                 and m["course_rms_200_300_deg"] <= 1.1 * m["course_rms_100_200_deg"] + 0.01
                 and m["altitude_rms_200_300_m"] <= 1.1 * m["altitude_rms_100_200_m"] + 0.01)
    res["drift_no_turbulence"] = m
    logs["drift_no_turbulence"] = log

    for seed in V5_SEEDS:
        log, wall, sim, _ = _circle(duration, seed=seed, turbulence=True, turbulence_W20=8.0,
                                    turbulence_altitude=ALT)
        t = log["t"][1:]
        after = t >= 50.0
        e_chi, e_h = course_err_deg(log)[after], (-log["position_d"][1:] - ALT)[after]
        att_hist = len(sim.state["attitude"].history)
        m = {"seed": seed,
             "course_rms_deg": round(_rms(e_chi), 3), "max_abs_course_error_deg": round(float(np.abs(e_chi).max()), 2),
             "altitude_rms_m": round(_rms(e_h), 3), "max_abs_altitude_error_m": round(float(np.abs(e_h).max()), 2),
             "mode_switches": mode_switches(log), "terminated": log["terminated"],
             "wall_time_s": round(wall, 1), "wall_s_per_sim_s": round(wall / duration, 3),
             "attitude_history_entries": att_hist,
             "attitude_history_per_step": round(att_hist / len(log["t"]), 1),
             "attitude_history_mb_estimate": round(att_hist * (4 * 8 + 112) / 1e6, 1)}
        m["pass"] = (m["terminated"] is None and m["mode_switches"] == 0
                     and m["altitude_rms_m"] < V5_ALT_RMS_MAX and m["course_rms_deg"] < V5_COURSE_RMS_MAX)
        res[f"turbulence_seed_{seed}"] = m
        logs[f"turbulence_seed_{seed}"] = log
    return res, logs


def main():
    results, all_logs = {}, {}
    for name, fn in (("V1_turn_and_altitude", v1), ("V2_altitude_ramps", v2), ("V3_course_rate", v3),
                     ("V4_course_wrap", v4), ("V5_long_flight", v5)):
        t0 = time.perf_counter()
        res, logs = fn()
        results[name] = res
        all_logs[name] = logs
        ok = all(m["pass"] for m in res.values())
        print(f"[{'PASS' if ok else 'FAIL'}] {name}  ({time.perf_counter() - t0:.0f} s)")
        for k, m in res.items():
            print(f"    {k}: {m}")
    status = "PASS" if all(m["pass"] for r in results.values() for m in r.values()) else "FAIL"

    fig, axes = plt.subplots(2, 3, figsize=(17, 8.5))
    ax = axes[0, 0]
    for k, lg in all_logs["V1_turn_and_altitude"].items():
        ax.plot(lg["t"][1:], -lg["position_d"][1:] - ALT, label=k)
    ax.set(xlabel="t [s]", ylabel="altitude error [m]", title="V1: altitude during 90 deg turns")
    ax.legend(fontsize=8)
    ax = axes[0, 1]
    for k, lg in all_logs["V2_altitude_ramps"].items():
        ax.plot(lg["t"][1:], -lg["position_d"][1:] - ALT, label=k)
    ax.set(xlabel="t [s]", ylabel="altitude change [m]", title="V2: altitude ramps")
    ax.legend(fontsize=7, ncol=2)
    ax = axes[0, 2]
    for k, lg in all_logs["V3_course_rate"].items():
        ax.plot(lg["t"][1:], course_err_deg(lg), label=k)
    ax.set(xlabel="t [s]", ylabel="course error [deg]", title="V3: course-rate tracking", ylim=(-20, 20))
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    for k, lg in all_logs["V4_course_wrap"].items():
        ax.plot(lg["t"][1:], np.degrees(lg["phi_c"]), label=k)
    ax.set(xlabel="t [s]", ylabel="phi_c [deg]", title="V4: roll command at 180 deg course commands")
    ax.legend(fontsize=8)
    lg = all_logs["V5_long_flight"]["turbulence_seed_0"]
    ax = axes[1, 1]
    ax.plot(lg["t"][1:], course_err_deg(lg), lw=0.6, label="course error [deg]")
    ax.plot(lg["t"][1:], -lg["position_d"][1:] - ALT, lw=0.8, label="altitude error [m]")
    ax.set(xlabel="t [s]", title="V5: 300 s circling, wind + turbulence (seed 0)")
    ax.legend(fontsize=8)
    ax = axes[1, 2]
    ax.plot(lg["position_e"], lg["position_n"], lw=0.5)
    ax.set(xlabel="east [m]", ylabel="north [m]", title="V5: ground track (wind drifts circles south)")
    ax.set_aspect("equal")
    fig.tight_layout()
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "verify_integration.png", dpi=110)
    plt.close(fig)

    out = {"id": "V", "name": "Phase-1 integration checks (full autopilot, sensor noise)", "status": status,
           "results": results, "figures": ["verify_integration.png"]}
    (RESULTS / "verify_integration.json").write_text(json.dumps(to_jsonable(out), indent=2, default=str))
    print(f"[{status}] integration checks")
    return out


if __name__ == "__main__":
    main()
