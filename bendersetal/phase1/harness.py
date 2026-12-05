"""Shared test harness for the phase-1 checks (P3, P5): fly course commands from trim.

AltHold is a test harness only, the same simple altitude -> pitch PID as phase 0's
AltitudeHoldHarness. The paper's altitude loop and state machine are P4.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))             # bendersetal/ -> sim, autopilot
sys.path.insert(0, str(HERE.parent / "phase0"))  # trim, initial states, logging

from common import full_trim, run, trim_state  # noqa: E402
from sim import PaperPyFly  # noqa: E402
from autopilot import (CourseLoop, InnerLoops, altitude_and_rate, course_and_ground_speed,  # noqa: E402
                       design_roll_gains, wrap)

VA, ALT = 15.0, 300.0
_TRIM = None


def trim():
    """Level trim at 15 m/s from a calm default sim (independent of wind, turbulence, inertia)."""
    global _TRIM
    if _TRIM is None:
        _TRIM = full_trim(PaperPyFly())
    return _TRIM


class AltHold:
    def __init__(self, dt, h_ref, theta_trim, kp=0.03, ki=0.004, kd=0.06, limit=np.radians(20)):
        self.dt, self.h_ref, self.theta_trim = dt, h_ref, theta_trim
        self.kp, self.ki, self.kd, self.limit = kp, ki, kd, limit
        self.integral = 0.0

    def theta_c(self, state):
        h, h_dot = altitude_and_rate(state)
        e = self.h_ref - h
        self.integral = float(np.clip(self.integral + self.dt * e, -200, 200))
        theta = self.theta_trim + self.kp * e + self.ki * self.integral - self.kd * h_dot
        return float(np.clip(theta, -self.limit, self.limit))


def fly_course(course_gains, schedule, duration=40.0, crab_compensation=True, wind=(0.0, 0.0, 0.0),
               yaw=0.0, seed=0, **config_kw):
    """Fly course steps relative to the initial course: schedule = [(t, delta_deg), ...].

    Returns the run() log plus per-step arrays chi, chi_c, phi_c, zeta (aligned with
    log["t"][1:]) and chi0, the initial course.
    """
    tr = trim()
    sim = PaperPyFly(config_kw=config_kw or None)
    sim.seed(seed)
    sim.reset(trim_state(sim, tr, alt=ALT, wind=wind, yaw=yaw))
    roll_gains, _ = design_roll_gains(sim.params, VA)
    inner = InnerLoops(sim.dt, tr, roll_gains)
    course = CourseLoop(sim.dt, course_gains, crab_compensation=crab_compensation)
    alt = AltHold(sim.dt, ALT, tr["pitch"])
    chi0 = course_and_ground_speed(sim.state)[0]
    rec = {"chi": [], "chi_c": [], "phi_c": [], "zeta": []}

    def controller(s, k):
        delta = 0.0
        for t, deg in schedule:
            if k * s.dt >= t:
                delta = deg
        chi, Vg = course_and_ground_speed(s.state)
        chi_c = wrap(chi0 + np.radians(delta))
        phi_c = course.update(chi_c, chi, s.state["yaw"].value, Vg)
        for key, val in (("chi", chi), ("chi_c", chi_c), ("phi_c", phi_c), ("zeta", course.last["zeta"])):
            rec[key].append(val)
        return inner.action(s.state, phi_c, alt.theta_c(s.state), VA)

    log = run(sim, controller, duration)
    for key, val in rec.items():
        log[key] = np.array(val)
    log["chi0"] = chi0
    return log


def course_step_metrics(log, t_step, step_deg, band=0.05):
    """Rise (10-90%), overshoot, settling (band of the step), steady-state error of a course step,
    plus peak |roll|, peak |sideslip| and peak altitude deviation after the step."""
    t = log["t"][1:]
    chi_rel = np.degrees(np.unwrap(log["chi"]) - log["chi0"])
    after = t >= t_step
    tt, y = t[after] - t_step, chi_rel[after]
    frac = y / step_deg
    t10 = tt[np.argmax(frac >= 0.1)]
    t90 = tt[np.argmax(frac >= 0.9)] if np.any(frac >= 0.9) else np.nan
    outside = np.where(np.abs(y - step_deg) > band * abs(step_deg))[0]
    if len(outside) == 0:
        settle = 0.0
    elif outside[-1] + 1 < len(tt):
        settle = float(tt[outside[-1] + 1])
    else:
        settle = None
    la = log["t"] >= t_step
    h = -log["position_d"]
    return {
        "rise_time_s": None if np.isnan(t90) else round(float(t90 - t10), 2),
        "overshoot_pct": round(100 * max(0.0, float(frac.max()) - 1), 1),
        "settling_time_s": None if settle is None else round(settle, 2),
        "steady_state_error_deg": round(float(step_deg - y[tt >= tt[-1] - 2].mean()), 2),
        "max_abs_roll_deg": round(float(np.degrees(np.abs(log["roll"][la]).max())), 1),
        "max_abs_beta_deg": round(float(np.degrees(np.abs(log["beta"][la]).max())), 1),
        "max_altitude_deviation_m": round(float(np.abs(h - ALT).max()), 1),
        "terminated": log["terminated"],
    }


# ------------------------------------------------------------------ longitudinal (P4)

def fly_longitudinal(altitude_gains, airspeed_pitch_gains, h_schedule=(), phi_schedule=(), duration=60.0,
                     config=None, seed=0, **config_kw):
    """Fly altitude steps h_schedule = [(t, delta_h_m), ...] and roll commands
    phi_schedule = [(t, deg), ...] with the longitudinal state machine (P4).

    Returns the run() log plus per-step arrays mode, theta_c, throttle (aligned with
    log["t"][1:]).
    """
    from autopilot import LongitudinalLoop

    tr = trim()
    sim = PaperPyFly(config_kw=config_kw or None)
    sim.seed(seed)
    sim.reset(trim_state(sim, tr, alt=ALT))
    roll_gains, _ = design_roll_gains(sim.params, VA)
    inner = InnerLoops(sim.dt, tr, roll_gains)
    lon = LongitudinalLoop(sim.dt, tr["pitch"], altitude_gains, airspeed_pitch_gains, config)
    rec = {"mode": [], "theta_c": [], "throttle": []}

    def controller(s, k):
        dh = phi = 0.0
        for t, v in h_schedule:
            if k * s.dt >= t:
                dh = v
        for t, v in phi_schedule:
            if k * s.dt >= t:
                phi = np.radians(v)
        h, _ = altitude_and_rate(s.state)
        theta_c, throttle_c = lon.update(ALT + dh, h, VA, s.state["Va"].value)
        u = inner.action(s.state, phi, theta_c, VA, throttle_c=throttle_c)
        rec["mode"].append(lon.mode.value)
        rec["theta_c"].append(theta_c)
        rec["throttle"].append(u[2])
        return u

    log = run(sim, controller, duration)
    for key, val in rec.items():
        log[key] = np.array(val)
    return log


def altitude_step_metrics(log, t_step, dh, hold_window=10.0):
    """Overshoot and settling (to max(1 m, 5%)) of an altitude step; hold errors over the
    last hold_window seconds; envelope extremes after the step."""
    t = log["t"]
    h = -log["position_d"] - ALT
    after = t >= t_step
    tt, y = t[after] - t_step, h[after]
    tol = max(1.0, 0.05 * abs(dh))
    outside = np.where(np.abs(y - dh) > tol)[0]
    if len(outside) == 0:
        settle = 0.0
    elif outside[-1] + 1 < len(tt):
        settle = float(tt[outside[-1] + 1])
    else:
        settle = None
    tail = tt >= tt[-1] - hold_window
    va = log["Va"][after]
    mode = log["mode"]
    return {
        "overshoot_pct": 0.0 if dh == 0 else round(100 * max(0.0, float((y / dh).max()) - 1), 1),
        "settling_time_s": None if settle is None else round(settle, 1),
        "hold_altitude_error_m": round(float(np.abs(y[tail] - dh).max()), 2),
        "hold_airspeed_error_mps": round(float(np.abs(va[tail] - VA).max()), 2),
        "airspeed_range_mps": [round(float(va.min()), 2), round(float(va.max()), 2)],
        "max_alpha_deg": round(float(np.degrees(log["alpha"][after].max())), 1),
        "pitch_range_deg": [round(float(np.degrees(log["pitch"][after].min())), 1),
                            round(float(np.degrees(log["pitch"][after].max())), 1)],
        "throttle_range": [round(float(log["throttle"].min()), 3), round(float(log["throttle"].max()), 3)],
        "mode_switches": int(np.sum(mode[1:] != mode[:-1])),
        "terminated": log["terminated"],
    }


# ------------------------------------------------------------- full autopilot (P5+)

def fly_autopilot(command, duration, wind=(0.0, 0.0, 0.0), yaw=0.0, alt=ALT, position=(0.0, 0.0),
                  crab_compensation=True, seed=0, record=("chi", "chi_c", "phi_c", "zeta", "mode"),
                  sensors=False, sensor_seed=0, **config_kw):
    """Fly the full Autopilot. command(t, sim) -> (chi_c, h_c, va_c) is called every step.

    sensors=True feeds the autopilot the paper's noisy measurements (sim/sensors.py)
    instead of true state. Returns the run() log plus the Autopilot.last fields named in
    `record`, as arrays aligned with log["t"][1:].
    """
    from autopilot import Autopilot
    from sim import Sensors

    tr = trim()
    sim = PaperPyFly(config_kw=config_kw or None)
    sim.seed(seed)
    sim.reset(trim_state(sim, tr, alt=alt, wind=wind, yaw=yaw, north=position[0], east=position[1]))
    ap = Autopilot(sim.dt, sim.params, tr, crab_compensation=crab_compensation)
    meas = Sensors(seed=sensor_seed, enabled=sensors)
    rec = {k: [] for k in record}

    def controller(s, k):
        chi_c, h_c, va_c = command(k * s.dt, s)
        u = ap.action(meas.measure(s) if sensors else s.state, chi_c, h_c, va_c)
        for key in record:
            rec[key].append(ap.last[key])
        return u

    log = run(sim, controller, duration)
    for key, val in rec.items():
        log[key] = np.array(val)
    return log


# ------------------------------------------------------------------ guided flight (P6+)

def fly_guided(waypoints, duration, wind=(0.0, 0.0, 0.0), crab_compensation=True, sensors=True,
               seed=0, sensor_seed=0, va_c=VA, start_offset=(0.0, 0.0, 0.0), observer=None, **config_kw):
    """Fly the full guidance + autopilot along NED waypoints from the first waypoint,
    heading along the first segment (plus start_offset in NED, metres).

    One measurement per step feeds both guidance and autopilot. observer(t, sim, meas), if
    given, is called every step with the same measurement (e.g. a wind estimator); it can't
    change the flight. Returns the run() log
    plus per-step arrays (aligned with log["t"][1:]): e_py, e_h, chi, chi_c, chi_d,
    segment, mode, phi_c, zeta, finished; and log["t_finished"] (None if not reached).
    """
    from autopilot import Autopilot
    from guidance import Guidance
    from sim import Sensors

    tr = trim()
    guide = Guidance(waypoints, va_c=va_c)
    wp = guide.manager.wp
    start = wp[0] + np.asarray(start_offset, dtype=float)
    yaw0 = float(guide.manager.chi_seg[0])
    sim = PaperPyFly(config_kw=config_kw or None)
    sim.seed(seed)
    sim.reset(trim_state(sim, tr, alt=-start[2], wind=wind, yaw=yaw0, north=start[0], east=start[1]))
    ap = Autopilot(sim.dt, sim.params, tr, crab_compensation=crab_compensation)
    meas = Sensors(seed=sensor_seed, enabled=sensors)
    keys_g = ("e_py", "e_h", "chi_d", "chi_p", "segment", "finished")
    keys_a = ("chi", "chi_c", "mode", "phi_c", "zeta")
    rec = {k: [] for k in keys_g + keys_a}
    done = {"t": None}

    def controller(s, k):
        m = meas.measure(s)
        if observer is not None:
            observer(k * s.dt, s, m)
        chi_c, h_c, va = guide.command(m)
        u = ap.action(m, chi_c, h_c, va)
        for key in keys_g:
            rec[key].append(guide.last[key])
        for key in keys_a:
            rec[key].append(ap.last[key])
        if guide.finished and done["t"] is None:
            done["t"] = k * s.dt
        return u

    log = run(sim, controller, duration)
    for key, val in rec.items():
        log[key] = np.array(val)
    log["t_finished"] = done["t"]
    log["waypoints"] = wp
    return log
