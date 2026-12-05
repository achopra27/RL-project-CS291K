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
