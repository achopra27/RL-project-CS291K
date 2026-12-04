"""Shared helpers for the phase-0 PyFly tests (see bendersetal/PLAN.md, "Phase 0").

Nothing here modifies PyFly. The helpers only build simulators, set exact initial
states, log every step, and hold altitude well enough to run the tests. The
altitude hold is a test harness, not the paper's autopilot (that is phase 1).
"""
import json
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

from pyfly.pyfly import PyFly
from pyfly.pid_controller import PIDController

RESULTS_DIR = Path(__file__).resolve().parent / "results"

G = 9.81
VA_PAPER = 15.0  # m/s, the paper's planning and simulation airspeed

# Table I of the paper (planner model of the Skywalker X8)
TABLE_I = {
    "S": 0.75, "mass": 3.36, "eta_prop": 0.8, "AR": 5.88, "CD0": 0.0102,
    "e": 0.9, "CL_max": 1.0987, "P_max": 300.0, "n_max": 2.0,
    "phi_max_deg": 45.0, "Va": 15.0,
}

STATUS_ORDER = {"PASS": 0, "WARN": 1, "FAIL": 2}


# ---------------------------------------------------------------- simulator setup

def make_sim(seed=0, **config_kw):
    """PyFly with the bundled X8 config and parameters. config_kw overrides config keys."""
    sim = PyFly(config_kw=config_kw)
    sim.seed(seed)  # PyFly.seed() needs an int; seed(None) raises TypeError (see T7)
    return sim


def R_nb(roll, pitch, yaw):
    """Rotation matrix from body to NED (ZYX Euler angles)."""
    cf, sf = np.cos(roll), np.sin(roll)
    ct, st = np.cos(pitch), np.sin(pitch)
    cp, sp = np.cos(yaw), np.sin(yaw)
    return np.array([
        [ct * cp, sf * st * cp - cf * sp, cf * st * cp + sf * sp],
        [ct * sp, sf * st * sp + cf * cp, cf * st * sp - sf * cp],
        [-st, sf * ct, cf * ct],
    ])


def euler_to_quat(roll, pitch, yaw):
    """Quaternion (e0, e1, e2, e3) in PyFly's convention."""
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    ])


def quat_to_R_nb(q):
    """Body-to-NED rotation from a PyFly quaternion (same matrix PyFly uses for position)."""
    e0, e1, e2, e3 = q
    return np.array([
        [e1 ** 2 + e0 ** 2 - e2 ** 2 - e3 ** 2, 2 * (e1 * e2 - e3 * e0), 2 * (e1 * e3 + e2 * e0)],
        [2 * (e1 * e2 + e3 * e0), e2 ** 2 + e0 ** 2 - e1 ** 2 - e3 ** 2, 2 * (e2 * e3 - e1 * e0)],
        [2 * (e1 * e3 - e2 * e0), 2 * (e2 * e3 + e1 * e0), e3 ** 2 + e0 ** 2 - e1 ** 2 - e2 ** 2],
    ])


def initial_state(Va=VA_PAPER, alpha=0.0, beta=0.0, roll=0.0, pitch=None, yaw=0.0, alt=100.0,
                  wind=(0.0, 0.0, 0.0), elevator=0.0, aileron=0.0, throttle=0.0, north=0.0, east=0.0):
    """A fully specified PyFly reset state (nothing left to the random initialiser).

    PyFly's velocity_u/v/w are the *ground* velocity in body axes, so the wind is
    added here to make the initial *airspeed* exactly Va at (alpha, beta).
    Default pitch = alpha, i.e. level flight.
    """
    pitch = alpha if pitch is None else pitch
    v_air_b = Va * np.array([np.cos(alpha) * np.cos(beta), np.sin(beta), np.sin(alpha) * np.cos(beta)])
    v_b = v_air_b + R_nb(roll, pitch, yaw).T @ np.asarray(wind, dtype=float)
    # X8 has elevons: elevator e and aileron a map to right = e - a, left = e + a
    return {
        "roll": roll, "pitch": pitch, "yaw": yaw,
        "omega_p": 0.0, "omega_q": 0.0, "omega_r": 0.0,
        "position_n": north, "position_e": east, "position_d": -alt,
        "velocity_u": v_b[0], "velocity_v": v_b[1], "velocity_w": v_b[2],
        "wind": [float(w) for w in wind],
        "elevon_right": elevator - aileron, "elevon_left": elevator + aileron,
        "throttle": throttle,
    }


# ------------------------------------------------------------------------ trim

def forces_body(sim, quat, omega, vel_b, elevator, aileron, throttle, rudder=0.0):
    """Total body-frame force (including gravity) and moment, from PyFly's own model.

    Uses the private PyFly._forces, so it is exactly the force model the simulator
    integrates. Valid without turbulence (with turbulence it reads the current step).
    """
    return sim._forces(np.asarray(quat), list(omega), np.asarray(vel_b, dtype=float),
                       [elevator, aileron, rudder, throttle])


def gravity_body(sim, quat):
    e0, e1, e2, e3 = quat
    return sim.params["mass"] * sim.g * np.array([
        2 * (e1 * e3 - e2 * e0), 2 * (e2 * e3 + e1 * e0), e3 ** 2 + e0 ** 2 - e1 ** 2 - e2 ** 2])


def longitudinal_trim(sim, Va=VA_PAPER, gamma=0.0, x0=(0.05, 0.0, 0.3)):
    """Wings-level trim at airspeed Va and flight-path angle gamma (no wind).

    Solves f_x = f_z = M_y = 0 for (alpha, elevator, throttle). Throttle is left
    unbounded so callers can see when the requirement exceeds 1 (envelope limit).
    """
    from scipy.optimize import fsolve

    sim.wind.steady = [0.0, 0.0, 0.0]

    def residual(x):
        alpha, de, dt = x
        q = euler_to_quat(0.0, alpha + gamma, 0.0)
        v_b = Va * np.array([np.cos(alpha), 0.0, np.sin(alpha)])
        f, tau = forces_body(sim, q, (0, 0, 0), v_b, de, 0.0, dt)
        W = sim.params["mass"] * sim.g
        return [f[0] / W, f[2] / W, tau[1]]

    sol, info, ier, msg = fsolve(residual, x0, full_output=True)
    alpha, de, dt = sol
    return {"alpha": alpha, "pitch": alpha + gamma, "elevator": de, "throttle": dt,
            "gamma": gamma, "Va": Va, "converged": ier == 1,
            "residual": float(np.max(np.abs(residual(sol))))}


def full_trim(sim, Va=VA_PAPER):
    """Level, straight 6-DOF trim: solve all six force/moment equations.

    Unknowns: alpha, beta, roll, elevator, aileron, throttle. Needed because the
    propeller torque rolls the aircraft, so a wings-level trim drifts open-loop.
    """
    from scipy.optimize import least_squares

    lon = longitudinal_trim(sim, Va)
    sim.wind.steady = [0.0, 0.0, 0.0]
    W = sim.params["mass"] * sim.g

    def residual(x):
        alpha, beta, roll, de, da, dt = x
        q = euler_to_quat(roll, alpha, 0.0)  # pitch = alpha keeps the flight path ~level
        v_b = Va * np.array([np.cos(alpha) * np.cos(beta), np.sin(beta), np.sin(alpha) * np.cos(beta)])
        f, tau = forces_body(sim, q, (0, 0, 0), v_b, de, da, dt)
        return np.concatenate([f / W, tau])

    x0 = [lon["alpha"], 0.0, 0.0, lon["elevator"], 0.0, lon["throttle"]]
    sol = least_squares(residual, x0, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    alpha, beta, roll, de, da, dt = sol.x
    return {"alpha": alpha, "beta": beta, "roll": roll, "pitch": alpha, "elevator": de,
            "aileron": da, "throttle": dt, "Va": Va,
            "residual": float(np.max(np.abs(sol.fun)))}


def trim_state(sim, trim, alt=100.0, wind=(0.0, 0.0, 0.0), yaw=0.0, **kw):
    return initial_state(Va=trim["Va"], alpha=trim["alpha"], beta=trim.get("beta", 0.0),
                         roll=trim.get("roll", 0.0), pitch=trim["pitch"], yaw=yaw, alt=alt,
                         wind=wind, elevator=trim["elevator"], aileron=trim.get("aileron", 0.0),
                         throttle=trim["throttle"], **kw)


# --------------------------------------------------------------- control harness

def preload_pid(pid, trim):
    """Set the bundled PID's integrators so its first output equals the trim controls.

    The bundled PID has no feed-forward, so starting from zero integrators would
    command zero throttle and zero elevator on the first step.
    """
    pid.int_va = -trim["throttle"] / pid.k_i_V
    pid.int_pitch = -trim["elevator"] / pid.k_i_theta


class AltitudeHoldHarness:
    """Test harness: bundled PyFly PID inner loops + a simple altitude -> pitch PI(D) loop.

    Only for holding altitude in the phase-0 tests (e.g. sustained turns). The paper's
    real autopilot (course loop, eq. 15-17, altitude loop, state machine) is phase 1.
    """

    def __init__(self, sim, trim, alt_ref, va_ref=VA_PAPER, kp_h=0.03, ki_h=0.004, kd_h=0.06,
                 pitch_limit=np.radians(20)):
        self.pid = PIDController(sim.dt)
        preload_pid(self.pid, trim)
        self.dt = sim.dt
        self.theta_trim = trim["pitch"]
        self.alt_ref, self.va_ref = alt_ref, va_ref
        self.kp_h, self.ki_h, self.kd_h = kp_h, ki_h, kd_h
        self.pitch_limit = pitch_limit
        self.int_h = 0.0
        self.roll_ref = 0.0

    def action(self, sim):
        s = sim.state
        h = -s["position_d"].value
        # climb rate from NED ground velocity
        R = R_nb(s["roll"].value, s["pitch"].value, s["yaw"].value)
        h_dot = -(R @ np.array([s["velocity_u"].value, s["velocity_v"].value, s["velocity_w"].value]))[2]
        e_h = self.alt_ref - h
        self.int_h = np.clip(self.int_h + self.dt * e_h, -200, 200)
        theta_ref = self.theta_trim + self.kp_h * e_h + self.ki_h * self.int_h - self.kd_h * h_dot
        theta_ref = float(np.clip(theta_ref, -self.pitch_limit, self.pitch_limit))
        self.pid.set_reference(phi=self.roll_ref, theta=theta_ref, va=self.va_ref)
        return pid_action(self.pid, sim)


def pid_action(pid, sim):
    s = sim.state
    omega = [s["omega_p"].value, s["omega_q"].value, s["omega_r"].value]
    return pid.get_action(s["roll"].value, s["pitch"].value, s["Va"].value, omega)


# --------------------------------------------------------------------- logging

LOG_KEYS = ["position_n", "position_e", "position_d", "velocity_u", "velocity_v", "velocity_w",
            "roll", "pitch", "yaw", "omega_p", "omega_q", "omega_r", "Va", "alpha", "beta",
            "wind_n", "wind_e", "wind_d"]


def snapshot(sim):
    s = sim.state
    row = {k: float(s[k].value) for k in LOG_KEYS}
    row["quat"] = np.array(s["attitude"].quaternion, dtype=float)
    row["elevator"] = float(s["elevator"].value)
    row["aileron"] = float(s["aileron"].value)
    row["throttle"] = float(s["throttle"].value)
    return row


def run(sim, controller, duration, on_step=None):
    """Step the sim for `duration` seconds.

    controller(sim, k) -> action. on_step(sim, k) is called before each step (e.g. to
    change references). Returns a dict of arrays; index 0 is the initial state, so each
    array has n_steps + 1 rows. Stops early if PyFly reports a constraint violation.
    """
    n = int(round(duration / sim.dt))
    rows = [snapshot(sim)]
    terminated = None
    t0 = time.perf_counter()
    for k in range(n):
        if on_step is not None:
            on_step(sim, k)
        ok, info = sim.step(controller(sim, k))
        rows.append(snapshot(sim))
        if not ok:
            terminated = info
            break
    wall = time.perf_counter() - t0
    log = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    log["t"] = np.arange(len(rows)) * sim.dt
    log["terminated"] = terminated
    log["wall_time"] = wall
    return log


def ground_velocity_ned(log):
    """NED ground velocity from logged attitude and body-axis ground velocity."""
    v_b = np.stack([log["velocity_u"], log["velocity_v"], log["velocity_w"]], axis=1)
    return np.array([R_nb(r, p, y) @ v for r, p, y, v in zip(log["roll"], log["pitch"], log["yaw"], v_b)])


# ------------------------------------------------------------------- reporting

def result(test_id, name, status, summary, metrics=None, notes=None, figures=None):
    assert status in STATUS_ORDER
    return {"id": test_id, "name": name, "status": status, "summary": summary,
            "metrics": metrics or {}, "notes": notes or [], "figures": figures or []}


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def save_result(res):
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{res['id'].lower()}.json"
    path.write_text(json.dumps(to_jsonable(res), indent=2))
    return path


def print_result(res):
    print(f"[{res['status']}] {res['id']} {res['name']}: {res['summary']}")
    for k, v in res["metrics"].items():
        print(f"    {k}: {v}")
    for n in res["notes"]:
        print(f"    note: {n}")
