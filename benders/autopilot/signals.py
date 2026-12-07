"""Signals the autopilot needs, derived from PaperPyFly state (phase-0 T5).

PyFly's velocity_u/v/w are the *ground* velocity in body axes, so the NED ground
velocity is R_nb @ [u, v, w], with R_nb from the attitude quaternion.
"""
import numpy as np


def wrap(angle):
    """Wrap an angle to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def R_nb_from_quat(q):
    """Body-to-NED rotation from a PyFly quaternion (e0, e1, e2, e3)."""
    e0, e1, e2, e3 = q
    return np.array([
        [e1 ** 2 + e0 ** 2 - e2 ** 2 - e3 ** 2, 2 * (e1 * e2 - e3 * e0), 2 * (e1 * e3 + e2 * e0)],
        [2 * (e1 * e2 + e3 * e0), e2 ** 2 + e0 ** 2 - e1 ** 2 - e3 ** 2, 2 * (e2 * e3 - e1 * e0)],
        [2 * (e1 * e3 - e2 * e0), 2 * (e2 * e3 + e1 * e0), e3 ** 2 + e0 ** 2 - e1 ** 2 - e2 ** 2],
    ])


def ground_velocity_ned(state):
    s = state
    v_b = np.array([s["velocity_u"].value, s["velocity_v"].value, s["velocity_w"].value])
    return R_nb_from_quat(np.asarray(s["attitude"].value)) @ v_b


def course_and_ground_speed(state):
    """(chi, Vg): course from the horizontal ground velocity, and its magnitude."""
    v = ground_velocity_ned(state)
    return float(np.arctan2(v[1], v[0])), float(np.hypot(v[0], v[1]))


def altitude_and_rate(state):
    """(h, h_dot) [m, m/s], altitude positive up."""
    v = ground_velocity_ned(state)
    return float(-state["position_d"].value), float(-v[2])
