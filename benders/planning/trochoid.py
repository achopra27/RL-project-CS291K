"""Turns in uniform wind (Benders eq. 1-2, Schopferer & Pfeifer eq. 12-13).

Coordinates are (north, east); headings and courses are measured clockwise from north.
A coordinated turn at constant airspeed and bank has a constant air-relative heading
rate psi_dot (> 0 right, < 0 left). In wind w = (w_n, w_e) the ground track is a trochoid:

    N(t) = N0 + Va/psi_dot (sin(psi0 + psi_dot t) - sin(psi0)) + w_n t
    E(t) = E0 - Va/psi_dot (cos(psi0 + psi_dot t) - cos(psi0)) + w_e t
"""
import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def ground_velocity(psi, Va, wind):
    return np.array([Va * np.cos(psi) + wind[0], Va * np.sin(psi) + wind[1]])


def course_of_heading(psi, Va, wind):
    v = ground_velocity(psi, Va, wind)
    return float(np.arctan2(v[1], v[0]))


def heading_for_course(chi, Va, wind):
    """Air heading that makes good ground course chi (wind triangle).

    The crab angle zeta = chi - psi satisfies Va sin(zeta) = w . r with r the unit vector
    right of the track, so psi = chi - asin(w . r / Va). Needs |w . r| < Va.
    """
    r = np.array([-np.sin(chi), np.cos(chi)])
    w_cross = float(np.asarray(wind)[:2] @ r)
    if abs(w_cross) >= Va:
        raise ValueError(f"crosswind {w_cross:.2f} m/s >= airspeed: course {np.degrees(chi):.1f} deg unflyable")
    return float(chi - np.arcsin(w_cross / Va))


def ground_speed_on_course(chi, Va, wind):
    psi = heading_for_course(chi, Va, wind)
    return float(np.linalg.norm(ground_velocity(psi, Va, wind)))


def trochoid_position(t, psi0, psi_dot, Va, wind):
    """Displacement (N, E) after time t (scalar or array) from the turn start."""
    t = np.asarray(t, dtype=float)
    k = Va / psi_dot
    dn = k * (np.sin(psi0 + psi_dot * t) - np.sin(psi0)) + wind[0] * t
    de = -k * (np.cos(psi0 + psi_dot * t) - np.cos(psi0)) + wind[1] * t
    return np.stack([dn, de], axis=-1)


def turn(chi_in, chi_out, direction, psi_dot_abs, Va, wind, extra_turns=0):
    """A turn from ground course chi_in to chi_out.

    direction: +1 right, -1 left. extra_turns: additional full 360 deg heading changes
    (inserted loops). Returns dict with heading change dpsi, duration T, displacement Q
    (N, E) from start to end, the start heading psi0 and the signed rate psi_dot.
    """
    psi_in = heading_for_course(chi_in, Va, wind)
    psi_out = heading_for_course(chi_out, Va, wind)
    dpsi = (direction * (psi_out - psi_in)) % (2 * np.pi)
    dpsi += 2 * np.pi * extra_turns
    psi_dot = direction * psi_dot_abs
    T = dpsi / psi_dot_abs
    Q = trochoid_position(T, psi_in, psi_dot, Va, wind)
    return {"psi0": psi_in, "psi_dot": psi_dot, "dpsi": float(dpsi), "T": float(T), "Q": Q}
