"""Guidance: waypoints + aircraft state -> (chi_c, h_c, Va_c) for the Autopilot (paper §IV-1, IV-2)."""
import numpy as np

from ..autopilot import altitude_and_rate, course_and_ground_speed
from .path_following import (
    LOS_DISTANCE,
    commanded_altitude,
    cross_track_error,
    los_course,
)
from .path_manager import LOOK_AHEAD_TIME, PathManager


class Guidance:
    def __init__(self, waypoints, va_c=15.0, los_distance=LOS_DISTANCE, look_ahead_time=LOOK_AHEAD_TIME):
        self.manager = PathManager(waypoints, look_ahead_time)
        self.va_c = va_c
        self.los_distance = los_distance
        self.last = {}

    @property
    def finished(self):
        return self.manager.finished

    def reset(self):
        self.manager.reset()

    def command(self, state):
        """state: PyFly state or Sensors.measure() output. Returns (chi_c, h_c, va_c)."""
        p = np.array([state["position_n"].value, state["position_e"].value, state["position_d"].value])
        _, Vg = course_and_ground_speed(state)
        m = self.manager
        i = m.update(p)
        r, q, chi_p = m.wp[i], m.q[i], m.chi_seg[i]
        e_py = cross_track_error(p, r, chi_p)
        chi_d = m.chi_d(p, Vg)
        chi_c = los_course(chi_d, e_py, self.los_distance)
        h_c = commanded_altitude(p, r, q)
        h, _ = altitude_and_rate(state)
        self.last = {"segment": i, "e_py": e_py, "chi_p": float(chi_p), "chi_d": chi_d, "chi_c": chi_c,
                     "h_c": h_c, "e_h": h_c - h, "finished": m.finished}
        return chi_c, h_c, self.va_c
