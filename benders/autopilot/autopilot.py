"""The paper's autopilot: commanded course, altitude and airspeed -> [elevator, aileron, throttle].

Assembles the phase-1 loops with the gains chosen in P2-P4 (PLAN.md, "Phase 1 results"):
    CourseLoop        eq. 15 + eq. 16/17     -> phi_c
    LongitudinalLoop  Beard ch. 6.5          -> theta_c, throttle override
    InnerLoops        roll, pitch, airspeed  -> actuator commands
"""
import numpy as np

from .course_loop import CourseLoop, design_course_gains
from .inner_loops import InnerLoops, design_roll_gains
from .longitudinal import (
    LongitudinalConfig,
    LongitudinalLoop,
    design_airspeed_pitch_gains,
    design_altitude_gains,
)
from .signals import altitude_and_rate, course_and_ground_speed

VA_DESIGN = 15.0
COURSE_OMEGA_N, COURSE_ZETA = 0.32, 1.0        # P3
ALT_OMEGA_N, ALT_ZETA = 0.3, 1.0               # P4
VA_PITCH_OMEGA_N, VA_PITCH_ZETA = 0.6, 1.0     # P4


class Autopilot:
    """trim: dict from phase0/common.full_trim. crab_compensation selects eq. 16 (True) or eq. 17."""

    def __init__(self, dt, params, trim, crab_compensation=True, va_design=VA_DESIGN,
                 course_gains=None, altitude_gains=None, airspeed_pitch_gains=None, longitudinal_config=None):
        roll_gains, _ = design_roll_gains(params, va_design)
        self.inner = InnerLoops(dt, trim, roll_gains)
        self.course = CourseLoop(dt, course_gains or design_course_gains(COURSE_OMEGA_N, COURSE_ZETA),
                                 crab_compensation=crab_compensation)
        self.longitudinal = LongitudinalLoop(
            dt, trim["pitch"],
            altitude_gains or design_altitude_gains(va_design, ALT_OMEGA_N, ALT_ZETA),
            airspeed_pitch_gains or design_airspeed_pitch_gains(VA_PITCH_OMEGA_N, VA_PITCH_ZETA),
            longitudinal_config or LongitudinalConfig())
        self.last = {}

    def reset(self):
        self.inner.reset()
        self.course.reset()
        self.longitudinal.reset()

    def action(self, state, chi_c, h_c, va_c):
        chi, Vg = course_and_ground_speed(state)
        h, _ = altitude_and_rate(state)
        phi_c = self.course.update(chi_c, chi, state["yaw"].value, Vg, phi=state["roll"].value)
        theta_c, throttle_c = self.longitudinal.update(h_c, h, va_c, state["Va"].value)
        u = self.inner.action(state, phi_c, theta_c, va_c, throttle_c=throttle_c)
        self.last = {"chi": chi, "Vg": Vg, "h": h, "chi_c": chi_c, "h_c": h_c, "va_c": va_c,
                     "phi_c": phi_c, "theta_c": theta_c, "zeta": self.course.last["zeta"],
                     "mode": self.longitudinal.mode.value, "u": np.array(u),
                     "course_integral": self.course.integral,
                     "altitude_integral": self.longitudinal.altitude.integral,
                     "airspeed_pitch_integral": self.longitudinal.airspeed.integral,
                     "roll_integral": self.inner.roll.integral,
                     "pitch_integral": self.inner.pitch.integral,
                     "throttle_integral": self.inner.airspeed.integral}
        return u
