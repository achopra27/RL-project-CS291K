"""Longitudinal autopilot (Beard & McLain ch. 6): altitude and airspeed via pitch and throttle.

State machine on the altitude error e_h = h_c - h (Beard ch. 6.5, simplified: no
take-off zone, since every Benders scenario starts airborne):

    CLIMB    e_h >  hold_zone : full throttle, pitch holds airspeed (airspeed-with-pitch)
    DESCEND  e_h < -hold_zone : idle throttle, pitch holds airspeed
    HOLD     otherwise        : pitch holds altitude (altitude-with-pitch),
                                throttle holds airspeed (InnerLoops' airspeed loop)

Holding airspeed with pitch in the climb and descend zones is what keeps a large
altitude change from stalling or overspeeding the aircraft.

Linear designs (Beard ch. 6):
    altitude:  h ~ Va theta / s           -> kp = 2 zeta w / Va,        ki = w^2 / Va
    airspeed:  Va_dot ~ -aV1 Va - g theta -> kp = (aV1 - 2 zeta w) / g, ki = -w^2 / g
(the pitch loop's DC gain is 1 thanks to its integrator).

Mode switches are bumpless: the loop taking over has its integrator set so that its
output equals the last pitch command.
"""
from dataclasses import dataclass
from enum import Enum

import numpy as np

from .inner_loops import LoopGains, _PID

G = 9.81


class Mode(Enum):
    CLIMB = "climb"
    DESCEND = "descend"
    HOLD = "hold"


def design_altitude_gains(Va, omega_n, zeta=1.0):
    return LoopGains(kp=2 * zeta * omega_n / Va, ki=omega_n ** 2 / Va, kd=0.0)


def design_airspeed_pitch_gains(omega_n, zeta=1.0, a_V1=0.0):
    return LoopGains(kp=(a_V1 - 2 * zeta * omega_n) / G, ki=-omega_n ** 2 / G, kd=0.0)


@dataclass
class LongitudinalConfig:
    hold_zone: float = 10.0                       # [m]
    theta_min: float = float(np.radians(-20.0))
    theta_max: float = float(np.radians(25.0))
    throttle_climb: float = 1.0
    throttle_descend: float = 0.0


class LongitudinalLoop:
    """Altitude/airspeed -> (theta_c, throttle_c). throttle_c is None in HOLD (InnerLoops'
    airspeed loop sets the throttle there)."""

    def __init__(self, dt, theta_trim, altitude_gains, airspeed_pitch_gains, config=None):
        self.cfg = config or LongitudinalConfig()
        self.altitude = _PID(altitude_gains, dt, u_ff=theta_trim)
        self.airspeed = _PID(airspeed_pitch_gains, dt, u_ff=theta_trim)
        self.mode = None
        self.theta_c = theta_trim
        self.last = {}

    def reset(self):
        self.altitude.reset()
        self.airspeed.reset()
        self.mode = None

    def _select_mode(self, e_h):
        if e_h > self.cfg.hold_zone:
            return Mode.CLIMB
        if e_h < -self.cfg.hold_zone:
            return Mode.DESCEND
        return Mode.HOLD

    def update(self, h_c, h, va_c, va):
        e_h, e_v = h_c - h, va_c - va
        mode = self._select_mode(e_h)
        if mode != self.mode:  # bumpless: the new loop starts from the last pitch command
            if mode == Mode.HOLD:
                self.altitude.track(self.theta_c, e_h)
            else:
                self.airspeed.track(self.theta_c, e_v)
            self.mode = mode
        lo, hi = self.cfg.theta_min, self.cfg.theta_max
        if mode == Mode.HOLD:
            self.theta_c = self.altitude.update(e_h, 0.0, lo, hi)
            throttle_c = None
        else:
            self.theta_c = self.airspeed.update(e_v, 0.0, lo, hi)
            throttle_c = self.cfg.throttle_climb if mode == Mode.CLIMB else self.cfg.throttle_descend
        self.last = {"mode": mode.value, "h_c": h_c, "e_h": e_h, "e_v": e_v,
                     "theta_c": self.theta_c, "throttle_c": throttle_c}
        return self.theta_c, throttle_c
