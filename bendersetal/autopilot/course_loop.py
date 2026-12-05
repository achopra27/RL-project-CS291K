"""Course loop (paper eq. 15-17): course error -> commanded course rate -> roll command.

    chi_dot_c = kp (chi_c - chi) + ki int(chi_c - chi)                         (15)
    phi_c     = atan(Vg chi_dot_c / (g cos zeta)),  zeta = chi - psi          (16, crab compensation)
    phi_c     = atan(Vg chi_dot_c / g)                                         (17, without)

With the coordinated-turn kinematics chi_dot ~ (g / Vg) phi, the Vg factors cancel and
the linearised loop is L(s) = (kp + ki/s) T_roll(s) / s. The gains are therefore
independent of ground speed and wind; with an ideal roll loop (T_roll = 1) the closed
loop is s^2 + kp s + ki, so kp = 2 zeta omega_n and ki = omega_n^2 (design_course_gains).
"""
from dataclasses import dataclass

import numpy as np

from .signals import wrap

G = 9.81
PHI_MAX = np.radians(45.0)      # bank limit (paper Table I); the planner uses 40 deg
PHI_CMD_MAX = np.radians(42.0)  # roll command limit: the roll loop overshoots a saturated
                                # command by ~3 deg (P3 150 deg step, V4 reversals), so 42 keeps
                                # actual bank within PHI_MAX
COS_ZETA_MIN = 0.5              # guard for eq. 16 when the crab angle is large (|zeta| > 60 deg)
REVERSAL_HYSTERESIS = np.radians(10.0)  # near +-180 deg keep the previous turn direction (V4)


@dataclass
class CourseGains:
    kp: float  # [1/s]
    ki: float  # [1/s^2]


def design_course_gains(omega_n, zeta=1.0):
    """PI gains for an ideal roll loop: closed loop s^2 + 2 zeta omega_n s + omega_n^2."""
    return CourseGains(kp=2 * zeta * omega_n, ki=omega_n ** 2)


def course_open_loop_tf(gains, roll_tf):
    """L(s) = (kp + ki/s) T_roll(s) / s, as a python-control TransferFunction."""
    import control as ct

    s = ct.tf("s")
    return ct.minreal((gains.kp + gains.ki / s) * roll_tf / s, verbose=False)


class CourseLoop:
    """Eq. 15 with eq. 16 (crab_compensation=True) or eq. 17, saturated at +-phi_max
    (default 42 deg, so the actual bank stays within the paper's 45 deg).

    Anti-windup: the integrator holds while phi_c is saturated in the direction of the
    error. The integrator is the paper's means of absorbing the eq. 16/17 model error
    (T3: PyFly's turns are 6-8% slower than g tan(phi) / Va).
    """

    def __init__(self, dt, gains, crab_compensation=True, phi_max=PHI_CMD_MAX,
                 reversal_hysteresis=REVERSAL_HYSTERESIS):
        self.dt, self.g = dt, gains
        self.crab_compensation = crab_compensation
        self.phi_max = phi_max
        self.reversal_hysteresis = reversal_hysteresis
        self.integral = 0.0
        self.prev_error = None
        self.last = {}

    def reset(self):
        self.integral = 0.0
        self.prev_error = None

    def _course_error(self, chi_c, chi):
        """Wrapped course error with turn-direction hysteresis near +-180 deg.

        At an exact reversal, measurement noise flips wrap(chi_c - chi) between +pi and
        -pi, so the roll command would reverse back and forth (V4). Within
        reversal_hysteresis of +-pi, the error keeps the sign of the previous step (its
        magnitude may then slightly exceed pi), so the turn continues in one direction.
        """
        error = wrap(chi_c - chi)
        p = self.prev_error
        if (p is not None and abs(error) > np.pi - self.reversal_hysteresis
                and np.sign(error) != np.sign(p) and abs(p) > np.pi / 2):
            error -= np.sign(error) * 2 * np.pi
        self.prev_error = error
        return error

    def _phi_from_rate(self, chi_dot, Vg, zeta):
        denom = G
        if self.crab_compensation:
            denom *= max(np.cos(zeta), COS_ZETA_MIN)
        return np.arctan(Vg * chi_dot / denom)

    def update(self, chi_c, chi, psi, Vg):
        """Roll command [rad] from commanded course chi_c, course chi, heading psi, ground speed Vg."""
        error = self._course_error(chi_c, chi)
        zeta = wrap(chi - psi)
        chi_dot_c = self.g.kp * error + self.g.ki * self.integral
        phi_unsat = self._phi_from_rate(chi_dot_c, Vg, zeta)
        phi_c = float(np.clip(phi_unsat, -self.phi_max, self.phi_max))
        saturated = abs(phi_unsat) > self.phi_max
        if not (saturated and np.sign(error) == np.sign(phi_unsat)):
            self.integral += self.dt * error
        self.last = {"chi_c": chi_c, "chi": chi, "error": error, "zeta": zeta, "Vg": Vg,
                     "chi_dot_c": chi_dot_c, "phi_c": phi_c, "saturated": saturated}
        return phi_c
