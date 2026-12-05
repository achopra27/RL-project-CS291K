"""Inner loops of the paper's autopilot (Beard & McLain ch. 6): roll, pitch and airspeed.

Outputs PyFly's command vector [elevator, aileron, throttle] for PaperPyFly.step().

Roll (retuned, PLAN.md "Phase 1"):
    The roll axis is modelled as phi/delta_a = a_phi2 / (s (s + a_phi1)) (Beard eq. 5.26).
    For PyFly's X8 at 15 m/s, a_phi1 ~ 25.5 and a_phi2 ~ 106: the airframe's own roll
    damping is already high. The bundled PID adds k_d = 0.5 (another ~53 of damping),
    which pushes the dominant closed-loop pole to ~-1.4 rad/s and gives the 2.4 s rise
    found in phase-0 T4. The retune keeps k_d small and places the dominant pole
    directly (see design_roll_gains), then adds an integrator a decade slower.

    PyFly's X8 inertia tensor is not physically realisable (J_xz = 0.93; see
    sim/pyfly_paper.py), so aileron input yaws the aircraft almost as hard as it rolls
    it, and fast rolls excite a lightly damped dutch roll (period ~1.6 s, no rudder).
    The phase-1 sweep (PLAN.md, "Phase 1 results") found sideslip grows with roll speed
    whatever the loop structure. Setpoint weighting, sideslip feedback and washed-out
    yaw-rate feedback were tried and rejected: too slow, not measurable on the paper's
    sensor suite, or destabilising. Chosen design: dominant pole 6 rad/s, k_d = 0.05,
    plus a first-order lag (tau = 0.3 s) on the roll command, which trims the overshoot
    from 22% to ~11% while keeping the rise time under 0.5 s. The lag sits inside the
    course loop, so the course-loop design must include it.

Pitch and airspeed keep PyFly's bundled gains (T4: pitch is fast enough), but start
from trim feed-forward instead of pre-loaded integrators.

All loops use conditional integration (no integration while the output is saturated
in the direction of the error). The aileron limit accounts for elevon mixing: the X8's
elevons are right = e - a and left = e + a, each limited to [-30, 35] deg, so the
aileron authority left over depends on the elevator command. The elevator is limited to
[-20, 25] deg so that at least 10 deg of aileron always remains (AILERON_RESERVE).
"""
from dataclasses import dataclass

import numpy as np

ELEVON_MIN, ELEVON_MAX = np.radians(-30.0), np.radians(35.0)
AILERON_MAX = np.radians(30.0)
# Aileron authority kept in reserve on the shared elevons: the elevator command is limited
# so that at least AILERON_RESERVE of aileron always remains. Without it, a saturated pitch
# loop (+35 deg elevator) left zero aileron and roll went uncontrolled (guidance tests).
AILERON_RESERVE = np.radians(10.0)
ELEVATOR_MIN, ELEVATOR_MAX = ELEVON_MIN + AILERON_RESERVE, ELEVON_MAX - AILERON_RESERVE


@dataclass
class LoopGains:
    kp: float
    ki: float
    kd: float


# PyFly's bundled pitch and airspeed gains (pyfly/pid_controller.py), in the sign
# convention used below (error = reference - measurement).
PITCH_GAINS = LoopGains(kp=-4.0, ki=-0.75, kd=-0.1)  # positive elevator -> nose down
AIRSPEED_GAINS = LoopGains(kp=0.5, ki=0.1, kd=0.0)
BUNDLED_ROLL_GAINS = LoopGains(kp=1.0, ki=0.0, kd=0.5)


def roll_plant(params, Va, rho=1.225):
    """(a_phi1, a_phi2) of the roll transfer function at airspeed Va (Beard eq. 5.26)."""
    Jx, Jz, Jxz = params["Jx"], params["Jz"], params["Jxz"]
    gamma = Jx * Jz - Jxz ** 2
    g3, g4 = Jz / gamma, Jxz / gamma
    C_p_p = g3 * params["C_l_p"] + g4 * params["C_n_p"]
    C_p_da = g3 * params["C_l_delta_a"] + g4 * params["C_n_delta_a"]
    q_bar_Sb = 0.5 * rho * Va ** 2 * params["S_wing"] * params["b"]
    a1 = -q_bar_Sb * C_p_p * params["b"] / (2 * Va)
    a2 = q_bar_Sb * C_p_da
    return a1, a2


ROLL_POLE, ROLL_KD, ROLL_CMD_TAU = 6.0, 0.05, 0.3  # phase-1 choice, see module docstring


def design_roll_gains(params, Va=15.0, rho=1.225, pole=ROLL_POLE, kd=ROLL_KD, integrator_ratio=0.1):
    """Roll PID gains that put the dominant closed-loop pole at -pole rad/s.

    With PD control the closed loop is s^2 + (a1 + a2 kd) s + a2 kp. For a fixed kd, the
    slower root equals -pole when kp = pole (a1 + a2 kd - pole) / a2. (Beard's
    omega_n/zeta formula would need a negative kd here, because a1 is large.) The
    integrator zero is placed integrator_ratio * pole, a decade below the dominant pole,
    so it only removes steady-state error.
    """
    a1, a2 = roll_plant(params, Va, rho)
    c = a1 + a2 * kd
    if pole >= c / 2:
        raise ValueError(f"pole {pole} not reachable as the slow real root (max {c / 2:.2f} for kd={kd})")
    kp = pole * (c - pole) / a2
    ki = kp * integrator_ratio * pole
    return LoopGains(kp=kp, ki=ki, kd=kd), (a1, a2)


def roll_closed_loop_tf(gains, a1, a2, roll_cmd_tau=ROLL_CMD_TAU):
    """Linear phi/phi_c of the roll loop: PI on the error, rate damping kd*p, command lag.

    Omits the dutch roll, so it underestimates overshoot (PLAN.md, "Phase 1 results").
    Returns a python-control TransferFunction.
    """
    import control as ct

    s = ct.tf("s")
    plant = a2 / (s * (s + a1))
    inner = ct.feedback(plant, gains.kd * s)
    loop = ct.feedback((gains.kp + gains.ki / s) * inner, 1)
    if roll_cmd_tau > 0:
        loop = loop / (roll_cmd_tau * s + 1)
    return ct.minreal(loop, verbose=False)


class _PID:
    """PID with feed-forward, output limits and conditional-integration anti-windup.

    u = u_ff + kp e + ki int(e) - kd rate, with e = reference - measurement. `rate` is
    the measured derivative (body rate), not the derivative of the error.
    """

    def __init__(self, gains, dt, u_ff=0.0):
        self.g, self.dt, self.u_ff = gains, dt, u_ff
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def track(self, u, error, rate=0.0):
        """Set the integrator so the loop's output would equal u now (bumpless transfer).

        Used while another source drives the output (e.g. full throttle in the climb
        zone), so the loop takes over without a jump.
        """
        g = self.g
        if g.ki != 0:
            self.integral = (u - self.u_ff - g.kp * error + g.kd * rate) / g.ki

    def update(self, error, rate, u_min, u_max):
        g = self.g
        u_unsat = self.u_ff + g.kp * error + g.ki * self.integral - g.kd * rate
        u = float(np.clip(u_unsat, u_min, u_max))
        # integrate unless saturated and the integral would push further into the limit
        push = g.ki * error
        if not ((u_unsat > u_max and push > 0) or (u_unsat < u_min and push < 0)):
            self.integral += self.dt * error
        return u


class InnerLoops:
    """Roll -> aileron, pitch -> elevator, airspeed -> throttle.

    trim: dict from phase0/common.full_trim (elevator, aileron, throttle) used as
    feed-forward. roll_gains: LoopGains, e.g. from design_roll_gains().
    roll_cmd_tau: time constant [s] of the first-order lag on the roll command
    (0 disables it).
    """

    def __init__(self, dt, trim, roll_gains, pitch_gains=PITCH_GAINS, airspeed_gains=AIRSPEED_GAINS,
                 roll_cmd_tau=ROLL_CMD_TAU):
        self.dt = dt
        self.roll = _PID(roll_gains, dt, u_ff=trim.get("aileron", 0.0))
        self.pitch = _PID(pitch_gains, dt, u_ff=trim["elevator"])
        self.airspeed = _PID(airspeed_gains, dt, u_ff=trim["throttle"])
        self.roll_cmd_tau = roll_cmd_tau
        self.phi_c_filtered = None
        self.last = {}

    def reset(self):
        for loop in (self.roll, self.pitch, self.airspeed):
            loop.reset()
        self.phi_c_filtered = None

    def _shape_roll(self, phi_c, phi):
        if self.roll_cmd_tau <= 0:
            return phi_c
        if self.phi_c_filtered is None:
            self.phi_c_filtered = phi  # start from the current bank: no initial jump
        self.phi_c_filtered += self.dt / self.roll_cmd_tau * (phi_c - self.phi_c_filtered)
        return self.phi_c_filtered

    @staticmethod
    def aileron_limit(elevator):
        """Largest |aileron| that keeps both elevons within limits for this elevator."""
        return float(max(0.0, min(AILERON_MAX, ELEVON_MAX - elevator, elevator - ELEVON_MIN)))

    def action(self, state, phi_c, theta_c, va_c, throttle_c=None):
        """state: PaperPyFly.state (or anything with the same keys and .value).

        throttle_c: if given, overrides the airspeed loop (climb/descent zones of the
        longitudinal state machine); the airspeed loop tracks it for a bumpless return.
        """
        s = state
        phi, theta, va = s["roll"].value, s["pitch"].value, s["Va"].value
        p, q = s["omega_p"].value, s["omega_q"].value

        # elevator first: the aileron authority depends on it
        d_e = self.pitch.update(theta_c - theta, q, ELEVATOR_MIN, ELEVATOR_MAX)
        a_lim = self.aileron_limit(d_e)
        phi_ref = self._shape_roll(phi_c, phi)
        d_a = self.roll.update(phi_ref - phi, p, -a_lim, a_lim)
        if throttle_c is None:
            d_t = self.airspeed.update(va_c - va, 0.0, 0.0, 1.0)
        else:
            d_t = float(np.clip(throttle_c, 0.0, 1.0))
            self.airspeed.track(d_t, va_c - va)

        self.last = {"phi_c": phi_c, "phi_ref": phi_ref, "theta_c": theta_c, "va_c": va_c,
                     "elevator": d_e, "aileron": d_a, "throttle": d_t, "aileron_limit": a_lim}
        return np.array([d_e, d_a, d_t])
