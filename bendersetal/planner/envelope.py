"""Flight envelope for planning ([4] eq. 4-6, [5] eq. 3-7, Schopferer & Pfeifer eq. 9-11).

For steady flight at airspeed V_A, bank phi and air-path inclination gamma:
    n   = cos(gamma) / cos(phi)                                              ([4] eq. 4)
    C_L = 2 W cos(gamma) / (rho V_A^2 S cos(phi))                            ([4] eq. 5)
    eta P = rho/2 V_A^3 S C_D0 + 2 W^2 cos^2(gamma) / (pi e A rho V_A S cos^2(phi))
            + W V_A sin(gamma)                                               ([4] eq. 6)
feasible if |n| <= n_max, C_L <= C_L,max and 0 <= P <= P_max.

Parameters: Table I's airframe (S, m, AR, C_D0, e, n_max), but the propulsive power and
C_L,max measured in PyFly (phase-0 T2): eta * P_max = 194.6 W at 15 m/s (Table I: 240 W),
C_L,max = 0.895 (Table I: 1.0987). With these, eq. 6 gives the climb limit PyFly actually
has; with Table I's values it would plan climbs PyFly can't fly (T2: 26.0 vs 20.3 deg).

power_margin < 1 plans with a fraction of the available power (S&P plan with "a safe
subset of the capabilities"), leaving the autopilot room to correct.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

G, RHO = 9.81, 1.225


@dataclass
class Envelope:
    Va: float = 15.0
    mass: float = 3.36          # Table I
    S: float = 0.75             # Table I
    AR: float = 5.88            # Table I
    CD0: float = 0.0102         # Table I (matches PyFly)
    e: float = 0.9              # Table I
    n_max: float = 2.0          # Table I
    CL_max: float = 0.895       # PyFly (T2); Table I 1.0987
    eta_P_max: float = 194.6    # [W] PyFly full throttle at 15 m/s (T2); Table I 0.8 * 300 W
    power_margin: float = 0.85

    @property
    def W(self):
        return self.mass * G

    def power_required(self, gamma, phi):
        """eta * P needed at air-path inclination gamma and bank phi ([4] eq. 6) [W]."""
        V, S = self.Va, self.S
        return (0.5 * RHO * V ** 3 * S * self.CD0
                + 2 * self.W ** 2 * np.cos(gamma) ** 2 / (np.pi * self.e * self.AR * RHO * V * S * np.cos(phi) ** 2)
                + self.W * V * np.sin(gamma))

    def load_factor(self, gamma, phi):
        return np.cos(gamma) / np.cos(phi)

    def lift_coefficient(self, gamma, phi):
        return 2 * self.W * np.cos(gamma) / (RHO * self.Va ** 2 * self.S * np.cos(phi))

    def feasible(self, gamma, phi, margin=True):
        P_avail = self.eta_P_max * (self.power_margin if margin else 1.0)
        P = self.power_required(gamma, phi)
        return bool(abs(self.load_factor(gamma, phi)) <= self.n_max
                    and self.lift_coefficient(gamma, phi) <= self.CL_max
                    and 0.0 <= P <= P_avail)

    def gamma_max(self, phi=0.0, margin=True):
        """Steepest feasible air-path climb [rad] at bank phi (power-limited)."""
        P_avail = self.eta_P_max * (self.power_margin if margin else 1.0)
        f = lambda g: self.power_required(g, phi) - P_avail  # noqa: E731
        if f(0.0) > 0:
            return 0.0
        return float(brentq(f, 0.0, np.radians(60.0)))

    def gamma_min(self, phi=0.0):
        """Steepest feasible descent [rad] at bank phi: idle power (P >= 0)."""
        f = lambda g: self.power_required(g, phi)  # noqa: E731
        return float(brentq(f, -np.radians(60.0), 0.0))

    def turn_rate(self, phi):
        """Air-relative heading rate of a coordinated turn [rad/s] (S&P eq. 5)."""
        return G * np.tan(phi) / self.Va
