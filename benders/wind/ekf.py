"""Wind velocity and lift-coefficient EKF of Wenz, Johansen & Cristofaro (ICUAS 2016) [26].

Estimator stage (b) in PLAN.md. Symbols as in [26] (§II-IV; equation numbers in brackets).

State x = [u_s, v_s, w_s, u_t, v_t, w_t, C_L0, C_La, gamma]: steady wind v_s and turbulent
wind v_t (NED), lift coefficients, pitot scale factor.

Inputs (per step): ground velocity in body axes v^b, rotation R_n^b (NED -> body), measured
longitudinal relative airspeed u_r^m (the pitot; we use the measured airspeed V_a^m), and
altitude h (for the Dryden length scales).

Model:
  v_bar_r = v^b - R v_s,  Va_bar = ||v_bar_r||                                   [20-21]
  v_r = v^b - R (v_s + v_t),  alpha = atan(w_r / u_r)                             [3-4]
  prediction: v_s, C_L0, C_La, gamma constant; v_t,k = v_t,k-1 - dT Va_bar/L v_t  [23-24]
  measurement z = [f_z, u^b]:
    h(x) = [-K Va_bar^2 (C_L0 + C_La alpha),  d1^T R (v_s + v_t) + gamma u_r^m]   [35]
  with K = rho S / (2 m).
  Dryden length scales and intensities from altitude h and ground wind V_wG     [16-19]
  (the feet-based constants of MIL-F-8785C, converted with h in metres).
  Process noise Q = diag(a_us, a_vs, a_ws, a_ut s_u sqrt(2 dT Va/L_u), ...,
                         a_CL0, a_CLa, a_gamma) dT^2                              [33]

Tuning. tuning="paper" uses [26] eq. 53-57 (x0, P0, a, R = diag(1, 0.6)). Transplanted
to PyFly it does not converge: P0 = 1e-2 on the steady wind (a prior of sigma = 0.1 m/s,
i.e. "no wind") with ~1e-11 process noise freezes v_s, while the turbulent-wind noise
500 sigma sqrt(2 dT V/L) dT^2 is large at a 0.1 s step, so v_t absorbs the whole wind
(and its spurious vertical part corrupts C_La); P0 = 1e-5 pins C_L0 near 0 although
PyFly's is 0.087. tuning="retuned" (default) keeps [26]'s model and frequency separation
but uses physically consistent noise: steady-wind prior sigma 5 m/s (horizontal) and
0.2 m/s (vertical) with a slow random walk; the exact discrete Dryden noise
sigma^2 (1 - exp(-2 dT Va/L)) on v_t; C_L0 prior sigma 0.1. A looser vertical prior
(1 m/s) let a spurious -1.4 m/s steady vertical wind trade off against the lift
coefficients (in level flight alpha hardly changes, so they aren't separable).

Jacobians are computed by central finite differences rather than transcribing [26]'s
analytic ones (eq. 25-46): the filter is the same and there is less to get wrong.
"""
import numpy as np

RHO = 1.225
FT = 0.3048

X0 = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=float)                                  # [53]
P0 = np.diag([1e-2, 1e-2, 1e-4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-1, 1e-8])                    # [54]
A_Q = np.array([1e-7, 1e-7, 1e-10, 5e2, 5e2, 2e2, 1e-6, 1e-10, 1e-15])                  # [55]
R_MEAS = np.diag([1.0, 0.6])                                                              # [56]


def dryden_parameters(h, V_wG):
    """Length scales L_u, L_v, L_w [m] and intensities sigma_u, sigma_v, sigma_w [m/s].

    MIL-F-8785C low-altitude model ([26] eq. 16-19), evaluated in feet and converted.
    """
    h_ft = max(h, 3.0) / FT
    L_u = h_ft / (0.177 + 0.000823 * h_ft) ** 1.2 * FT
    L_w = h_ft * FT
    sigma_w = 0.1 * V_wG
    sigma_u = sigma_w / (0.177 + 0.000823 * h_ft) ** 0.4
    return np.array([L_u, L_u, L_w]), np.array([sigma_u, sigma_u, sigma_w])


# re-tuned for PyFly (see module docstring)
P0_RETUNED = np.diag([25.0, 25.0, 0.04, 1e-2, 1e-2, 1e-2, 1e-2, 1e-1, 1e-6])
Q_STEADY_RETUNED = np.array([0.02, 0.02, 0.002]) ** 2   # random-walk density [(m/s)^2 / s]
Q_CL_RETUNED = np.array([1e-8, 1e-8, 1e-12])             # C_L0, C_La, gamma [1/s]


class WindEKF:
    """EKF of [26]. step(v_b, R_bn, u_rm, h, f_z_meas) once per filter period dT.

    R_bn: rotation NED -> body (R_n^b in [26]). tuning: "retuned" (default) or "paper".
    """

    def __init__(self, dt, mass, S, V_wG=5.0, tuning="retuned", x0=X0, R=R_MEAS):
        if tuning not in ("retuned", "paper"):
            raise ValueError("tuning must be 'retuned' or 'paper'")
        self.dt = dt
        self.K = RHO * S / (2 * mass)
        self.V_wG = V_wG
        self.tuning = tuning
        self.x = np.array(x0, dtype=float)
        self.P = np.array(P0 if tuning == "paper" else P0_RETUNED, dtype=float)
        self.a_q = A_Q.copy()
        self.R = np.asarray(R, dtype=float)
        self.last = {}

    # ---------------------------------------------------------------- model
    def _va_bar(self, x, v_b, R_bn):
        return float(np.linalg.norm(v_b - R_bn @ x[0:3]))

    def f(self, x, v_b, R_bn, h):
        L, _ = dryden_parameters(h, self.V_wG)
        va = self._va_bar(x, v_b, R_bn)
        xn = x.copy()
        xn[3:6] = x[3:6] - self.dt * va / L * x[3:6]
        return xn

    def h(self, x, v_b, R_bn, u_rm):
        v_r = v_b - R_bn @ (x[0:3] + x[3:6])
        alpha = np.arctan2(v_r[2], v_r[0])
        va_bar = self._va_bar(x, v_b, R_bn)
        f_z = -self.K * va_bar ** 2 * (x[6] + x[7] * alpha)
        u_b = (R_bn @ (x[0:3] + x[3:6]))[0] + x[8] * u_rm
        return np.array([f_z, u_b])

    def Q(self, x, v_b, R_bn, h):
        L, sigma = dryden_parameters(h, self.V_wG)
        va = self._va_bar(x, v_b, R_bn)
        if self.tuning == "paper":                                              # [33]
            q = self.a_q.copy()
            q[3:6] *= sigma * np.sqrt(2 * self.dt * va / L)
            return np.diag(q) * self.dt ** 2
        q = np.empty(9)
        q[0:3] = Q_STEADY_RETUNED * self.dt
        q[3:6] = sigma ** 2 * (1.0 - np.exp(-2.0 * self.dt * va / L))           # exact discrete Dryden
        q[6:9] = Q_CL_RETUNED * self.dt
        return np.diag(q)

    @staticmethod
    def _jacobian(fun, x, eps=1e-6):
        y0 = fun(x)
        J = np.zeros((len(y0), len(x)))
        for i in range(len(x)):
            d = np.zeros_like(x)
            d[i] = eps
            J[:, i] = (fun(x + d) - fun(x - d)) / (2 * eps)
        return J

    # ---------------------------------------------------------------- filter
    def step(self, v_b, R_bn, u_rm, h, f_z_meas):
        v_b = np.asarray(v_b, dtype=float)
        # predict
        F = self._jacobian(lambda x: self.f(x, v_b, R_bn, h), self.x)
        x_pred = self.f(self.x, v_b, R_bn, h)
        P_pred = F @ self.P @ F.T + self.Q(self.x, v_b, R_bn, h)
        # update with z = [f_z, u^b]
        z = np.array([f_z_meas, v_b[0]])
        H = self._jacobian(lambda x: self.h(x, v_b, R_bn, u_rm), x_pred)
        innov = z - self.h(x_pred, v_b, R_bn, u_rm)
        S = H @ P_pred @ H.T + self.R
        Kg = P_pred @ H.T @ np.linalg.inv(S)
        self.x = x_pred + Kg @ innov
        I_KH = np.eye(len(self.x)) - Kg @ H
        self.P = I_KH @ P_pred @ I_KH.T + Kg @ self.R @ Kg.T  # Joseph form
        self.last = {"innovation": innov, "S": S}
        return self.x

    @property
    def steady_wind(self):
        return self.x[0:3].copy()

    @property
    def total_wind(self):
        return self.x[0:3] + self.x[3:6]
