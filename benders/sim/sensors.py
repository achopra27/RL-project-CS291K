"""Measurement layer (paper §V): what the autopilot and estimator see instead of true state.

The paper assumes attitude R_nb and a bias-free ground-velocity estimate v_g, with
Gaussian white noise of variance
    1e-4 (m/s)^2   on v_g (each NED component)
    1e-3 (m/s)^2   on airspeed Va (pitot)
    1e-3 (m/s^2)^2 on the specific force f_z (accelerometer)
and attitude noise-free (noise handled by the attitude estimator).

Not specified by the paper, so taken noise-free here: body rates (gyros, part of the
same attitude estimator), position and altitude (GNSS + translational motion observer).

measure(sim) returns a dict with the same keys and .value interface as PyFly's state
for everything the autopilot reads, so Autopilot.action() takes it unchanged. The v_g
noise is added in NED and rotated back into PyFly's body-axis velocity_u/v/w, so course,
ground speed and climb rate are all derived from the noisy v_g.
"""
import numpy as np

VAR_VG, VAR_VA, VAR_FZ = 1e-4, 1e-3, 1e-3

PASSTHROUGH = ("roll", "pitch", "yaw", "omega_p", "omega_q", "omega_r",
               "position_n", "position_e", "position_d", "alpha", "beta")


class Measured:
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value


class Sensors:
    """Seeded measurement noise. enabled=False returns exact values (same interface)."""

    def __init__(self, seed=0, enabled=True, var_vg=VAR_VG, var_va=VAR_VA, var_fz=VAR_FZ):
        self.rng = np.random.default_rng(seed)
        self.enabled = enabled
        self.sd_vg, self.sd_va, self.sd_fz = np.sqrt(var_vg), np.sqrt(var_va), np.sqrt(var_fz)

    def measure(self, sim):
        s = sim.state
        quat = np.asarray(s["attitude"].value, dtype=float)
        R_nb = sim._rot_b_v(quat).T  # body -> NED, the matrix PyFly integrates position with
        v_b = np.array([s["velocity_u"].value, s["velocity_v"].value, s["velocity_w"].value])
        v_ned = R_nb @ v_b
        va = float(s["Va"].value)
        f_z = float(sim.specific_force[2]) if getattr(sim, "specific_force", None) is not None else np.nan
        if self.enabled:
            v_ned = v_ned + self.rng.normal(0.0, self.sd_vg, 3)
            va += self.rng.normal(0.0, self.sd_va)
            f_z += self.rng.normal(0.0, self.sd_fz)
        v_b_meas = R_nb.T @ v_ned
        out = {k: Measured(float(s[k].value)) for k in PASSTHROUGH}
        out["attitude"] = Measured(quat)
        out["velocity_u"], out["velocity_v"], out["velocity_w"] = (Measured(float(x)) for x in v_b_meas)
        out["Va"] = Measured(va)
        out["v_g_ned"] = Measured(v_ned)
        out["f_z"] = Measured(f_z)
        return out
