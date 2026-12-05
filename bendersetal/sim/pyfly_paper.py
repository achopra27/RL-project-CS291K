"""PyFly with the simulator changes needed to reproduce Benders et al. (2018).

Implements the "Phase 1 sim wrapper" items of bendersetal/PLAN.md as subclasses, so
the external/pyfly submodule stays unchanged:

1. Dryden turbulence built with the intended arguments (PyFly passes
   (sim_length, dt, b) into (dt, b, h)), with altitude, airspeed and wind strength
   W20 as config keys. The gust sequence is continuous across generation chunks:
   PyFly's own chunked generation jumps by up to ~2 m/s every chunk.
2. The specific force f = (f_aero + f_prop) / m (what an accelerometer measures,
   body axes) after every step, which the paper's wind estimator needs.
3. The logged wind_n/e/d states hold the total wind in NED (steady + R_nb * turbulence).
   PyFly adds body-axis turbulence directly onto the NED steady wind.
4. A ground check: the step fails with termination "ground" below ground_altitude.
5. An optional inertia override, for sensitivity checks only. PyFly's X8 inertia
   tensor (from Gryte's model) is not physically realisable: its principal moments
   (0.10, 0.17, 2.01 kg m^2) violate the triangle inequality, and the principal axis is
   tilted 50 deg from body x, so aileron input yaws the aircraft almost as much as it
   rolls it. It is kept as the default because the paper's simulator probably used the
   same model (PLAN.md, "Phase 1 results").

Extra config keys (pass through config_kw, like any PyFly config key):
    turbulence_W20       wind speed at 20 ft / 6 m [m/s]; None -> use turbulence_intensity preset.
                         The paper uses 8 m/s.
    turbulence_altitude  altitude the Dryden filters are built for [m] (default 100)
    turbulence_airspeed  airspeed the Dryden filters are built for [m/s] (default 15, the paper's)
    ground_altitude      altitude below which a step fails [m] (default 0)
    inertia_override     dict with any of Jx, Jy, Jz, Jxz [kg m^2] replacing PyFly's values
                         (default None: PyFly's X8 inertia, unchanged)

Usage:
    from sim import PaperPyFly
    sim = PaperPyFly(config_kw={"turbulence": True, "turbulence_W20": 8.0})
    sim.seed(0)
    sim.reset(state={...})
    ok, info = sim.step(action)
    sim.specific_force        # body-axis specific force after the last step [m/s^2]
"""
import numpy as np
from scipy.signal import cont2discrete, lfilter

from pyfly.dryden import DrydenGustModel
from pyfly.pyfly import PyFly, Wind

KNOTS = 0.5144
W20_PRESETS = {"light": 15 * KNOTS, "moderate": 30 * KNOTS, "severe": 45 * KNOTS}

DEFAULTS = {
    "turbulence_W20": None,
    "turbulence_altitude": 100.0,
    "turbulence_airspeed": 15.0,
    "ground_altitude": 0.0,
    "inertia_override": None,
}


class PaperDryden(DrydenGustModel):
    """PyFly's Dryden model (MIL-F-8785C), with any W20 and continuous chunked output.

    The shaping filters are PyFly's own. They are discretised once (zero-order hold at
    dt) and run with lfilter, carrying the filter state between chunks, so a sequence
    generated in chunks is identical to one generated in a single call.

    Every gust output is proportional to W20 (all filter gains scale with sigma_w =
    0.1 W20; the time constants do not depend on it), so a custom W20 is the "light"
    filter bank scaled by W20 / W20_light.
    """

    def __init__(self, dt, b, h, V_a, intensity=None, W20=None):
        preset = intensity or "light"
        if W20 is None:
            W20 = W20_PRESETS[preset]
        else:
            preset = "light"
        super().__init__(dt=dt, b=b, h=h, V_a=V_a, intensity=preset)
        self.b, self.h, self.V_a, self.W20 = b, h, V_a, W20
        self.scale = W20 / W20_PRESETS[preset]
        self.discrete = {}
        for name, f in self.filters.items():
            num, den, _ = cont2discrete((np.atleast_1d(f.filter.num), np.atleast_1d(f.filter.den)), dt, method="zoh")
            num, den = np.ravel(num), np.ravel(den)
            self.discrete[name] = (num / den[0], den / den[0])
        self.zi = None

    def reset(self, noise=None):
        super().reset(noise)
        self.zi = {name: np.zeros(max(len(a), len(b)) - 1) for name, (b, a) in self.discrete.items()}

    def _noise_chunk(self, length):
        if self.noise is None:
            return self._generate_noise(length)
        idx = np.arange(self.sim_length, self.sim_length + length)
        return np.take(self.noise, idx, axis=1, mode="wrap")  # noise is pre-scaled in reset()

    def _filter(self, name, u):
        b, a = self.discrete[name]
        y, self.zi[name] = lfilter(b, a, u, zi=self.zi[name])
        return self.scale * y

    def simulate(self, length):
        noise = self._noise_chunk(length)
        vel_lin = np.array([self._filter("H_u", noise[0]),
                            self._filter("H_v", noise[1]),
                            self._filter("H_w", noise[2])])
        vel_ang = np.array([self._filter("H_p", noise[3]),
                            self._filter("H_q", noise[1]),
                            self._filter("H_r", noise[2])])
        if self.vel_lin is None:
            self.vel_lin, self.vel_ang = vel_lin, vel_ang
        else:
            self.vel_lin = np.concatenate((self.vel_lin, vel_lin), axis=1)
            self.vel_ang = np.concatenate((self.vel_ang, vel_ang), axis=1)
        self.sim_length += length


class PaperWind(Wind):
    """PyFly's Wind with a correctly built Dryden model and NED-frame wind logging."""

    def __init__(self, turbulence, mag_min, mag_max, b, dt, sim_length, intensity, W20, h, V_a, R_nb_fn):
        super().__init__(turbulence=False, mag_min=mag_min, mag_max=mag_max, b=b,
                         turbulence_intensity=intensity, sim_length=sim_length, dt=dt)
        self.turbulence = turbulence
        self.dryden = PaperDryden(dt=dt, b=b, h=h, V_a=V_a, intensity=intensity, W20=W20) if turbulence else None
        self.R_nb_fn = R_nb_fn  # () -> current body-to-NED rotation matrix
        self.seed()

    def turbulence_ned(self, timestep):
        """Linear turbulence at timestep, rotated from body axes to NED at the current attitude."""
        if not self.turbulence:
            return np.zeros(3)
        return self.R_nb_fn() @ self._get_turbulence(timestep, "linear")

    def set_value(self, timestep):
        value = np.array(self.steady, dtype=float) + self.turbulence_ned(timestep)  # copy: never mutate steady
        for i, comp in enumerate(self.components):
            comp.set_value(value[i])


class PaperPyFly(PyFly):
    """PyFly with the changes listed in the module docstring. Same API as PyFly."""

    def __init__(self, config_path=None, parameter_path=None, config_kw=None):
        kw = {}
        if config_path is not None:
            kw["config_path"] = config_path
        if parameter_path is not None:
            kw["parameter_path"] = parameter_path
        # PyFly's config loader recurses into dict values and expects the key to exist
        # already, so dict-valued wrapper keys are taken out before calling it.
        config_kw = dict(config_kw or {})
        inertia_override = config_kw.pop("inertia_override", None)
        super().__init__(config_kw=config_kw or None, **kw)
        for key, val in DEFAULTS.items():
            self.cfg.setdefault(key, val)
        self.cfg["inertia_override"] = inertia_override

        stock = self.wind
        self.wind = PaperWind(turbulence=self.cfg["turbulence"], mag_min=stock.mag_min, mag_max=stock.mag_max,
                              b=self.params["b"], dt=self.dt, sim_length=stock.turbulence_sim_length,
                              intensity=self.cfg["turbulence_intensity"], W20=self.cfg["turbulence_W20"],
                              h=self.cfg["turbulence_altitude"], V_a=self.cfg["turbulence_airspeed"],
                              R_nb_fn=self._R_nb)
        self.wind.components = stock.components
        self.ground_altitude = self.cfg["ground_altitude"]
        if self.cfg["inertia_override"]:
            self._override_inertia(self.cfg["inertia_override"])
        self.specific_force = None
        self.specific_force_history = None

    def _override_inertia(self, override):
        """Replace inertia values and recompute PyFly's gamma terms (pyfly.py:894-907).

        self.I is updated in place because PyFly's energy states hold a reference to it.
        """
        unknown = set(override) - {"Jx", "Jy", "Jz", "Jxz"}
        if unknown:
            raise KeyError(f"inertia_override: unknown keys {sorted(unknown)}")
        self.params.update({k: float(v) for k, v in override.items()})
        p = self.params
        self.I[:] = [[p["Jx"], 0, -p["Jxz"]], [0, p["Jy"], 0], [-p["Jxz"], 0, p["Jz"]]]
        I = self.I
        g0 = I[0, 0] * I[2, 2] - I[0, 2] ** 2
        self.gammas[:] = [
            g0,
            (np.abs(I[0, 2]) * (I[0, 0] - I[1, 1] + I[2, 2])) / g0,
            (I[2, 2] * (I[2, 2] - I[1, 1]) + I[0, 2] ** 2) / g0,
            I[2, 2] / g0,
            np.abs(I[0, 2]) / g0,
            (I[2, 2] - I[0, 0]) / I[1, 1],
            np.abs(I[0, 2]) / I[1, 1],
            ((I[0, 0] - I[1, 1]) * I[0, 0] + I[0, 2] ** 2) / g0,
            I[0, 0] / g0,
        ]

    def _R_nb(self):
        return self._rot_b_v(np.asarray(self.state["attitude"].value)).T

    def _gravity_body(self, quat):
        e0, e1, e2, e3 = quat
        return self.params["mass"] * self.g * np.array([
            2 * (e1 * e3 - e2 * e0), 2 * (e2 * e3 + e1 * e0), e3 ** 2 + e0 ** 2 - e1 ** 2 - e2 ** 2])

    def _compute_specific_force(self, step_index):
        """(f_aero + f_prop) / m in body axes at the current state.

        Evaluated with the turbulence sample of step_index, the same sample PyFly uses
        for the Va, alpha and beta it records for this step.
        """
        saved = self.cur_sim_step
        self.cur_sim_step = step_index
        try:
            quat = np.asarray(self.state["attitude"].value)
            omega = self.get_states_vector(["omega_p", "omega_q", "omega_r"])
            vel = np.array(self.get_states_vector(["velocity_u", "velocity_v", "velocity_w"]))
            controls = self.get_states_vector(self.model_inputs)
            f, _ = self._forces(quat, omega, vel, controls)
        finally:
            self.cur_sim_step = saved
        return (f - self._gravity_body(quat)) / self.params["mass"]

    def reset(self, state=None, turbulence_noise=None):
        super().reset(state=state, turbulence_noise=turbulence_noise)
        self.specific_force = self._compute_specific_force(0)
        self.specific_force_history = [self.specific_force]

    def step(self, commands):
        k = self.cur_sim_step
        success, info = super().step(commands)
        if not success:
            return success, info
        self.specific_force = self._compute_specific_force(k)
        self.specific_force_history.append(self.specific_force)
        if -self.state["position_d"].value < self.ground_altitude:
            return False, {"termination": "ground"}
        return success, info

    @property
    def wind_ned(self):
        """Total wind (steady + turbulence) in NED at the last step [m/s]."""
        return np.array([c.value for c in self.wind.components])
