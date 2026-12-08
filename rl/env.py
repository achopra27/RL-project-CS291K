"""Gym environment for following an offline-planned, fixed path."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np

from benders.autopilot import Autopilot, design_roll_gains
from benders.autopilot.inner_loops import InnerLoops
from benders.autopilot.signals import R_nb_from_quat, course_and_ground_speed
from benders.guidance import Guidance
from benders.phase0.common import trim_state
from benders.runner import trim as get_trim
from benders.sim import PaperPyFly, Sensors
from benders.wind import WindEKF

from .interface import (
    ACTION_DIM,
    OBSERVATION_DIM,
    PHI_LIMIT,
    PREVIEW_TIMES,
    THETA_LIMITS,
    VA_LIMITS,
)

ESTIMATOR_RATE_HZ = 10
WIND_DELTA_WINDOW = 1.0  # seconds over which wind estimate change is measured


@dataclass
class WindSchedule:
    """Piecewise-linear wind evolution during an episode.

    ``initial`` is the NED wind at t=0.  ``changes`` is a list of
    ``(time_start, duration, delta_n, delta_e)`` tuples: at *time_start* the
    wind begins a linear ramp of *duration* seconds, adding *(delta_n, delta_e)*
    to whatever the wind was just before the ramp started.  Changes are applied
    in order; overlapping ramps stack (each ramp's "before" is the wind at the
    moment it begins, so a ramp that starts during another ramp's transition
    ramps from the partially-shifted value).

    Use :func:`random_wind_schedule` in ``training.py`` to build one.
    """
    initial: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    changes: list = field(default_factory=list)  # [(t_start, duration, dn, de), ...]

    def wind_at(self, t: float) -> np.ndarray:
        """Return the NED wind vector at simulation time *t*."""
        w = self.initial.copy()
        for t_start, duration, dn, de in self.changes:
            if t <= t_start:
                continue
            frac = min(1.0, (t - t_start) / max(duration, 1e-6))
            w[0] += frac * dn
            w[1] += frac * de
        return w

    @staticmethod
    def constant(wind_ned):
        """Create a schedule with no changes — static wind for the whole episode."""
        return WindSchedule(initial=np.asarray(wind_ned, dtype=float))


class FixedPathEnv(gym.Env):
    """Follow a provided path without replanning during the episode.

    The action is normalized ``(phi_c, theta_c, Va_c)``. Inner roll, pitch and
    airspeed loops remain deterministic. The optional expert runs the existing
    guidance and autopilot on the same measurements and can provide DAgger labels.
    While the policy flies, the expert's outer-loop integrators are held (see
    ``_query_expert``): its commands are never applied, so integrating the errors
    the policy leaves would wind them up and saturate the labels.

    A new ``PlannedPath`` can be supplied in ``reset(options={"path": path})``.
    Path creation is deliberately left outside the environment.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        path,
        controller="policy",
        query_expert=False,
        sensors=True,
        estimator=True,
        max_episode_seconds=None,
        config_kw=None,
        trim=None,
    ):
        super().__init__()
        if controller not in ("policy", "classical"):
            raise ValueError("controller must be 'policy' or 'classical'")
        self.path = path
        self.controller = controller
        self.query_expert = bool(query_expert)
        self.sensors_enabled = bool(sensors)
        self.estimator_enabled = bool(estimator)
        if max_episode_seconds is not None and (
            not np.isfinite(max_episode_seconds) or max_episode_seconds <= 0
        ):
            raise ValueError("max_episode_seconds must be finite and positive")
        self.max_episode_seconds = max_episode_seconds
        self.config_kw = dict(config_kw or {})
        self.trim = trim if trim is not None else get_trim()
        self.sim = PaperPyFly(config_kw=self.config_kw or None)
        self.params = self.sim.params
        self.dt = self.sim.dt
        self.estimator_period = max(1, round(1.0 / (ESTIMATOR_RATE_HZ * self.dt)))

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-5.0, 5.0, shape=(OBSERVATION_DIM,), dtype=np.float32)

        self.guidance = None
        self.expert = None
        self.policy_inner = None
        self.sensors = None
        self.ekf = None
        self.wind = np.zeros(3, dtype=float)
        self.wind_schedule = None
        self.step_count = 0
        self._measurement = None
        self._observation = None
        self._guide_commands = None
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._previous_progress = 0.0
        self._episode_limit = 0
        self._prev_wind_estimate = np.zeros(3, dtype=float)
        self._wind_delta_steps = max(1, round(WIND_DELTA_WINDOW / self.dt))

    @staticmethod
    def decode_action(action):
        """Map normalized policy actions to bank, pitch and airspeed setpoints."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if a.shape != (ACTION_DIM,) or not np.all(np.isfinite(a)):
            raise ValueError(f"action must be a finite vector of shape ({ACTION_DIM},)")
        theta_mid = (THETA_LIMITS[0] + THETA_LIMITS[1]) / 2.0
        theta_half = (THETA_LIMITS[1] - THETA_LIMITS[0]) / 2.0
        va_mid = (VA_LIMITS[0] + VA_LIMITS[1]) / 2.0
        va_half = (VA_LIMITS[1] - VA_LIMITS[0]) / 2.0
        return float(a[0] * PHI_LIMIT), float(theta_mid + a[1] * theta_half), float(va_mid + a[2] * va_half)

    @staticmethod
    def encode_action(phi_c, theta_c, va_c):
        """Map expert setpoints into the policy's normalized action space."""
        theta_mid = (THETA_LIMITS[0] + THETA_LIMITS[1]) / 2.0
        theta_half = (THETA_LIMITS[1] - THETA_LIMITS[0]) / 2.0
        va_mid = (VA_LIMITS[0] + VA_LIMITS[1]) / 2.0
        va_half = (VA_LIMITS[1] - VA_LIMITS[0]) / 2.0
        return np.clip(np.array([
            phi_c / PHI_LIMIT,
            (theta_c - theta_mid) / theta_half,
            (va_c - va_mid) / va_half,
        ], dtype=np.float32), -1.0, 1.0)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.path = options.get("path", self.path)
        if self.path is None or len(self.path.waypoints) < 2:
            raise ValueError("path must contain at least two waypoints")

        # Wind: accept a WindSchedule, a static NED vector, or default to calm.
        wind_option = options.get("wind_schedule", options.get("wind", None))
        if isinstance(wind_option, WindSchedule):
            self.wind_schedule = wind_option
        elif wind_option is not None:
            wind_vec = np.asarray(wind_option, dtype=float)
            if wind_vec.shape == (2,):
                wind_vec = np.append(wind_vec, 0.0)
            if wind_vec.shape != (3,) or not np.all(np.isfinite(wind_vec)):
                raise ValueError("wind must be a finite NED vector of length two or three")
            self.wind_schedule = WindSchedule.constant(wind_vec)
        else:
            self.wind_schedule = WindSchedule.constant(np.zeros(3))
        self.wind = self.wind_schedule.wind_at(0.0)

        sim_seed = int(options.get("sim_seed", seed if seed is not None else 0))
        sensor_seed = int(options.get("sensor_seed", sim_seed + 1))
        self.sim.seed(sim_seed)
        self.guidance = Guidance(self.path.waypoints, va_c=15.0)
        self.expert = Autopilot(self.dt, self.params, self.trim)
        roll_gains, _ = design_roll_gains(self.params, self.trim["Va"])
        self.policy_inner = InnerLoops(self.dt, self.trim, roll_gains)
        self.sensors = Sensors(seed=sensor_seed, enabled=self.sensors_enabled)
        self.ekf = (WindEKF(1.0 / ESTIMATOR_RATE_HZ, self.params["mass"], self.params["S_wing"])
                    if self.estimator_enabled else None)

        first = self.path.waypoints[0]
        initial_yaw = float(self.guidance.manager.chi_seg[0])
        self.sim.reset(trim_state(
            self.sim, self.trim, alt=-first[2], wind=self.wind, yaw=initial_yaw,
            north=first[0], east=first[1],
        ))
        self.step_count = 0
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._previous_progress = 0.0
        planned_duration = float(getattr(self.path, "t_total", 60.0))
        duration_limit = self.max_episode_seconds
        if duration_limit is None:
            duration_limit = max(30.0, 2.0 * planned_duration + 10.0)
        self._episode_limit = max(1, round(duration_limit / self.dt))

        measurement = self.sensors.measure(self.sim)
        self._update_estimator(measurement, force=True)
        # Initialise wind delta tracking
        initial_wind_est = self.ekf.steady_wind.copy() if self.ekf is not None else np.zeros(3)
        self._prev_wind_estimate = initial_wind_est
        self._wind_estimate_history = [initial_wind_est.copy()]

        self._observation = self._make_observation(measurement)
        self._measurement = measurement
        self._previous_progress = self._path_progress(measurement)
        return self._observation.copy(), self._info(measurement)

    def step(self, action):
        if self._observation is None or self._guide_commands is None or self._measurement is None:
            raise RuntimeError("reset() must be called before step()")

        measurement = self._measurement
        if self.controller == "classical" or self.query_expert:
            start = time.perf_counter()
            expert_u = self._query_expert(measurement)
            expert_seconds = time.perf_counter() - start
            expert_action = self.encode_action(
                self.expert.last["phi_c"], self.expert.last["theta_c"], self.expert.last["va_c"])
        else:
            expert_u = None
            expert_seconds = 0.0
            expert_action = None

        if self.controller == "classical":
            controls = expert_u
            applied_action = expert_action
            controller_seconds = expert_seconds
        else:
            controller_start = time.perf_counter()
            applied_action = np.asarray(action, dtype=np.float32)
            phi_c, theta_c, va_c = self.decode_action(applied_action)
            controls = self.policy_inner.action(measurement, phi_c, theta_c, va_c)
            controller_seconds = time.perf_counter() - controller_start

        ok, termination_info = self.sim.step(controls)
        self.step_count += 1

        # Evolve wind according to schedule
        sim_time = self.step_count * self.dt
        self.wind = self.wind_schedule.wind_at(sim_time)
        self.sim.wind.steady = self.wind.copy()

        next_measurement = self.sensors.measure(self.sim)
        self._update_estimator(next_measurement)
        # Track wind estimate history for delta computation
        current_wind_est = self.ekf.steady_wind.copy() if self.ekf is not None else np.zeros(3)
        self._wind_estimate_history.append(current_wind_est.copy())

        next_observation = self._make_observation(next_measurement)
        self._measurement = next_measurement

        progress = self._path_progress(next_measurement)
        progress_delta = max(0.0, progress - self._previous_progress)
        self._previous_progress = progress
        metrics = self.guidance.last
        va = float(next_measurement["Va"].value)
        reward = self.dt * (
            -0.5 * (metrics["e_py"] / 30.0) ** 2
            -0.25 * (metrics["e_h"] / 20.0) ** 2
            -0.1 * ((va - 15.0) / 5.0) ** 2
            +0.05 * progress_delta / max(15.0 * self.dt, 1e-6)
            -0.05 * float(np.sum((np.asarray(applied_action) - self._last_action) ** 2))
        )
        self._last_action = np.asarray(applied_action, dtype=np.float32)
        self._observation = next_observation

        finished = bool(self.guidance.finished)
        crashed = not ok
        terminated = finished or crashed
        truncated = not terminated and self.step_count >= self._episode_limit
        if crashed:
            reward -= 10.0

        info = self._info(next_measurement)
        info.update({
            "cross_track_error": float(metrics["e_py"]),
            "altitude_error": float(metrics["e_h"]),
            "airspeed_error": float(va - 15.0),
            "progress_m": float(progress),
            "controller_seconds": float(controller_seconds),
            "expert_seconds": float(expert_seconds),
            "finished": finished,
            "termination": termination_info if crashed else None,
        })
        if expert_action is not None:
            info["expert_action"] = expert_action.copy()
        return next_observation.copy(), float(reward), terminated, truncated, info

    def _query_expert(self, measurement):
        """Run the classical autopilot on ``measurement`` and return its actuator commands.

        When the classical controller flies, this is just ``Autopilot.action``. When the
        policy flies, the expert's commands are only labels, so the aircraft never
        responds to them. Integrating the errors the policy leaves would then wind the
        expert's integrators up without bound (the altitude integral reached ~13x its
        expert-flight peak, pinning the pitch label at its limit) and teach the policy
        commands unrelated to the current state. The course and altitude/airspeed
        integrators are therefore held at their values before the call, except that a
        longitudinal mode switch keeps its bumpless-transfer reset.
        """
        if self.controller == "classical":
            return self.expert.action(measurement, *self._guide_commands)

        course, longitudinal = self.expert.course, self.expert.longitudinal
        held = (course.integral, longitudinal.altitude.integral,
                longitudinal.airspeed.integral, longitudinal.mode)
        expert_u = self.expert.action(measurement, *self._guide_commands)
        course.integral = held[0]
        if longitudinal.mode == held[3]:
            longitudinal.altitude.integral, longitudinal.airspeed.integral = held[1], held[2]
        return expert_u

    def _update_estimator(self, measurement, force=False):
        if self.ekf is None or (not force and self.step_count % self.estimator_period != 0):
            return
        R_bn = R_nb_from_quat(np.asarray(measurement["attitude"].value)).T
        v_g = np.asarray(measurement["v_g_ned"].value, dtype=float)
        v_b = R_bn @ v_g
        self.ekf.step(
            v_b, R_bn, measurement["Va"].value, -measurement["position_d"].value,
            measurement["f_z"].value,
        )

    def _make_observation(self, measurement):
        p = np.array([
            measurement["position_n"].value,
            measurement["position_e"].value,
            measurement["position_d"].value,
        ], dtype=float)
        self._guide_commands = self.guidance.command(measurement)
        metrics = self.guidance.last
        yaw = float(measurement["yaw"].value)
        cy, sy = np.cos(yaw), np.sin(yaw)

        preview = []
        _, vg = course_and_ground_speed(measurement)
        pm = self.guidance.manager
        start = max(0.0, pm.along_track(p))
        segment = pm.i
        segment_offset = start
        for preview_time in PREVIEW_TIMES:
            remaining = max(vg, 0.0) * preview_time
            index = segment
            offset = segment_offset + remaining
            while index < pm.n_segments - 1 and offset > pm.seg_len[index]:
                offset -= pm.seg_len[index]
                index += 1
            offset = min(offset, pm.seg_len[index])
            target = pm.wp[index] + pm.q[index] * offset
            dn, de, dd = target - p
            forward = cy * dn + sy * de
            right = -sy * dn + cy * de
            preview.extend((forward / 100.0, right / 100.0, -dd / 50.0))

        wind_ned = self.ekf.steady_wind if self.ekf is not None else np.zeros(3)
        wind_forward = cy * wind_ned[0] + sy * wind_ned[1]
        wind_right = -sy * wind_ned[0] + cy * wind_ned[1]

        # Wind estimate change over the last WIND_DELTA_WINDOW seconds
        history = self._wind_estimate_history
        lookback = min(self._wind_delta_steps, len(history) - 1)
        if lookback > 0:
            prev_est = history[-(lookback + 1)]
            curr_est = history[-1] if history else wind_ned
        else:
            prev_est = curr_est = wind_ned
        delta_ned = curr_est - prev_est
        wind_delta_forward = cy * delta_ned[0] + sy * delta_ned[1]
        wind_delta_right = -sy * delta_ned[0] + cy * delta_ned[1]

        obs = np.array([
            np.clip(metrics["e_py"] / 100.0, -5.0, 5.0),
            np.clip(metrics["e_h"] / 50.0, -5.0, 5.0),
            *preview,
            np.clip(wind_forward / 15.0, -5.0, 5.0),
            np.clip(wind_right / 15.0, -5.0, 5.0),
            np.clip(wind_delta_forward / 5.0, -5.0, 5.0),
            np.clip(wind_delta_right / 5.0, -5.0, 5.0),
            np.clip(measurement["roll"].value / np.pi, -5.0, 5.0),
            np.clip(measurement["pitch"].value / np.pi, -5.0, 5.0),
            np.clip(measurement["omega_p"].value, -5.0, 5.0),
            np.clip(measurement["omega_q"].value, -5.0, 5.0),
            np.clip(measurement["omega_r"].value, -5.0, 5.0),
            np.clip(measurement["Va"].value / 30.0, -5.0, 5.0),
            np.clip(measurement["velocity_u"].value / 30.0, -5.0, 5.0),
            np.clip(measurement["velocity_v"].value / 30.0, -5.0, 5.0),
            np.clip(measurement["velocity_w"].value / 30.0, -5.0, 5.0),
        ], dtype=np.float32)
        if obs.shape != (OBSERVATION_DIM,):
            raise RuntimeError(f"observation shape changed: expected {(OBSERVATION_DIM,)}, got {obs.shape}")
        return obs

    def _path_progress(self, measurement):
        p = np.array([
            measurement["position_n"].value,
            measurement["position_e"].value,
            measurement["position_d"].value,
        ], dtype=float)
        pm = self.guidance.manager
        return float(np.sum(pm.seg_len[:pm.i]) + np.clip(pm.along_track(p), 0.0, pm.seg_len[pm.i]))

    def _info(self, measurement):
        wind_estimate = self.ekf.steady_wind.copy() if self.ekf is not None else np.zeros(3)
        return {
            "wind_estimate": wind_estimate,
            "wind_actual": self.wind.copy(),
            "position": np.array([
                measurement["position_n"].value,
                measurement["position_e"].value,
                measurement["position_d"].value,
            ], dtype=float),
            "airspeed_mps": float(measurement["Va"].value),
            "roll_rad": float(measurement["roll"].value),
            "alpha_rad": float(measurement["alpha"].value),
        }
