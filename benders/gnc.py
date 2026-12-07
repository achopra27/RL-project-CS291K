"""The paper's GNC structure (Benders et al. 2018, Fig. 3) as one closed loop.

    path planning --waypoints--> path manager --> path following --> autopilot --> aircraft
          ^                                                                          |
          +------------- wind velocity estimation <-- sensors / state estimation <---+

A Mission is a sequence of Segments. Each segment is planned when the aircraft reaches it
(the first at start-up), with its own wind source:
    "zero"      plan without wind knowledge
    "fixed"     plan with a given wind (e.g. the true wind, for known-wind experiments)
    "estimate"  plan with the wind estimator's steady horizontal wind at that moment
so a segment boundary is a re-planning event (the paper re-plans at Pos. B). A segment is
either a corner route (planner.route.plan) or a start/goal search through obstacles
(planner.roadmap.plan_route). Each segment starts where the previous one's path ends.

GNC.step(measurement, t, true_wind) runs the loop once and returns PyFly's actuator
commands [elevator, aileron, throttle]. `measurement` is sim.sensors.Sensors.measure()
output (or PyFly state); `true_wind` is only used by the oracle estimator.
"""
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .autopilot import Autopilot
from .autopilot.signals import R_nb_from_quat
from .guidance import Guidance
from .planning import plan, plan_route
from .wind import OracleWind, WindEKF

ESTIMATOR_RATE_HZ = 10


@dataclass
class Segment:
    """A planning unit. kind="corners": `corners` [(n, e, alt), ...]. kind="roadmap": `start`
    (n, e), `start_heading` [rad], `goal` (n, e), `distance` (clearance function), `margin`,
    `bounds`, `altitude`, plus optional roadmap keywords in `roadmap_kw`."""
    kind: str = "corners"
    corners: list | None = None
    wind_source: str = "zero"                 # "zero" | "fixed" | "estimate"
    wind: tuple = (0.0, 0.0)                  # used when wind_source == "fixed"
    name: str = ""
    start: tuple | None = None
    start_heading: float = 0.0
    goal: tuple | None = None
    distance: Callable | None = None
    margin: float = 0.0
    bounds: tuple | None = None
    altitude: float = 100.0
    roadmap_kw: dict = field(default_factory=dict)

    def plan(self, wind):
        if self.kind == "corners":
            return plan(self.corners, wind=wind), None
        if self.kind == "roadmap":
            rm, path = plan_route(self.start, self.start_heading, self.goal, self.distance, self.margin,
                                  bounds=self.bounds, wind=wind, altitude=self.altitude, **self.roadmap_kw)
            return path, rm
        raise ValueError(f"unknown segment kind {self.kind!r}")


@dataclass
class Mission:
    segments: list
    va: float = 15.0


class GNC:
    def __init__(self, dt, params, trim, mission, estimator="ekf", crab_compensation=True, V_wG=5.0):
        if estimator not in ("ekf", "oracle", None):
            raise ValueError("estimator must be 'ekf', 'oracle' or None")
        self.dt, self.mission = dt, mission
        self.autopilot = Autopilot(dt, params, trim, crab_compensation=crab_compensation)
        self.estimator_kind = estimator
        est_dt = 1.0 / ESTIMATOR_RATE_HZ
        self.est_every = max(1, int(round(est_dt / dt)))
        self.ekf = WindEKF(est_dt, params["mass"], params["S_wing"], V_wG=V_wG) if estimator == "ekf" else None
        self.oracle = OracleWind(est_dt) if estimator == "oracle" else None
        self.k = 0
        self.segment_index = -1
        self.plans = []           # per segment: dict(path, roadmap, wind_used, t_planned)
        self.guidance = None
        self.finished = False
        self.t_finished = None
        self.last = {}
        self._start_segment(0, t=0.0)

    # ----------------------------------------------------------- estimation
    @property
    def wind_estimate(self):
        if self.ekf is not None:
            return self.ekf.steady_wind
        if self.oracle is not None:
            return self.oracle.steady_wind
        return np.zeros(3)

    def _update_estimator(self, m, true_wind):
        if self.k % self.est_every:
            return
        if self.ekf is not None:
            R_bn = R_nb_from_quat(np.asarray(m["attitude"].value)).T
            v_g = m["v_g_ned"].value if "v_g_ned" in m else R_bn.T @ np.array(
                [m["velocity_u"].value, m["velocity_v"].value, m["velocity_w"].value])
            f_z = m["f_z"].value if "f_z" in m else np.nan
            self.ekf.step(R_bn @ v_g, R_bn, m["Va"].value, -m["position_d"].value, f_z)
        if self.oracle is not None:
            if true_wind is None:
                raise ValueError("the oracle estimator needs true_wind")
            self.oracle.step(true_wind)

    # ----------------------------------------------------------- planning
    def _segment_wind(self, seg):
        if seg.wind_source == "zero":
            return (0.0, 0.0)
        if seg.wind_source == "fixed":
            return tuple(map(float, seg.wind[:2]))
        if seg.wind_source == "estimate":
            if self.estimator_kind is None:
                raise ValueError(f"segment {seg.name!r} plans with the estimate but no estimator is running")
            w = self.wind_estimate
            return float(w[0]), float(w[1])
        raise ValueError(f"unknown wind_source {seg.wind_source!r}")

    def _start_segment(self, i, t):
        seg = self.mission.segments[i]
        if i > 0 and seg.kind == "corners":
            # start where the previous path ended (corner lists repeat the boundary point)
            prev_end = self.plans[-1]["path"].waypoints[-1]
            first = seg.corners[0]
            if np.hypot(prev_end[0] - first[0], prev_end[1] - first[1]) > 1.0:
                raise ValueError(f"segment {seg.name!r} doesn't start where the previous one ends")
        wind = self._segment_wind(seg)
        path, rm = seg.plan(wind)
        self.plans.append({"name": seg.name or f"segment {i}", "path": path, "roadmap": rm,
                           "wind_used": wind, "t_planned": t, "t_est": path.t_total})
        self.segment_index = i
        self.guidance = Guidance(path.waypoints, va_c=self.mission.va)

    # ----------------------------------------------------------- loop
    def step(self, m, t, true_wind=None):
        if self.guidance is None:
            raise Exception("GNC::step called before GNC::__init__")
            
        self._update_estimator(m, true_wind)
        chi_c, h_c, va = self.guidance.command(m)
        if self.guidance.finished and not self.finished:
            if self.segment_index + 1 < len(self.mission.segments):
                self._start_segment(self.segment_index + 1, t)          # re-planning event
                chi_c, h_c, va = self.guidance.command(m)
            else:
                self.finished, self.t_finished = True, t
        u = self.autopilot.action(m, chi_c, h_c, va)
        g, a = self.guidance.last, self.autopilot.last
        self.last = {"segment": self.segment_index, "e_py": g["e_py"], "e_h": g["e_h"], "chi_p": g["chi_p"],
                     "chi_d": g["chi_d"], "chi_c": chi_c, "h_c": h_c, "chi": a["chi"], "phi_c": a["phi_c"],
                     "zeta": a["zeta"], "mode": a["mode"], "wind_estimate": self.wind_estimate}
        self.k += 1
        return u
