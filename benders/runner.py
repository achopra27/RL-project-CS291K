"""Drive a Mission through the GNC loop in PaperPyFly: one function for every scenario.

This is the top-level simulation driver (PLAN.md "Phase 2" and "Phase 3" scenarios).
It wires together the full control loop described in Benders et al. (2018), Fig. 3:

    sensors --> state estimation --> wind estimation --> path planning
        ^                                                    |
        +--- path manager --> path following --> autopilot --> aircraft

Per simulation step (dt = 0.01 s, 100 Hz):
    1. Sensors.measure(sim)      → noisy state measurement
    2. GNC.step(measurement, t)  → [elevator, aileron, throttle]
    3. PaperPyFly.step(commands) → integrate 6-DOF flight model

The wind EKF updates at 10 Hz (every 10th step); path re-planning occurs at segment
boundaries when the current path's waypoints are exhausted.

Exports:
    fly_mission  – run a Mission to completion, returning the flight log and GNC state.
    trim         – lazy singleton returning the full trim state (cached across calls).
    RECORD       – tuple of per-step GNC diagnostic keys logged alongside the sim log.

Usage:
    from gnc import Mission, Segment, fly_mission

    mission = Mission(segments=[Segment(kind="corners", corners=[...])])
    log, gnc = fly_mission(mission, duration=60.0, wind=(3.0, 0.0, 0.0),
                           estimator="ekf", turbulence=True, turbulence_W20=8.0)
    log["position_n"]  # NED trajectory
    gnc.plans          # per-segment: path, wind used, planning time
"""
import numpy as np

from .gnc import GNC
from .phase0.common import *
from .sim import PaperPyFly, Sensors

_TRIM = None

def trim():
    global _TRIM
    if _TRIM is None:
        _TRIM = full_trim(PaperPyFly())
    return _TRIM


RECORD = ("segment", "e_py", "e_h", "chi_p", "chi_d", "chi_c", "chi", "phi_c", "zeta", "mode")


def fly_mission(mission, duration, wind=(0.0, 0.0, 0.0), estimator="ekf", crab_compensation=True,
                sensors=True, seed=0, sensor_seed=0, **config_kw):
    """Fly `mission` from the start of its first planned path, heading along it.

    wind: steady NED wind of the simulation. config_kw: PaperPyFly config (e.g.
    turbulence=True, turbulence_W20=8.0). Returns (log, gnc): the run() log plus per-step
    arrays RECORD and wind_estimate (aligned with log["t"][1:]), log["t_finished"], and
    the GNC object (its .plans hold each segment's path, wind used and planning time).
    """
    tr = trim()
    sim = PaperPyFly(config_kw=config_kw or None)
    sim.seed(seed)
    gnc = GNC(sim.dt, sim.params, tr, mission, estimator=estimator, crab_compensation=crab_compensation)
    wp0 = gnc.plans[0]["path"].waypoints
    yaw0 = float(gnc.guidance.manager.chi_seg[0])
    sim.reset(trim_state(sim, tr, alt=-wp0[0, 2], wind=wind, yaw=yaw0, north=wp0[0, 0], east=wp0[0, 1]))
    meas = Sensors(seed=sensor_seed, enabled=sensors)
    true_steady = np.asarray(wind, dtype=float)
    rec = {k: [] for k in RECORD + ("wind_estimate",)}

    def controller(s, k):
        m = meas.measure(s)
        u = gnc.step(m, k * s.dt, true_wind=true_steady)
        for key, _ in rec:
            rec[key].append(gnc.last[key])
        return u

    log = run(sim, controller, duration)
    for key, val in rec.items():
        log[key] = np.array(val)
    log["t_finished"] = gnc.t_finished
    return log, gnc
