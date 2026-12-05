"""Fly a Mission with the GNC loop in PaperPyFly: one function for every scenario."""
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "phase0") not in sys.path:
    sys.path.insert(0, str(_ROOT / "phase0"))  # trim and initial states (phase0/common.py)

from common import full_trim, run, trim_state  # noqa: E402
from sim import PaperPyFly, Sensors  # noqa: E402

from .system import GNC  # noqa: E402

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
        for key in rec:
            rec[key].append(gnc.last[key])
        return u

    log = run(sim, controller, duration)
    for key, val in rec.items():
        log[key] = np.array(val)
    log["t_finished"] = gnc.t_finished
    return log, gnc
