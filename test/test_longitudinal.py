"""Unit tests for autopilot.longitudinal and the InnerLoops throttle override."""
import numpy as np
import pytest

from benders.autopilot import (
    InnerLoops,
    LongitudinalConfig,
    LongitudinalLoop,
    LoopGains,
    Mode,
    design_airspeed_pitch_gains,
    design_altitude_gains,
)

THETA_TRIM = np.radians(3.24)
TRIM = {"elevator": np.radians(0.935), "aileron": 0.0, "throttle": 0.2307, "pitch": THETA_TRIM}


class V:
    def __init__(self, value):
        self.value = value


def state(Va=15.0):
    return {"roll": V(0.0), "pitch": V(THETA_TRIM), "Va": V(Va), "omega_p": V(0.0), "omega_q": V(0.0)}


def make_loop(zone=10.0):
    return LongitudinalLoop(0.01, THETA_TRIM, design_altitude_gains(15.0, 0.3), design_airspeed_pitch_gains(0.6),
                            LongitudinalConfig(hold_zone=zone))


def test_gain_formulas():
    a = design_altitude_gains(15.0, 0.3, 1.0)
    assert a.kp == pytest.approx(0.04) and a.ki == pytest.approx(0.006)
    v = design_airspeed_pitch_gains(0.6, 1.0)
    assert v.kp == pytest.approx(-1.2 / 9.81) and v.ki == pytest.approx(-0.36 / 9.81)


@pytest.mark.parametrize("e_h,mode,throttle", [(25.0, Mode.CLIMB, 1.0), (-25.0, Mode.DESCEND, 0.0),
                                               (5.0, Mode.HOLD, None), (-10.0, Mode.HOLD, None)])
def test_mode_selection_and_throttle(e_h, mode, throttle):
    lon = make_loop()
    _, thr = lon.update(300.0 + e_h, 300.0, 15.0, 15.0)
    assert lon.mode == mode and thr == throttle


def test_hold_at_zero_error_gives_trim_pitch():
    lon = make_loop()
    theta, _ = lon.update(300.0, 300.0, 15.0, 15.0)
    assert theta == pytest.approx(THETA_TRIM)


def test_climb_pitch_responds_to_airspeed():
    # The first update switches mode, and the bumpless transfer makes that output equal the
    # previous command (trim); the airspeed error then acts through the integrator.
    slow_loop, fast_loop = make_loop(), make_loop()
    for _ in range(100):
        slow, _ = slow_loop.update(330.0, 300.0, 15.0, 14.0)  # too slow: pitch down
        fast, _ = fast_loop.update(330.0, 300.0, 15.0, 16.0)  # too fast: pitch up
    assert slow < THETA_TRIM < fast


def test_first_update_is_bumpless_from_trim():
    lon = make_loop()
    theta, _ = lon.update(330.0, 300.0, 15.0, 14.0)
    assert theta == pytest.approx(THETA_TRIM)


def test_bumpless_switch_climb_to_hold():
    lon = make_loop()
    for _ in range(300):  # climb with an airspeed error so the airspeed integrator moves
        theta_climb, _ = lon.update(330.0, 300.0, 15.0, 16.0)
    theta_hold, thr = lon.update(309.0, 300.0, 15.0, 16.0)  # inside the hold zone now
    assert lon.mode == Mode.HOLD and thr is None
    assert theta_hold == pytest.approx(theta_climb, abs=1e-3)


def test_pitch_command_limits():
    lon = make_loop()
    for _ in range(2000):
        theta, _ = lon.update(330.0, 300.0, 15.0, 30.0)  # far too fast: wants a huge pitch-up
    assert theta == pytest.approx(lon.cfg.theta_max)


def test_inner_loops_throttle_override_is_bumpless():
    loops = InnerLoops(0.01, TRIM, LoopGains(1.0, 0.0, 0.0))
    u = loops.action(state(Va=14.0), 0.0, THETA_TRIM, 15.0, throttle_c=1.0)
    assert u[2] == 1.0
    u = loops.action(state(Va=14.0), 0.0, THETA_TRIM, 15.0)  # back to the airspeed loop
    assert u[2] == pytest.approx(1.0, abs=0.01)


def test_autopilot_assembles_phase1_gains():
    from benders.autopilot import Autopilot, design_course_gains
    from benders.sim import PaperPyFly

    sim = PaperPyFly()
    ap = Autopilot(sim.dt, sim.params, TRIM)
    assert ap.course.g == design_course_gains(0.32, 1.0)
    assert ap.longitudinal.altitude.g == design_altitude_gains(15.0, 0.3)
    assert ap.longitudinal.airspeed.g == design_airspeed_pitch_gains(0.6)
    assert ap.inner.roll_cmd_tau == 0.3
