"""Unit tests for autopilot.course_loop and autopilot.signals."""
import numpy as np
import pytest

from benders.autopilot import (
    CourseGains,
    CourseLoop,
    course_and_ground_speed,
    design_course_gains,
    ground_velocity_ned,
    wrap,
)
from benders.autopilot.course_loop import (
    COS_ZETA_MIN,
    PHI_CMD_MAX,
    PHI_MAX,
    PHI_RATE_MAX,
    REVERSAL_HYSTERESIS,
    G,
)

NO_RATE = {"phi_rate_max": np.inf}  # tests of the static eq. 15-17 law
from benders.autopilot.signals import R_nb_from_quat
from benders.phase0.common import R_nb, euler_to_quat


class V:
    def __init__(self, value):
        self.value = value


def test_wrap_range_and_shortest_direction():
    assert wrap(np.radians(190)) == pytest.approx(np.radians(-170))
    assert wrap(np.radians(-190)) == pytest.approx(np.radians(170))
    assert -np.pi <= wrap(np.pi) < np.pi


def test_design_course_gains_ideal_roll():
    g = design_course_gains(0.32, 1.0)
    assert g.kp == pytest.approx(0.64) and g.ki == pytest.approx(0.1024)


def test_course_error_takes_short_way_across_north():
    loop = CourseLoop(0.01, CourseGains(1.0, 0.0))
    # at 350 deg, commanded 10 deg: turn right (+20 deg), not left (-340)
    phi = loop.update(np.radians(10), np.radians(350), np.radians(350), 15.0)
    assert loop.last["error"] == pytest.approx(np.radians(20))
    assert phi > 0


def test_eq16_equals_eq17_without_crab_and_exceeds_it_with_crab():
    eq16 = CourseLoop(0.01, CourseGains(0.5, 0.0), crab_compensation=True, **NO_RATE)
    eq17 = CourseLoop(0.01, CourseGains(0.5, 0.0), crab_compensation=False, **NO_RATE)
    chi_c, chi = np.radians(10), 0.0
    assert eq16.update(chi_c, chi, chi, 15.0) == pytest.approx(eq17.update(chi_c, chi, chi, 15.0))
    psi = np.radians(-15)  # crab angle zeta = 15 deg
    phi16, phi17 = eq16.update(chi_c, chi, psi, 15.0), eq17.update(chi_c, chi, psi, 15.0)
    assert phi16 == pytest.approx(np.arctan(15.0 * 0.5 * np.radians(10) / (G * np.cos(np.radians(15)))))
    assert abs(phi16) > abs(phi17)


def test_cos_zeta_guard():
    loop = CourseLoop(0.01, CourseGains(0.1, 0.0), crab_compensation=True, **NO_RATE)
    phi = loop.update(np.radians(5), 0.0, np.radians(-80), 15.0)  # zeta = 80 deg -> guarded
    assert phi == pytest.approx(np.arctan(15.0 * 0.1 * np.radians(5) / (G * COS_ZETA_MIN)))


def test_saturation_and_anti_windup():
    loop = CourseLoop(0.01, CourseGains(1.0, 0.5), **NO_RATE)
    for _ in range(200):
        phi = loop.update(np.radians(90), 0.0, 0.0, 15.0)
    assert phi == pytest.approx(PHI_CMD_MAX) and loop.integral == 0.0
    loop.update(np.radians(-1), 0.0, 0.0, 15.0)  # small opposite error: unsaturated, integrates
    assert loop.integral < 0.0


def test_quaternion_rotation_matches_euler():
    roll, pitch, yaw = np.radians([20, 5, 130])
    np.testing.assert_allclose(R_nb_from_quat(euler_to_quat(roll, pitch, yaw)), R_nb(roll, pitch, yaw), atol=1e-12)


def test_course_from_ground_velocity_with_crab():
    # heading 0 (north), body velocity with a sideways component: course is east of north
    roll, pitch, yaw = 0.0, 0.0, 0.0
    state = {"attitude": V(euler_to_quat(roll, pitch, yaw)),
             "velocity_u": V(15.0), "velocity_v": V(5.0), "velocity_w": V(0.0)}
    chi, Vg = course_and_ground_speed(state)
    assert chi == pytest.approx(np.arctan2(5.0, 15.0)) and Vg == pytest.approx(np.hypot(15, 5))
    np.testing.assert_allclose(ground_velocity_ned(state), [15.0, 5.0, 0.0], atol=1e-12)


def test_default_command_cap_below_bank_limit():
    assert PHI_CMD_MAX < PHI_MAX
    assert CourseLoop(0.01, CourseGains(1.0, 0.0)).phi_max == PHI_CMD_MAX


def test_reversal_keeps_turn_direction_under_noise():
    loop = CourseLoop(0.01, CourseGains(1.0, 0.0))
    rng = np.random.default_rng(0)
    signs = []
    for _ in range(200):  # commanded course exactly behind, course jittering around 0
        phi = loop.update(np.pi, rng.normal(0.0, np.radians(0.5)), 0.0, 15.0)
        signs.append(np.sign(phi))
    assert len(set(signs)) == 1  # one direction throughout


def test_hysteresis_only_near_reversal():
    loop = CourseLoop(0.01, CourseGains(1.0, 0.0))
    loop.update(np.radians(150), 0.0, 0.0, 15.0)                # +150: turn right
    loop.update(np.radians(-150), 0.0, 0.0, 15.0)               # -150 is outside the band: turn left
    assert loop.last["error"] == pytest.approx(np.radians(-150))
    loop.update(np.radians(179), 0.0, 0.0, 15.0)                # inside band, previous error -150
    assert loop.last["error"] == pytest.approx(np.radians(179) - 2 * np.pi)  # keeps turning left
    assert np.pi - REVERSAL_HYSTERESIS < abs(loop.last["error"]) < np.pi + REVERSAL_HYSTERESIS


def test_reset_clears_turn_direction_memory():
    loop = CourseLoop(0.01, CourseGains(1.0, 0.0))
    loop.update(np.radians(-179), 0.0, 0.0, 15.0)
    loop.reset()
    loop.update(np.radians(179), 0.0, 0.0, 15.0)
    assert loop.last["error"] == pytest.approx(np.radians(179))


def test_roll_command_rate_limit():
    loop = CourseLoop(0.01, CourseGains(1.0, 0.0))
    phis = [loop.update(np.radians(90), 0.0, 0.0, 15.0) for _ in range(150)]
    steps = np.diff([0.0] + phis)
    assert np.max(np.abs(steps)) == pytest.approx(PHI_RATE_MAX * 0.01)
    assert phis[-1] == pytest.approx(PHI_CMD_MAX)  # reaches the cap after ~0.93 s


def test_rate_limiter_starts_from_current_bank():
    loop = CourseLoop(0.01, CourseGains(1.0, 0.0))
    phi = loop.update(np.radians(30), 0.0, 0.0, 15.0, phi=np.radians(20))
    assert phi == pytest.approx(np.radians(20) + PHI_RATE_MAX * 0.01)


def test_integrator_holds_while_rate_limited_toward_error():
    loop = CourseLoop(0.01, CourseGains(1.0, 0.5))
    loop.update(np.radians(30), 0.0, 0.0, 15.0)   # wants ~40 deg, rate limited, error > 0
    assert loop.integral == 0.0 and loop.last["limited"]
