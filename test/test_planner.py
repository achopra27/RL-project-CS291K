"""Unit tests for the Phase 2 planner (planner/)."""
import numpy as np
import pytest

from benders.planning import (
    PLAN_BANK,
    Envelope,
    PlanningError,
    course_of_heading,
    ground_speed_on_course,
    heading_for_course,
    plan,
    trochoid_position,
    turn,
)

VA = 15.0
WIND_FROM_N = (-5.0, 0.0)


# ------------------------------------------------------------------ envelope

def test_envelope_reproduces_pyfly_climb_limit():
    env = Envelope(power_margin=1.0)
    assert np.degrees(env.gamma_max(0.0)) == pytest.approx(20.27, abs=0.6)  # T2: 20.27 deg


def test_table_I_power_gives_the_paper_model_limit():
    env = Envelope(power_margin=1.0, eta_P_max=240.0, CL_max=1.0987)
    assert np.degrees(env.gamma_max(0.0)) == pytest.approx(25.97, abs=0.6)  # T2's Table I model


def test_envelope_banking_reduces_climb_and_checks_limits():
    env = Envelope()
    assert env.gamma_max(PLAN_BANK) < env.gamma_max(0.0)
    assert env.feasible(np.radians(5), PLAN_BANK)
    assert not env.feasible(np.radians(30), 0.0)                      # power
    assert not env.feasible(0.0, np.radians(65))                      # load factor 2.37 > 2
    assert env.gamma_min(0.0) < 0


# ------------------------------------------------------------------ trochoid and wind triangle

def test_trochoid_without_wind_is_a_circle():
    psi_dot = Envelope().turn_rate(PLAN_BANK)
    t = np.linspace(0, 2 * np.pi / psi_dot, 200)
    p = trochoid_position(t, 0.0, psi_dot, VA, (0.0, 0.0))
    R = VA / psi_dot
    center = np.array([0.0, R])                       # right turn from heading north
    np.testing.assert_allclose(np.linalg.norm(p - center, axis=1), R, rtol=1e-9)
    assert R == pytest.approx(VA ** 2 / (9.81 * np.tan(PLAN_BANK)))


def test_trochoid_matches_numerical_integration():
    psi_dot, psi0, wind = -0.4, np.radians(30), (-5.0, 2.0)
    dt, T = 1e-4, 6.0
    pos, psi = np.zeros(2), psi0
    for _ in range(int(T / dt)):
        pos += dt * np.array([VA * np.cos(psi) + wind[0], VA * np.sin(psi) + wind[1]])
        psi += psi_dot * dt
    np.testing.assert_allclose(trochoid_position(T, psi0, psi_dot, VA, wind), pos, atol=2e-3)


@pytest.mark.parametrize("chi_deg", [0, 45, 90, 135, 180, -135, -90, -45])
def test_heading_for_course_inverts_course_of_heading(chi_deg):
    chi = np.radians(chi_deg)
    psi = heading_for_course(chi, VA, WIND_FROM_N)
    assert course_of_heading(psi, VA, WIND_FROM_N) == pytest.approx(chi, abs=1e-9)


def test_ground_speed_head_and_tail_wind():
    assert ground_speed_on_course(0.0, VA, WIND_FROM_N) == pytest.approx(10.0)       # into the wind
    assert ground_speed_on_course(np.pi, VA, WIND_FROM_N) == pytest.approx(20.0)     # downwind
    with pytest.raises(ValueError):
        heading_for_course(np.pi / 2, VA, (-16.0, 0.0))                              # crosswind > Va


def test_turn_ends_on_the_outgoing_course():
    env = Envelope()
    tr = turn(0.0, np.pi / 2, +1, env.turn_rate(PLAN_BANK), VA, WIND_FROM_N)
    psi_end = tr["psi0"] + tr["psi_dot"] * tr["T"]
    assert course_of_heading(psi_end, VA, WIND_FROM_N) == pytest.approx(np.pi / 2, abs=1e-9)


# ------------------------------------------------------------------ route planner

SQUARE = [(0, 0, 100), (300, 0, 100), (300, 300, 100), (0, 300, 100)]


@pytest.mark.parametrize("wind", [(0.0, 0.0), WIND_FROM_N, (3.0, -4.0)])
def test_corner_turns_start_and_end_on_the_legs(wind):
    p = plan(SQUARE, wind=wind)
    c = np.asarray(SQUARE, float)[:, :2]
    for tr in p.corners:
        j = tr["corner"]
        x_in = (c[j] - c[j - 1]) / np.linalg.norm(c[j] - c[j - 1])
        x_out = (c[j + 1] - c[j]) / np.linalg.norm(c[j + 1] - c[j])
        start, end = c[j] - tr["a"] * x_in, c[j] + tr["b"] * x_out
        Q = trochoid_position(tr["T"], tr["psi0"], tr["psi_dot"], VA, wind)
        np.testing.assert_allclose(start + Q, end, atol=1e-6)
        assert tr["a"] > 0 and tr["b"] > 0


def test_planned_path_ends_at_last_corner_with_small_spacing():
    p = plan(SQUARE, wind=WIND_FROM_N)
    wp = p.waypoints
    np.testing.assert_allclose(wp[0], [0, 0, -100], atol=1e-6)
    np.testing.assert_allclose(wp[-1], [0, 300, -100], atol=1e-6)
    assert np.max(np.linalg.norm(np.diff(wp[:, :2], axis=0), axis=1)) <= 5.0
    assert np.all(np.diff(p.t) > 0)


def test_turns_are_tighter_upwind_in_ground_frame():
    """Turning into the wind the ground track is tighter than turning downwind (trochoid)."""
    upwind = plan([(0, 0, 100), (0, 200, 100), (200, 200, 100)], wind=WIND_FROM_N)  # east -> north
    downwind = plan([(0, 0, 100), (0, 200, 100), (-200, 200, 100)], wind=WIND_FROM_N)  # east -> south
    size = lambda p: p.corners[0]["a"] + p.corners[0]["b"]  # noqa: E731
    assert size(upwind) < size(downwind)


def test_climb_profile_reaches_altitudes_within_envelope():
    corners = [(0, 0, 60), (400, 0, 60), (400, 400, 90), (800, 400, 90)]
    p = plan(corners)
    h = -p.waypoints[:, 2]
    assert h[0] == pytest.approx(60) and h[-1] == pytest.approx(90, abs=1e-6)
    s = p.samples
    w = np.gradient(s["h"], s["t"])
    env = Envelope()
    assert np.max(w) <= VA * np.sin(env.gamma_max(PLAN_BANK)) + 1e-3
    assert all(L["feasible"] for L in p.legs)


def test_climb_starts_at_leg_start_and_descent_ends_at_leg_end():
    p = plan([(0, 0, 60), (400, 0, 60), (400, 600, 70), (0, 600, 60)])
    s, legs = p.samples, p.legs
    t_leg1_start = p.corners[0]["t_start"]  # climbs may begin in the turn that starts the leg
    t_leg2_end = p.t_total
    h = s["h"]
    climb_start = s["t"][np.argmax(h > 60 + 1e-6)]
    assert climb_start == pytest.approx(t_leg1_start, abs=0.1)
    descent_done = s["t"][np.argmax(np.isclose(h, 60) & (s["t"] > t_leg1_start + 5))]
    assert descent_done == pytest.approx(t_leg2_end, abs=0.2)
    assert legs[1]["dh_m"] == 10 and legs[2]["dh_m"] == -10


def test_infeasible_climb_inserts_a_loop():
    corners = [(0, 0, 60), (150, 0, 60), (150, 150, 110), (300, 150, 110)]
    without = plan(corners, auto_loops=False)
    assert not without.legs[1]["feasible"]                # 50 m in ~13 s: too steep
    p = plan(corners)
    assert sum(tr["loops"] for tr in p.corners) >= 1
    assert all(L["feasible"] for L in p.legs)
    assert -p.waypoints[-1, 2] == pytest.approx(110, abs=1e-6)


def test_short_leg_raises():
    with pytest.raises(PlanningError):
        plan([(0, 0, 100), (300, 0, 100), (300, 10, 100), (0, 10, 100)])


def test_every_sample_is_on_the_path_and_ends_exactly_at_the_last_corner():
    """Regression: the final sample (t = t_total) used to miss every segment mask by rounding
    and keep uninitialised memory (a stray waypoint, nondeterministic)."""
    corners = [(0.0, -150.0, 100), (450.0, -150.0, 100), (450.0, 156.0, 100), (156.0, -150.0, 100), (350.0, -150.0, 100)]
    for _ in range(5):
        p = plan(corners, wind=WIND_FROM_N)
        assert np.all(np.isfinite(p.samples["n"])) and np.all(np.isfinite(p.samples["e"]))
        np.testing.assert_allclose(p.waypoints[-1, :2], [350.0, -150.0], atol=1e-6)
        steps = np.linalg.norm(np.diff(p.waypoints[:, :2], axis=0), axis=1)
        assert steps.max() <= 5.0
