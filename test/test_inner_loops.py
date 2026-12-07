"""Unit tests for autopilot.inner_loops and the PaperPyFly inertia override."""
import numpy as np
import pytest
from pyfly.pyfly import PyFly

from benders.autopilot import InnerLoops, LoopGains, design_roll_gains, roll_plant
from benders.autopilot.inner_loops import _PID, AILERON_MAX, ELEVON_MAX, ELEVON_MIN
from benders.sim import PaperPyFly

TRIM = {"elevator": np.radians(0.935), "aileron": np.radians(0.096), "throttle": 0.2307, "pitch": np.radians(3.24)}


class V:
    def __init__(self, value):
        self.value = value


def state(roll=0.0, pitch=TRIM["pitch"], Va=15.0, p=0.0, q=0.0):
    return {"roll": V(roll), "pitch": V(pitch), "Va": V(Va), "omega_p": V(p), "omega_q": V(q)}


@pytest.fixture(scope="module")
def params():
    return PaperPyFly().params


def test_roll_plant_matches_beard_terms(params):
    a1, a2 = roll_plant(params, 15.0)
    assert a1 == pytest.approx(25.51, abs=0.05)
    assert a2 == pytest.approx(106.35, abs=0.05)


@pytest.mark.parametrize("pole,kd", [(4.0, 0.0), (6.0, 0.05), (8.0, 0.1)])
def test_design_places_dominant_pole(params, pole, kd):
    g, (a1, a2) = design_roll_gains(params, pole=pole, kd=kd)
    roots = np.roots([1, a1 + a2 * g.kd, a2 * g.kp])  # PD closed loop
    assert max(roots.real) == pytest.approx(-pole, rel=1e-9)
    assert g.ki == pytest.approx(g.kp * 0.1 * pole)


def test_design_rejects_unreachable_pole(params):
    with pytest.raises(ValueError):
        design_roll_gains(params, pole=50.0, kd=0.0)


def test_aileron_limit_respects_both_elevons():
    for de in np.radians([-30, -10, 0, 0.935, 10, 35]):
        lim = InnerLoops.aileron_limit(de)
        assert 0.0 <= lim <= AILERON_MAX
        assert ELEVON_MIN - 1e-12 <= de - lim and de + lim <= ELEVON_MAX + 1e-12
    assert InnerLoops.aileron_limit(np.radians(35)) == 0.0


def test_positive_roll_error_gives_positive_aileron():
    loops = InnerLoops(0.01, TRIM, LoopGains(1.0, 0.0, 0.0), roll_cmd_tau=0.0)
    u = loops.action(state(roll=0.0), np.radians(10), TRIM["pitch"], 15.0)
    assert u[1] > TRIM["aileron"]


def test_trim_feedforward_at_zero_error():
    loops = InnerLoops(0.01, TRIM, LoopGains(1.0, 0.5, 0.05))
    u = loops.action(state(), 0.0, TRIM["pitch"], 15.0)
    np.testing.assert_allclose(u, [TRIM["elevator"], TRIM["aileron"], TRIM["throttle"]], atol=1e-12)


def test_roll_command_lag_starts_from_current_bank():
    loops = InnerLoops(0.01, TRIM, LoopGains(1.0, 0.0, 0.0), roll_cmd_tau=0.3)
    loops.action(state(roll=np.radians(20)), np.radians(20), TRIM["pitch"], 15.0)
    assert loops.last["phi_ref"] == pytest.approx(np.radians(20))
    loops.action(state(roll=np.radians(20)), np.radians(30), TRIM["pitch"], 15.0)
    assert np.radians(20) < loops.last["phi_ref"] < np.radians(30)


def test_anti_windup_stops_integration_in_saturation():
    pid = _PID(LoopGains(1.0, 1.0, 0.0), dt=0.01)
    for _ in range(100):
        u = pid.update(error=10.0, rate=0.0, u_min=-0.5, u_max=0.5)
    assert u == 0.5 and pid.integral == 0.0
    pid.update(error=-0.1, rate=0.0, u_min=-0.5, u_max=0.5)  # error reverses: integrate again
    assert pid.integral < 0.0


def test_inertia_override_default_is_unchanged():
    stock, paper = PyFly(), PaperPyFly()
    np.testing.assert_array_equal(stock.I, paper.I)
    assert stock.gammas == paper.gammas


def test_inertia_override_recomputes_gammas_in_place():
    sim = PaperPyFly(config_kw={"inertia_override": {"Jxz": 0.12}})
    I_ref = sim.I
    assert sim.params["Jxz"] == 0.12 and sim.I[0, 2] == -0.12
    g0 = sim.params["Jx"] * sim.params["Jz"] - 0.12 ** 2
    assert sim.gammas[0] == pytest.approx(g0)
    assert sim.gammas[3] == pytest.approx(sim.params["Jz"] / g0)
    # energy states hold a reference to the same matrix
    assert any(getattr(v, "inertia_matrix", None) is I_ref for v in sim.state.values())


def test_inertia_override_rejects_unknown_keys():
    with pytest.raises(KeyError):
        PaperPyFly(config_kw={"inertia_override": {"Jyy": 1.0}})


def test_elevator_limited_to_keep_aileron_reserve():
    from benders.autopilot.inner_loops import (
        AILERON_RESERVE,
        ELEVATOR_MAX,
        ELEVATOR_MIN,
    )
    loops = InnerLoops(0.01, TRIM, LoopGains(1.0, 0.0, 0.0), roll_cmd_tau=0.0)
    u = loops.action(state(pitch=np.radians(60)), np.radians(40), 0.0, 15.0)   # wants full nose-down
    assert u[0] == pytest.approx(ELEVATOR_MAX)
    assert loops.last["aileron_limit"] == pytest.approx(AILERON_RESERVE)
    assert abs(u[1]) == pytest.approx(AILERON_RESERVE)  # roll still commanded
    u = loops.action(state(pitch=np.radians(-60)), 0.0, np.radians(30), 15.0)  # full nose-up
    assert u[0] == pytest.approx(ELEVATOR_MIN)
