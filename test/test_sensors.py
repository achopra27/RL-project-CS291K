"""Unit tests for sim/sensors.py."""
import numpy as np
import pytest

from benders.autopilot import (
    altitude_and_rate,
    course_and_ground_speed,
    ground_velocity_ned,
)
from benders.phase0.common import full_trim, trim_state
from benders.sim import PaperPyFly, Sensors
from benders.sim.sensors import VAR_FZ, VAR_VA, VAR_VG


@pytest.fixture(scope="module")
def sim():
    s = PaperPyFly()
    s.seed(0)
    tr = dict(full_trim(PaperPyFly()), roll=np.radians(20))  # banked, so body and NED axes differ
    s.reset(trim_state(s, tr, alt=100.0, wind=(-5.0, 0.0, 0.0), yaw=np.radians(70)))
    return s


def test_disabled_sensors_equal_true_state(sim):
    m = Sensors(enabled=False).measure(sim)
    assert course_and_ground_speed(m) == pytest.approx(course_and_ground_speed(sim.state), abs=1e-12)
    assert altitude_and_rate(m) == pytest.approx(altitude_and_rate(sim.state), abs=1e-12)
    assert m["Va"].value == sim.state["Va"].value
    assert m["f_z"].value == pytest.approx(sim.specific_force[2])
    for k in ("roll", "pitch", "yaw", "omega_p", "omega_q"):
        assert m[k].value == sim.state[k].value


def test_noise_statistics_match_paper(sim):
    sens = Sensors(seed=1)
    n = 20000
    true_v = ground_velocity_ned(sim.state)
    true_va = sim.state["Va"].value
    vg, va, fz = [], [], []
    for _ in range(n):
        m = sens.measure(sim)
        vg.append(m["v_g_ned"].value - true_v)
        va.append(m["Va"].value - true_va)
        fz.append(m["f_z"].value - sim.specific_force[2])
    vg, va, fz = np.array(vg), np.array(va), np.array(fz)
    np.testing.assert_allclose(vg.var(axis=0), VAR_VG, rtol=0.05)
    assert va.var() == pytest.approx(VAR_VA, rel=0.05)
    assert fz.var() == pytest.approx(VAR_FZ, rel=0.05)
    assert abs(vg.mean()) < 3 * np.sqrt(VAR_VG / n) * 3  # bias-free


def test_noisy_vg_reaches_course_computation(sim):
    m = Sensors(seed=2).measure(sim)
    v = m["v_g_ned"].value
    chi, Vg = course_and_ground_speed(m)
    assert chi == pytest.approx(np.arctan2(v[1], v[0]), abs=1e-12)
    assert Vg == pytest.approx(np.hypot(v[0], v[1]), abs=1e-12)
    assert altitude_and_rate(m)[1] == pytest.approx(-v[2], abs=1e-12)


def test_seeded_reproducibility(sim):
    a = [Sensors(seed=7).measure(sim)["Va"].value for _ in range(1)]
    b = [Sensors(seed=7).measure(sim)["Va"].value for _ in range(1)]
    assert a == b
