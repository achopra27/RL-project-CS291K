"""Unit tests for estimator/ (EKF of [26] and the oracle)."""
import numpy as np
import pytest

from benders.autopilot.signals import R_nb_from_quat
from benders.phase0.common import euler_to_quat
from benders.wind import OracleWind, WindEKF, dryden_parameters

MASS, S, VA = 3.364, 0.75, 15.0


def test_dryden_parameters_match_mil_spec():
    L, sigma = dryden_parameters(100.0, 5.0)
    assert L[2] == pytest.approx(100.0)                       # L_w = h
    assert L[0] == pytest.approx(263.0, rel=0.02)             # L_u at 100 m (feet-based formula)
    assert sigma[2] == pytest.approx(0.5)                     # 0.1 V_wG
    assert sigma[0] > sigma[2]


def synthetic_flight(x_true, n=600, dt=0.1, yaw_rate=0.15, alpha=np.radians(3.2), noise=0.0, seed=0):
    """Measurements generated from the EKF's own model, aircraft turning at constant rate."""
    rng = np.random.default_rng(seed)
    ekf_model = WindEKF(dt, MASS, S)
    for k in range(n):
        R_bn = R_nb_from_quat(euler_to_quat(0.0, alpha, yaw_rate * k * dt)).T
        v_r = VA * np.array([np.cos(alpha), 0.0, np.sin(alpha)])
        v_b = v_r + R_bn @ x_true[0:3]
        u_rm = VA / x_true[8]
        z = ekf_model.h(x_true, v_b, R_bn, u_rm)
        yield v_b, R_bn, u_rm, z[0] + noise * rng.normal()


@pytest.mark.parametrize("wind", [(-5.0, 0.0), (3.0, -4.0)])
def test_ekf_recovers_steady_wind_from_model_data(wind):
    x_true = np.array([wind[0], wind[1], 0.0, 0, 0, 0, 0.087, 4.0, 1.0])
    ekf = WindEKF(0.1, MASS, S)
    for v_b, R_bn, u_rm, fz in synthetic_flight(x_true, noise=0.03):
        ekf.step(v_b, R_bn, u_rm, 100.0, fz)
    np.testing.assert_allclose(ekf.steady_wind[:2] + ekf.x[3:5], wind, atol=0.3)
    np.testing.assert_allclose(ekf.steady_wind[:2], wind, atol=0.5)


def test_paper_tuning_puts_the_wind_into_the_turbulent_state():
    """Documents why the default is re-tuned: [26]'s P0/Q freeze the steady wind here."""
    x_true = np.array([-5.0, 0.0, 0.0, 0, 0, 0, 0.087, 4.0, 1.0])
    ekf = WindEKF(0.1, MASS, S, tuning="paper")
    for v_b, R_bn, u_rm, fz in synthetic_flight(x_true, n=300):
        ekf.step(v_b, R_bn, u_rm, 100.0, fz)
    assert abs(ekf.steady_wind[0]) < 1.0           # steady part barely moves
    assert ekf.x[3] < -2.5                         # most of the wind sits in the turbulent state


def test_ekf_covariance_stays_symmetric_positive():
    x_true = np.array([-5.0, 0.0, 0.0, 0, 0, 0, 0.087, 4.0, 1.0])
    ekf = WindEKF(0.1, MASS, S)
    for v_b, R_bn, u_rm, fz in synthetic_flight(x_true, n=200, noise=0.05):
        ekf.step(v_b, R_bn, u_rm, 100.0, fz)
    np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-10)
    assert np.all(np.linalg.eigvalsh(ekf.P) > 0)


def test_rejects_unknown_tuning():
    with pytest.raises(ValueError):
        WindEKF(0.1, MASS, S, tuning="other")


def test_oracle_delays_and_low_passes():
    o = OracleWind(dt=0.1, tau=10.0, delay=2.0)
    est = [o.step((-5.0, 0.0, 0.0))[0] for _ in range(20)]
    assert all(e == 0.0 for e in est)              # nothing during the 2 s delay
    for _ in range(1000):
        e = o.step((-5.0, 0.0, 0.0))
    assert e[0] == pytest.approx(-5.0, abs=0.01)
