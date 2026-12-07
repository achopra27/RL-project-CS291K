"""Unit tests for gnc/ (the Fig. 3 loop): planning and re-planning logic, no simulation."""
import numpy as np
import pytest

from benders.gnc import GNC, Mission, Segment
from benders.sim import PaperPyFly

TRIM = {"elevator": np.radians(0.935), "aileron": 0.0, "throttle": 0.2307, "pitch": np.radians(3.24)}
A = [(0.0, 0.0, 100.0), (300.0, 0.0, 100.0), (300.0, 300.0, 100.0)]
B = [(300.0, 300.0, 100.0), (0.0, 300.0, 100.0), (0.0, 600.0, 100.0)]


@pytest.fixture(scope="module")
def params():
    return PaperPyFly().params


def make(params, seg_b, estimator="ekf"):
    return GNC(0.01, params, TRIM, Mission([Segment(corners=A, name="A"), seg_b]), estimator=estimator)


def test_first_segment_planned_at_start_without_wind(params):
    g = make(params, Segment(corners=B, wind_source="zero"))
    assert len(g.plans) == 1 and g.plans[0]["wind_used"] == (0.0, 0.0) and g.plans[0]["t_planned"] == 0.0


def test_replanning_uses_the_estimate_at_that_moment(params):
    g = make(params, Segment(corners=B, wind_source="estimate", name="B"))
    g.ekf.x[0:2] = (-4.2, 1.3)                 # pretend the EKF has converged
    g._start_segment(1, t=55.0)
    assert g.plans[1]["wind_used"] == pytest.approx((-4.2, 1.3))
    assert g.plans[1]["t_planned"] == 55.0 and g.segment_index == 1
    np.testing.assert_allclose(g.guidance.manager.wp[0], [300.0, 300.0, -100.0], atol=1e-6)


def test_fixed_wind_segment(params):
    g = make(params, Segment(corners=B, wind_source="fixed", wind=(-5.0, 0.0)))
    g._start_segment(1, t=10.0)
    assert g.plans[1]["wind_used"] == (-5.0, 0.0)


def test_estimate_without_estimator_raises(params):
    g = make(params, Segment(corners=B, wind_source="estimate"), estimator=None)
    with pytest.raises(ValueError):
        g._start_segment(1, t=10.0)


def test_segment_must_start_where_previous_ends(params):
    bad = [(0.0, 300.0, 100.0), (0.0, 600.0, 100.0)]
    g = make(params, Segment(corners=bad, wind_source="zero"))
    with pytest.raises(ValueError):
        g._start_segment(1, t=10.0)


def test_rejects_unknown_estimator(params):
    with pytest.raises(ValueError):
        make(params, Segment(corners=B), estimator="kalman")
