"""Unit tests for planner/roadmap.py on a small wall-with-gap world."""
import numpy as np
import pytest

from benders.planning import PlanningError, plan_route

# a wall along N in [-20, 20], E in [-300, 300] with a 30 m gap at E in [-15, 15]
WALLS = [(-20.0, 20.0, -300.0, -15.0), (-20.0, 20.0, 15.0, 300.0)]


def dist(points_ne):
    p = np.atleast_2d(np.asarray(points_ne, dtype=float))
    d = np.full(len(p), np.inf)
    for n0, n1, e0, e1 in WALLS:
        dn = np.maximum.reduce([n0 - p[:, 0], np.zeros(len(p)), p[:, 0] - n1])
        de = np.maximum.reduce([e0 - p[:, 1], np.zeros(len(p)), p[:, 1] - e1])
        d = np.minimum(d, np.hypot(dn, de))
    return d


KW = {"bounds": (-200, 200, -420, 420), "wind": (0.0, 0.0), "altitude": 100.0, "spacing": 40.0, "neighbour_radius": 130.0}


def crosses_gap(path):
    on_wall_row = np.abs(path.waypoints[:, 0]) <= 20
    return bool(np.any(on_wall_row & (np.abs(path.waypoints[:, 1]) <= 15)))


def test_small_margin_goes_through_the_gap():
    res, path = plan_route((160.0, 0.0), np.pi, (-160.0, 0.0), dist, 5.0, **KW)
    assert crosses_gap(path)
    assert res.stats["min_clearance_m"] >= 5.0


def test_large_margin_goes_around():
    res, path = plan_route((160.0, 0.0), np.pi, (-160.0, 0.0), dist, 20.0, **KW)
    assert not crosses_gap(path)
    assert res.stats["min_clearance_m"] >= 20.0
    assert np.max(np.abs(path.waypoints[:, 1])) > 300          # past a wall end


def test_shortcutting_reduces_corners_and_keeps_clearance():
    res, path = plan_route((160.0, 0.0), np.pi, (-160.0, 0.0), dist, 20.0, **KW)
    assert len(res.corners) <= len(res.corners_raw)
    assert np.all(dist(path.waypoints[:, :2]) >= 20.0)


def test_start_inside_margin_raises():
    with pytest.raises(PlanningError):
        plan_route((25.0, 0.0), np.pi, (-160.0, 0.0), dist, 20.0, **KW)
