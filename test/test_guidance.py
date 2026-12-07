"""P1 unit tests for the guidance layer (PLAN.md, "Phase 1 scope and acceptance")."""
import numpy as np
import pytest

from benders.autopilot import wrap
from benders.guidance import (
    LOS_DISTANCE,
    Guidance,
    PathManager,
    clean_waypoints,
    commanded_altitude,
    cross_track_error,
    los_course,
    switching_normal,
)
from benders.guidance.path_following import PAPER_LOS_DISTANCE

NORTH = 0.0


def straight(n=10, step=5.0, heading=0.0, alt=100.0, climb=0.0):
    """Waypoints every `step` m along `heading`, climbing `climb` m per step."""
    d = np.array([np.cos(heading), np.sin(heading)])
    return np.array([[i * step * d[0], i * step * d[1], -(alt + i * climb)] for i in range(n)])


def corner(leg=50.0, step=5.0, turn_deg=90.0, alt=100.0):
    """North for `leg` m, then turn right by turn_deg, `leg` m more."""
    a = straight(int(leg / step) + 1, step, 0.0, alt)
    h2 = np.radians(turn_deg)
    d2 = np.array([np.cos(h2), np.sin(h2)])
    b = np.array([[a[-1, 0] + i * step * d2[0], a[-1, 1] + i * step * d2[1], -alt] for i in range(1, int(leg / step) + 1)])
    return np.vstack([a, b])


# ------------------------------------------------------------------ LOS (eq. 12-13 corrected)

def test_cross_track_positive_right_of_path():
    assert cross_track_error([0.0, 10.0, -100], [0, 0, -100], NORTH) == pytest.approx(10.0)   # east of a north path
    assert cross_track_error([0.0, -10.0, -100], [0, 0, -100], NORTH) == pytest.approx(-10.0)
    assert cross_track_error([30.0, 0.0, -100], [0, 0, -100], NORTH) == pytest.approx(0.0)


def test_los_turns_back_toward_path():
    # 10 m right (east) of a north path: command a left (negative) correction of atan(10/dL)
    chi_c = los_course(NORTH, cross_track_error([0, 10, -100], [0, 0, -100], NORTH))
    assert chi_c == pytest.approx(-np.arctan(10 / LOS_DISTANCE))
    chi_c = los_course(NORTH, cross_track_error([0, -10, -100], [0, 0, -100], NORTH))
    assert chi_c > 0


def test_los_sign_holds_for_any_path_direction():
    for chi_p in np.radians([0, 45, 90, 135, 180, -135, -90, -45]):
        right = np.array([-np.sin(chi_p), np.cos(chi_p)]) * 5.0  # 5 m right of the path
        e = cross_track_error([right[0], right[1], -100], [0, 0, -100], chi_p)
        assert e == pytest.approx(5.0)
        assert wrap(los_course(chi_p, e) - chi_p) < 0  # correction to the left


def test_paper_printed_eq12_steers_away():
    """Documents the printed sign error: e = p_A - p with chi_c = chi_d + atan(-e_py/dL)."""
    p, p_A = np.array([0.0, 10.0]), np.array([0.0, 0.0])
    e = p_A - p
    e_py_paper = -np.sin(NORTH) * e[0] + np.cos(NORTH) * e[1]   # eq. 13 as printed
    chi_c_paper = NORTH + np.arctan(-e_py_paper / 12.0)          # eq. 12 as printed
    assert chi_c_paper > 0  # aircraft is east of the path and turns further east


# ------------------------------------------------------------------ vertical (eq. 14 corrected)

def test_climbing_segment_commands_rising_altitude():
    r, q = np.array([0.0, 0.0, -100.0]), np.array([1.0, 0.0, -0.1]) / np.hypot(1.0, 0.1)
    h = [commanded_altitude([x, 0.0, -100.0], r, q) for x in (0.0, 10.0, 20.0)]
    assert h == pytest.approx([100.0, 101.0, 102.0])


def test_descending_and_level_segments():
    r = np.array([0.0, 0.0, -100.0])
    q_down = np.array([1.0, 0.0, 0.1]) / np.hypot(1.0, 0.1)
    assert commanded_altitude([10.0, 0.0, -100.0], r, q_down) == pytest.approx(99.0)
    assert commanded_altitude([10.0, 3.0, -90.0], r, np.array([1.0, 0.0, 0.0])) == pytest.approx(100.0)


def test_vertical_ignores_cross_track_offset():
    r, q = np.array([0.0, 0.0, -100.0]), np.array([1.0, 0.0, -0.1]) / np.hypot(1.0, 0.1)
    assert commanded_altitude([10.0, 8.0, -100.0], r, q) == pytest.approx(101.0)


# ------------------------------------------------------------------ path manager (eq. 10-11 corrected)

def test_switch_at_bisector_on_a_right_angle():
    wp = corner(leg=50.0)          # corner at (50, 0)
    pm = PathManager(wp)
    pm.i = 9                       # segment (45,0) -> (50,0), next goes east
    n = switching_normal(wp[9], wp[10], wp[11])
    assert n == pytest.approx(np.array([1, 1, 0]) / np.sqrt(2))
    assert pm.update([48.0, 0.0, -100.0]) == 9           # before the bisector
    assert pm.update([49.0, 1.5, -100.0]) == 10          # just past it: (p - B).n > 0


def test_collinear_segments_switch_at_perpendicular_plane():
    pm = PathManager(straight(5))
    assert pm.update([4.99, 0.0, -100.0]) == 0
    assert pm.update([5.01, 0.0, -100.0]) == 1
    assert pm.update([12.0, 3.0, -100.0]) == 2           # several switches in one update


def test_paper_printed_eq11_is_degenerate():
    """Documents the printed error: n = (q_AB - q_BC)/||.|| with 0 >= (p - p_B).n."""
    A, B, C = np.array([0.0, 0, 0]), np.array([50.0, 0, 0]), np.array([50.0, 50, 0])
    q_ab, q_bc = (B - A) / 50, (C - B) / 50
    n_paper = (q_ab - q_bc) / np.linalg.norm(q_ab - q_bc)
    assert 0 >= (A - B) @ n_paper                          # "switches" already at p_A
    C_straight = np.array([100.0, 0, 0])                   # collinear segment after B
    q_bc_straight = (C_straight - B) / 50
    assert np.linalg.norm(q_ab - q_bc_straight) == 0       # collinear: n undefined (0/0)


def test_reversal_normal_falls_back_to_incoming_direction():
    A, B, C = np.array([0.0, 0, 0]), np.array([10.0, 0, 0]), np.array([0.0, 0, 0])
    assert switching_normal(A, B, C) == pytest.approx(np.array([1.0, 0, 0]))


def test_finished_after_last_waypoint():
    pm = PathManager(straight(3))                        # ends at (10, 0)
    pm.update([9.0, 0.0, -100.0])
    assert not pm.finished
    pm.update([10.5, 0.0, -100.0])
    assert pm.finished and pm.i == 1


def test_clean_waypoints_drops_duplicates_and_validates():
    wp = clean_waypoints([[0, 0, 0], [0, 0, 0], [5, 0, 0]])
    assert len(wp) == 2
    with pytest.raises(ValueError):
        clean_waypoints([[0, 0, 0], [0, 0, 0]])


# ------------------------------------------------------------------ predicted waypoint (dT = 0.5 s)

def test_predicted_waypoint_on_straight():
    pm = PathManager(straight(10), look_ahead_time=0.5)
    pm.update([7.0, 0.0, -100.0])
    p_pred, j = pm.predicted_waypoint([7.0, 0.0, -100.0], Vg=15.0)
    assert p_pred == pytest.approx([14.5, 0.0, -100.0]) and j == 2
    assert pm.chi_d([7.0, 0.0, -100.0], 15.0) == pytest.approx(0.0)


def test_predicted_waypoint_anticipates_corner():
    wp = corner(leg=50.0)
    pm = PathManager(wp, look_ahead_time=0.5)
    pos = [44.0, 0.0, -100.0]
    pm.update(pos)
    assert pm.chi_d(pos, Vg=15.0) == pytest.approx(np.pi / 2)  # 7.5 m ahead is past the corner
    pos = [40.0, 0.0, -100.0]
    assert pm.chi_d(pos, Vg=15.0) == pytest.approx(0.0)        # 7.5 m ahead is still before it


# ------------------------------------------------------------------ Guidance wrapper

class V:
    def __init__(self, value):
        self.value = value


def fake_state(n, e, alt, v_ned):
    from benders.phase0.common import euler_to_quat
    yaw = np.arctan2(v_ned[1], v_ned[0])
    return {"position_n": V(n), "position_e": V(e), "position_d": V(-alt),
            "attitude": V(euler_to_quat(0.0, 0.0, yaw)),
            "velocity_u": V(np.hypot(v_ned[0], v_ned[1])), "velocity_v": V(0.0), "velocity_w": V(v_ned[2])}


def test_guidance_on_path_commands_path_course_and_altitude():
    g = Guidance(straight(20, heading=np.radians(30), climb=0.5))
    chi_c, h_c, va_c = g.command(fake_state(*(np.array([np.cos(np.radians(30)), np.sin(np.radians(30))]) * 22.0),
                                            102.2, (12.99, 7.5, 0.0)))
    assert chi_c == pytest.approx(np.radians(30), abs=1e-6)
    assert h_c == pytest.approx(100.0 + 22.0 * 0.5 / 5.0, abs=1e-3)
    assert abs(g.last["e_py"]) < 1e-9 and va_c == 15.0


def test_los_distance_deviation_is_explicit():
    assert PAPER_LOS_DISTANCE == 12.0 and LOS_DISTANCE == 30.0
    e = 10.0
    assert los_course(0.0, e, PAPER_LOS_DISTANCE) == pytest.approx(-np.arctan(10 / 12))


def test_look_ahead_time_deviation_is_explicit():
    from benders.guidance import LOOK_AHEAD_TIME, PAPER_LOOK_AHEAD_TIME
    assert PAPER_LOOK_AHEAD_TIME == 0.5 and LOOK_AHEAD_TIME == 1.5
    pm = PathManager(straight(20))
    pm.update([7.0, 0.0, -100.0])
    p_pred, _ = pm.predicted_waypoint([7.0, 0.0, -100.0], Vg=15.0)
    assert p_pred[0] == pytest.approx(7.0 + 22.5)
