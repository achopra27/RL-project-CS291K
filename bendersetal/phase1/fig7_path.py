"""The paper's Fig. 7 level-flight path, read off the figure, as waypoints for P6/P7.

Reading (page 6 rendered at 300 dpi; 1.34 px/m east, 1.30 px/m north). Each straight leg
was read from the black "planned path" and extended to its neighbours to get the corner
vertices below (N, E in metres). Flight order, from the arrows:

  Part A (planned without wind knowledge)
    start at Pos. A heading north; small counter-clockwise triangle on the left;
    north along E = -150; large clockwise triangle on the right; back north along
    E = -150, passing Pos. B (0, -150) for the second time (the paper re-plans here).
  Part B (re-planned with the estimated wind)
    north to N = 450; clockwise triangle on top; north along E = -150 again.

The paper's planner rounds corners with trochoids (eq. 1-3); that planner is Phase 2. Here
each corner is a circular fillet:
    Part A: R = Va^2 / (g tan 40 deg) = 27.3 m          (still air, as the paper planned A)
    Part B: R = (Va + W)^2 / (g tan 40 deg) = 48.6 m    (worst-case 5 m/s wind)
40 deg is the planning bank angle (PLAN.md: S&P's margin below the 45 deg limit). Waypoints
are spaced at most 5 m apart, as the paper discretises its paths ("< 5 m").

Known differences from the figure (overlay checked): the paper's Part A corners are tighter
(it planned for still air at up to 45 deg), most visibly at the two bottom corners; Part B
corners here are rounder than the paper's wind-aware trochoids, which are tight when
turning into the wind. Part B stays flyable at <= 40 deg in the 5 m/s wind (what a
wind-aware planner guarantees); Part A, planned for still air, is too tight in tailwind
turns (the paper's point about Part A).

This is an approximation of the paper's geometry: corner positions are within roughly
+-5 m of the figure, and the turn shapes differ (circles, not trochoids).
"""
import numpy as np

VA, WIND, G = 15.0, 5.0, 9.81
PLAN_BANK = np.radians(40.0)
R_A = VA ** 2 / (G * np.tan(PLAN_BANK))
R_B = (VA + WIND) ** 2 / (G * np.tan(PLAN_BANK))
SPACING = 5.0
ALTITUDE = 100.0

POS_A = (30.0, -167.0)
POS_B = (0.0, -150.0)
# corner vertices (N, E) and the fillet radius used at each
PART_A = [(73.5, -167.0), (73.5, -338.0), (-125.0, -150.0), (150.0, -150.0), (150.0, 157.0), (-136.0, -150.0)]
PART_B = [(450.0, -150.0), (450.0, 156.0), (156.0, -150.0)]
END = (350.0, -150.0)


def _unit(v):
    return v / np.linalg.norm(v)


def _resample(a, b, spacing):
    n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
    return [a + (b - a) * i / n for i in range(n)]


def _fillet(p_prev, v, p_next, R):
    """Tangent points and arc samples of a circular fillet of radius R at corner v."""
    d1, d2 = _unit(v - p_prev), _unit(p_next - v)
    turn = np.arctan2(d1[0] * d2[1] - d1[1] * d2[0], d1 @ d2)   # >0: right turn (N-E plane)
    T = R * np.tan(abs(turn) / 2)
    if T > min(np.linalg.norm(v - p_prev), np.linalg.norm(p_next - v)):
        raise ValueError(f"fillet R={R:.1f} m does not fit at corner {v}")
    start, end = v - d1 * T, v + d2 * T
    right = np.array([-d1[1], d1[0]])
    center = start + np.sign(turn) * R * right
    a0 = np.arctan2(start[1] - center[1], start[0] - center[0])
    n = max(2, int(np.ceil(R * abs(turn) / SPACING)))
    angles = a0 + np.linspace(0.0, turn, n + 1)
    arc = [center + R * np.array([np.cos(a), np.sin(a)]) for a in angles]
    return start, end, arc


def build():
    """Returns (waypoints (N, 3) NED, info dict with Pos. B index and part boundaries)."""
    corners = [np.array(POS_A)] + [np.array(c) for c in PART_A + PART_B] + [np.array(END)]
    radii = [R_A] * len(PART_A) + [R_B] * len(PART_B)
    pts, cursor = [], corners[0]
    for k in range(1, len(corners) - 1):
        start, end, arc = _fillet(corners[k - 1], corners[k], corners[k + 1], radii[k - 1])
        pts += _resample(cursor, start, SPACING)
        pts += arc[:-1]
        cursor = end
    pts += _resample(cursor, corners[-1], SPACING) + [corners[-1]]
    ne = np.array(pts)
    keep = np.r_[True, np.linalg.norm(np.diff(ne, axis=0), axis=1) > 1e-6]
    ne = ne[keep]
    wp = np.column_stack([ne, np.full(len(ne), -ALTITUDE)])

    # Pos. B: the waypoint closest to (0, -150) on the second pass up the vertical (after the
    # last Part A corner, before the first Part B corner)
    d = np.linalg.norm(ne - np.array(POS_B), axis=1)
    last_a = np.argmin(np.linalg.norm(ne - (np.array(PART_A[-1]) + [40.0, 0.0]), axis=1))
    i_b = int(last_a + np.argmin(d[last_a:last_a + 60]))
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ne, axis=0), axis=1))]
    info = {"pos_b_index": i_b, "length_m": float(s[-1]), "part_a_length_m": float(s[i_b]),
            "R_A_m": R_A, "R_B_m": R_B, "max_spacing_m": float(np.max(np.diff(s))), "n_waypoints": len(wp)}
    return wp, info


if __name__ == "__main__":
    wp, info = build()
    print(info)
