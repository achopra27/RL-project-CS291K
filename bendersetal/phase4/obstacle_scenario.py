"""The paper's obstacle scenario (Fig. 13-16), read off the figures, and clearance geometry.

Geometry (Fig. 13 and 16 at 300 dpi; both agree to ~2 m):
  two rectangular obstacles, N in [-52, 52] m; west E in [-366, -14] m, east E from +14 m
  (it extends past the plot; taken to E = 1000 m). A 28 m gap at E ~ 0.
  Steady wind 10 m/s from the north (psi_w = 180 deg); Dryden turbulence, W20 = 8 m/s.
  Start at about (N, E) = (270, 400) heading south (used: (285, 400), see START_N); goal
  about (-110, 300).

Routes (each straight line read from two points on the black planned path; corners are the
lines' intersections):
  S = 10 m (Fig. 13): south, south-west, west, west-south-west into the gap, south through
                      the gap (downwind), east to the goal.
  S = 30 m (Fig. 16): south, south-west, west along N ~ 141, west-south-west, south along
                      E ~ -399 around the west end of the west obstacle, east to the goal.
Altitude is not given; 100 m is used (it only sets the turbulence length scales).
"""
import numpy as np

WIND_MPS = 10.0
WIND = (-WIND_MPS, 0.0)      # from the north: air moves south
W20 = 8.0
ALTITUDE = 100.0

OBSTACLES = [  # (n_min, n_max, e_min, e_max)
    (-52.0, 52.0, -366.0, -14.0),
    (-52.0, 52.0, 14.0, 1000.0),
]


def _line(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return p, (q - p) / np.linalg.norm(q - p)


def _x(l1, l2):
    (p1, d1), (p2, d2) = l1, l2
    s = np.linalg.solve(np.column_stack([d1, -d2]), p2 - p1)
    return p1 + s[0] * d1


def _route(lines, start, goal, alt=ALTITUDE):
    pts = [np.asarray(start, float)] + [_x(lines[i], lines[i + 1]) for i in range(len(lines) - 1)] + [np.asarray(goal, float)]
    return [(float(p[0]), float(p[1]), alt) for p in pts]


# S = 10 m route (Fig. 13; 0.946 px/m east, 1.031 px/m north)
_R10 = [_line((274, 400), (221, 400)),          # south from the start
        _line((221, 385), (163, 263)),          # south-west
        _line((144, 221), (139, 136)),          # nearly west
        _line((139, 136), (100, 4)),            # west-south-west into the gap
        _line((60, 0), (-60, 0)),               # south through the gap
        _line((-99, 31), (-109, 295))]          # east to the goal
START_N = 285.0  # moved ~11-15 m north of the plotted start so the first turn fits at our
                 # 40 deg planning bank in the 10 m/s tailwind (the paper plans at up to 45 deg)
ROUTE_S10 = _route(_R10, (START_N, 400), (-109, 295))

# S = 30 m route (Fig. 16; 0.9475 px/m east, 1.03 px/m north)
_R30 = [_line((270, 400), (226, 400)),
        _line((226, 389), (134, 205)),
        _line((139, 194), (141, -270)),
        _line((141, -270), (105, -381)),
        _line((81, -399), (-45, -399)),
        _line((-98, -365), (-110, 316))]
ROUTE_S30 = _route(_R30, (START_N, 400), (-110, 316))

PAPER = {  # Tables III-IV
    "S10_no_turbulence": {"t_est": 66, "t_sim": 64, "rms": 3.0, "max": 9.3},
    "S10_turbulence": {"t_est": 66, "t_sim": 70, "rms": 5.38, "max": 20.0},
    "S30_no_turbulence": {"t_est": 146, "t_sim": 163, "rms": 2.4, "max": 11.0},
    "S30_turbulence": {"t_est": 146, "t_sim": 163, "rms": 2.8, "max": 15.3},
}


def distance_to_obstacles(points_ne):
    """Shortest horizontal distance [m] from each point to any obstacle (0 inside)."""
    p = np.atleast_2d(np.asarray(points_ne, dtype=float))
    d = np.full(len(p), np.inf)
    for n0, n1, e0, e1 in OBSTACLES:
        dn = np.maximum.reduce([n0 - p[:, 0], np.zeros(len(p)), p[:, 0] - n1])
        de = np.maximum.reduce([e0 - p[:, 1], np.zeros(len(p)), p[:, 1] - e1])
        d = np.minimum(d, np.hypot(dn, de))
    return d


if __name__ == "__main__":
    for name, r in (("S10", ROUTE_S10), ("S30", ROUTE_S30)):
        c = np.asarray(r)
        L = np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1)
        print(name, np.round(c[:, :2], 1).tolist(), "legs", np.round(L, 1).tolist(), "total", round(float(L.sum()), 1),
              "min corner clearance", round(float(distance_to_obstacles(c[:, :2]).min()), 1))
