"""The paper's climbing scenario (Fig. 9-12): routes read off the figures.

Both plans start at (N, E) = (-212, -50) heading north at 60 m and end at (170, -119)
at 110 m. Wind 6 m/s: "headwind" psi_w = 180 deg (from the north), "tailwind" psi_w = 0.

Headwind plan (Fig. 9-10). Corners read off Fig. 10 (300 dpi; 1.567 px/m east,
1.79 px/m north): north, then north-west, then a short north leg, then NNE to the end.
Altitude (Fig. 9): level at 60 m until ~270 m along the path, then a climb to 110 m on
the last leg.

Tailwind plan (Fig. 11-12). In a tailwind the same climb is too steep, so the paper's
roadmap search routes a counter-clockwise triangular detour of about 500 m north-west
of the climb (Fig. 12). Each straight line of the detour was read from two points on the
black planned path (zoomed 2x) and the corners are the lines' intersections:
  upper diagonal  through (15, -150) and (202, -293)   heading ~323 deg
  left side       through (211, -333) and (162, -365)  heading ~213 deg
  lower diagonal  through (159, -360) and (68, -210)   heading ~121 deg
  final leg       through (77, -190) and (170, -119)   heading ~37 deg
Altitudes (Fig. 11): 60 m until the detour starts (~250 m), 80 m by the detour's top
(~500 m), a plateau, 110 m by the end of the lower diagonal (~780 m), then level.

The detour is the paper's route choice (a roadmap search, Phase 4 here); our planner then
plans its turns and climbs. Our corner-loop rule can't produce it: a 360 deg turn in a
6 m/s wind drifts ~68 m downwind, more than the 33-34 m legs around the climb can absorb.
"""
import numpy as np

START = (-212.0, -50.0)
END = (170.0, -119.0)
H0, H1, H_MID = 60.0, 110.0, 80.0
WIND = 6.0
HEADWIND = (-WIND, 0.0)   # from the north (psi_w = 180 deg): air moves south
TAILWIND = (WIND, 0.0)    # from the south (psi_w = 0 deg): air moves north

HEADWIND_ROUTE = [(*START, H0), (-178.0, -50.0, H0), (-28.0, -150.0, H0), (5.0, -150.0, H0), (*END, H1)]


def _line(p, q):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return p, (q - p) / np.linalg.norm(q - p)


def _intersect(l1, l2):
    (p1, d1), (p2, d2) = l1, l2
    s = np.linalg.solve(np.column_stack([d1, -d2]), p2 - p1)
    return p1 + s[0] * d1


UPPER = _line((15.0, -150.0), (202.0, -293.0))
LEFT = _line((211.0, -333.0), (162.0, -365.0))
LOWER = _line((159.0, -360.0), (68.0, -210.0))
FINAL = _line((77.0, -190.0), END)

V_TOP = _intersect(UPPER, LEFT)
V_LEFT = _intersect(LEFT, LOWER)
V_LOW = _intersect(LOWER, FINAL)

TAILWIND_ROUTE = [(*START, H0), (-178.0, -50.0, H0), (-28.0, -150.0, H0), (15.0, -150.0, H0),
                  (*V_TOP, H_MID), (*V_LEFT, H_MID), (*V_LOW, H1), (*END, H1)]


if __name__ == "__main__":
    for name, r in (("headwind", HEADWIND_ROUTE), ("tailwind", TAILWIND_ROUTE)):
        c = np.asarray(r)
        L = np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1)
        print(name, "corners:", np.round(c, 1).tolist())
        print("   leg lengths:", np.round(L, 1).tolist(), "total", round(float(L.sum()), 1))
