"""Path following (paper §IV-2): LOS course law and vertical law, with the sign corrections.

Horizontal (eq. 12-13, corrected; PLAN.md "Paper specification gaps"):
    e_py = -sin(chi_p) (p_n - r_n) + cos(chi_p) (p_e - r_e)    (Beard: e = p - r, r = p_A)
    chi_c = chi_d - atan(e_py / dL),                          dL = 30 m (paper: 12 m)
e_py > 0 when the aircraft is right of the path, which commands a left correction. The
paper prints e = p_A - p together with chi_c = chi_d + atan(-e_py / dL), which steers away
from the path.

Vertical (eq. 14, corrected; Beard ch. 10):
    n_lon = (q x k) / ||q x k||,  e = p - r,  s = e - (e . n_lon) n_lon
    h_c = -r_d - sqrt(s_n^2 + s_e^2) * q_d / sqrt(q_n^2 + q_e^2)
The paper prints "+" before the square root, which commands altitude *below* p_A along a
climbing segment.
"""
import numpy as np

from ..autopilot import wrap

PAPER_LOS_DISTANCE = 12.0  # [m] the paper's dL
LOS_DISTANCE = 30.0        # [m] used here. With dL = 12 m the LOS loop is faster than our course
                           # loop can follow (linear: 6 deg phase margin, damping 0.04; in the sim
                           # an undamped +-15-35 m snake that led to a departure). 30 m gives 43 deg
                           # phase margin. The roll loop, limited by PyFly's X8 dutch roll, sets the
                           # course-loop bandwidth (PLAN.md, "Guidance").


def cross_track_error(p, r, chi_p):
    """Signed horizontal cross-track error [m], positive right of the path (eq. 13 corrected)."""
    return float(-np.sin(chi_p) * (p[0] - r[0]) + np.cos(chi_p) * (p[1] - r[1]))


def los_course(chi_d, e_py, los_distance=LOS_DISTANCE):
    """Commanded course (eq. 12 corrected)."""
    return float(wrap(chi_d - np.arctan(e_py / los_distance)))


def commanded_altitude(p, r, q):
    """Commanded altitude [m, up] on the segment from r along unit vector q (eq. 14 corrected)."""
    p, r, q = (np.asarray(x, dtype=float) for x in (p, r, q))
    e = p - r
    k = np.array([0.0, 0.0, 1.0])
    qh = np.hypot(q[0], q[1])
    if qh < 1e-9:  # vertical segment: no horizontal progress to scale by
        return float(-r[2])
    n_lon = np.cross(q, k)
    n_lon /= np.linalg.norm(n_lon)
    s = e - (e @ n_lon) * n_lon
    return float(-r[2] - np.hypot(s[0], s[1]) * q[2] / qh)
