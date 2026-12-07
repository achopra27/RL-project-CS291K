"""Path manager (paper §IV-1, Beard & McLain ch. 10): waypoint switching and the predicted waypoint.

Waypoint switching (eq. 10-11, corrected). The current segment runs from p_A to p_B; p_C
is the waypoint after p_B. The manager moves on to segment BC when the aircraft crosses
the half-plane through p_B with normal

    n = (q_AB + q_BC) / ||q_AB + q_BC||,   q_* unit vectors,   switch when (p - p_B)^T n >= 0.

The paper prints n = (q_AB - q_BC)/||q_AB - q_BC|| with 0 >= (p - p_B)^T n. That is
undefined on collinear segments (most of a path discretised every 5 m), and on a 90 deg
corner the difference vector lies along the switching line, so the condition already
holds at p_A. Beard ch. 10, which the paper cites for this algorithm, uses the bisector
normal above. On the last segment the manager reports `finished` once the aircraft
passes the final waypoint's perpendicular plane.

Predicted waypoint (§IV-1). p_pred lies on the path, a distance Vg * dT (dT = 1.5 s here;
paper 0.5 s) ahead
of the aircraft's projection onto the current segment, measured along the polyline. The
desired course chi_d is the course of the segment containing p_pred, so the commanded
course anticipates corners by dT (the paper: "a smoothing of the bank angle steps").
The paper does not say exactly where p_pred is measured from; this is our reading.
"""
import numpy as np

PAPER_LOOK_AHEAD_TIME = 0.5  # [s] the paper's dT ("manually tuned ... for the considered vehicle")
LOOK_AHEAD_TIME = 1.5        # [s] used here, retuned for PyFly's X8 (the paper calls dT a tuning factor).
                             # On the Fig. 7 path: calm RMS e_py 6.6 m at 0.5 s, 3.7 m at 1.5 s (PLAN.md, "P6/P7").


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def clean_waypoints(waypoints, min_spacing=1e-6):
    """(N, 3) NED waypoints with consecutive duplicates removed. Needs at least 2 points."""
    wp = np.asarray(waypoints, dtype=float)
    if wp.ndim != 2 or wp.shape[1] != 3:
        raise ValueError("waypoints must be an (N, 3) NED array")
    keep = [0] + [i for i in range(1, len(wp)) if np.linalg.norm(wp[i] - wp[i - 1]) > min_spacing]
    wp = wp[keep]
    if len(wp) < 2:
        raise ValueError("need at least two distinct waypoints")
    return wp


def switching_normal(p_A, p_B, p_C):
    """Half-plane normal at p_B (Beard ch. 10). Falls back to q_AB at a 180 deg reversal."""
    q_ab, q_bc = _unit(p_B - p_A), _unit(p_C - p_B)
    s = q_ab + q_bc
    return _unit(s) if np.linalg.norm(s) > 1e-9 else q_ab


class PathManager:
    def __init__(self, waypoints, look_ahead_time=LOOK_AHEAD_TIME):
        self.wp = clean_waypoints(waypoints)
        self.seg = np.diff(self.wp, axis=0)                  # segment vectors
        self.seg_len = np.linalg.norm(self.seg, axis=1)
        self.q = self.seg / self.seg_len[:, None]            # unit segment directions (NED)
        self.chi_seg = np.arctan2(self.q[:, 1], self.q[:, 0])  # horizontal course of each segment
        self.look_ahead_time = look_ahead_time
        self.i = 0                                           # current segment: wp[i] -> wp[i+1]
        self.finished = False

    @property
    def n_segments(self):
        return len(self.seg)

    def reset(self):
        self.i = 0
        self.finished = False

    def update(self, p):
        """Advance the current segment for aircraft position p (NED). Returns segment index."""
        p = np.asarray(p, dtype=float)
        while self.i < self.n_segments - 1:
            A, B, C = self.wp[self.i], self.wp[self.i + 1], self.wp[self.i + 2]
            if (p - B) @ switching_normal(A, B, C) >= 0:
                self.i += 1
            else:
                break
        if self.i == self.n_segments - 1 and (p - self.wp[-1]) @ self.q[-1] >= 0:
            self.finished = True
        return self.i

    def along_track(self, p):
        """Distance along the current segment of p's projection (may be <0 or > length)."""
        return float((np.asarray(p, dtype=float) - self.wp[self.i]) @ self.q[self.i])

    def predicted_waypoint(self, p, Vg):
        """(p_pred, segment index containing it) at distance Vg * look_ahead_time ahead."""
        i = self.i
        s = min(max(self.along_track(p), 0.0), self.seg_len[i]) + max(Vg, 0.0) * self.look_ahead_time
        while s > self.seg_len[i] and i < self.n_segments - 1:
            s -= self.seg_len[i]
            i += 1
        return self.wp[i] + self.q[i] * s, i  # on the last segment, extends past the end

    def chi_d(self, p, Vg):
        """Desired course at the predicted waypoint."""
        _, j = self.predicted_waypoint(p, Vg)
        return float(self.chi_seg[j])
