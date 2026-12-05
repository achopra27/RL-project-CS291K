"""Wind-aware planning along a fixed corner sequence (PLAN.md, "Phase 2").

The paper's level-flight and climbing scenarios (Fig. 7, 9-12) are fixed corner sequences
without obstacles; the planner's job there is to make the route flyable in the given wind.
The roadmap and A* search ([4]) are only needed for the obstacle scenario (Phase 4).

Horizontal ([5] §IV-B, local straight-curve-straight problem). At each interior corner B
with incoming unit direction x_in and outgoing x_out, a constant-bank turn in the wind
(planner/trochoid.py) changes the ground course from chi_in to chi_out. Its start-to-end
displacement Q fixes where it starts and ends on the two legs:

    turn start S = B - a x_in,  turn end E = B + b x_out,  E - S = Q  =>  a x_in + b x_out = Q

([5] eq. 10-11). The turn fits if a, b >= 0 and consecutive turns don't overlap on a leg.

Vertical (S&P §V; Benders eq. 3). Each leg's altitude change happens inside its time
window, from the start of the turn that begins the leg to the start of the turn that ends
it, so climbs may begin in that turn (a climbing turn, as in the paper's Fig. 11). Climbs
start at the beginning of the window and descents finish at its end (S&P: maximise
altitude over time). The vertical speed is held at w_max = Va sin(gamma_max) with smooth
ramps (cubic smoothstep in w, so dw/dt = 0 at both ends; Benders uses a quartic). gamma_max
comes from the envelope at the planning bank angle (conservative on straights).

Loop insertion (Fig. 11-12). If a leg's climb doesn't fit in its window, the turn at the
corner that starts the leg gets an extra 360 deg (repeated as needed), lengthening the
window. The paper's planner finds its loop through the roadmap search (a teardrop
excursion in Fig. 12); here it is a rule, and the loop is a full turn at the corner. The
first leg has no corner before it, so an infeasible first-leg climb raises.
"""
from dataclasses import dataclass, field

import numpy as np

from .envelope import Envelope
from .trochoid import ground_speed_on_course, trochoid_position, turn, wrap

PLAN_BANK = np.radians(40.0)  # S&P margin below the 45 deg limit (PLAN.md)
SPACING = 5.0                 # [m] paper: discretised "with a step size less than 5 m"
SAMPLE_DT = 0.05              # [s]
AZ_MAX = 1.0                  # [m/s^2] vertical acceleration for the w ramps (~0.1 g)
MIN_TURN = np.radians(0.5)    # course changes below this are treated as straight


@dataclass
class PlannedPath:
    waypoints: np.ndarray            # (N, 3) NED, spacing <= SPACING
    t: np.ndarray                    # planned time at each waypoint [s]
    t_total: float
    wind: tuple
    corners: list = field(default_factory=list)   # per interior corner: turn data
    legs: list = field(default_factory=list)      # per leg: vertical data
    samples: dict = field(default_factory=dict)   # dense time samples (t, n, e, h)


class PlanningError(ValueError):
    pass


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _vertical_profile(t, t0, t1, dh, w_max, climb_first):
    """Altitude change at times t for a leg window [t0, t1] (0 outside before, dh after)."""
    if dh == 0:
        return np.zeros_like(t), 0.0
    w = np.sign(dh) * w_max
    tau = max(1.0, w_max / AZ_MAX)              # ramp duration
    plateau = abs(dh) / w_max - tau             # dh = w (plateau + tau)
    if plateau < 0:                             # short change: lower the peak rate
        tau = np.sqrt(abs(dh) / AZ_MAX) if abs(dh) / AZ_MAX > 1.0 else 1.0
        w = dh / tau
        plateau = 0.0
    duration = plateau + 2 * tau
    start = t0 if climb_first else t1 - duration
    # integrate w(t): ramp up over tau, plateau, ramp down over tau
    s = t - start
    up = np.clip(s, 0, tau)
    mid = np.clip(s - tau, 0, plateau)
    down = np.clip(s - tau - plateau, 0, tau)

    def ramp_integral(x):  # integral of smoothstep(u/tau) du from 0 to x
        u = x / tau
        return tau * (u ** 3 - u ** 4 / 2)
    h = w * (ramp_integral(up) + mid + (down - (ramp_integral(tau) - ramp_integral(tau - down))))
    return h, duration


def plan(corners, wind=(0.0, 0.0), Va=15.0, bank=PLAN_BANK, envelope=None, spacing=SPACING,
         extra_turns=None, auto_loops=True, max_loops=3):
    """Plan a flyable path through corners [(north, east, altitude_up), ...] in a uniform wind.

    wind: (w_n, w_e) [m/s], the direction the air moves towards (NED). extra_turns:
    {corner index: number of extra 360 deg turns} to force loops. Returns PlannedPath.
    """
    env = envelope or Envelope(Va=Va)
    c = np.asarray(corners, dtype=float)
    if c.ndim != 2 or c.shape[1] != 3 or len(c) < 2:
        raise PlanningError("corners must be an (M+1, 3) array of (north, east, altitude)")
    wind = np.asarray(wind, dtype=float)[:2]
    loops = dict(extra_turns or {})
    for _ in range(max_loops * len(c) + 1):
        path = _plan_once(c, wind, Va, bank, env, spacing, loops)
        bad = [L for L in path.legs if not L["feasible"]]
        if not bad or not auto_loops:
            return path
        j = bad[0]["index"]                     # corner that starts the first infeasible leg
        if j < 1:
            raise PlanningError("leg 0 climb infeasible: no corner before it for a loop")
        loops[j] = loops.get(j, 0) + 1
        if loops[j] > max_loops:
            raise PlanningError(f"leg {bad[0]['index']} still infeasible with {max_loops} loops at corner {j}")
    raise PlanningError("loop insertion did not converge")


def _plan_once(c, wind, Va, bank, env, spacing, loops):
    ne, alt = c[:, :2], c[:, 2]
    d = np.diff(ne, axis=0)
    L = np.linalg.norm(d, axis=1)
    if np.any(L < 1e-6):
        raise PlanningError("repeated corner")
    x = d / L[:, None]
    chi = np.arctan2(x[:, 1], x[:, 0])
    psi_dot = env.turn_rate(bank)

    # --- turns at interior corners
    turns = []
    for j in range(1, len(c) - 1):
        dchi = wrap(chi[j] - chi[j - 1])
        k = loops.get(j, 0)
        if abs(dchi) < MIN_TURN and k == 0:
            turns.append({"corner": j, "a": 0.0, "b": 0.0, "T": 0.0, "loops": 0, "straight": True})
            continue
        direction = 1 if dchi >= 0 else -1
        tr = turn(chi[j - 1], chi[j], direction, psi_dot, Va, wind, extra_turns=k)
        A = np.column_stack([x[j - 1], x[j]])
        if abs(np.linalg.det(A)) < 1e-6:
            raise PlanningError(f"corner {j}: legs (anti)parallel, no straight-curve-straight solution")
        a, b = np.linalg.solve(A, tr["Q"])
        turns.append({"corner": j, "a": float(a), "b": float(b), "T": tr["T"], "loops": k,
                      "direction": direction, "dpsi_deg": float(np.degrees(tr["dpsi"])),
                      "psi0": tr["psi0"], "psi_dot": tr["psi_dot"], "straight": False,
                      "radius_air_m": Va / psi_dot})
        if a < -1e-6 or b < -1e-6:
            raise PlanningError(f"corner {j}: turn does not fit (a={a:.1f} m, b={b:.1f} m)")

    # --- legs must hold both turns
    for i in range(len(L)):
        used = (turns[i - 1]["b"] if i >= 1 else 0.0) + (turns[i]["a"] if i < len(turns) else 0.0)
        if used > L[i] + 1e-6:
            raise PlanningError(f"leg {i} ({L[i]:.1f} m) too short for its turns ({used:.1f} m)")

    # --- time-parametrised horizontal path
    segs = []      # (kind, t_start, duration, data)
    t = 0.0
    pos = ne[0].copy()
    turn_start_times = [0.0]
    for i in range(len(L)):
        start_turn_b = turns[i - 1]["b"] if i >= 1 else 0.0
        end_turn_a = turns[i]["a"] if i < len(turns) else 0.0
        straight_len = L[i] - start_turn_b - end_turn_a
        vg = ground_speed_on_course(chi[i], Va, wind)
        if straight_len > 1e-9:
            dur = straight_len / vg
            segs.append(("straight", t, dur, {"p0": pos.copy(), "v": x[i] * vg}))
            t += dur
            pos = pos + x[i] * straight_len
        if i < len(turns):
            tr = turns[i]
            tr["t_start"] = t
            turn_start_times.append(t)
            if not tr["straight"]:
                segs.append(("turn", t, tr["T"], {"p0": pos.copy(), "psi0": tr["psi0"], "psi_dot": tr["psi_dot"]}))
                t += tr["T"]
                pos = ne[i + 1] + x[i + 1] * tr["b"]
            tr["t_end"] = t
    t_total = t
    turn_start_times.append(t_total)

    ts = np.arange(0.0, t_total + SAMPLE_DT / 2, SAMPLE_DT)
    if ts[-1] < t_total:
        ts = np.append(ts, t_total)
    pts = np.full((len(ts), 2), np.nan)
    for k, (kind, t0, dur, dd) in enumerate(segs):
        last = k == len(segs) - 1
        m = (ts >= t0) & ((ts <= t0 + dur + 1e-9) | last)  # the last segment also takes t_total
        tt = np.minimum(ts[m] - t0, dur)
        if kind == "straight":
            pts[m] = dd["p0"] + np.outer(tt, dd["v"])
        else:
            pts[m] = dd["p0"] + trochoid_position(tt, dd["psi0"], dd["psi_dot"], Va, wind)
    if np.isnan(pts).any():
        raise PlanningError("internal: path samples not covered by any segment")

    # --- vertical profile, leg by leg
    w_max_up = Va * np.sin(env.gamma_max(bank))
    w_max_down = Va * np.sin(min(abs(env.gamma_min(bank)), env.gamma_max(bank)))  # symmetric, conservative
    h = np.full_like(ts, alt[0])
    legs = []
    for i in range(len(L)):
        t0, t1 = turn_start_times[i], turn_start_times[i + 1]
        dh = alt[i + 1] - alt[i]
        w_max = w_max_up if dh > 0 else w_max_down
        dz, duration = _vertical_profile(ts, t0, t1, dh, w_max, climb_first=dh > 0)
        h += dz
        window = t1 - t0
        gamma_req = np.degrees(np.arcsin(min(1.0, abs(dh) / (Va * window)))) if window > 0 else 90.0
        legs.append({"index": i, "dh_m": float(dh), "window_s": float(window), "climb_duration_s": float(duration),
                     "gamma_air_required_deg": float(np.sign(dh) * gamma_req),
                     "gamma_air_max_deg": float(np.degrees(np.arcsin(w_max / Va))),
                     "feasible": bool(duration <= window + 1e-9)})

    # --- resample by horizontal arc length, spacing <= `spacing`
    seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg_len)]
    n = max(1, int(np.ceil(s[-1] / (spacing * 0.98))))
    s_grid = np.linspace(0.0, s[-1], n + 1)
    wp_n = np.interp(s_grid, s, pts[:, 0])
    wp_e = np.interp(s_grid, s, pts[:, 1])
    wp_h = np.interp(s_grid, s, h)
    wp_t = np.interp(s_grid, s, ts)
    wps = np.column_stack([wp_n, wp_e, -wp_h])
    return PlannedPath(waypoints=wps, t=wp_t, t_total=float(t_total), wind=tuple(wind), corners=turns, legs=legs,
                       samples={"t": ts, "n": pts[:, 0], "e": pts[:, 1], "h": h})
