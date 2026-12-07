"""Roadmap planner with A* over edge transitions ([4] Benders 2018, [5] Benders & Schopferer 2017).

Chooses the route (corner sequence) through an obstacle field; planner/route.py then plans
the flyable path along it.

Roadmap ([4] §IV-A). Nodes on a grid (the paper combines a grid with Hammersley quasi-random
samples; a grid alone is used here) with clearance >= S from every obstacle; straight edges
between nodes up to `neighbour_radius` apart whose whole segment keeps clearance >= S.

Search ([4] §IV-B, an implicit line-graph). A* states are directed edges (i -> j). Moving on
to edge (j -> k) needs a constant-bank turn at j in the wind, placed by the straight-curve-
straight solution of [5] eq. 10-11 (planner/trochoid.py). Following [4], turns run from
edge midpoint to edge midpoint, so the turn must start in the second half of (i -> j) and end
in the first half of (j -> k); its trajectory must keep clearance >= S. Cost is flight time;
the heuristic is distance to the goal over the largest possible ground speed (Va + |w|).
The first edge from the start must leave within `start_heading_tol` of the start heading.

Post-processing ([5] §IV-E). Greedy shortcutting: from each corner, jump to the farthest
later corner for which route.plan() succeeds and the planned path keeps clearance >= S.

Obstacles are given by a clearance function distance(points_ne) -> metres (0 inside).
"""
import heapq
from dataclasses import dataclass, field

import numpy as np

from .envelope import Envelope
from .route import PLAN_BANK, PlanningError, plan
from .trochoid import ground_speed_on_course, trochoid_position, turn, wrap


@dataclass
class RoadmapResult:
    corners: list                    # (north, east) route corners after shortcutting
    corners_raw: list                # before shortcutting
    cost_s: float                    # A* cost (flight time along the raw route)
    expanded: int
    n_nodes: int
    n_edges: int
    stats: dict = field(default_factory=dict)


def _segment_clear(distance, p, q, margin, step=2.0):
    n = max(2, int(np.ceil(np.linalg.norm(q - p) / step)) + 1)
    s = np.linspace(0.0, 1.0, n)[:, None]
    return bool(np.all(distance(p + s * (q - p)) >= margin))


class Roadmap:
    def __init__(self, distance, margin, bounds, spacing=40.0, neighbour_radius=130.0, origin=(0.0, 0.0)):
        """bounds = (n_min, n_max, e_min, e_max); the grid includes `origin` (N, E)."""
        self.distance, self.margin = distance, margin
        n_min, n_max, e_min, e_max = bounds
        on, oe = origin
        ns = on + spacing * np.arange(np.ceil((n_min - on) / spacing), np.floor((n_max - on) / spacing) + 1)
        es = oe + spacing * np.arange(np.ceil((e_min - oe) / spacing), np.floor((e_max - oe) / spacing) + 1)
        grid = np.array([(n, e) for n in ns for e in es])
        self.nodes = grid[distance(grid) >= margin]
        self.adj = {i: [] for i in range(len(self.nodes))}
        n_edges = 0
        for i in range(len(self.nodes)):
            d = np.linalg.norm(self.nodes - self.nodes[i], axis=1)
            for j in np.where((d > 1e-6) & (d <= neighbour_radius + 1e-6))[0]:
                if j > i and _segment_clear(distance, self.nodes[i], self.nodes[j], margin):
                    self.adj[i].append(int(j))
                    self.adj[int(j)].append(i)
                    n_edges += 1
        self.n_edges = n_edges

    def add_node(self, p, neighbour_radius=130.0):
        """Add a free node (start or goal) and connect it; returns its index."""
        p = np.asarray(p, dtype=float)
        if self.distance(p[None])[0] < self.margin:
            raise PlanningError(f"point {p} violates the safety margin")
        idx = len(self.nodes)
        self.nodes = np.vstack([self.nodes, p])
        self.adj[idx] = []
        d = np.linalg.norm(self.nodes[:-1] - p, axis=1)
        for j in np.where((d > 1e-6) & (d <= neighbour_radius + 1e-6))[0]:
            if _segment_clear(self.distance, p, self.nodes[j], self.margin):
                self.adj[idx].append(int(j))
                self.adj[int(j)].append(idx)
                self.n_edges += 1
        return idx


def search(roadmap, start, start_heading, goal, wind, Va=15.0, bank=PLAN_BANK, envelope=None,
           start_heading_tol=np.radians(10.0), neighbour_radius=130.0, max_expansions=200000):
    """A* over edge transitions. start, goal: (north, east). Returns RoadmapResult (raw route)."""
    env = envelope or Envelope(Va=Va)
    psi_dot = env.turn_rate(bank)
    wind = np.asarray(wind, dtype=float)[:2]
    s = roadmap.add_node(start, neighbour_radius)
    g = roadmap.add_node(goal, neighbour_radius)
    P = roadmap.nodes
    v_max = Va + np.linalg.norm(wind)
    goal_p = P[g]

    def edge_info(i, j):
        d = P[j] - P[i]
        L = float(np.linalg.norm(d))
        chi = float(np.arctan2(d[1], d[0]))
        return L, chi, d / L, ground_speed_on_course(chi, Va, wind)

    cache = {}

    def transition(i, j, k):
        """Extra time and feasibility of turning at j from (i->j) onto (j->k)."""
        key = (i, j, k)
        if key in cache:
            return cache[key]
        L1, chi1, x1, vg1 = edge_info(i, j)
        L2, chi2, x2, vg2 = edge_info(j, k)
        dchi = wrap(chi2 - chi1)
        if abs(dchi) < np.radians(0.5):
            out = (0.0, True)
        elif abs(abs(dchi) - np.pi) < np.radians(5.0):
            out = (np.inf, False)                       # reversal: no SCS solution
        else:
            tr = turn(chi1, chi2, 1 if dchi > 0 else -1, psi_dot, Va, wind)
            a, b = np.linalg.solve(np.column_stack([x1, x2]), tr["Q"])
            if a < 0 or b < 0 or a > L1 / 2 or b > L2 / 2:
                out = (np.inf, False)
            else:
                ts = np.linspace(0.0, tr["T"], max(3, int(tr["T"] / 0.2)))
                pts = (P[j] - a * x1) + trochoid_position(ts, tr["psi0"], tr["psi_dot"], Va, wind)
                if np.any(roadmap.distance(pts) < roadmap.margin):
                    out = (np.inf, False)
                else:
                    out = (tr["T"] - a / vg1 - b / vg2, True)   # turn replaces the straight bits
        cache[key] = out
        return out

    def h(j):
        return float(np.linalg.norm(goal_p - P[j]) / v_max)

    open_heap, best, parent = [], {}, {}
    for k in roadmap.adj[s]:
        L, chi, _, vg = edge_info(s, k)
        if abs(wrap(chi - start_heading)) <= start_heading_tol:
            cost = L / vg
            best[(s, k)] = cost
            parent[(s, k)] = None
            heapq.heappush(open_heap, (cost + h(k), cost, (s, k)))
    expanded = 0
    while open_heap and expanded < max_expansions:
        f, cost, (i, j) = heapq.heappop(open_heap)
        if cost > best.get((i, j), np.inf) + 1e-9:
            continue
        expanded += 1
        if j == g:
            route = [j, i]
            st = (i, j)
            while parent[st] is not None:
                st = parent[st]
                route.append(st[0])
            route = route[::-1]
            corners = [tuple(P[n]) for n in route]
            return RoadmapResult(corners=corners, corners_raw=corners, cost_s=cost, expanded=expanded,
                                 n_nodes=len(P), n_edges=roadmap.n_edges)
        for k in roadmap.adj[j]:
            if k == i:
                continue
            extra, ok = transition(i, j, k)
            if not ok:
                continue
            L, _, _, vg = edge_info(j, k)
            c = cost + extra + L / vg
            if c < best.get((j, k), np.inf) - 1e-9:
                best[(j, k)] = c
                parent[(j, k)] = (i, j)
                heapq.heappush(open_heap, (c + h(k), c, (j, k)))
    raise PlanningError(f"no route found (expanded {expanded} edge states)")


def path_clear(path, distance, margin):
    return bool(np.all(distance(path.waypoints[:, :2]) >= margin))


def shortcut(corners, distance, margin, altitude, wind, **plan_kw):
    """Greedy shortcutting ([5] §IV-E): from each corner, jump to the farthest feasible later one."""
    c = [tuple(p) for p in corners]
    out = [c[0]]
    i = 0
    while i < len(c) - 1:
        for j in range(len(c) - 1, i, -1):
            trial = out + [c[k] for k in range(j, len(c))]
            try:
                p = plan([(n, e, altitude) for n, e in trial], wind=wind, auto_loops=False, **plan_kw)
            except PlanningError:
                continue
            if path_clear(p, distance, margin):
                out.append(c[j])
                i = j
                break
        else:
            out.append(c[i + 1])
            i += 1
    return out


def plan_route(start, start_heading, goal, distance, margin, bounds, wind, altitude, Va=15.0,
               spacing=40.0, neighbour_radius=130.0, origin=(0.0, 0.0), do_shortcut=True):
    """Roadmap + A* + shortcutting; returns (RoadmapResult, PlannedPath)."""
    rm = Roadmap(distance, margin, bounds, spacing, neighbour_radius, origin)
    res = search(rm, start, start_heading, goal, wind, Va=Va, neighbour_radius=neighbour_radius)
    if do_shortcut:
        res.corners = shortcut(res.corners_raw, distance, margin, altitude, wind)
    path = plan([(n, e, altitude) for n, e in res.corners], wind=wind, auto_loops=False)
    res.stats = {"min_clearance_m": float(distance(path.waypoints[:, :2]).min())}
    return res, path
