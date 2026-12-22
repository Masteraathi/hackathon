"""Risk- and slope-aware 8-neighbor A* pathfinding on the 64x64 100m lattice."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from fireline_blackout.core.grid import OFFSETS_8, GridSpec


@dataclass(frozen=True)
class PathResult:
    cells: tuple[tuple[int, int], ...]
    cost: float
    distance_m: float
    reachable: bool


_SQRT2 = math.sqrt(2.0)


def _octile(r0: int, c0: int, r1: int, c1: int, cell_m: float) -> float:
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    return cell_m * ((dr + dc) + (_SQRT2 - 2.0) * min(dr, dc))


def astar_route(
    start: tuple[int, int],
    goal: tuple[int, int],
    traversable: np.ndarray,
    cost_scale: np.ndarray,
    *,
    grid: GridSpec | None = None,
    max_expansions: int = 2400,
) -> PathResult:
    """Deterministic A* shortest path in metres weighted by terrain/risk cost_scale >= 1."""
    g = grid or GridSpec()
    if start == goal:
        return PathResult(cells=(start,), cost=0.0, distance_m=0.0, reachable=True)
    if not g.in_bounds(*start) or not g.in_bounds(*goal):
        return PathResult(cells=(), cost=math.inf, distance_m=math.inf, reachable=False)
    if not traversable[goal[0], goal[1]]:
        return PathResult(cells=(), cost=math.inf, distance_m=math.inf, reachable=False)

    pq: list[tuple[float, float, int, int]] = []
    g_score = np.full(g.shape, math.inf, dtype=np.float64)
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    g_score[start[0], start[1]] = 0.0
    heapq.heappush(pq, (_octile(*start, *goal, g.cell_size_m), 0.0, start[0], start[1]))

    expanded = 0
    while pq and expanded < max_expansions:
        _f, cur_g, r, c = heapq.heappop(pq)
        if cur_g > g_score[r, c] + 1e-9:
            continue
        if (r, c) == goal:
            # Reconstruct path & true Euclidean distance in metres.
            path = [(r, c)]
            dist_m = 0.0
            cur = (r, c)
            while cur != start:
                prv = parent[cur]
                dist_m += math.hypot(cur[0] - prv[0], cur[1] - prv[1]) * g.cell_size_m
                path.append(prv)
                cur = prv
            path.reverse()
            return PathResult(cells=tuple(path), cost=cur_g, distance_m=dist_m, reachable=True)

        expanded += 1
        for dr, dc in OFFSETS_8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < g.rows and 0 <= nc < g.cols):
                continue
            if not traversable[nr, nc] and (nr, nc) != start:
                continue
            step_m = g.cell_size_m * (_SQRT2 if (dr != 0 and dc != 0) else 1.0)
            nxt_g = cur_g + step_m * float(cost_scale[nr, nc])
            if nxt_g < g_score[nr, nc]:
                g_score[nr, nc] = nxt_g
                parent[(nr, nc)] = (r, c)
                f = nxt_g + _octile(nr, nc, goal[0], goal[1], g.cell_size_m)
                heapq.heappush(pq, (f, nxt_g, nr, nc))

    return PathResult(cells=(), cost=math.inf, distance_m=math.inf, reachable=False)


def advance_along_path(
    path: tuple[tuple[int, int], ...],
    budget_m: float,
    cell_size_m: float = 100.0,
) -> tuple[tuple[tuple[int, int], ...], float]:
    """Return prefix of ``path`` reachable within ``budget_m`` (exact Euclidean metres)."""
    if len(path) <= 1:
        return (path, 0.0)
    taken = [path[0]]
    used = 0.0
    for i in range(1, len(path)):
        prv, nxt = path[i - 1], path[i]
        seg = math.hypot(nxt[0] - prv[0], nxt[1] - prv[1]) * cell_size_m
        if used + seg <= budget_m + 1e-6:
            taken.append(nxt)
            used += seg
        else:
            break
    return (tuple(taken), used)
