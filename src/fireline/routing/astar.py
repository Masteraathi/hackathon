"""Deterministic A* pathfinding on a GridSpec lattice.

Properties:
- Supports 4- and 8-neighbor connectivity.
- Uses admissible heuristics (Manhattan for 4-neighbor, Octile for 8-neighbor,
  Chebyshev, or zero for exact Dijkstra equivalence) scaled by caller-supplied
  ``min_step_cost``.
- Deterministic lexicographic priority queue ordering ``(f, h, g, r, c)``.
- Rejects out-of-bounds endpoints and negative or NaN edge costs loudly.
"""

from __future__ import annotations

import heapq
import math
from typing import Literal

from fireline.core.grid import GridSpec, Neighborhood
from fireline.core.types import CostMap, GridPath, SimulationState

HeuristicMode = Literal["auto", "manhattan", "octile", "chebyshev", "zero"]

_SQRT2 = math.sqrt(2.0)


def _compute_heuristic(
    a: tuple[int, int],
    b: tuple[int, int],
    mode: HeuristicMode,
    min_step_cost: float,
) -> float:
    if mode == "zero" or min_step_cost == 0.0:
        return 0.0
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    if mode == "manhattan":
        dist = float(dr + dc)
    elif mode == "chebyshev":
        dist = float(max(dr, dc))
    elif mode == "octile":
        short_d = min(dr, dc)
        long_d = max(dr, dc)
        dist = (long_d - short_d) + _SQRT2 * short_d
    else:
        raise ValueError(f"Unsupported heuristic mode: {mode!r}")
    return dist * min_step_cost


def astar_search(
    grid_spec: GridSpec,
    cost_map: CostMap,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    agent_type: str = "",
    state: SimulationState | None = None,
    connectivity: Neighborhood = 4,
    heuristic: HeuristicMode = "auto",
    min_step_cost: float = 1.0,
) -> GridPath:
    """Compute a deterministic minimum-cost path from ``start`` to ``goal``.

    Note: ``min_step_cost`` must be a lower bound on actual orthogonal edge
    costs (and ``sqrt(2) * min_step_cost`` on diagonal edges when using
    ``octile``) to guarantee admissibility and optimality. Pass ``0.0`` (or
    ``heuristic="zero"``) for guaranteed optimality on arbitrary non-negative
    edge costs.
    """
    start_rc = grid_spec.require_in_bounds(*start)
    goal_rc = grid_spec.require_in_bounds(*goal)

    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}")
    if not math.isfinite(min_step_cost) or min_step_cost < 0.0:
        raise ValueError(f"min_step_cost must be finite and non-negative, got {min_step_cost!r}")

    resolved_heuristic: HeuristicMode
    if heuristic == "auto":
        resolved_heuristic = "manhattan" if connectivity == 4 else "octile"
    else:
        resolved_heuristic = heuristic

    if not cost_map.is_traversable(start_rc[0], start_rc[1], agent_type, state):
        return GridPath(cells=(), total_cost=math.inf, reachable=False, expanded_nodes=0)
    if not cost_map.is_traversable(goal_rc[0], goal_rc[1], agent_type, state):
        return GridPath(cells=(), total_cost=math.inf, reachable=False, expanded_nodes=0)
    if start_rc == goal_rc:
        return GridPath(cells=(start_rc,), total_cost=0.0, reachable=True, expanded_nodes=0)

    h_start = _compute_heuristic(start_rc, goal_rc, resolved_heuristic, min_step_cost)
    open_heap: list[tuple[float, float, float, int, int]] = [
        (h_start, h_start, 0.0, start_rc[0], start_rc[1])
    ]
    g_score: dict[tuple[int, int], float] = {start_rc: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    closed: set[tuple[int, int]] = set()
    expanded = 0

    while open_heap:
        _, _, cur_g, cr, cc = heapq.heappop(open_heap)
        current = (cr, cc)
        if current in closed:
            continue
        if current == goal_rc:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            path.reverse()
            return GridPath(
                cells=tuple(path),
                total_cost=float(cur_g),
                reachable=True,
                expanded_nodes=expanded,
            )

        closed.add(current)
        expanded += 1

        for nr, nc in grid_spec.neighbors(cr, cc, connectivity=connectivity):
            nxt = (nr, nc)
            if nxt in closed:
                continue
            if not cost_map.is_traversable(nr, nc, agent_type, state):
                continue

            step = float(cost_map.step_cost(current, nxt, agent_type, state))
            if math.isnan(step) or step < 0.0:
                raise ValueError(
                    f"Edge step cost must be non-negative and non-NaN; got {step!r} for {current} -> {nxt}."
                )
            if math.isinf(step):
                continue

            tentative_g = cur_g + step
            if tentative_g < g_score.get(nxt, math.inf):
                g_score[nxt] = tentative_g
                came_from[nxt] = current
                h_nxt = _compute_heuristic(nxt, goal_rc, resolved_heuristic, min_step_cost)
                heapq.heappush(open_heap, (tentative_g + h_nxt, h_nxt, tentative_g, nr, nc))

    return GridPath(cells=(), total_cost=math.inf, reachable=False, expanded_nodes=expanded)
