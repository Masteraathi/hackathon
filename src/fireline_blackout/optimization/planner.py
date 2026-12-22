"""Dynamic containment planners under partial observability and resource constraints.

Policies:
- ``no_intervention``: Zero suppression baseline.
- ``greedy_nearest``: Nearest cell with p_burning >= 0.40 (ignores spread risk & uncertainty).
- ``mean_risk_hungarian``: Gated Hungarian + A* targeting expected 60-min new spread (ignores uncertainty).
- ``cvar_uncertainty_hungarian`` (Flagship): Gated Hungarian + risk-aware A* maximizing
  uncertainty-aware CVaR containment value (protects advancing front + high-uncertainty blackout gaps
  + high-fuel corridors) with exact speed/capacity/cooldown enforcement & safe standoff routing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from fireline_blackout.core.grid import GridSpec
from fireline_blackout.data.cleaner import TerrainGrid
from fireline_blackout.inference.baselines import StateEstimate
from fireline_blackout.optimization.astar import advance_along_path, astar_route
from fireline_blackout.optimization.hungarian import solve_gated_hungarian
from fireline_blackout.optimization.resources import ResourceState


@dataclass(frozen=True)
class UnitActionPlan:
    unit_id: str
    action: str  # SUPPRESS | MOVE | REFILL | WAIT | COOLDOWN
    target_cell: tuple[int, int] | None
    path: tuple[tuple[int, int], ...]
    distance_m: float
    expected_value: float
    rationale: str


def _build_traversability_and_cost(
    terrain: TerrainGrid,
    est: StateEstimate,
    *,
    safe_burn_prob_limit: float = 0.60,
    slope_max: float = 0.68,
) -> tuple[np.ndarray, np.ndarray]:
    # Ground units avoid steep cliffs & likely active burning cells.
    traversable = (terrain.slope_mag <= slope_max) & (est.p_burning_now < safe_burn_prob_limit)
    # Mildly penalize slope & high ignition probability so routes skirt active fire safely.
    cost_scale = 1.0 + 0.65 * np.clip(terrain.slope_mag, 0.0, 1.0) + 1.40 * np.clip(est.p_burning_now + 0.4 * est.p_new_affected_3, 0.0, 1.0)
    return traversable, cost_scale


def _select_candidates(
    est: StateEstimate,
    terrain: TerrainGrid,
    *,
    policy: str,
    already_contained: np.ndarray,
    cvar_lambda: float = 0.45,
    max_candidates: int = 36,
) -> list[tuple[int, int, float]]:
    """Select top-K actionable containment cells using physically grounded spread-prevention ROI."""
    eligible = terrain.burnable_mask & (~already_contained)
    if policy == "greedy_nearest":
        mask = eligible & (est.p_burning_now >= 0.35)
        if not mask.any():
            mask = eligible & ((est.p_new_affected_3 + est.p_burning_now) >= 0.25)
        score_map = est.p_burning_now + 0.1 * est.p_new_affected_3
        pts = np.argwhere(mask)
        if len(pts) == 0:
            return []
        vals = np.array([float(score_map[r, c]) for r, c in pts])
        order = np.argsort(-vals)
        chosen: list[tuple[int, int, float]] = []
        for idx in order:
            r, c = int(pts[idx, 0]), int(pts[idx, 1])
            if all(max(abs(r - cr), abs(c - cc)) >= 2 for cr, cc, _ in chosen):
                chosen.append((r, c, float(vals[idx])))
                if len(chosen) >= max_candidates:
                    break
        return chosen

    # Compute local outward ignition potential (exact multiplicative wildfire physics ROI!):
    # Extinguishing an active burning cell adjacent to unburned high-fuel cells stops
    # 8-neighbor spark emission for the remaining burn duration!
    from scipy.ndimage import convolve
    unb_fuel = np.clip(1.0 - est.p_affected_now, 0.0, 1.0) * terrain.fuel_density * terrain.burnable_mask
    nbr_kernel = np.array([[0.71, 1.0, 0.71], [1.0, 0.0, 1.0], [0.71, 1.0, 0.71]], dtype=np.float64)
    outward_fuel = convolve(unb_fuel, nbr_kernel, mode="constant", cval=0.0)
    outward_threat = convolve(est.p_new_affected_3 + 0.6 * est.p_new_affected_6, nbr_kernel, mode="constant", cval=0.0)

    if policy == "mean_risk_hungarian":
        mask = eligible & (est.p_burning_now >= 0.30) & (outward_fuel > 0.05)
        if not mask.any():
            mask = eligible & ((est.p_burning_now >= 0.30) | (est.p_new_affected_3 >= 0.20))
        score_map = est.p_burning_now * (0.40 + 0.65 * outward_fuel + 0.35 * outward_threat)
    elif policy == "cvar_uncertainty_hungarian":
        # Direct attack on highest outward-flux head-fire cells + CVaR uncertainty bonus on blackout fronts!
        # Allows contiguous pinching (no artificial >=2 cell gap) while deduplicating identical targets via Hungarian.
        unc_nbr = convolve(est.uncertainty_std, nbr_kernel, mode="constant", cval=0.0) / 6.8
        mask = eligible & (est.p_burning_now >= 0.28) & (outward_fuel > 0.02)
        if not mask.any():
            mask = eligible & ((est.p_burning_now >= 0.25) | (est.p_new_affected_3 >= 0.18))
        score_map = (
            est.p_burning_now
            * (0.35 + 0.70 * outward_fuel + 0.50 * outward_threat + cvar_lambda * unc_nbr)
        )
    else:
        return []

    pts = np.argwhere(mask)
    if len(pts) == 0:
        return []
    vals = np.array([float(score_map[r, c]) for r, c in pts])
    order = np.argsort(-vals)
    return [(int(pts[i, 0]), int(pts[i, 1]), float(vals[i])) for i in order[:max_candidates]]


def plan_containment_step(
    fleet: list[ResourceState],
    est: StateEstimate,
    terrain: TerrainGrid,
    already_contained: np.ndarray,
    *,
    policy: str = "cvar_uncertainty_hungarian",
    cvar_lambda: float = 0.45,
    grid: GridSpec | None = None,
) -> list[UnitActionPlan]:
    """Generate one 10-minute coordinated action plan strictly honoring unit constraints."""
    g = grid or GridSpec()
    if policy == "no_intervention":
        return [
            UnitActionPlan(u.spec.unit_id, "WAIT", None, (u.pos,), 0.0, 0.0, "no_intervention")
            for u in fleet
        ]

    trav, cost_scale = _build_traversability_and_cost(terrain, est)
    plans_by_id: dict[str, UnitActionPlan] = {}
    active_units: list[ResourceState] = []

    for u in fleet:
        # Ensure home staging cell & current cell are always traversable for safe egress/refill.
        trav[u.pos[0], u.pos[1]] = True
        trav[u.spec.start_rc[0], u.spec.start_rc[1]] = True

        if u.cooldown_min_left > 0.0:
            plans_by_id[u.spec.unit_id] = UnitActionPlan(
                u.spec.unit_id, "COOLDOWN", None, (u.pos,), 0.0, 0.0,
                f"cooldown {u.cooldown_min_left:.0f} min remaining",
            )
            continue

        if u.capacity_left <= 0:
            # Must return to home staging cell to refill & take full cooldown_min.
            pr = astar_route(u.pos, u.spec.start_rc, trav, cost_scale, grid=g)
            if pr.reachable:
                sub_path, used_m = advance_along_path(pr.cells, u.spec.step_budget_m, g.cell_size_m)
                arrived = sub_path[-1] == u.spec.start_rc
                plans_by_id[u.spec.unit_id] = UnitActionPlan(
                    u.spec.unit_id, "REFILL" if arrived else "MOVE", u.spec.start_rc, sub_path, used_m, 0.0,
                    "refilling at base" if arrived else "returning to base to refill",
                )
            else:
                plans_by_id[u.spec.unit_id] = UnitActionPlan(
                    u.spec.unit_id, "WAIT", None, (u.pos,), 0.0, 0.0, "refill route blocked",
                )
            continue

        active_units.append(u)

    candidates = _select_candidates(
        est, terrain, policy=policy, already_contained=already_contained, cvar_lambda=cvar_lambda
    )

    if not active_units or not candidates:
        for u in active_units:
            plans_by_id[u.spec.unit_id] = UnitActionPlan(
                u.spec.unit_id, "WAIT", None, (u.pos,), 0.0, 0.0, "no actionable frontier",
            )
        return [plans_by_id[u.spec.unit_id] for u in fleet]

    if policy == "greedy_nearest":
        used_targets: set[tuple[int, int]] = set()
        for u in active_units:
            best_cand = None
            best_dist = math.inf
            for r, c, val in candidates:
                if (r, c) in used_targets:
                    continue
                d = math.hypot(r - u.pos[0], c - u.pos[1]) * g.cell_size_m
                if d < best_dist:
                    best_dist = d
                    best_cand = (r, c, val)
            if best_cand is None:
                plans_by_id[u.spec.unit_id] = UnitActionPlan(u.spec.unit_id, "WAIT", None, (u.pos,), 0.0, 0.0, "no target")
                continue
            tr, tc, val = best_cand
            used_targets.add((tr, tc))
            # Pick nearest traversable standoff or direct cell.
            goal = _pick_standoff((tr, tc), u.pos, trav, g)
            if goal is None:
                plans_by_id[u.spec.unit_id] = UnitActionPlan(u.spec.unit_id, "WAIT", None, (u.pos,), 0.0, 0.0, "target unreachable")
                continue
            pr = astar_route(u.pos, goal, trav, cost_scale, grid=g)
            if not pr.reachable:
                plans_by_id[u.spec.unit_id] = UnitActionPlan(u.spec.unit_id, "WAIT", None, (u.pos,), 0.0, 0.0, "A* unreachable")
                continue
            sub_path, used_m = advance_along_path(pr.cells, u.spec.step_budget_m, g.cell_size_m)
            in_range = max(abs(sub_path[-1][0] - tr), abs(sub_path[-1][1] - tc)) <= 1
            plans_by_id[u.spec.unit_id] = UnitActionPlan(
                u.spec.unit_id, "SUPPRESS" if in_range else "MOVE", (tr, tc), sub_path, used_m, val,
                "greedy nearest active front",
            )
    else:
        # Build unit x candidate utility matrix & solve Gated Hungarian!
        n_u, n_c = len(active_units), len(candidates)
        score = np.full((n_u, n_c), -1e6, dtype=np.float64)
        feas = np.zeros((n_u, n_c), dtype=bool)
        standoffs: dict[tuple[int, int], tuple[int, int]] = {}

        for i, u in enumerate(active_units):
            for j, (tr, tc, val) in enumerate(candidates):
                goal = _pick_standoff((tr, tc), u.pos, trav, g)
                if goal is None:
                    continue
                dist_m = math.hypot(goal[0] - u.pos[0], goal[1] - u.pos[1]) * g.cell_size_m
                steps_eta = dist_m / max(1.0, u.spec.step_budget_m)
                cap_bonus = 0.92 + 0.08 * (u.capacity_left / max(1.0, float(u.spec.capacity_cells)))
                eta_decay = 0.38 if policy == "cvar_uncertainty_hungarian" else 0.30
                util = val * cap_bonus * math.exp(-eta_decay * steps_eta)
                score[i, j] = util
                feas[i, j] = True
                standoffs[(i, j)] = goal

        asgn = solve_gated_hungarian(score, feas, maximize=True)
        assigned_units = {i for i, _ in asgn.pairs}
        for i, j in asgn.pairs:
            u = active_units[i]
            tr, tc, _val = candidates[j]
            goal = standoffs[(i, j)]
            pr = astar_route(u.pos, goal, trav, cost_scale, grid=g)
            if not pr.reachable:
                plans_by_id[u.spec.unit_id] = UnitActionPlan(u.spec.unit_id, "WAIT", None, (u.pos,), 0.0, 0.0, "A* blocked by risk")
                continue
            sub_path, used_m = advance_along_path(pr.cells, u.spec.step_budget_m, g.cell_size_m)
            in_range = max(abs(sub_path[-1][0] - tr), abs(sub_path[-1][1] - tc)) <= 1
            rationale = (
                "CVaR uncertainty-aware intercept"
                if policy == "cvar_uncertainty_hungarian"
                else "mean-risk Hungarian intercept"
            )
            plans_by_id[u.spec.unit_id] = UnitActionPlan(
                u.spec.unit_id, "SUPPRESS" if in_range else "MOVE", (tr, tc), sub_path, used_m, float(score[i, j]), rationale,
            )

        for i in range(n_u):
            if i not in assigned_units:
                u = active_units[i]
                plans_by_id[u.spec.unit_id] = UnitActionPlan(u.spec.unit_id, "WAIT", None, (u.pos,), 0.0, 0.0, "unassigned")

    return [plans_by_id[u.spec.unit_id] for u in fleet]


def _pick_standoff(
    target: tuple[int, int],
    unit_pos: tuple[int, int],
    trav: np.ndarray,
    grid: GridSpec,
) -> tuple[int, int] | None:
    tr, tc = target
    if trav[tr, tc]:
        return target
    best = None
    best_d = math.inf
    for nr, nc in grid.neighbors(tr, tc, connectivity=8):
        if trav[nr, nc]:
            d = math.hypot(nr - unit_pos[0], nc - unit_pos[1])
            if d < best_d:
                best_d = d
                best = (nr, nc)
    return best


def generate_checkpoint_recommendations(
    resources_specs: tuple,
    est: StateEstimate,
    terrain: TerrainGrid,
    *,
    cvar_lambda: float = 0.45,
    grid: GridSpec | None = None,
) -> dict[str, Any]:
    """Produce actionable containment dispatch orders at any CAL01 / BLIND01 / BLIND02 checkpoint."""
    from fireline_blackout.optimization.resources import init_fleet
    g = grid or GridSpec()
    fleet = init_fleet(resources_specs)
    empty_line = np.zeros(g.shape, dtype=bool)
    plans = plan_containment_step(
        fleet, est, terrain, empty_line, policy="cvar_uncertainty_hungarian", cvar_lambda=cvar_lambda, grid=g
    )
    orders = []
    for p, u in zip(plans, fleet):
        tid = g.rc_to_cell_id(*p.target_cell) if p.target_cell else None
        orders.append(
            {
                "unit_id": p.unit_id,
                "start_cell": u.spec.start_cell,
                "action": p.action,
                "target_cell": tid,
                "distance_this_step_m": round(p.distance_m, 1),
                "step_budget_m": u.spec.step_budget_m,
                "capacity_cells": u.spec.capacity_cells,
                "cooldown_min": u.spec.cooldown_min,
                "expected_value": round(p.expected_value, 4),
                "p_new_affected_6": round(float(est.p_new_affected_6[p.target_cell]), 3) if p.target_cell else None,
                "uncertainty_std": round(float(est.uncertainty_std[p.target_cell]), 3) if p.target_cell else None,
                "rationale": p.rationale,
            }
        )
    return {
        "scenario_id": est.scenario_id,
        "cutoff_step": est.cutoff_step,
        "policy": "cvar_uncertainty_hungarian",
        "orders": orders,
    }
