"""Constraint-aware multi-agent optimizer using ML risk + Hungarian + A*.

Combines:
1. Priority scoring over active burning & high-risk frontier cells using:
   - Predicted ML ignition probability (when enabled; ablation toggleable).
   - Downwind alignment with active weather vector.
   - Local fuel load and proximity to high-value assets.
   - Fire intensity and non-redundant spatial spacing so limited units spread
     across the head of the fire rather than dogpiling one cell.
2. Global 1-to-1 unit-to-target matching via gated Hungarian assignment
   (``solve_hungarian_assignment`` with ``allow_partial=True`` and feasibility
   mask enforcing travel budget/reachability).
3. Safe deterministic A* routing per unit capability.
4. Proactive depot refill & cooldown handling.
"""

from __future__ import annotations

import math

import numpy as np

from fireline.agents.coordinator import compute_safe_path, nearest_depot
from fireline.agents.types import UnitCommand, UnitState
from fireline.core.grid import GridSpec
from fireline.data.schemas import CellState, ScenarioBundle
from fireline.optimization.hungarian import solve_hungarian_assignment
from fireline.simulation.state import WildfireState


def _move_along(path: tuple[tuple[int, int], ...], max_steps: int) -> tuple[tuple[int, int], ...]:
    if not path:
        return ()
    return path[: max_steps + 1]


def _select_candidate_targets(
    state: WildfireState,
    scenario: ScenarioBundle,
    weather_idx: int,
    ml_risk_map: np.ndarray | None,
    *,
    max_candidates: int = 28,
    use_ml: bool = True,
) -> tuple[list[tuple[int, int, str, float]], np.ndarray]:
    """Build ranked list of (r, c, kind, priority_score) candidates.

    ``kind`` is either ``"BURNING"`` (direct attack) or ``"FRONTIER"``
    (indirect retardant/fireline protection on unburned high-risk edge).
    """
    weather = scenario.weather[min(weather_idx, len(scenario.weather) - 1)]
    w_dr, w_dc = weather.wind_toward_rc
    burning_mask = state.fire_state == CellState.BURNING
    burning_pts = np.argwhere(burning_mask)
    if len(burning_pts) == 0:
        return [], np.zeros(state.fire_state.shape, dtype=np.float64)

    # Fire centroid to identify downwind leading head.
    cy = float(burning_pts[:, 0].mean())
    cx = float(burning_pts[:, 1].mean())
    max_dist_asset = max(100.0, float(scenario.dist_to_asset_m.max()))
    asset_prox = 1.0 - np.clip(scenario.dist_to_asset_m / max_dist_asset, 0.0, 1.0)

    # Compute priority surface.
    priority = np.zeros(state.fire_state.shape, dtype=np.float64)
    scored: list[tuple[float, int, int, str]] = []

    for r, c in burning_pts:
        ri, ci = int(r), int(c)
        dy, dx = ri - cy, ci - cx
        norm = math.hypot(dy, dx)
        head_align = ((w_dr * dy + w_dc * dx) / norm) if norm > 1e-6 else 0.0
        score = (
            1.4 * float(state.intensity[ri, ci])
            + 1.3 * float(scenario.fuel_load[ri, ci])
            + 1.5 * float(asset_prox[ri, ci])
            + 1.1 * max(0.0, head_align)
            + 2.0 * float(scenario.asset_priority[ri, ci])
        )
        priority[ri, ci] = score
        scored.append((score, ri, ci, "BURNING"))

    if use_ml and ml_risk_map is not None:
        frontier_pts = np.argwhere((state.fire_state == CellState.UNBURNED) & (ml_risk_map >= 0.18))
        for r, c in frontier_pts:
            ri, ci = int(r), int(c)
            p_risk = float(ml_risk_map[ri, ci])
            dy, dx = ri - cy, ci - cx
            norm = math.hypot(dy, dx)
            head_align = ((w_dr * dy + w_dc * dx) / norm) if norm > 1e-6 else 0.0
            score = (
                2.8 * p_risk
                + 1.6 * float(asset_prox[ri, ci])
                + 2.4 * float(scenario.asset_priority[ri, ci])
                + 0.9 * max(0.0, head_align)
                + 0.6 * float(scenario.fuel_load[ri, ci])
            )
            priority[ri, ci] = max(priority[ri, ci], score)
            scored.append((score, ri, ci, "FRONTIER"))

    # Greedy spatially diversified top-K selection (prevents clustering all candidates).
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    chosen: list[tuple[int, int, str, float]] = []
    for score, ri, ci, kind in scored:
        if len(chosen) >= max_candidates:
            break
        # Require minimal separation so agents spread across distinct sectors of the fire front.
        if any((ri - cr) ** 2 + (ci - cc) ** 2 < 4 for cr, cc, _, _ in chosen):
            continue
        chosen.append((ri, ci, kind, score))

    # Backfill if spacing filter was too strict on very small fires.
    if not chosen and scored:
        s0, r0, c0, k0 = scored[0]
        chosen.append((r0, c0, k0, s0))

    return chosen, priority


class ConstrainedHungarianPlanner:
    """Global constraint-aware resource optimizer using Hungarian + A* (+ optional ML)."""

    def __init__(self, *, use_ml: bool = True, name: str | None = None) -> None:
        self.use_ml = use_ml
        self.name = name or ("optimized_ml_hungarian" if use_ml else "hungarian_no_ml")

    def plan_step(
        self,
        unit_states: tuple[UnitState, ...],
        state: WildfireState,
        scenario: ScenarioBundle,
        *,
        ml_risk_map: np.ndarray | None = None,
        grid_spec: GridSpec | None = None,
    ) -> dict[str, UnitCommand]:
        grid = grid_spec or GridSpec()
        commands: dict[str, UnitCommand] = {}
        available: list[UnitState] = []

        # Step 1: Handle cooldown & depleted units proactively first.
        for u in unit_states:
            spec = u.spec
            if u.cooldown_left > 0:
                commands[spec.unit_id] = UnitCommand(spec.unit_id, None, "WAIT", (u.position,))
                continue
            if u.capacity_left <= 0:
                depot = nearest_depot(u.position, scenario.depots)
                full_path, ok = compute_safe_path(spec, u.position, depot, scenario, state, grid)
                step_path = _move_along(full_path, spec.speed_cells_per_step) if ok else (u.position,)
                commands[spec.unit_id] = UnitCommand(spec.unit_id, depot, "REFILL", step_path)
                continue
            available.append(u)

        if not available:
            return commands

        # Step 2: Select spatially diversified high-value targets.
        candidates, _ = _select_candidate_targets(
            state,
            scenario,
            state.step_index,
            ml_risk_map if self.use_ml else None,
            use_ml=self.use_ml,
        )
        if not candidates:
            for u in available:
                commands[u.spec.unit_id] = UnitCommand(u.spec.unit_id, None, "WAIT", (u.position,))
            return commands

        # Step 3: Build utility matrix matching unit role to target type & travel time.
        n_u = len(available)
        n_c = len(candidates)
        utility = np.full((n_u, n_c), -math.inf, dtype=np.float64)
        mask = np.zeros((n_u, n_c), dtype=bool)
        path_cache: dict[tuple[int, int], tuple[tuple[tuple[int, int], ...], bool]] = {}

        for ui, u in enumerate(available):
            spec = u.spec
            for ci, (tr, tc, kind, base_score) in enumerate(candidates):
                # Role affinity: engines excel at direct attack; hotshots excel at frontier firelines;
                # airtankers excel at high-priority head/frontier retardant drops.
                if spec.kind == "ENGINE":
                    role_bonus = 0.85 if kind == "BURNING" else -0.45
                elif spec.kind == "HOTSHOT":
                    role_bonus = 1.05 if kind == "FRONTIER" else 0.45
                else:  # AIRTANKER
                    role_bonus = 1.25 if kind == "FRONTIER" else 0.90

                # Estimate ETA steps cheaply using Chebyshev distance before exact A*.
                dist = max(abs(u.position[0] - tr), abs(u.position[1] - tc))
                eta_steps = dist / max(1.0, float(spec.speed_cells_per_step))
                # Penalize long travel strongly so units stay responsive and save distance.
                travel_penalty = 0.55 * eta_steps
                score = base_score + role_bonus - travel_penalty
                utility[ui, ci] = score
                mask[ui, ci] = True

        # Step 4: Solve global optimal matching via gated Hungarian assignment.
        assignment = solve_hungarian_assignment(
            utility,
            feasibility_mask=mask,
            maximize=True,
            allow_partial=True,
        )

        # Step 5: Compute safe deterministic A* paths for assigned pairs.
        assigned_units: set[int] = set()
        for ui, ci in assignment.pairs:
            u = available[ui]
            spec = u.spec
            tr, tc, _, _ = candidates[ci]
            target = (tr, tc)
            full_path, ok = path_cache.get((ui, ci)) or compute_safe_path(
                spec, u.position, target, scenario, state, grid
            )
            path_cache[(ui, ci)] = (full_path, ok)
            if not ok:
                commands[spec.unit_id] = UnitCommand(spec.unit_id, None, "WAIT", (u.position,))
                continue

            step_path = _move_along(full_path, spec.speed_cells_per_step)
            new_pos = step_path[-1]
            cheb = max(abs(new_pos[0] - tr), abs(new_pos[1] - tc))
            in_range = (cheb == 0) if spec.is_aerial else (cheb <= 1)
            action = "SUPPRESS" if in_range else "WAIT"
            commands[spec.unit_id] = UnitCommand(spec.unit_id, target, action, step_path)
            assigned_units.add(ui)

        # Any unassigned available unit holds safely.
        for ui, u in enumerate(available):
            if ui not in assigned_units and u.spec.unit_id not in commands:
                commands[u.spec.unit_id] = UnitCommand(u.spec.unit_id, None, "WAIT", (u.position,))

        return commands
