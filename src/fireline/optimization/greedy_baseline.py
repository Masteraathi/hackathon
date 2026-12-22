"""Transparent, deterministic baseline planners for paired evaluation.

Includes:
- ``NoInterventionPlanner``: uncontrolled wildfire reference.
- ``GreedyNearestPlanner``: uncoordinated nearest-burning-cell dispatch
  (no ML risk forecast, no asset prioritization, no Hungarian coordination).
"""

from __future__ import annotations

import numpy as np

from fireline.agents.coordinator import compute_safe_path, nearest_depot
from fireline.agents.types import UnitCommand, UnitState
from fireline.core.grid import GridSpec
from fireline.data.schemas import CellState, ScenarioBundle
from fireline.simulation.state import WildfireState


def _move_along(path: tuple[tuple[int, int], ...], max_steps: int) -> tuple[tuple[int, int], ...]:
    if not path:
        return ()
    return path[: max_steps + 1]


class NoInterventionPlanner:
    """Zero-action reference policy for measuring uncontrolled fire progression."""

    name = "no_intervention"

    def plan_step(
        self,
        unit_states: tuple[UnitState, ...],
        state: WildfireState,
        scenario: ScenarioBundle,
        *,
        ml_risk_map: np.ndarray | None = None,
        grid_spec: GridSpec | None = None,
    ) -> dict[str, UnitCommand]:
        del state, scenario, ml_risk_map, grid_spec
        return {
            u.spec.unit_id: UnitCommand(
                unit_id=u.spec.unit_id,
                target_cell=None,
                action="WAIT",
                path=(u.position,),
            )
            for u in unit_states
        }


class GreedyNearestPlanner:
    """Uncoordinated greedy nearest-fire baseline.

    Each available unit independently selects the closest active burning cell
    by Euclidean distance and moves via safe A*. No ML risk map, asset weight,
    or global assignment de-confliction is performed.
    """

    name = "greedy_nearest"

    def plan_step(
        self,
        unit_states: tuple[UnitState, ...],
        state: WildfireState,
        scenario: ScenarioBundle,
        *,
        ml_risk_map: np.ndarray | None = None,
        grid_spec: GridSpec | None = None,
    ) -> dict[str, UnitCommand]:
        del ml_risk_map  # Baseline intentionally does not use predictive AI.
        grid = grid_spec or GridSpec()
        burning_pts = [(int(r), int(c)) for r, c in np.argwhere(state.fire_state == CellState.BURNING)]
        commands: dict[str, UnitCommand] = {}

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

            if not burning_pts:
                commands[spec.unit_id] = UnitCommand(spec.unit_id, None, "WAIT", (u.position,))
                continue

            # Pick strictly nearest burning cell (deterministic tie-break by (r, c)).
            target = min(
                burning_pts,
                key=lambda pt: ((pt[0] - u.position[0]) ** 2 + (pt[1] - u.position[1]) ** 2, pt[0], pt[1]),
            )
            full_path, ok = compute_safe_path(spec, u.position, target, scenario, state, grid)
            if not ok:
                commands[spec.unit_id] = UnitCommand(spec.unit_id, None, "WAIT", (u.position,))
                continue

            step_path = _move_along(full_path, spec.speed_cells_per_step)
            new_pos = step_path[-1]
            cheb = max(abs(new_pos[0] - target[0]), abs(new_pos[1] - target[1]))
            in_range = (cheb == 0) if spec.is_aerial else (cheb <= 1)
            action = "SUPPRESS" if in_range else "WAIT"
            commands[spec.unit_id] = UnitCommand(spec.unit_id, target, action, step_path)

        return commands
