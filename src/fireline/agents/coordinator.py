"""Dynamic CostMaps and constraint-enforcing multi-agent execution coordinator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from fireline.agents.types import UnitCommand, UnitSpec, UnitState, UnitStatus
from fireline.core.grid import GridSpec
from fireline.data.schemas import CellState, ScenarioBundle
from fireline.routing.astar import astar_search
from fireline.routing.cost_map import MatrixCostMap
from fireline.simulation.state import WildfireState


def build_unit_cost_map(
    spec: UnitSpec,
    scenario: ScenarioBundle,
    state: WildfireState,
    grid: GridSpec,
) -> MatrixCostMap:
    """Build traversability and step-cost map honoring unit physics & safety rules."""
    if spec.is_aerial:
        # Aircraft fly unimpeded over terrain, water, and fire.
        return MatrixCostMap(grid, np.ones(grid.shape, dtype=np.float64))

    # Ground units: base cost scaled by slope; roads are fastest; water/rock/burning blocked.
    if spec.kind == "ENGINE":
        cost = 1.15 + 2.2 * np.clip(scenario.slope_mag, 0.0, 1.0)
        cost = np.where(scenario.road_mask, 0.65, cost)
        slope_ok = scenario.slope_mag <= 0.48
    else:  # HOTSHOT handles steeper off-road terrain better than engines.
        cost = 1.05 + 1.2 * np.clip(scenario.slope_mag, 0.0, 1.0)
        cost = np.where(scenario.road_mask, 0.80, cost)
        slope_ok = scenario.slope_mag <= 0.72

    traversable = (~scenario.water_mask) & slope_ok
    # Roads override slope restrictions, but active fire ALWAYS blocks ground traversal.
    traversable[scenario.road_mask] = True
    traversable &= state.fire_state != CellState.BURNING
    # Always allow the home depot cell so units are never permanently trapped at base.
    traversable[spec.home_depot[0], spec.home_depot[1]] = True
    return MatrixCostMap(grid, cost, traversable_mask=traversable)


def compute_safe_path(
    spec: UnitSpec,
    start: tuple[int, int],
    goal: tuple[int, int],
    scenario: ScenarioBundle,
    state: WildfireState,
    grid: GridSpec,
) -> tuple[tuple[tuple[int, int], ...], bool]:
    """Compute a deterministic A* path from start to goal (or safe adjacent cell).

    Ground units cannot enter active burning cells, so when targeting a burning
    cell they route to the nearest traversable adjacent cell to engage it.
    """
    cost_map = build_unit_cost_map(spec, scenario, state, grid)
    if spec.is_aerial:
        p = astar_search(
            grid,
            cost_map,
            start,
            goal,
            connectivity=8,
            min_step_cost=1.0,
        )
        return p.cells, p.reachable

    # If goal is directly traversable, route straight to it.
    if cost_map.is_traversable(goal[0], goal[1], spec.kind, None):
        p = astar_search(
            grid,
            cost_map,
            start,
            goal,
            connectivity=8,
            heuristic="octile",
            min_step_cost=0.65,
        )
        if p.reachable:
            return p.cells, True

    # Otherwise, pick the lowest-cost reachable adjacent standoff cell.
    best_cells: tuple[tuple[int, int], ...] = ()
    best_cost = math.inf
    for nr, nc in grid.neighbors(goal[0], goal[1], connectivity=8):
        if not cost_map.is_traversable(nr, nc, spec.kind, None):
            continue
        p = astar_search(
            grid,
            cost_map,
            start,
            (nr, nc),
            connectivity=8,
            heuristic="octile",
            min_step_cost=0.65,
        )
        if p.reachable and p.total_cost < best_cost:
            best_cost = p.total_cost
            best_cells = p.cells

    return best_cells, bool(best_cells)


def nearest_depot(pos: tuple[int, int], depots: tuple[tuple[int, int], ...]) -> tuple[int, int]:
    return min(depots, key=lambda d: (abs(d[0] - pos[0]) + abs(d[1] - pos[1]), d[0], d[1]))


@dataclass(frozen=True)
class StepExecutionResult:
    """Outputs of executing one coordinated multi-agent interval."""

    unit_states: tuple[UnitState, ...]
    extinguish_mask: np.ndarray
    fireline_mask: np.ndarray
    retardant_delta: np.ndarray
    constraint_violations: int
    violation_notes: tuple[str, ...]
    suppressed_targets: tuple[tuple[int, int], ...]


class MultiAgentCoordinator:
    """Applies planned UnitCommands while strictly auditing hard constraints."""

    def __init__(self, grid_spec: GridSpec | None = None) -> None:
        self.grid = grid_spec or GridSpec()

    def execute_step(
        self,
        unit_states: tuple[UnitState, ...],
        commands: dict[str, UnitCommand],
        state: WildfireState,
        scenario: ScenarioBundle,
    ) -> StepExecutionResult:
        ext_mask = np.zeros(self.grid.shape, dtype=bool)
        line_mask = np.zeros(self.grid.shape, dtype=bool)
        ret_delta = np.zeros(self.grid.shape, dtype=np.float32)

        new_states: list[UnitState] = []
        violations = 0
        notes: list[str] = []
        suppressed: list[tuple[int, int]] = []

        for ust in unit_states:
            spec = ust.spec
            cmd = commands.get(
                spec.unit_id,
                UnitCommand(unit_id=spec.unit_id, target_cell=None, action="WAIT", path=(ust.position,)),
            )

            # Enforce cooldown strictly.
            if ust.cooldown_left > 0:
                new_states.append(
                    UnitState(
                        spec=spec,
                        position=ust.position,
                        capacity_left=ust.capacity_left,
                        cooldown_left=ust.cooldown_left - 1,
                        status=UnitStatus.COOLDOWN,
                        assigned_target=None,
                        last_path=(ust.position,),
                        total_distance_cells=ust.total_distance_cells,
                        total_payload_used=ust.total_payload_used,
                        total_actions=ust.total_actions,
                    )
                )
                continue

            # Validate movement path length & safety constraints.
            path = cmd.path if cmd.path else (ust.position,)
            if path[0] != ust.position:
                violations += 1
                notes.append(f"{spec.unit_id}: path start mismatch")
                path = (ust.position,)

            steps_taken = max(0, len(path) - 1)
            if steps_taken > spec.speed_cells_per_step:
                violations += 1
                notes.append(f"{spec.unit_id}: speed exceeded ({steps_taken} > {spec.speed_cells_per_step})")
                path = path[: spec.speed_cells_per_step + 1]
                steps_taken = max(0, len(path) - 1)

            for pr, pc in path[1:]:
                if not self.grid.in_bounds(pr, pc):
                    violations += 1
                    notes.append(f"{spec.unit_id}: out-of-bounds cell ({pr},{pc})")
                    path = (ust.position,)
                    steps_taken = 0
                    break
                if not spec.is_aerial and state.fire_state[pr, pc] == CellState.BURNING:
                    violations += 1
                    notes.append(f"{spec.unit_id}: ground unit entered active fire ({pr},{pc})")
                    path = (ust.position,)
                    steps_taken = 0
                    break

            new_pos = path[-1]
            dist_total = ust.total_distance_cells + steps_taken
            cap_left = ust.capacity_left
            cool_left = 0
            payload_total = ust.total_payload_used
            actions_total = ust.total_actions
            status = UnitStatus.EN_ROUTE if steps_taken > 0 else UnitStatus.IDLE
            target = cmd.target_cell

            if cmd.action == "REFILL":
                if new_pos in scenario.depots:
                    cap_left = spec.max_capacity
                    cool_left = spec.refill_cooldown_steps
                    status = UnitStatus.REFILLING
                    target = None
                else:
                    status = UnitStatus.EN_ROUTE

            elif cmd.action == "SUPPRESS" and target is not None:
                if cap_left <= 0:
                    violations += 1
                    notes.append(f"{spec.unit_id}: attempted suppression with zero capacity")
                else:
                    tr, tc = target
                    # Engagement range: aerial must arrive at target; ground must be within Chebyshev <= 1.
                    cheb = max(abs(new_pos[0] - tr), abs(new_pos[1] - tc))
                    in_range = (cheb == 0) if spec.is_aerial else (cheb <= 1)
                    if in_range:
                        rad = spec.suppress_radius
                        r0, r1 = max(0, tr - rad), min(self.grid.rows, tr + rad + 1)
                        c0, c1 = max(0, tc - rad), min(self.grid.cols, tc + rad + 1)

                        if spec.is_aerial:
                            # Aerial drop knocks down target cell & coats 3x3 patch in retardant line
                            # (slows perimeter spread instead of erasing all 9 burning cells instantly).
                            ext_mask[tr, tc] = True
                            ret_delta[r0:r1, c0:c1] = np.maximum(
                                ret_delta[r0:r1, c0:c1], spec.retardant_strength
                            )
                        elif spec.can_cut_fireline:
                            # Hotshot cuts persistent fireline on unburned or extinguishes burning.
                            if state.fire_state[tr, tc] == CellState.BURNING:
                                ext_mask[tr, tc] = True
                            else:
                                line_mask[tr, tc] = True
                            # Wet immediate ring lightly to slow spotting across line.
                            ret_delta[r0:r1, c0:c1] = np.maximum(
                                ret_delta[r0:r1, c0:c1], spec.retardant_strength
                            )
                        else:
                            # Engine executes direct attack + adjacent retardant wetting.
                            ext_mask[tr, tc] = True
                            for nr, nc in self.grid.neighbors(tr, tc, connectivity=4):
                                ret_delta[nr, nc] = max(float(ret_delta[nr, nc]), spec.retardant_strength * 0.65)

                        cap_left -= 1
                        payload_total += 1
                        actions_total += 1
                        cool_left = spec.action_cooldown_steps
                        status = UnitStatus.SUPPRESSING
                        suppressed.append(target)

                        # Automatic post-drop turnaround cooldown if aerial depleted at depot later.
                        if cap_left == 0:
                            target = None

            new_states.append(
                UnitState(
                    spec=spec,
                    position=new_pos,
                    capacity_left=cap_left,
                    cooldown_left=cool_left,
                    status=status,
                    assigned_target=target,
                    last_path=path,
                    total_distance_cells=dist_total,
                    total_payload_used=payload_total,
                    total_actions=actions_total,
                )
            )

        return StepExecutionResult(
            unit_states=tuple(new_states),
            extinguish_mask=ext_mask,
            fireline_mask=line_mask,
            retardant_delta=ret_delta,
            constraint_violations=violations,
            violation_notes=tuple(notes),
            suppressed_targets=tuple(suppressed),
        )
