"""Closed-loop headless simulation runner integrating CA, ML risk, planners, and agents."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from fireline.agents.coordinator import MultiAgentCoordinator
from fireline.agents.types import UnitCommand, UnitSpec, UnitState, build_default_fleet, make_initial_unit_states
from fireline.core.grid import GridSpec
from fireline.core.rng import RNGManager
from fireline.core.security import canonical_sha256
from fireline.data.schemas import CellState, ScenarioBundle, WeatherStep
from fireline.simulation.ca_kernel import PhysicsCAKernel
from fireline.simulation.params import CAParameters
from fireline.simulation.state import WildfireState, make_initial_state


class RiskMapPredictor(Protocol):
    def predict_risk_map(
        self,
        state: WildfireState,
        scenario: ScenarioBundle,
        weather: WeatherStep,
        *,
        grid_spec: GridSpec | None = None,
    ) -> np.ndarray: ...


class DispatchPlanner(Protocol):
    name: str

    def plan_step(
        self,
        unit_states: tuple[UnitState, ...],
        state: WildfireState,
        scenario: ScenarioBundle,
        *,
        ml_risk_map: np.ndarray | None = None,
        grid_spec: GridSpec | None = None,
    ) -> dict[str, UnitCommand]: ...


@dataclass(frozen=True)
class StepSnapshot:
    """Compact per-step record for replay, analytics, and Streamlit visualization."""

    step_index: int
    elapsed_minutes: int
    fire_state: np.ndarray          # (64, 64) uint8
    risk_map: np.ndarray            # (64, 64) float32
    retardant: np.ndarray           # (64, 64) float32
    weather: WeatherStep
    units: tuple[UnitState, ...]
    counts: dict[str, int]
    constraint_violations: int
    suppressed_targets: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class SimulationRun:
    """Complete result of one headless simulation execution."""

    scenario_id: str
    policy_name: str
    seed: int
    source_type: str
    snapshots: tuple[StepSnapshot, ...]
    metrics: dict[str, Any]
    violation_notes: tuple[str, ...]
    runtime_seconds: float
    replay_hash: str


def compute_run_metrics(
    scenario: ScenarioBundle,
    snapshots: tuple[StepSnapshot, ...],
    grid: GridSpec,
    *,
    policy_name: str,
    runtime_seconds: float,
) -> dict[str, Any]:
    """Compute exact quantitative KPIs aligned with PS1_1.pdf."""
    last = snapshots[-1]
    final_fs = last.fire_state
    burnable_total = int((~scenario.non_burnable_mask).sum())
    burned_cells = int(((final_fs == CellState.BURNING) | (final_fs == CellState.BURNED_OUT)).sum())
    contained_cells = int((final_fs == CellState.CONTAINED).sum())
    # Each 100 m x 100 m cell = 10,000 m^2 = 1.0 hectare.
    ha_per_cell = grid.cell_area_m2 / 10000.0
    burned_area_ha = burned_cells * ha_per_cell
    burned_pct = (100.0 * burned_cells / max(1, burnable_total))

    # Containment time: first step where burning == 0 (or censored at horizon).
    containment_step: int | None = None
    for snap in snapshots:
        if snap.counts["burning"] == 0:
            containment_step = snap.step_index
            break
    is_contained = containment_step is not None
    containment_time_min = (
        grid.step_to_minutes(containment_step)
        if containment_step is not None
        else grid.step_to_minutes(last.step_index)
    )

    # Asset protection (% of total asset priority mass remaining unburned).
    total_asset_mass = float(scenario.asset_priority.sum())
    burned_mask = (final_fs == CellState.BURNING) | (final_fs == CellState.BURNED_OUT)
    lost_asset_mass = float(scenario.asset_priority[burned_mask].sum())
    protected_assets_pct = (
        100.0 * (1.0 - lost_asset_mass / total_asset_mass) if total_asset_mass > 0.0 else 100.0
    )

    total_dist_cells = sum(u.total_distance_cells for u in last.units)
    total_dist_km = total_dist_cells * (grid.cell_size_m / 1000.0)
    total_payload = sum(u.total_payload_used for u in last.units)
    total_actions = sum(u.total_actions for u in last.units)
    total_violations = sum(s.constraint_violations for s in snapshots)
    peak_burning = max(s.counts["burning"] for s in snapshots)

    return {
        "scenario_id": scenario.scenario_id,
        "policy_name": policy_name,
        "source_type": scenario.source_type,
        "steps_executed": last.step_index,
        "horizon_minutes": last.elapsed_minutes,
        "burned_cells": burned_cells,
        "burned_area_ha": round(burned_area_ha, 2),
        "burned_pct": round(burned_pct, 3),
        "peak_burning_cells": peak_burning,
        "contained_cells": contained_cells,
        "contained_flag": is_contained,
        "containment_time_min": containment_time_min,
        "protected_assets_pct": round(protected_assets_pct, 3),
        "total_travel_distance_km": round(total_dist_km, 2),
        "payload_used": total_payload,
        "suppression_actions": total_actions,
        "constraint_violations": total_violations,
        "runtime_seconds": round(runtime_seconds, 4),
    }


def run_simulation(
    scenario: ScenarioBundle,
    planner: DispatchPlanner,
    *,
    seed: int = 2026,
    max_steps: int | None = None,
    ca_params: CAParameters | None = None,
    grid_spec: GridSpec | None = None,
    fleet: tuple[UnitSpec, ...] | None = None,
    risk_predictor: RiskMapPredictor | None = None,
) -> SimulationRun:
    """Execute one reproducible, closed-loop wildfire & containment simulation."""
    t0 = time.perf_counter()
    grid = grid_spec or GridSpec()
    kernel = PhysicsCAKernel(params=ca_params, grid_spec=grid)
    coordinator = MultiAgentCoordinator(grid_spec=grid)
    rng = RNGManager(seed).spawn(f"ca_{scenario.scenario_id}")

    units = make_initial_unit_states(fleet or build_default_fleet(scenario.depots))
    state = make_initial_state(
        scenario,
        grid_spec=grid,
        burn_duration_steps=kernel.params.burn_duration_steps,
    )
    horizon = min(len(scenario.weather), max_steps) if max_steps is not None else len(scenario.weather)

    w0 = scenario.weather[0]
    risk0 = (
        risk_predictor.predict_risk_map(state, scenario, w0, grid_spec=grid)
        if risk_predictor is not None
        else kernel.compute_ignition_probability_map(state, scenario, w0)
    )
    snapshots: list[StepSnapshot] = [
        StepSnapshot(
            step_index=0,
            elapsed_minutes=0,
            fire_state=state.fire_state.copy(),
            risk_map=risk0.astype(np.float32),
            retardant=state.retardant.copy(),
            weather=w0,
            units=units,
            counts=state.state_counts(),
            constraint_violations=0,
            suppressed_targets=(),
        )
    ]
    all_notes: list[str] = []

    for t in range(horizon):
        weather = scenario.weather[t]
        risk_map = (
            risk_predictor.predict_risk_map(state, scenario, weather, grid_spec=grid)
            if risk_predictor is not None
            else kernel.compute_ignition_probability_map(state, scenario, weather)
        )

        commands = planner.plan_step(
            units,
            state,
            scenario,
            ml_risk_map=risk_map,
            grid_spec=grid,
        )
        exec_res = coordinator.execute_step(units, commands, state, scenario)
        units = exec_res.unit_states
        if exec_res.violation_notes:
            all_notes.extend(exec_res.violation_notes)

        next_state = kernel.step(
            state,
            scenario,
            weather,
            rng,
            suppression_extinguish_mask=exec_res.extinguish_mask,
            suppression_fireline_mask=exec_res.fireline_mask,
            suppression_retardant_delta=exec_res.retardant_delta,
        )
        state = next_state

        snapshots.append(
            StepSnapshot(
                step_index=state.step_index,
                elapsed_minutes=state.elapsed_minutes,
                fire_state=state.fire_state.copy(),
                risk_map=risk_map.astype(np.float32),
                retardant=state.retardant.copy(),
                weather=weather,
                units=units,
                counts=state.state_counts(),
                constraint_violations=exec_res.constraint_violations,
                suppressed_targets=exec_res.suppressed_targets,
            )
        )

        if state.burning_count == 0:
            break

    elapsed = time.perf_counter() - t0
    snap_tuple = tuple(snapshots)
    metrics = compute_run_metrics(
        scenario,
        snap_tuple,
        grid,
        policy_name=planner.name,
        runtime_seconds=elapsed,
    )
    replay_hash = canonical_sha256(
        {
            "scenario_id": scenario.scenario_id,
            "policy_name": planner.name,
            "seed": seed,
            "final_burned": metrics["burned_cells"],
            "final_contained": metrics["contained_cells"],
            "payload_used": metrics["payload_used"],
            "travel_km": metrics["total_travel_distance_km"],
            "violations": metrics["constraint_violations"],
            "curve": [s.counts["burning"] + s.counts["burned_out"] for s in snap_tuple],
        }
    )

    return SimulationRun(
        scenario_id=scenario.scenario_id,
        policy_name=planner.name,
        seed=seed,
        source_type=scenario.source_type,
        snapshots=snap_tuple,
        metrics=metrics,
        violation_notes=tuple(all_notes),
        runtime_seconds=elapsed,
        replay_hash=replay_hash,
    )
