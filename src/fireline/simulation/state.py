"""Simulation state containers for THE FIRELINE CA engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from fireline.core.grid import GridSpec
from fireline.data.schemas import CellState, ScenarioBundle


@dataclass(frozen=True)
class WildfireState:
    """Immutable snapshot of wildfire grid arrays at a discrete 10-minute step."""

    step_index: int
    elapsed_minutes: int
    fire_state: np.ndarray        # (64, 64) uint8 values from CellState
    burn_steps_remaining: np.ndarray  # (64, 64) int16
    intensity: np.ndarray         # (64, 64) float32 [0, 1]
    moisture: np.ndarray          # (64, 64) float32 [0, 1]
    retardant: np.ndarray         # (64, 64) float32 [0, 1]

    @property
    def burning_count(self) -> int:
        return int((self.fire_state == CellState.BURNING).sum())

    @property
    def burned_out_count(self) -> int:
        return int((self.fire_state == CellState.BURNED_OUT).sum())

    @property
    def total_burned_count(self) -> int:
        return int(((self.fire_state == CellState.BURNING) | (self.fire_state == CellState.BURNED_OUT)).sum())

    @property
    def contained_count(self) -> int:
        return int((self.fire_state == CellState.CONTAINED).sum())

    @property
    def unburned_burnable_count(self) -> int:
        return int((self.fire_state == CellState.UNBURNED).sum())

    def state_counts(self) -> dict[str, int]:
        return {
            "unburned": self.unburned_burnable_count,
            "burning": self.burning_count,
            "burned_out": self.burned_out_count,
            "contained": self.contained_count,
            "non_burnable": int((self.fire_state == CellState.NON_BURNABLE).sum()),
        }

    def copy_arrays(self) -> Mapping[str, np.ndarray]:
        return {
            "fire_state": self.fire_state.copy(),
            "burn_steps_remaining": self.burn_steps_remaining.copy(),
            "intensity": self.intensity.copy(),
            "moisture": self.moisture.copy(),
            "retardant": self.retardant.copy(),
        }


def make_initial_state(
    scenario: ScenarioBundle,
    *,
    grid_spec: GridSpec | None = None,
    burn_duration_steps: int = 5,
) -> WildfireState:
    """Create t=0 WildfireState strictly from a cleaned ScenarioBundle."""
    grid = grid_spec or GridSpec()
    fire_state = np.full(grid.shape, CellState.UNBURNED, dtype=np.uint8)
    fire_state[scenario.non_burnable_mask] = CellState.NON_BURNABLE

    burn_rem = np.zeros(grid.shape, dtype=np.int16)
    intensity = np.zeros(grid.shape, dtype=np.float32)

    for r, c in scenario.initial_ignitions:
        grid.require_in_bounds(r, c)
        fire_state[r, c] = CellState.BURNING
        burn_rem[r, c] = burn_duration_steps
        intensity[r, c] = 0.85

    return WildfireState(
        step_index=0,
        elapsed_minutes=0,
        fire_state=fire_state,
        burn_steps_remaining=burn_rem,
        intensity=intensity,
        moisture=scenario.moisture.astype(np.float32, copy=True),
        retardant=np.zeros(grid.shape, dtype=np.float32),
    )
