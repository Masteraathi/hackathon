"""Generic, spec-agnostic grid cost-map implementations.

No terrain, fuel, smoke, or fireline traversal rules are assumed here.
Callers supply explicit cost and traversability arrays matching GridSpec.
"""

from __future__ import annotations

import math

import numpy as np

from fireline.core.errors import SchemaValidationError
from fireline.core.grid import GridSpec
from fireline.core.types import CostMap, SimulationState


class MatrixCostMap:
    """CostMap backed by caller-supplied 2D cost and optional traversability arrays."""

    def __init__(
        self,
        grid_spec: GridSpec,
        cell_costs: np.ndarray,
        traversable_mask: np.ndarray | None = None,
        *,
        diagonal_scale: float = math.sqrt(2.0),
    ) -> None:
        self.grid_spec = grid_spec
        costs = np.asarray(cell_costs, dtype=np.float64)
        if costs.ndim != 2 or costs.shape != grid_spec.shape:
            raise SchemaValidationError(
                f"cell_costs shape {costs.shape} does not match GridSpec shape {grid_spec.shape}."
            )
        if np.isnan(costs).any():
            raise SchemaValidationError("cell_costs contains NaN values.")
        if (costs < 0.0).any():
            raise SchemaValidationError("cell_costs must be non-negative.")

        if traversable_mask is None:
            mask = np.isfinite(costs)
        else:
            mask = np.asarray(traversable_mask, dtype=bool)
            if mask.ndim != 2 or mask.shape != grid_spec.shape:
                raise SchemaValidationError(
                    f"traversable_mask shape {mask.shape} does not match GridSpec shape {grid_spec.shape}."
                )
            mask = mask & np.isfinite(costs)

        if not math.isfinite(diagonal_scale) or diagonal_scale <= 0.0:
            raise ValueError(f"diagonal_scale must be positive and finite, got {diagonal_scale!r}")

        self._costs = costs.copy()
        self._costs.setflags(write=False)
        self._mask = mask.copy()
        self._mask.setflags(write=False)
        self.diagonal_scale = float(diagonal_scale)

    def is_traversable(
        self,
        r: int,
        c: int,
        agent_type: str = "",
        state: SimulationState | None = None,
    ) -> bool:
        del agent_type, state
        if not self.grid_spec.in_bounds(r, c):
            return False
        return bool(self._mask[r, c])

    def step_cost(
        self,
        src: tuple[int, int],
        dst: tuple[int, int],
        agent_type: str = "",
        state: SimulationState | None = None,
    ) -> float:
        del agent_type, state
        sr, sc = self.grid_spec.require_in_bounds(*src)
        dr, dc = self.grid_spec.require_in_bounds(*dst)
        if not self._mask[dr, dc]:
            return math.inf
        row_delta = abs(dr - sr)
        col_delta = abs(dc - sc)
        if max(row_delta, col_delta) != 1:
            raise ValueError(f"step_cost expects adjacent cells, got src={src}, dst={dst}.")
        scale = self.diagonal_scale if (row_delta == 1 and col_delta == 1) else 1.0
        return float(self._costs[dr, dc]) * scale


__all__ = ["CostMap", "MatrixCostMap"]
