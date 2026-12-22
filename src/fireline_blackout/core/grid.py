"""Spatial grid and discrete simulation clock for PS1: THE BLACKOUT.

Single source of truth verified against terrain.csv:
- cell_id ``CXXXX`` maps to flat row-major index ``idx = int(cell_id[1:])``
- ``row = idx // 64``, ``col = idx % 64``
- ``x_m = col * 100``, ``y_m = row * 100`` (exact 0 m error across all 4,096 cells)
- 10-minute discrete simulation intervals
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Literal

import numpy as np

Neighborhood = Literal[4, 8]

OFFSETS_4: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))
OFFSETS_8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


class GridError(ValueError):
    """Raised on invalid grid coordinates, shapes, or cell identifiers."""


@dataclass(frozen=True)
class GridSpec:
    """Immutable 64 x 64 / 100 m / 10-minute lattice specification."""

    rows: int = 64
    cols: int = 64
    cell_size_m: float = 100.0
    step_minutes: int = 10

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise GridError(f"Grid dimensions must be positive, got ({self.rows}, {self.cols}).")
        if self.cell_size_m <= 0.0 or not np.isfinite(self.cell_size_m):
            raise GridError(f"cell_size_m must be positive finite, got {self.cell_size_m}.")
        if self.step_minutes <= 0:
            raise GridError(f"step_minutes must be positive, got {self.step_minutes}.")

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def num_cells(self) -> int:
        return self.rows * self.cols

    @property
    def cell_area_ha(self) -> float:
        return (self.cell_size_m * self.cell_size_m) / 10_000.0

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.rows and 0 <= c < self.cols

    def require_in_bounds(self, r: int, c: int) -> tuple[int, int]:
        if not self.in_bounds(r, c):
            raise GridError(f"Cell ({r}, {c}) outside ({self.rows}, {self.cols}).")
        return (r, c)

    def cell_id_to_idx(self, cell_id: str) -> int:
        if not isinstance(cell_id, str) or len(cell_id) < 2 or cell_id[0] != "C":
            raise GridError(f"Invalid cell_id format: {cell_id!r}")
        idx = int(cell_id[1:])
        if not (0 <= idx < self.num_cells):
            raise GridError(f"cell_id index {idx} outside [0, {self.num_cells}).")
        return idx

    def cell_id_to_rc(self, cell_id: str) -> tuple[int, int]:
        return divmod(self.cell_id_to_idx(cell_id), self.cols)

    def rc_to_cell_id(self, r: int, c: int) -> str:
        self.require_in_bounds(r, c)
        return f"C{r * self.cols + c:04d}"

    def idx_to_cell_id(self, idx: int) -> str:
        if not (0 <= idx < self.num_cells):
            raise GridError(f"Index {idx} outside [0, {self.num_cells}).")
        return f"C{idx:04d}"

    def all_cell_ids(self) -> np.ndarray:
        return np.array([f"C{i:04d}" for i in range(self.num_cells)], dtype=object)

    def neighbors(self, r: int, c: int, connectivity: Neighborhood = 8) -> Iterator[tuple[int, int]]:
        self.require_in_bounds(r, c)
        offsets = OFFSETS_4 if connectivity == 4 else OFFSETS_8
        for dr, dc in offsets:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                yield (nr, nc)

    def validate_shape(self, arr: np.ndarray, name: str = "array") -> None:
        if arr.shape != self.shape:
            raise GridError(f"{name} shape {arr.shape} != expected {self.shape}.")
