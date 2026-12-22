"""Single source of truth for THE FIRELINE spatial grid and simulation clock.

Default configuration reflects the confirmed platform specification:
- 64 x 64 spatial grid
- 100-metre cells (6.4 km x 6.4 km domain)
- 10-minute discrete simulation intervals

No external CRS/georeferencing is assumed; coordinates are strictly local
cell-index and metre offsets relative to the grid origin (0, 0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Literal

import numpy as np

from fireline.core.errors import GridBoundsError

Neighborhood = Literal[4, 8]

# Deterministic neighbor offset orderings (row_delta, col_delta).
_OFFSETS_4: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (0, 1),
    (1, 0),
    (0, -1),
)
_OFFSETS_8: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)


@dataclass(frozen=True)
class GridSpec:
    """Immutable specification of spatial dimensions and discrete clock step."""

    rows: int = 64
    cols: int = 64
    cell_size_m: float = 100.0
    step_minutes: int = 10

    def __post_init__(self) -> None:
        if isinstance(self.rows, bool) or not isinstance(self.rows, int) or self.rows <= 0:
            raise GridBoundsError(f"rows must be a positive int, got {self.rows!r}")
        if isinstance(self.cols, bool) or not isinstance(self.cols, int) or self.cols <= 0:
            raise GridBoundsError(f"cols must be a positive int, got {self.cols!r}")
        if (
            isinstance(self.cell_size_m, bool)
            or not np.isfinite(self.cell_size_m)
            or self.cell_size_m <= 0.0
        ):
            raise GridBoundsError(
                f"cell_size_m must be a positive finite number, got {self.cell_size_m!r}"
            )
        if (
            isinstance(self.step_minutes, bool)
            or not isinstance(self.step_minutes, int)
            or self.step_minutes <= 0
        ):
            raise GridBoundsError(
                f"step_minutes must be a positive int, got {self.step_minutes!r}"
            )

    @property
    def shape(self) -> tuple[int, int]:
        """Return (rows, cols)."""
        return (self.rows, self.cols)

    @property
    def num_cells(self) -> int:
        """Return total cell count."""
        return self.rows * self.cols

    @property
    def width_m(self) -> float:
        """Return total domain width along columns in metres."""
        return self.cols * self.cell_size_m

    @property
    def height_m(self) -> float:
        """Return total domain height along rows in metres."""
        return self.rows * self.cell_size_m

    @property
    def cell_area_m2(self) -> float:
        """Return area of a single cell in square metres."""
        return self.cell_size_m * self.cell_size_m

    def in_bounds(self, r: int, c: int) -> bool:
        """Return True iff (r, c) lies within [0, rows) x [0, cols)."""
        return 0 <= r < self.rows and 0 <= c < self.cols

    def require_in_bounds(self, r: int, c: int) -> tuple[int, int]:
        """Validate (r, c) is in bounds and return it, else raise GridBoundsError."""
        if not self.in_bounds(r, c):
            raise GridBoundsError(
                f"Cell ({r}, {c}) is outside grid bounds (rows={self.rows}, cols={self.cols})."
            )
        return (r, c)

    def validate_shape(self, array: np.ndarray, *, name: str = "array") -> None:
        """Raise GridBoundsError if array shape does not match (rows, cols)."""
        if array.shape != self.shape:
            raise GridBoundsError(
                f"{name} shape {array.shape} does not match expected GridSpec shape {self.shape}."
            )

    def cell_to_flat(self, r: int, c: int) -> int:
        """Convert in-bounds (r, c) to row-major flat index."""
        self.require_in_bounds(r, c)
        return r * self.cols + c

    def flat_to_cell(self, index: int) -> tuple[int, int]:
        """Convert row-major flat index to (r, c)."""
        if isinstance(index, bool) or not isinstance(index, int) or not (0 <= index < self.num_cells):
            raise GridBoundsError(
                f"Flat index {index!r} is outside valid range [0, {self.num_cells})."
            )
        return divmod(index, self.cols)

    def cell_center_m(self, r: int, c: int) -> tuple[float, float]:
        """Return local (x_m, y_m) centre coordinates in metres from origin (0, 0).

        x_m increases with column index; y_m increases with row index.
        """
        self.require_in_bounds(r, c)
        return ((c + 0.5) * self.cell_size_m, (r + 0.5) * self.cell_size_m)

    def step_to_minutes(self, step_index: int) -> int:
        """Convert non-negative simulation step index to elapsed minutes."""
        if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index < 0:
            raise GridBoundsError(f"step_index must be a non-negative int, got {step_index!r}")
        return step_index * self.step_minutes

    def neighbors(self, r: int, c: int, *, connectivity: Neighborhood = 4) -> Iterator[tuple[int, int]]:
        """Yield in-bounds neighbor coordinates in deterministic order."""
        self.require_in_bounds(r, c)
        if connectivity == 4:
            offsets = _OFFSETS_4
        elif connectivity == 8:
            offsets = _OFFSETS_8
        else:
            raise ValueError(f"connectivity must be 4 or 8, got {connectivity!r}")

        for dr, dc in offsets:
            nr = r + dr
            nc = c + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                yield (nr, nc)
