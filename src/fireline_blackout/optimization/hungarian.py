"""Gated SciPy Hungarian (linear sum assignment) supporting partial infeasible matching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class AssignmentResult:
    pairs: tuple[tuple[int, int], ...]
    unassigned_rows: tuple[int, ...]
    unassigned_cols: tuple[int, ...]
    total_value: float


def solve_gated_hungarian(
    score_matrix: np.ndarray,
    feasibility_mask: np.ndarray,
    *,
    maximize: bool = True,
) -> AssignmentResult:
    """Optimal maximum-cardinality partial matching respecting hard feasibility mask."""
    raw = np.asarray(score_matrix, dtype=np.float64)
    if raw.ndim != 2 or np.isnan(raw).any():
        raise ValueError("score_matrix must be 2D without NaN values.")
    n_rows, n_cols = raw.shape
    if n_rows == 0 or n_cols == 0:
        return AssignmentResult((), tuple(range(n_rows)), tuple(range(n_cols)), 0.0)

    feas = np.asarray(feasibility_mask, dtype=bool) & np.isfinite(raw)
    if not feas.any():
        return AssignmentResult((), tuple(range(n_rows)), tuple(range(n_cols)), 0.0)

    work = -raw if maximize else raw
    vals = work[feas]
    vmin = float(vals.min())
    shifted = vals - vmin
    max_s = float(shifted.max())
    penalty = max_s * min(n_rows, n_cols) + max(1.0, max_s)
    mat = np.full(raw.shape, penalty, dtype=np.float64)
    mat[feas] = shifted

    r_ind, c_ind = linear_sum_assignment(mat)
    pairs = tuple(
        sorted((int(r), int(c)) for r, c in zip(r_ind, c_ind) if feas[r, c])
    )
    used_r = {r for r, _ in pairs}
    used_c = {c for _, c in pairs}
    total = float(sum(raw[r, c] for r, c in pairs))
    return AssignmentResult(
        pairs=pairs,
        unassigned_rows=tuple(r for r in range(n_rows) if r not in used_r),
        unassigned_cols=tuple(c for c in range(n_cols) if c not in used_c),
        total_value=total,
    )
