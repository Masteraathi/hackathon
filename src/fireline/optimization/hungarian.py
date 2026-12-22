"""Gated Hungarian (linear sum) assignment wrapper using SciPy.

Supports:
- Square and rectangular cost/utility matrices.
- Explicit feasibility masking and +inf (minimize) / -inf (maximize) exclusions.
- Strict full-matching mode (raises InfeasibleAssignmentError if impossible)
  and optional maximum-cardinality partial matching mode.
- Exact recomputation and verification of reported total cost from original
  caller-supplied values.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from fireline.core.errors import InfeasibleAssignmentError, SchemaValidationError
from fireline.core.types import AssignmentResult


def solve_hungarian_assignment(
    cost_matrix: np.ndarray,
    *,
    feasibility_mask: np.ndarray | None = None,
    maximize: bool = False,
    allow_partial: bool = False,
    allow_negative: bool = True,
) -> AssignmentResult:
    """Solve linear sum assignment with strict validation and infeasibility gating.

    Parameters
    ----------
    cost_matrix:
        2D numeric array of shape ``(n_rows, n_cols)``. NaNs are rejected.
        ``+inf`` marks infeasible entries when ``maximize=False``; ``-inf``
        marks infeasible entries when ``maximize=True``.
    feasibility_mask:
        Optional boolean array of identical shape where ``False`` forbids pairing.
    maximize:
        When True, maximize total value; otherwise minimize total cost.
    allow_partial:
        When False, require ``min(n_rows, n_cols)`` feasible pairs or raise
        ``InfeasibleAssignmentError``. When True, return a maximum-cardinality
        optimal-cost feasible matching.
    allow_negative:
        When False, reject finite negative entries.
    """
    raw = np.asarray(cost_matrix, dtype=np.float64)
    if raw.ndim != 2:
        raise SchemaValidationError(f"cost_matrix must be 2D, got ndim={raw.ndim}.")
    if np.isnan(raw).any():
        raise SchemaValidationError("cost_matrix contains NaN values.")

    n_rows, n_cols = raw.shape
    if n_rows == 0 or n_cols == 0:
        return AssignmentResult(
            pairs=(),
            unassigned_rows=tuple(range(n_rows)),
            unassigned_cols=tuple(range(n_cols)),
            total_cost=0.0,
            optimal=True,
            maximize=maximize,
        )

    if feasibility_mask is None:
        feasible = np.isfinite(raw)
    else:
        mask = np.asarray(feasibility_mask, dtype=bool)
        if mask.shape != raw.shape:
            raise SchemaValidationError(
                f"feasibility_mask shape {mask.shape} does not match cost_matrix shape {raw.shape}."
            )
        feasible = mask & np.isfinite(raw)

    # Reject wrong-signed infinities explicitly so caller mistakes surface loudly.
    if maximize and np.isposinf(raw).any():
        raise SchemaValidationError("cost_matrix contains +inf entries in maximize mode.")
    if not maximize and np.isneginf(raw).any():
        raise SchemaValidationError("cost_matrix contains -inf entries in minimize mode.")

    if not allow_negative and (raw[feasible] < 0.0).any():
        raise SchemaValidationError("cost_matrix contains negative finite entries with allow_negative=False.")

    if not feasible.any():
        if allow_partial:
            return AssignmentResult(
                pairs=(),
                unassigned_rows=tuple(range(n_rows)),
                unassigned_cols=tuple(range(n_cols)),
                total_cost=0.0,
                optimal=True,
                maximize=maximize,
            )
        raise InfeasibleAssignmentError("No feasible entries exist in cost_matrix.")

    # Convert to minimization matrix with +inf for forbidden edges.
    work = np.full(raw.shape, np.inf, dtype=np.float64)
    work[feasible] = -raw[feasible] if maximize else raw[feasible]

    if allow_partial:
        finite_vals = work[feasible]
        min_val = float(finite_vals.min())
        shifted = finite_vals - min_val
        max_shifted = float(shifted.max())
        max_pairs = min(n_rows, n_cols)
        max_feasible_sum = max_shifted * float(max_pairs)
        penalty = max_feasible_sum + max(1.0, max_shifted)
        if not np.isfinite(penalty) or penalty <= max_feasible_sum:
            raise InfeasibleAssignmentError(
                "Matrix value scale prevents numerically safe partial Hungarian penalty construction."
            )
        solver_matrix = np.full(raw.shape, penalty, dtype=np.float64)
        solver_matrix[feasible] = shifted
    else:
        solver_matrix = work

    try:
        row_ind, col_ind = linear_sum_assignment(solver_matrix)
    except ValueError as exc:
        raise InfeasibleAssignmentError(
            f"No feasible full assignment of size {min(n_rows, n_cols)} exists."
        ) from exc

    # Sort deterministically by row index and filter infeasible sentinels if partial.
    chosen: list[tuple[int, int]] = []
    for r, c in sorted(zip(row_ind.tolist(), col_ind.tolist()), key=lambda pair: (pair[0], pair[1])):
        if feasible[r, c]:
            chosen.append((r, c))
        elif not allow_partial:
            raise InfeasibleAssignmentError(
                f"Assignment returned infeasible pair ({r}, {c}) in strict mode."
            )

    expected_k = min(n_rows, n_cols)
    if not allow_partial and len(chosen) != expected_k:
        raise InfeasibleAssignmentError(
            f"Expected {expected_k} feasible pairs, obtained {len(chosen)}."
        )

    assigned_rows = {r for r, _ in chosen}
    assigned_cols = {c for _, c in chosen}
    unassigned_rows = tuple(r for r in range(n_rows) if r not in assigned_rows)
    unassigned_cols = tuple(c for c in range(n_cols) if c not in assigned_cols)
    total_cost = float(sum(raw[r, c] for r, c in chosen))

    return AssignmentResult(
        pairs=tuple(chosen),
        unassigned_rows=unassigned_rows,
        unassigned_cols=unassigned_cols,
        total_cost=total_cost,
        optimal=True,
        maximize=maximize,
    )
