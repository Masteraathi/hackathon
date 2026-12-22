"""Unit tests for gated Hungarian assignment wrapper."""

from __future__ import annotations

import itertools
import math
import unittest

import numpy as np

from fireline.core.errors import InfeasibleAssignmentError, SchemaValidationError
from fireline.optimization.hungarian import solve_hungarian_assignment


def _brute_force_best(
    mat: np.ndarray,
    mask: np.ndarray,
    *,
    maximize: bool,
) -> tuple[int, float]:
    """Exact oracle returning (max_cardinality, best_total_cost) for small matrices."""
    n_rows, n_cols = mat.shape
    best_card = -1
    best_val = -math.inf if maximize else math.inf

    if n_rows <= n_cols:
        for cols in itertools.permutations(range(n_cols), n_rows):
            pairs = [(r, c) for r, c in enumerate(cols) if mask[r, c] and np.isfinite(mat[r, c])]
            card = len(pairs)
            val = float(sum(mat[r, c] for r, c in pairs))
            if card > best_card or (
                card == best_card and ((maximize and val > best_val) or (not maximize and val < best_val))
            ):
                best_card = card
                best_val = val
    else:
        for rows in itertools.permutations(range(n_rows), n_cols):
            pairs = [(r, c) for c, r in enumerate(rows) if mask[r, c] and np.isfinite(mat[r, c])]
            card = len(pairs)
            val = float(sum(mat[r, c] for r, c in pairs))
            if card > best_card or (
                card == best_card and ((maximize and val > best_val) or (not maximize and val < best_val))
            ):
                best_card = card
                best_val = val

    return best_card, best_val


class TestHungarian(unittest.TestCase):
    def test_exact_match_against_brute_force(self) -> None:
        rng = np.random.default_rng(99)
        for shape in ((3, 3), (3, 5), (5, 3), (4, 4)):
            for maximize in (False, True):
                mat = rng.uniform(-5.0, 20.0, size=shape)
                mask = rng.random(shape) > 0.35
                expected_card, expected_val = _brute_force_best(mat, mask, maximize=maximize)

                res = solve_hungarian_assignment(
                    mat,
                    feasibility_mask=mask,
                    maximize=maximize,
                    allow_partial=True,
                )
                self.assertEqual(len(res.pairs), expected_card)
                self.assertAlmostEqual(res.total_cost, expected_val, places=9)
                self.assertEqual(len(res.pairs) + len(res.unassigned_rows), shape[0])
                self.assertEqual(len(res.pairs) + len(res.unassigned_cols), shape[1])
                for r, c in res.pairs:
                    self.assertTrue(mask[r, c])

    def test_strict_infeasible_raises(self) -> None:
        mat = np.array(
            [
                [1.0, math.inf, math.inf],
                [2.0, math.inf, math.inf],
                [3.0, 4.0, 5.0],
            ]
        )
        with self.assertRaises(InfeasibleAssignmentError):
            solve_hungarian_assignment(mat, allow_partial=False)

        partial = solve_hungarian_assignment(mat, allow_partial=True)
        self.assertEqual(len(partial.pairs), 2)
        self.assertAlmostEqual(partial.total_cost, 5.0)  # (0,0)=1 + (2,1)=4 or (2,2)=5 -> best is 1+4=5

    def test_empty_matrix(self) -> None:
        res = solve_hungarian_assignment(np.empty((0, 4)))
        self.assertEqual(res.pairs, ())
        self.assertEqual(res.unassigned_rows, ())
        self.assertEqual(res.unassigned_cols, (0, 1, 2, 3))
        self.assertEqual(res.total_cost, 0.0)

    def test_validation_errors(self) -> None:
        with self.assertRaises(SchemaValidationError):
            solve_hungarian_assignment(np.array([1.0, 2.0]))  # 1D
        with self.assertRaises(SchemaValidationError):
            solve_hungarian_assignment(np.array([[1.0, np.nan], [2.0, 3.0]]))
        with self.assertRaises(SchemaValidationError):
            solve_hungarian_assignment(np.array([[1.0, -2.0], [2.0, 3.0]]), allow_negative=False)
        with self.assertRaises(SchemaValidationError):
            solve_hungarian_assignment(np.array([[1.0, math.inf]]), maximize=True)
        with self.assertRaises(SchemaValidationError):
            solve_hungarian_assignment(np.array([[1.0, -math.inf]]), maximize=False)


if __name__ == "__main__":
    unittest.main()
