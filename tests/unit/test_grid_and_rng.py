"""Unit tests for GridSpec (64x64, 100m, 10min) and RNGManager."""

from __future__ import annotations

import unittest

import numpy as np

from fireline.core.errors import GridBoundsError
from fireline.core.grid import GridSpec
from fireline.core.rng import RNGManager


class TestGridSpec(unittest.TestCase):
    def test_platform_defaults(self) -> None:
        grid = GridSpec()
        self.assertEqual(grid.rows, 64)
        self.assertEqual(grid.cols, 64)
        self.assertEqual(grid.cell_size_m, 100.0)
        self.assertEqual(grid.step_minutes, 10)
        self.assertEqual(grid.shape, (64, 64))
        self.assertEqual(grid.num_cells, 4096)
        self.assertEqual(grid.width_m, 6400.0)
        self.assertEqual(grid.height_m, 6400.0)
        self.assertEqual(grid.cell_area_m2, 10000.0)

    def test_invalid_dimensions_rejected(self) -> None:
        with self.assertRaises(GridBoundsError):
            GridSpec(rows=0)
        with self.assertRaises(GridBoundsError):
            GridSpec(cols=-1)
        with self.assertRaises(GridBoundsError):
            GridSpec(cell_size_m=0.0)
        with self.assertRaises(GridBoundsError):
            GridSpec(cell_size_m=float("nan"))
        with self.assertRaises(GridBoundsError):
            GridSpec(step_minutes=0)
        with self.assertRaises(GridBoundsError):
            GridSpec(rows=True)  # type: ignore[arg-type]

    def test_index_and_coordinate_roundtrip(self) -> None:
        grid = GridSpec()
        for r, c in ((0, 0), (0, 63), (31, 42), (63, 63)):
            idx = grid.cell_to_flat(r, c)
            self.assertEqual(grid.flat_to_cell(idx), (r, c))

        self.assertEqual(grid.cell_center_m(0, 0), (50.0, 50.0))
        self.assertEqual(grid.cell_center_m(1, 2), (250.0, 150.0))
        self.assertEqual(grid.step_to_minutes(0), 0)
        self.assertEqual(grid.step_to_minutes(6), 60)

        with self.assertRaises(GridBoundsError):
            grid.cell_to_flat(64, 0)
        with self.assertRaises(GridBoundsError):
            grid.flat_to_cell(4096)
        with self.assertRaises(GridBoundsError):
            grid.step_to_minutes(-1)

    def test_neighbors_deterministic_and_bounded(self) -> None:
        grid = GridSpec(rows=4, cols=4)
        self.assertEqual(list(grid.neighbors(0, 0, connectivity=4)), [(0, 1), (1, 0)])
        self.assertEqual(list(grid.neighbors(0, 0, connectivity=8)), [(0, 1), (1, 1), (1, 0)])
        self.assertEqual(len(list(grid.neighbors(2, 2, connectivity=4))), 4)
        self.assertEqual(len(list(grid.neighbors(2, 2, connectivity=8))), 8)
        with self.assertRaises(ValueError):
            list(grid.neighbors(1, 1, connectivity=6))  # type: ignore[arg-type]

    def test_validate_shape(self) -> None:
        grid = GridSpec()
        grid.validate_shape(np.zeros((64, 64)))
        with self.assertRaises(GridBoundsError):
            grid.validate_shape(np.zeros((64, 63)), name="bad")


class TestRNGManager(unittest.TestCase):
    def test_reproducible_and_order_independent(self) -> None:
        m1 = RNGManager(master_seed=12345)
        a1 = m1.get("alpha").random(5)
        b1 = m1.get("beta").random(5)

        # Retrieve in reverse order and add an extra stream first.
        m2 = RNGManager(master_seed=12345)
        _ = m2.get("gamma").random(10)
        b2 = m2.get("beta").random(5)
        a2 = m2.get("alpha").random(5)

        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(b1, b2)
        self.assertFalse(np.array_equal(a1, b1))

    def test_different_seed_changes_stream(self) -> None:
        x = RNGManager(master_seed=1).spawn("sim").random(5)
        y = RNGManager(master_seed=2).spawn("sim").random(5)
        self.assertFalse(np.array_equal(x, y))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RNGManager(master_seed=-1)
        with self.assertRaises(ValueError):
            RNGManager(master_seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            RNGManager(master_seed=0).spawn("   ")


if __name__ == "__main__":
    unittest.main()
