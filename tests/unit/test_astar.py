"""Unit tests for deterministic A* pathfinding and MatrixCostMap."""

from __future__ import annotations

import math
import unittest

import numpy as np

from fireline.core.errors import GridBoundsError, SchemaValidationError
from fireline.core.grid import GridSpec
from fireline.routing.astar import astar_search
from fireline.routing.cost_map import MatrixCostMap


class TestAStar(unittest.TestCase):
    def test_unit_grid_4_and_8_neighbors(self) -> None:
        grid = GridSpec(rows=5, cols=5)
        cost_map = MatrixCostMap(grid, np.ones((5, 5), dtype=np.float64))

        p4 = astar_search(grid, cost_map, (0, 0), (4, 4), connectivity=4, min_step_cost=1.0)
        self.assertTrue(p4.reachable)
        self.assertEqual(len(p4.cells), 9)
        self.assertAlmostEqual(p4.total_cost, 8.0)
        self.assertEqual(p4.cells[0], (0, 0))
        self.assertEqual(p4.cells[-1], (4, 4))

        p8 = astar_search(grid, cost_map, (0, 0), (4, 4), connectivity=8, min_step_cost=1.0)
        self.assertTrue(p8.reachable)
        self.assertEqual(p8.cells, ((0, 0), (1, 1), (2, 2), (3, 3), (4, 4)))
        self.assertAlmostEqual(p8.total_cost, 4.0 * math.sqrt(2.0))

    def test_obstacles_and_unreachable(self) -> None:
        grid = GridSpec(rows=5, cols=5)
        mask = np.ones((5, 5), dtype=bool)
        mask[2, :] = False  # Complete wall separating top and bottom.
        cost_map = MatrixCostMap(grid, np.ones((5, 5)), traversable_mask=mask)

        blocked = astar_search(grid, cost_map, (0, 0), (4, 4), connectivity=4)
        self.assertFalse(blocked.reachable)
        self.assertEqual(blocked.cells, ())
        self.assertTrue(math.isinf(blocked.total_cost))

        # Open a single gap.
        mask[2, 3] = True
        cost_map_open = MatrixCostMap(grid, np.ones((5, 5)), traversable_mask=mask)
        opened = astar_search(grid, cost_map_open, (0, 0), (4, 4), connectivity=4)
        self.assertTrue(opened.reachable)
        self.assertIn((2, 3), opened.cells)

    def test_trivial_and_blocked_endpoints(self) -> None:
        grid = GridSpec(rows=4, cols=4)
        mask = np.ones((4, 4), dtype=bool)
        mask[3, 3] = False
        cost_map = MatrixCostMap(grid, np.ones((4, 4)), traversable_mask=mask)

        same = astar_search(grid, cost_map, (1, 1), (1, 1))
        self.assertTrue(same.reachable)
        self.assertEqual(same.cells, ((1, 1),))
        self.assertEqual(same.total_cost, 0.0)

        bad_goal = astar_search(grid, cost_map, (0, 0), (3, 3))
        self.assertFalse(bad_goal.reachable)

        with self.assertRaises(GridBoundsError):
            astar_search(grid, cost_map, (0, 0), (4, 0))

    def test_differential_against_dijkstra_on_random_grids(self) -> None:
        rng = np.random.default_rng(2026)
        grid = GridSpec(rows=16, cols=16)

        for connectivity in (4, 8):
            for _ in range(15):
                costs = rng.uniform(1.0, 10.0, size=grid.shape)
                mask = rng.random(grid.shape) > 0.25
                mask[0, 0] = True
                mask[15, 15] = True
                cost_map = MatrixCostMap(grid, costs, traversable_mask=mask)

                # Zero heuristic yields exact Dijkstra baseline.
                dijkstra_path = astar_search(
                    grid, cost_map, (0, 0), (15, 15),
                    connectivity=connectivity,
                    heuristic="zero",
                    min_step_cost=0.0,
                )
                a_star_path = astar_search(
                    grid, cost_map, (0, 0), (15, 15),
                    connectivity=connectivity,
                    heuristic="auto",
                    min_step_cost=1.0,
                )

                self.assertEqual(a_star_path.reachable, dijkstra_path.reachable)
                if dijkstra_path.reachable:
                    self.assertAlmostEqual(a_star_path.total_cost, dijkstra_path.total_cost, places=9)
                    # A* with admissible heuristic expands no more nodes than Dijkstra (within tie-break).
                    self.assertLessEqual(a_star_path.expanded_nodes, dijkstra_path.expanded_nodes)

    def test_deterministic_repeated_runs(self) -> None:
        grid = GridSpec(rows=64, cols=64)
        cost_map = MatrixCostMap(grid, np.ones((64, 64), dtype=np.float64))
        p1 = astar_search(grid, cost_map, (2, 3), (60, 58), connectivity=8)
        p2 = astar_search(grid, cost_map, (2, 3), (60, 58), connectivity=8)
        self.assertEqual(p1, p2)

    def test_invalid_cost_map_inputs(self) -> None:
        grid = GridSpec(rows=4, cols=4)
        with self.assertRaises(SchemaValidationError):
            MatrixCostMap(grid, np.full((4, 4), -1.0))
        arr = np.ones((4, 4))
        arr[0, 1] = np.nan
        with self.assertRaises(SchemaValidationError):
            MatrixCostMap(grid, arr)


if __name__ == "__main__":
    unittest.main()
