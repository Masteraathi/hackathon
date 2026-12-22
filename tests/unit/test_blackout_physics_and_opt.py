"""Unit tests for wind filter, reliability detector, A*, Hungarian, and resource constraints."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fireline_blackout.core.grid import GridSpec
from fireline_blackout.inference.baselines import enforce_coherence
from fireline_blackout.optimization.astar import advance_along_path, astar_route
from fireline_blackout.optimization.hungarian import solve_gated_hungarian
from fireline_blackout.optimization.resources import load_resources
from fireline_blackout.physics.weather_filter import (
    circular_diff_deg,
    circular_geometric_median_deg,
    wind_from_deg_to_toward_rc,
)

ROOT = Path(__file__).resolve().parents[2]


class TestPhysicsAndOptimization(unittest.TestCase):
    def test_circular_median_resists_outliers(self) -> None:
        angles = np.array([10.0, 12.0, 358.0, 2.0, 5.0, 185.0])
        med, _spread = circular_geometric_median_deg(angles)
        self.assertLess(abs(circular_diff_deg(med, 5.0)), 6.0)

    def test_wind_convention_img_met_cardinal(self) -> None:
        # Wind FROM 0 deg (North) blows TOWARD +row (South) in img_met?
        # wt = 180 -> cos(180)=-1, sin(180)=0; wind FROM 180 -> wt=0 -> cos(0)=+1 (+row)!
        dr, dc = wind_from_deg_to_toward_rc(198.0, "img_met")
        self.assertGreater(dr, 0.85)  # matches CAL01 step 30 downward spread!
        dr2, dc2 = wind_from_deg_to_toward_rc(74.0, "img_met")
        self.assertLess(dc2, -0.85)   # matches CAL01 step 18 leftward spread!

    def test_coherence_enforced(self) -> None:
        b = np.array([[0.8, 0.9], [0.2, 0.5]])
        a = np.array([[0.4, 0.7], [0.8, 0.9]])
        n3 = np.array([[0.5, 0.5], [0.5, 0.5]])
        n6 = np.array([[0.3, 0.8], [0.1, 0.2]])
        burnable = np.array([[True, False], [True, True]])
        pb, pa, pn3, pn6 = enforce_coherence(b, a, n3, n6, burnable)
        self.assertEqual(pb[0, 1], 0.0)
        self.assertTrue((pb <= pa + 1e-9).all())
        self.assertTrue((pn3 <= pn6 + 1e-9).all())
        self.assertTrue((pn6 <= 1.0 - pa + 1e-9).all())

    def test_astar_avoids_blocked_fire(self) -> None:
        g = GridSpec(rows=10, cols=10)
        trav = np.ones((10, 10), dtype=bool)
        trav[5, 0:8] = False  # barrier wall with gap at cols 8..9
        cost = np.ones((10, 10), dtype=np.float64)
        res = astar_route((2, 2), (8, 2), trav, cost, grid=g)
        self.assertTrue(res.reachable)
        self.assertTrue(all(trav[r, c] for r, c in res.cells))
        sub, dist = advance_along_path(res.cells, 350.0, g.cell_size_m)
        self.assertLessEqual(dist, 350.0 + 1e-6)
        self.assertEqual(sub[0], (2, 2))

    def test_hungarian_respects_infeasible_mask(self) -> None:
        scores = np.array([[10.0, 2.0, 1.0], [9.0, 8.0, 1.0]])
        feas = np.array([[False, True, True], [True, True, False]])
        res = solve_gated_hungarian(scores, feas, maximize=True)
        for r, c in res.pairs:
            self.assertTrue(feas[r, c])
        self.assertEqual(res.pairs, ((0, 1), (1, 0)))
        self.assertAlmostEqual(res.total_value, 11.0)

    def test_exact_resources_csv_loaded_unchanged(self) -> None:
        df = pd.read_csv(ROOT / "data" / "raw" / "core_reference" / "resources.csv")
        specs = load_resources(df)
        self.assertEqual(len(specs), 6)
        u1 = next(s for s in specs if s.unit_id == "U1")
        self.assertEqual(u1.start_cell, "C0000")
        self.assertEqual(u1.speed_m_per_min, 90.0)
        self.assertEqual(u1.capacity_cells, 8)
        self.assertEqual(u1.cooldown_min, 30.0)
        u4 = next(s for s in specs if s.unit_id == "U4")
        self.assertEqual(u4.start_rc, (63, 63))
        self.assertEqual(u4.cooldown_steps, 3)


if __name__ == "__main__":
    unittest.main()
