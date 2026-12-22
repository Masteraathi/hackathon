"""Unit tests for RollingHorizonMPCPlanner and offline 3D pydeck terrain view."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from fireline.dashboard.plots_3d import build_3d_terrain_deck
from fireline.data.preprocessing import load_and_preprocess_scenario
from fireline.optimization.rolling_horizon import RollingHorizonMPCPlanner
from fireline.simulation.runner import run_simulation


class TestMPCAnd3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        scen_dir = Path("data/synthetic/canyon_updraft")
        cls.scenario = load_and_preprocess_scenario(scen_dir)

    def test_rolling_horizon_mpc_deterministic_zero_violations(self) -> None:
        p = RollingHorizonMPCPlanner(horizon_steps=2)
        r1 = run_simulation(self.scenario, p, seed=101, max_steps=16)
        r2 = run_simulation(self.scenario, p, seed=101, max_steps=16)
        self.assertEqual(r1.replay_hash, r2.replay_hash)
        self.assertEqual(r1.metrics["constraint_violations"], 0)
        self.assertGreater(r1.metrics["suppression_actions"], 0)

    def test_3d_deck_strictly_offline_no_external_urls(self) -> None:
        r = run_simulation(self.scenario, RollingHorizonMPCPlanner(horizon_steps=2), seed=101, max_steps=3)
        snap = r.snapshots[-1]
        deck = build_3d_terrain_deck(snap.fire_state, self.scenario, risk_map=snap.risk_map)
        spec = json.loads(deck.to_json())
        self.assertIsNone(spec.get("mapProvider"))
        self.assertIsNone(spec.get("mapStyle"))
        self.assertNotIn("mapbox", json.dumps(spec).lower())
        self.assertNotIn("https://", json.dumps(spec).lower())
        self.assertEqual(len(spec["layers"]), 2)


if __name__ == "__main__":
    unittest.main()
