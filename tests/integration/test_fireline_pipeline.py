"""Integration tests for THE FIRELINE end-to-end offline pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from fireline.core.errors import ModelLoadError
from fireline.core.grid import GridSpec
from fireline.core.types import ModelSpec
from fireline.data.preprocessing import load_and_preprocess_scenario
from fireline.data.schemas import CellState, WeatherStep
from fireline.data.synthetic_generator import generate_synthetic_scenario_files
from fireline.models.lgbm_adapter import LightGBMNativeAdapter
from fireline.models.xgb_adapter import XGBoostNativeAdapter
from fireline.optimization.constrained import ConstrainedHungarianPlanner
from fireline.optimization.greedy_baseline import GreedyNearestPlanner
from fireline.simulation.ca_kernel import PhysicsCAKernel
from fireline.simulation.runner import run_simulation
from fireline.simulation.state import make_initial_state


class TestFirelinePipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.data_dir = Path(cls._tmp.name) / "synthetic"
        generate_synthetic_scenario_files(
            cls.data_dir,
            scenario_ids=("ridge_wind_shift", "canyon_updraft"),
            master_seed=777,
        )
        cls.scenario = load_and_preprocess_scenario(cls.data_dir / "ridge_wind_shift")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_preprocessing_cleans_injected_defects(self) -> None:
        dq = self.scenario.quality_report
        self.assertEqual(dq.source_type, "synthetic")
        self.assertGreater(dq.weather_duplicates_removed, 0)
        self.assertGreater(dq.weather_missing_imputed, 0)
        self.assertGreater(dq.weather_outliers_clipped, 0)
        self.assertGreater(sum(dq.weather_unit_conversions.values()), 0)
        self.assertGreater(sum(dq.grid_missing_imputed.values()), 0)
        self.assertGreater(sum(dq.grid_outliers_clipped.values()), 0)
        self.assertTrue(np.isfinite(self.scenario.elevation_m).all())
        self.assertTrue(np.isfinite(self.scenario.moisture).all())
        self.assertEqual(self.scenario.elevation_m.shape, (64, 64))

    def test_ca_physics_directional_monotonicity(self) -> None:
        grid = GridSpec()
        kernel = PhysicsCAKernel(grid_spec=grid)

        # Flat landscape with uniform fuel & moisture; single burning cell at center (32, 32).
        base_fire = np.full(grid.shape, CellState.UNBURNED, dtype=np.uint8)
        base_fire[32, 32] = CellState.BURNING
        state = make_initial_state(self.scenario, grid_spec=grid)
        state = type(state)(
            step_index=0,
            elapsed_minutes=0,
            fire_state=base_fire,
            burn_steps_remaining=np.where(base_fire == CellState.BURNING, 5, 0).astype(np.int16),
            intensity=np.where(base_fire == CellState.BURNING, 0.85, 0.0).astype(np.float32),
            moisture=np.full(grid.shape, 0.20, dtype=np.float32),
            retardant=np.zeros(grid.shape, dtype=np.float32),
        )
        # Uniform flat terrain copy.
        flat_scen = type(self.scenario)(
            **{
                **self.scenario.__dict__,
                "elevation_m": np.full(grid.shape, 1000.0, dtype=np.float64),
                "fuel_load": np.full(grid.shape, 0.8, dtype=np.float64),
            }
        )
        # Wind FROM West (270 deg) blows TOWARD East (+col).
        w_east = WeatherStep(0, wind_speed_mps=10.0, wind_from_deg=270.0, temperature_c=32.0, humidity_pct=25.0, rainfall_mm=0.0)
        p_map = kernel.compute_ignition_probability_map(state, flat_scen, w_east)
        # Downwind neighbor (32, 33) must ignite with strictly higher prob than upwind (32, 31).
        self.assertGreater(p_map[32, 33], p_map[32, 31])

        # Retardant must strictly reduce ignition probability.
        ret_state = type(state)(
            step_index=0,
            elapsed_minutes=0,
            fire_state=base_fire,
            burn_steps_remaining=state.burn_steps_remaining,
            intensity=state.intensity,
            moisture=state.moisture,
            retardant=np.full(grid.shape, 0.8, dtype=np.float32),
        )
        p_ret = kernel.compute_ignition_probability_map(ret_state, flat_scen, w_east)
        self.assertLess(p_ret[32, 33], p_map[32, 33])

        # Upslope neighbor must ignite faster than downslope neighbor under calm wind.
        rr, cc = np.mgrid[0 : grid.rows, 0 : grid.cols].astype(np.float64)
        slope_scen = type(flat_scen)(**{**flat_scen.__dict__, "elevation_m": cc * 35.0})
        w_calm = WeatherStep(0, wind_speed_mps=0.0, wind_from_deg=0.0, temperature_c=30.0, humidity_pct=30.0, rainfall_mm=0.0)
        p_slope = kernel.compute_ignition_probability_map(state, slope_scen, w_calm)
        self.assertGreater(p_slope[32, 33], p_slope[32, 31])

    def test_determinism_and_zero_violations(self) -> None:
        r1 = run_simulation(self.scenario, GreedyNearestPlanner(), seed=101, max_steps=20)
        r2 = run_simulation(self.scenario, GreedyNearestPlanner(), seed=101, max_steps=20)
        self.assertEqual(r1.replay_hash, r2.replay_hash)
        self.assertEqual(r1.metrics["constraint_violations"], 0)

        r3 = run_simulation(self.scenario, ConstrainedHungarianPlanner(use_ml=False), seed=101, max_steps=20)
        r4 = run_simulation(self.scenario, ConstrainedHungarianPlanner(use_ml=False), seed=101, max_steps=20)
        self.assertEqual(r3.replay_hash, r4.replay_hash)
        self.assertEqual(r3.metrics["constraint_violations"], 0)

    def test_external_ml_adapters_reject_pickle_extensions(self) -> None:
        spec_lgb = ModelSpec(
            model_id="bad_lgb",
            framework="lightgbm",
            artifact_path=Path("models/bad.pkl"),
            sha256="0" * 64,
            feature_names=("a",),
            output_schema={},
        )
        with self.assertRaises(ModelLoadError):
            LightGBMNativeAdapter(spec_lgb)

        spec_xgb = ModelSpec(
            model_id="bad_xgb",
            framework="xgboost",
            artifact_path=Path("models/bad.joblib"),
            sha256="0" * 64,
            feature_names=("a",),
            output_schema={},
        )
        with self.assertRaises(ModelLoadError):
            XGBoostNativeAdapter(spec_xgb)


if __name__ == "__main__":
    unittest.main()
