"""Integration tests for DRAGO validation audit, stress tests, and Adaption Labs export."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fireline.copilot.adaption_exporter import export_adaption_bundle
from fireline.data.preprocessing import load_and_preprocess_scenario
from fireline.data.synthetic_generator import generate_synthetic_scenario_files
from fireline.data.validation import audit_scenarios
from fireline.evaluation.stress_tests import run_stress_tests


class TestDragoExtensions(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.data_dir = Path(cls._tmp.name) / "synthetic"
        generate_synthetic_scenario_files(
            cls.data_dir,
            scenario_ids=("ridge_wind_shift", "canyon_updraft", "plateau_crown_run"),
            master_seed=555,
        )
        cls.scenarios = {
            sid: load_and_preprocess_scenario(cls.data_dir / sid)
            for sid in ("ridge_wind_shift", "canyon_updraft", "plateau_crown_run")
        }

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_data_validation_and_contamination_detection(self) -> None:
        clean = audit_scenarios(
            self.scenarios,
            train_ids=("ridge_wind_shift",),
            val_ids=("canyon_updraft",),
            test_ids=("plateau_crown_run",),
        )
        self.assertTrue(clean["all_physical_bounds_valid"])
        self.assertTrue(clean["zero_split_contamination"])
        self.assertEqual(clean["source_type_breakdown"]["synthetic"], 3)

        dirty = audit_scenarios(
            self.scenarios,
            train_ids=("ridge_wind_shift", "canyon_updraft"),
            val_ids=("canyon_updraft",),
            test_ids=("plateau_crown_run",),
        )
        self.assertFalse(dirty["zero_split_contamination"])
        self.assertIn("canyon_updraft", dirty["split_overlap_ids"])

    def test_stress_tests_zero_violations(self) -> None:
        stress = run_stress_tests(
            {"plateau_crown_run": self.scenarios["plateau_crown_run"]},
            risk_predictor=None,
            seed=123,
            max_steps=16,
        )
        self.assertEqual(
            set(stress["summary"].keys()),
            {"sudden_wind_shift_gust", "reduced_fleet_50pct", "noisy_weather_sensors"},
        )
        for info in stress["summary"].values():
            self.assertEqual(info["total_violations"], 0)

    def test_adaption_exporter_creates_valid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as out_tmp:
            summary = {"source_type": "synthetic"}
            runs = [
                {
                    "scenario_id": "s1",
                    "seed": 1,
                    "source_type": "synthetic",
                    "policy_name": "no_intervention",
                    "horizon_minutes": 120,
                    "burned_area_ha": 100.0,
                    "containment_time_min": 120,
                    "contained_flag": False,
                    "protected_assets_pct": 50.0,
                    "total_travel_distance_km": 0.0,
                    "payload_used": 0,
                    "constraint_violations": 0,
                },
                {
                    "scenario_id": "s1",
                    "seed": 1,
                    "source_type": "synthetic",
                    "policy_name": "greedy_nearest",
                    "horizon_minutes": 120,
                    "burned_area_ha": 30.0,
                    "containment_time_min": 100,
                    "contained_flag": True,
                    "protected_assets_pct": 90.0,
                    "total_travel_distance_km": 20.0,
                    "payload_used": 12,
                    "constraint_violations": 0,
                },
                {
                    "scenario_id": "s1",
                    "seed": 1,
                    "source_type": "synthetic",
                    "policy_name": "optimized_ml_hungarian",
                    "horizon_minutes": 120,
                    "burned_area_ha": 12.0,
                    "containment_time_min": 70,
                    "contained_flag": True,
                    "protected_assets_pct": 99.0,
                    "total_travel_distance_km": 11.0,
                    "payload_used": 8,
                    "constraint_violations": 0,
                },
            ]
            manifest = export_adaption_bundle(summary, runs, out_tmp)
            self.assertEqual(manifest["n_sitrep_examples"], 1)
            self.assertEqual(manifest["n_alert_seeds"], 1)
            sft_line = (Path(out_tmp) / "sitrep_sft.jsonl").read_text(encoding="utf-8").strip()
            obj = json.loads(sft_line)
            self.assertEqual(len(obj["messages"]), 3)
            self.assertIn("12.0 ha", obj["messages"][2]["content"])

    def test_verified_multilingual_alerts_audit(self) -> None:
        alerts_path = Path("data/adaption_exports/verified_multilingual_alerts.json")
        if not alerts_path.is_file():
            self.skipTest("Cleaned Adaption alerts file not present.")
        alerts = json.loads(alerts_path.read_text(encoding="utf-8"))
        self.assertEqual(len(alerts), 30)
        keys = {(a["scenario_id"], a["language_code"]) for a in alerts}
        self.assertEqual(len(keys), 30)
        self.assertEqual({a["language_code"] for a in alerts}, {"en", "ta", "ml", "te", "hi"})
        for a in alerts:
            self.assertTrue(a["numeric_audit_ok"], msg=f"Failed numeric audit: {a['scenario_id']} {a['language_code']}")
            self.assertEqual(a["unexpected_numbers"], [])
            self.assertTrue(a["human_review_required"])


if __name__ == "__main__":
    unittest.main()
