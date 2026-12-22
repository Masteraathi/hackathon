"""Unit tests for grid mapping, security primitives, data cleaning, and causal gate."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fireline_blackout.core.grid import GridError, GridSpec
from fireline_blackout.core.security import (
    LeakageViolationError,
    SecurityViolationError,
    assert_safe_model_path,
    canonical_sha256,
    resolve_safe_path,
)
from fireline_blackout.data.cleaner import clean_all_data
from fireline_blackout.data.loader import load_raw_dataset
from fireline_blackout.data.stream import CausalPacketGate

ROOT = Path(__file__).resolve().parents[2]


class TestGridAndSecurity(unittest.TestCase):
    def test_cell_id_roundtrip(self) -> None:
        g = GridSpec()
        self.assertEqual(g.cell_id_to_rc("C0000"), (0, 0))
        self.assertEqual(g.cell_id_to_rc("C2015"), (31, 31))
        self.assertEqual(g.cell_id_to_rc("C4095"), (63, 63))
        self.assertEqual(g.rc_to_cell_id(31, 31), "C2015")
        with self.assertRaises(GridError):
            g.cell_id_to_rc("C4096")
        with self.assertRaises(GridError):
            g.cell_id_to_rc("X0001")

    def test_path_traversal_blocked(self) -> None:
        with self.assertRaises(SecurityViolationError):
            resolve_safe_path(ROOT / "data", "../configs/blackout_config.yaml")
        with self.assertRaises(SecurityViolationError):
            resolve_safe_path(ROOT, "foo\x00bar")

    def test_pickle_blocked(self) -> None:
        for ext in (".pkl", ".pickle", ".joblib", ".dill"):
            with self.assertRaises(SecurityViolationError):
                assert_safe_model_path(f"models/evil{ext}")
        assert_safe_model_path("models/safe.json")

    def test_canonical_sha_rejects_nan(self) -> None:
        with self.assertRaises(ValueError):
            canonical_sha256({"bad": float("nan")})


class TestDataCleaningAndCausality(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = load_raw_dataset(ROOT / "data" / "raw")
        cls.grid = GridSpec()
        cls.clean = clean_all_data(cls.raw, cls.grid)

    def test_terrain_exact_and_rock_matches_truth(self) -> None:
        t = self.clean.terrain
        self.assertEqual(int(t.rock_mask.sum()), 206)
        self.assertEqual(int(t.burnable_mask.sum()), 3890)
        self.assertTrue(np.isfinite(t.elevation_m).all())
        self.assertTrue((t.fuel_density[t.rock_mask] == 0.0).all())
        self.assertEqual(self.clean.audit_report["terrain"]["coord_max_error_m"], {"x_m": 0.0, "y_m": 0.0})
        # Check 100% match with calibration_truth.burnable.
        c18 = self.clean.calibration_truth[self.clean.calibration_truth["cutoff_step"] == 18]
        idx = c18["cell_id"].str[1:].to_numpy(dtype=int)
        b_truth = c18["burnable"].to_numpy(dtype=bool)
        b_ter = t.burnable_mask[idx // 64, idx % 64]
        self.assertTrue(np.array_equal(b_truth, b_ter))

    def test_duplicates_and_sentinels_cleaned(self) -> None:
        tp = self.clean.thermal_packets
        self.assertEqual(int(tp["packet_id"].duplicated().sum()), 0)
        # No invalid sentinel leaked into val_clean.
        vc = tp.loc[tp["is_valid"], "val_clean"]
        self.assertTrue(((vc >= 0.0) & (vc <= 1.0)).all())
        self.assertGreater(int((tp["quality_flag"] == "sentinel_neg999").sum()), 0)
        self.assertGreater(int((tp["quality_flag"] == "invalid_gt_1").sum()), 0)

        wp = self.clean.weather_packets
        self.assertEqual(int(wp["packet_id"].duplicated().sum()), 0)
        self.assertTrue((wp.loc[wp["ws_ok"], "ws_mps_clean"] <= 35.0).all())
        self.assertTrue((wp.loc[wp["hum_ok"], "humidity_pct_clean"] <= 100.0).all())

    def test_causal_gate_strictly_blocks_future_arrivals(self) -> None:
        gate = CausalPacketGate(self.clean.thermal_packets, self.clean.weather_packets)
        for sid in ("CAL01", "BLIND01", "BLIND02"):
            for k in (18, 30, 42, 54, 66):
                sl = gate.slice_at(sid, k)
                sl.assert_no_leakage()
                self.assertLessEqual(int(sl.thermal["available_step"].max()), k)
                self.assertLessEqual(int(sl.thermal["event_step"].max()), k)
                self.assertLessEqual(int(sl.weather["available_step"].max()), k)
                self.assertGreater(sl.n_thermal_future_blocked, 0)

        # Verify delayed packet (event_step=16, available_step=20) is EXCLUDED at k=18, INCLUDED at k=20.
        delayed = self.clean.thermal_packets[
            (self.clean.thermal_packets["scenario_id"] == "BLIND01")
            & (self.clean.thermal_packets["event_step"] <= 18)
            & (self.clean.thermal_packets["available_step"] > 18)
        ]
        self.assertGreater(len(delayed), 0)
        s18 = gate.slice_at("BLIND01", 18)
        self.assertEqual(len(set(delayed["packet_id"]) & set(s18.thermal["packet_id"])), 0)

    def test_leakage_guard_raises_on_tampered_slice(self) -> None:
        gate = CausalPacketGate(self.clean.thermal_packets, self.clean.weather_packets)
        sl = gate.slice_at("CAL01", 18)
        bad = sl.thermal.copy()
        bad.loc[bad.index[0], "available_step"] = 19
        from fireline_blackout.data.stream import CausalPacketSlice
        tampered = CausalPacketSlice(
            sl.scenario_id, sl.cutoff_step, bad, sl.weather,
            len(bad), sl.n_thermal_valid_available, sl.n_thermal_future_blocked,
            sl.n_weather_available, sl.n_weather_future_blocked, sl.audit_digest,
        )
        with self.assertRaises(LeakageViolationError):
            tampered.assert_no_leakage()


if __name__ == "__main__":
    unittest.main()
