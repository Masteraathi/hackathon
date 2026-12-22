"""Integration tests verifying blind outputs, integrity hashes, containment constraints, and Streamlit UI."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fireline_blackout.core.security import verify_sha256

ROOT = Path(__file__).resolve().parents[2]


class TestArtifactsAndDashboard(unittest.TestCase):
    def test_blind_submission_integrity_and_coherence(self) -> None:
        blind_dir = ROOT / "runs" / "blind_submissions"
        hashes = json.loads((blind_dir / "submission_hashes.json").read_text(encoding="utf-8"))
        for fname in ("BLIND01_forecasts.csv", "BLIND02_forecasts.csv", "PS1_BLIND_ALL_FORECASTS.csv"):
            verify_sha256(blind_dir / fname, hashes[fname])

        df = pd.read_csv(blind_dir / "PS1_BLIND_ALL_FORECASTS.csv")
        self.assertEqual(len(df), 2 * 5 * 4096)
        self.assertFalse(df[["p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"]].isna().any().any())
        # Strict probability invariants.
        self.assertTrue(((df["p_burning_now"] >= 0) & (df["p_burning_now"] <= 1)).all())
        self.assertTrue((df["p_burning_now"] <= df["p_affected_now"] + 1e-6).all())
        self.assertTrue((df["p_new_affected_3"] <= df["p_new_affected_6"] + 1e-6).all())
        self.assertTrue((df["p_new_affected_6"] <= 1.0 - df["p_affected_now"] + 1e-6).all())
        # Non-burnable rock cells must have strictly zero probability.
        rock = df[df["burnable"] == 0]
        self.assertEqual(float(rock[["p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"]].abs().max().max()), 0.0)

    def test_causal_audit_and_zero_hard_violations(self) -> None:
        audit = json.loads((ROOT / "runs" / "blind_submissions" / "causal_leakage_audit.json").read_text(encoding="utf-8"))
        self.assertTrue(audit["all_checks_passed"])
        cont = json.loads((ROOT / "runs" / "containment" / "containment_benchmark.json").read_text(encoding="utf-8"))
        for pol, stats in cont["summary_by_policy"].items():
            self.assertEqual(stats["total_hard_violations"], 0, f"Hard violation in {pol}")

    def test_streamlit_dashboard_smoke(self) -> None:
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Dashboard exceptions: {at.exception}")


if __name__ == "__main__":
    unittest.main()
