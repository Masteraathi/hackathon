"""Unified offline CLI controlling both Core THE FIRELINE and Bonus THE BLACKOUT."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _check_artifacts() -> dict[str, object]:
    checks = {
        "core_eval_summary": "runs/latest_eval/evaluation_summary.json",
        "core_daid_v2_model": "models/local_daid/model_card.json",
        "core_stress_tests": "runs/latest_eval/stress_tests.json",
        "adaption_verified_alerts": "data/adaption_exports/verified_multilingual_alerts.json",
        "blackout_raw_data": "data/raw/thermal_packets.csv",
        "blackout_eval_summary": "runs/evaluation/pipeline_summary.json",
        "blackout_blind_all": "runs/blind_submissions/PS1_BLIND_ALL_FORECASTS.csv",
        "blackout_submission_hashes": "runs/blind_submissions/submission_hashes.json",
        "blackout_leakage_audit": "runs/blind_submissions/causal_leakage_audit.json",
        "blackout_containment": "runs/containment/containment_benchmark.json",
        "blackout_final_pdf": "docs/blackout/DRAGO_FINAL_REPORT.pdf",
    }
    return {
        k: {
            "exists": (REPO_ROOT / rel).is_file(),
            "bytes": (REPO_ROOT / rel).stat().st_size if (REPO_ROOT / rel).is_file() else 0,
            "path": rel,
        }
        for k, rel in checks.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fireline-unified",
        description="Unified offline CLI for THE FIRELINE (Core + Bonus THE BLACKOUT)",
    )
    parser.add_argument(
        "command",
        choices=["status", "run-core", "run-blackout", "run-pdfs", "run-all"],
        default="status",
        nargs="?",
    )
    args = parser.parse_args(argv)

    if args.command == "status":
        print(json.dumps({"root": str(REPO_ROOT), "artifacts": _check_artifacts()}, indent=2))
        return 0

    if args.command in {"run-core", "run-all"}:
        rc = subprocess.call(
            [sys.executable, "-m", "fireline.cli.main", "--seeds", "101,202,303", "--max-steps", "36", "all"],
            cwd=str(REPO_ROOT),
        )
        if rc != 0:
            return rc

    if args.command in {"run-blackout", "run-all"}:
        rc = subprocess.call(
            [sys.executable, "-m", "fireline_blackout.cli", "--config", "configs/blackout_config.yaml", "run-all"],
            cwd=str(REPO_ROOT),
        )
        if rc != 0:
            return rc

    if args.command == "run-pdfs":
        return subprocess.call(
            [sys.executable, "-m", "fireline_blackout.cli", "--config", "configs/blackout_config.yaml", "build-pdfs"],
            cwd=str(REPO_ROOT),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
