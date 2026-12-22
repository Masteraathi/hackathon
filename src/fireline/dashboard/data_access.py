"""Pure read-only data loaders for the offline Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.data.preprocessing import load_and_preprocess_scenario
from fireline.data.schemas import ScenarioBundle

REPO_ROOT = Path(__file__).resolve().parents[3]
SYNTH_DIR = REPO_ROOT / "data" / "synthetic"
REAL_DIR = REPO_ROOT / "data" / "real_nilgiris"
MODEL_DIR = REPO_ROOT / "models" / "local_daid"
RUN_DIR = REPO_ROOT / "runs" / "latest_eval"
ADAPTION_DIR = REPO_ROOT / "runs" / "adaption_export"
ADAPTION_DATA_DIR = REPO_ROOT / "data" / "adaption_exports"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_eval_summary(run_dir: Path = RUN_DIR) -> dict[str, Any] | None:
    return _load_json(run_dir / "evaluation_summary.json")


def load_eval_runs_df(run_dir: Path = RUN_DIR) -> pd.DataFrame | None:
    p = run_dir / "evaluation_runs.csv"
    if not p.is_file():
        return None
    return pd.read_csv(p)


def load_manifest(run_dir: Path = RUN_DIR) -> dict[str, Any] | None:
    return _load_json(run_dir / "manifest.json")


def load_stress_tests(run_dir: Path = RUN_DIR) -> dict[str, Any] | None:
    return _load_json(run_dir / "stress_tests.json")


def load_data_validation(run_dir: Path = RUN_DIR) -> dict[str, Any] | None:
    return _load_json(run_dir / "data_validation_report.json")


def load_adaption_manifest(adapt_dir: Path = ADAPTION_DIR) -> dict[str, Any] | None:
    return _load_json(adapt_dir / "adaption_export_manifest.json")


def load_verified_multilingual_alerts(data_dir: Path = ADAPTION_DATA_DIR) -> list[dict[str, Any]] | None:
    p = data_dir / "verified_multilingual_alerts.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def load_autoscientist_audit(data_dir: Path = ADAPTION_DATA_DIR) -> dict[str, Any] | None:
    return _load_json(data_dir / "adaption_autoscientist_audit.json")


def load_model_card(model_dir: Path = MODEL_DIR) -> dict[str, Any] | None:
    return _load_json(model_dir / "model_card.json")


def load_scenario_bundle(scenario_id: str) -> ScenarioBundle:
    real_path = REAL_DIR / scenario_id
    if (real_path / "metadata.json").is_file():
        return load_and_preprocess_scenario(real_path)
    return load_and_preprocess_scenario(SYNTH_DIR / scenario_id)


def load_replay_npz(
    scenario_id: str,
    policy_name: str,
    run_dir: Path = RUN_DIR,
) -> dict[str, np.ndarray] | None:
    p = run_dir / "replays" / f"{scenario_id}__{policy_name}.npz"
    if not p.is_file():
        return None
    with np.load(p, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}
