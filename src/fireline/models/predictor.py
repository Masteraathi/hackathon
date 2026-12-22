"""Checksum-verified predictor supporting native LightGBM (.txt), XGBoost (.json/.ubj),
and trusted local scikit-learn (.joblib) risk classifiers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from fireline.core.errors import ModelLoadError
from fireline.core.grid import GridSpec
from fireline.core.security import resolve_safe_path, verify_sha256
from fireline.data.schemas import ScenarioBundle, WeatherStep
from fireline.models.features import FEATURE_NAMES, extract_grid_features
from fireline.simulation.state import WildfireState


class FireRiskPredictor:
    """Loads a SHA-256-verified risk classifier without unnecessary pickle use."""

    def __init__(self, model_dir: Path | str) -> None:
        self.model_dir = Path(model_dir).resolve(strict=False)
        card_path = resolve_safe_path(self.model_dir, "model_card.json")
        if not card_path.is_file():
            raise ModelLoadError(f"Model card not found: '{card_path}'.")
        self.model_card: dict[str, Any] = json.loads(card_path.read_text(encoding="utf-8"))

        expected_features = tuple(self.model_card.get("feature_names", ()))
        if expected_features != FEATURE_NAMES:
            raise ModelLoadError(
                f"Feature contract mismatch: model expects {expected_features}, code provides {FEATURE_NAMES}."
            )

        artifact_name = str(self.model_card["artifact_filename"])
        expected_sha = str(self.model_card["artifact_sha256"])
        artifact_path = resolve_safe_path(self.model_dir, artifact_name)
        verify_sha256(artifact_path, expected_sha)

        self._framework = str(self.model_card.get("framework", "scikit-learn")).lower()
        if self._framework == "lightgbm":
            import lightgbm as lgb  # type: ignore[import-not-found]

            self._booster = lgb.Booster(model_file=str(artifact_path))
            self._estimator = None
        elif self._framework == "xgboost":
            import xgboost as xgb  # type: ignore[import-not-found]

            self._xgb = xgb
            booster = xgb.Booster()
            booster.load_model(str(artifact_path))
            self._booster = booster
            self._estimator = None
        else:
            self._booster = None
            self._estimator = joblib.load(artifact_path)

    def predict_risk_map(
        self,
        state: WildfireState,
        scenario: ScenarioBundle,
        weather: WeatherStep,
        *,
        grid_spec: GridSpec | None = None,
    ) -> np.ndarray:
        """Return `(64, 64)` ignition probability map for the active fire frontier."""
        grid = grid_spec or GridSpec()
        feat_grid, cand_mask = extract_grid_features(state, scenario, weather, grid_spec=grid)
        risk_map = np.zeros(grid.shape, dtype=np.float64)
        if cand_mask.any():
            X = feat_grid[cand_mask]
            if self._framework == "lightgbm":
                probs = np.asarray(self._booster.predict(X), dtype=np.float64)
            elif self._framework == "xgboost":
                dmat = self._xgb.DMatrix(X)
                probs = np.asarray(self._booster.predict(dmat), dtype=np.float64)
            else:
                probs = np.asarray(self._estimator.predict_proba(X)[:, 1], dtype=np.float64)
            risk_map[cand_mask] = np.clip(probs, 0.0, 1.0)
        return risk_map
