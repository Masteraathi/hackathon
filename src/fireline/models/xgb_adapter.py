"""Native (non-pickle) XGBoost adapter for verified external `.json`/`.ubj` models.

Ready for drop-in use when the official external XGBoost model artifact is
supplied and the `xgboost` package is installed in the local environment.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from fireline.core.errors import ModelLoadError, SchemaValidationError
from fireline.core.security import assert_safe_model_extension, verify_sha256
from fireline.core.types import ModelSpec


class XGBoostNativeAdapter:
    """Loads an external XGBoost JSON/UBJ model strictly without pickle."""

    def __init__(self, spec: ModelSpec) -> None:
        if spec.framework.lower() != "xgboost":
            raise ModelLoadError(f"Expected framework 'xgboost', got {spec.framework!r}.")
        assert_safe_model_extension(spec.artifact_path)
        if spec.artifact_path.suffix.lower() not in {".json", ".ubj"}:
            raise ModelLoadError(
                f"XGBoost native adapter expects .json/.ubj file, got '{spec.artifact_path.suffix}'."
            )
        verify_sha256(spec.artifact_path, spec.sha256)
        try:
            import xgboost as xgb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ModelLoadError(
                "Package 'xgboost' is not installed in this offline environment."
            ) from exc

        self.spec = spec
        self._xgb = xgb
        self._booster = xgb.Booster()
        self._booster.load_model(str(spec.artifact_path))

    def predict(self, features: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
        missing = [f for f in self.spec.feature_names if f not in features]
        if missing:
            raise SchemaValidationError(f"Missing required XGBoost features: {missing}")
        cols = [np.asarray(features[f], dtype=np.float64).reshape(-1) for f in self.spec.feature_names]
        X = np.column_stack(cols)
        dmat = self._xgb.DMatrix(X, feature_names=list(self.spec.feature_names))
        preds = np.asarray(self._booster.predict(dmat), dtype=np.float64)
        return {"prediction": preds}
