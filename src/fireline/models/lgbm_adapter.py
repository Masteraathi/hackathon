"""Native (non-pickle) LightGBM adapter for verified external `.txt` models.

Ready for drop-in use when the official external LightGBM model artifact is
supplied and the `lightgbm` package is installed in the local environment.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np

from fireline.core.errors import ModelLoadError, SchemaValidationError
from fireline.core.security import assert_safe_model_extension, verify_sha256
from fireline.core.types import ModelSpec


class LightGBMNativeAdapter:
    """Loads an external LightGBM text model strictly without pickle."""

    def __init__(self, spec: ModelSpec) -> None:
        if spec.framework.lower() != "lightgbm":
            raise ModelLoadError(f"Expected framework 'lightgbm', got {spec.framework!r}.")
        assert_safe_model_extension(spec.artifact_path)
        if spec.artifact_path.suffix.lower() not in {".txt", ".model"}:
            raise ModelLoadError(
                f"LightGBM native adapter expects .txt/.model file, got '{spec.artifact_path.suffix}'."
            )
        verify_sha256(spec.artifact_path, spec.sha256)
        try:
            import lightgbm as lgb  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ModelLoadError(
                "Package 'lightgbm' is not installed in this offline environment."
            ) from exc

        self.spec = spec
        self._booster = lgb.Booster(model_file=str(spec.artifact_path))

    def predict(self, features: Mapping[str, np.ndarray]) -> Mapping[str, np.ndarray]:
        missing = [f for f in self.spec.feature_names if f not in features]
        if missing:
            raise SchemaValidationError(f"Missing required LightGBM features: {missing}")
        cols = [np.asarray(features[f], dtype=np.float64).reshape(-1) for f in self.spec.feature_names]
        X = np.column_stack(cols)
        preds = np.asarray(self._booster.predict(X), dtype=np.float64)
        return {"prediction": preds}
