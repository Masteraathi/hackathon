"""Schema and array invariant validation helpers."""

from __future__ import annotations

from typing import Any, Collection, Mapping

import numpy as np
from jsonschema import Draft202012Validator

from fireline.core.errors import SchemaValidationError
from fireline.core.grid import GridSpec


def validate_grid_array(
    array: Any,
    grid_spec: GridSpec,
    *,
    name: str = "layer",
    allowed_dtypes: Collection[np.dtype | type] | None = None,
    allow_nan: bool = False,
    allow_inf: bool = False,
) -> np.ndarray:
    """Validate a 2D array against ``grid_spec`` shape, dtype, and finiteness rules."""
    if not isinstance(array, np.ndarray):
        raise SchemaValidationError(f"{name} must be a numpy.ndarray, got {type(array).__name__}.")
    if array.ndim != 2 or array.shape != grid_spec.shape:
        raise SchemaValidationError(
            f"{name} shape {array.shape} does not match expected GridSpec shape {grid_spec.shape}."
        )

    if allowed_dtypes is not None:
        normalized = {np.dtype(dt) for dt in allowed_dtypes}
        if array.dtype not in normalized:
            allowed_str = ", ".join(sorted(str(dt) for dt in normalized))
            raise SchemaValidationError(
                f"{name} dtype '{array.dtype}' is not in allowed dtypes: [{allowed_str}]."
            )

    if np.issubdtype(array.dtype, np.floating) or np.issubdtype(array.dtype, np.complexfloating):
        if not allow_nan and np.isnan(array).any():
            raise SchemaValidationError(f"{name} contains NaN values.")
        if not allow_inf and np.isinf(array).any():
            raise SchemaValidationError(f"{name} contains infinite values.")

    return array


def validate_json_schema(payload: Any, schema: Mapping[str, Any], *, name: str = "payload") -> None:
    """Validate a JSON-compatible object using Draft 2020-12 JSON Schema."""
    Draft202012Validator.check_schema(dict(schema))
    validator = Draft202012Validator(dict(schema))
    errors = sorted(validator.iter_errors(payload), key=lambda err: list(err.path))
    if errors:
        first = errors[0]
        location = ".".join(str(part) for part in first.path) or "<root>"
        raise SchemaValidationError(
            f"{name} failed JSON Schema validation at '{location}': {first.message}"
        )
