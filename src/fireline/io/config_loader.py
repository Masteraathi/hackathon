"""Strict YAML/JSON configuration loading with Pydantic v2 validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError

from fireline.core.errors import ConfigValidationError
from fireline.core.security import resolve_safe_path

ModelT = TypeVar("ModelT", bound=BaseModel)


class StrictConfig(BaseModel):
    """Base configuration model rejecting unknown fields and post-init mutation."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class GridConfig(StrictConfig):
    """Validated spatial/temporal configuration matching platform defaults."""

    rows: int = 64
    cols: int = 64
    cell_size_m: float = 100.0
    step_minutes: int = 10


def _read_mapping_file(base_dir: Path | str, relative_or_path: Path | str) -> dict:
    safe_path = resolve_safe_path(base_dir, relative_or_path)
    if not safe_path.is_file():
        raise ConfigValidationError(f"Config file not found: '{safe_path}'.")

    raw_text = safe_path.read_text(encoding="utf-8")
    suffix = safe_path.suffix.lower()
    try:
        if suffix in {".yaml", ".yml"}:
            parsed = yaml.safe_load(raw_text)
        elif suffix == ".json":
            parsed = json.loads(raw_text)
        else:
            raise ConfigValidationError(
                f"Unsupported config format '{suffix}' for '{safe_path}'. Expected .yaml, .yml, or .json."
            )
    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        raise ConfigValidationError(f"Failed to parse config '{safe_path}': {exc}") from exc

    if not isinstance(parsed, dict):
        raise ConfigValidationError(
            f"Config root must be a mapping/object in '{safe_path}', got {type(parsed).__name__}."
        )
    return parsed


def load_strict_config(
    base_dir: Path | str,
    config_path: Path | str,
    schema_cls: type[ModelT],
) -> ModelT:
    """Safely load a YAML/JSON config within ``base_dir`` and validate via ``schema_cls``."""
    raw = _read_mapping_file(base_dir, config_path)
    try:
        return schema_cls.model_validate(raw)
    except ValidationError as exc:
        raise ConfigValidationError(f"Config validation failed for '{config_path}': {exc}") from exc
