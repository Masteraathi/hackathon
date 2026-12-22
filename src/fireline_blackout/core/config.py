"""Typed YAML configuration loader for THE FIRELINE: BLACKOUT."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from fireline_blackout.core.grid import GridSpec
from fireline_blackout.core.security import resolve_safe_path


@dataclass(frozen=True)
class BlackoutConfig:
    """Validated project configuration loaded from configs/blackout_config.yaml."""

    root_dir: Path
    raw: dict[str, Any]
    grid: GridSpec
    paths: dict[str, Path]
    seeds: dict[str, Any]
    weather_filter: dict[str, Any]
    reliability: dict[str, Any]
    particle_filter: dict[str, Any]
    containment: dict[str, Any]
    source_notice: str = field(default="Synthetic benchmark only")


def load_config(config_path: Path | str | None = None, root_dir: Path | str | None = None) -> BlackoutConfig:
    """Load and validate YAML config with path-containment enforcement."""
    root = Path(root_dir).resolve() if root_dir is not None else Path.cwd().resolve()
    cfg_path = (
        resolve_safe_path(root, config_path)
        if config_path is not None
        else resolve_safe_path(root, "configs/blackout_config.yaml")
    )
    data = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Config at '{cfg_path}' must be a YAML mapping.")

    g = data["grid"]
    grid = GridSpec(
        rows=int(g["rows"]),
        cols=int(g["cols"]),
        cell_size_m=float(g["cell_size_m"]),
        step_minutes=int(g["step_minutes"]),
    )
    paths = {k: resolve_safe_path(root, v) for k, v in data["paths"].items()}
    return BlackoutConfig(
        root_dir=root,
        raw=data,
        grid=grid,
        paths=paths,
        seeds=dict(data["seeds"]),
        weather_filter=dict(data["weather_filter"]),
        reliability=dict(data["reliability"]),
        particle_filter=dict(data["particle_filter"]),
        containment=dict(data["containment"]),
        source_notice=str(data.get("project", {}).get("source_notice", "Synthetic benchmark only")),
    )
