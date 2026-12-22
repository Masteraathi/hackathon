"""Read-only raw dataset loader with SHA-256 integrity manifest."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from fireline_blackout.core.security import compute_sha256, resolve_safe_path

EXPECTED_FILES: tuple[str, ...] = (
    "calibration_truth.csv",
    "checkpoints.csv",
    "scenario_catalog.csv",
    "sensor_sources.csv",
    "thermal_packets.csv",
    "weather_packets.csv",
    "core_reference/historical_transitions.csv",
    "core_reference/resources.csv",
    "core_reference/terrain.csv",
    "core_reference/weather.csv",
)

REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "calibration_truth.csv": (
        "scenario_id", "cutoff_step", "cell_id", "burning_now",
        "affected_now", "new_affected_3", "new_affected_6", "burnable",
    ),
    "checkpoints.csv": (
        "scenario_id", "cutoff_step", "cutoff_minute",
        "forecast_horizon_steps_1", "forecast_horizon_steps_2",
    ),
    "scenario_catalog.csv": (
        "scenario_id", "split", "initial_step", "last_truth_step", "initial_ignition_cell",
    ),
    "sensor_sources.csv": ("source_id", "sensor_type", "thermal_units", "description"),
    "thermal_packets.csv": (
        "scenario_id", "packet_id", "source_id", "cell_id", "event_step",
        "available_step", "thermal_value", "thermal_unit", "quality_hint",
    ),
    "weather_packets.csv": (
        "scenario_id", "packet_id", "station_id", "event_step", "available_step",
        "x_m", "y_m", "wind_speed", "speed_unit", "wind_from_deg", "temp_c", "humidity_pct",
    ),
    "core_reference/historical_transitions.csv": (
        "scenario_id", "fuel_density", "moisture", "slope_deg",
        "wind_toward_target_ms", "distance_m", "ignited_next_step",
    ),
    "core_reference/resources.csv": (
        "unit_id", "start_cell", "speed_m_per_min", "capacity_cells", "cooldown_min",
    ),
    "core_reference/terrain.csv": (
        "cell_id", "x_m", "y_m", "elevation", "elevation_unit",
        "fuel_density", "fuel_moisture", "land_cover",
    ),
    "core_reference/weather.csv": (
        "station_id", "hour", "x_m", "y_m", "wind_speed",
        "speed_unit", "wind_from_deg", "temp_c", "humidity_pct",
    ),
}


@dataclass(frozen=True)
class RawDatasetBundle:
    """Immutable container for verified raw PS1: THE BLACKOUT CSV tables."""

    raw_dir: Path
    manifest: dict[str, dict[str, Any]]
    calibration_truth: pd.DataFrame
    checkpoints: pd.DataFrame
    scenario_catalog: pd.DataFrame
    sensor_sources: pd.DataFrame
    thermal_packets: pd.DataFrame
    weather_packets: pd.DataFrame
    historical_transitions: pd.DataFrame
    resources: pd.DataFrame
    terrain: pd.DataFrame
    reference_weather: pd.DataFrame


def load_raw_dataset(raw_dir: Path | str) -> RawDatasetBundle:
    """Load, schema-validate, and SHA-256 fingerprint all 10 official CSV files."""
    base = Path(raw_dir).resolve()
    tables: dict[str, pd.DataFrame] = {}
    manifest: dict[str, dict[str, Any]] = {}

    for rel in EXPECTED_FILES:
        fp = resolve_safe_path(base, rel)
        if not fp.is_file():
            raise FileNotFoundError(f"Missing required dataset file: '{fp}'.")
        df = pd.read_csv(fp)
        missing_cols = [c for c in REQUIRED_COLUMNS[rel] if c not in df.columns]
        if missing_cols:
            raise ValueError(f"File '{rel}' missing required columns: {missing_cols}")
        tables[rel] = df
        manifest[rel] = {
            "bytes": int(fp.stat().st_size),
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "sha256": compute_sha256(fp),
        }

    return RawDatasetBundle(
        raw_dir=base,
        manifest=manifest,
        calibration_truth=tables["calibration_truth.csv"],
        checkpoints=tables["checkpoints.csv"],
        scenario_catalog=tables["scenario_catalog.csv"],
        sensor_sources=tables["sensor_sources.csv"],
        thermal_packets=tables["thermal_packets.csv"],
        weather_packets=tables["weather_packets.csv"],
        historical_transitions=tables["core_reference/historical_transitions.csv"],
        resources=tables["core_reference/resources.csv"],
        terrain=tables["core_reference/terrain.csv"],
        reference_weather=tables["core_reference/weather.csv"],
    )
