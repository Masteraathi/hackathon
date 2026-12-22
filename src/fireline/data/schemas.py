"""Domain data schemas for THE FIRELINE scenario bundles and quality audits."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Mapping

import numpy as np


class CellState(IntEnum):
    """Discrete wildfire cell states on the 64 x 64 lattice."""

    UNBURNED = 0
    BURNING = 1
    BURNED_OUT = 2
    CONTAINED = 3
    NON_BURNABLE = 4


@dataclass(frozen=True)
class WeatherStep:
    """Standardized weather observation for a single 10-minute interval."""

    step_index: int
    wind_speed_mps: float
    wind_from_deg: float        # Meteorological convention: direction wind blows FROM [0, 360)
    temperature_c: float
    humidity_pct: float
    rainfall_mm: float

    @property
    def wind_toward_rad(self) -> float:
        """Direction vector angle (radians) toward which wind blows in (col=x, row=y) coords.

        Note: Grid row increases downward (south); 0 deg = wind from North (blows South, +row).
        """
        toward_deg = (self.wind_from_deg + 180.0) % 360.0
        return float(np.deg2rad(toward_deg))

    @property
    def wind_toward_rc(self) -> tuple[float, float]:
        """Unit vector (dr, dc) pointing in the direction wind blows TOWARD.

        0 deg = North -> wind blows South (+dr=1, dc=0)
        90 deg = East -> wind blows West (dr=0, -dc=1)
        """
        rad = self.wind_toward_rad
        dr = -float(np.cos(rad))
        dc = float(np.sin(rad))
        return (dr, dc)


@dataclass(frozen=True)
class DataQualityReport:
    """Audit record produced by the data cleaning and integration pipeline."""

    scenario_id: str
    source_type: str                     # "synthetic" | "official"
    raw_weather_rows: int
    clean_weather_rows: int
    weather_duplicates_removed: int
    weather_missing_imputed: int
    weather_outliers_clipped: int
    weather_unit_conversions: Mapping[str, int]
    grid_missing_imputed: Mapping[str, int]
    grid_outliers_clipped: Mapping[str, int]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "source_type": self.source_type,
            "raw_weather_rows": self.raw_weather_rows,
            "clean_weather_rows": self.clean_weather_rows,
            "weather_duplicates_removed": self.weather_duplicates_removed,
            "weather_missing_imputed": self.weather_missing_imputed,
            "weather_outliers_clipped": self.weather_outliers_clipped,
            "weather_unit_conversions": dict(self.weather_unit_conversions),
            "grid_missing_imputed": dict(self.grid_missing_imputed),
            "grid_outliers_clipped": dict(self.grid_outliers_clipped),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class ScenarioBundle:
    """Cleaned, spatially and temporally aligned scenario ready for simulation/ML."""

    scenario_id: str
    source_type: str                     # Explicitly "synthetic" until official datasets arrive
    description: str
    elevation_m: np.ndarray              # (64, 64) float64
    slope_mag: np.ndarray                # (64, 64) float64 rise/run magnitude
    aspect_rad: np.ndarray               # (64, 64) float64
    fuel_load: np.ndarray                # (64, 64) float64 [0, 1]
    moisture: np.ndarray                 # (64, 64) float64 [0, 1]
    veg_continuity: np.ndarray           # (64, 64) float64 local 3x3 fuel mean
    asset_priority: np.ndarray           # (64, 64) float64 [0, 1] high-value zones
    road_mask: np.ndarray                # (64, 64) bool
    water_mask: np.ndarray               # (64, 64) bool
    non_burnable_mask: np.ndarray        # (64, 64) bool
    dist_to_water_m: np.ndarray          # (64, 64) float64
    dist_to_asset_m: np.ndarray          # (64, 64) float64
    initial_ignitions: tuple[tuple[int, int], ...]
    depots: tuple[tuple[int, int], ...]
    weather: tuple[WeatherStep, ...]
    quality_report: DataQualityReport
    metadata: Mapping[str, Any] = field(default_factory=dict)
