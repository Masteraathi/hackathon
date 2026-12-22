"""Multi-source wildfire data cleaning, unit standardization, and feature engineering.

Handles:
- Duplicate weather records (deduplicated deterministically on ``step_index``).
- Mixed measurement units (°F -> °C, km/h -> m/s, knots -> m/s).
- Sensor spikes / physically invalid outliers (clipped to documented bounds).
- Missing values in time series (linear interpolation + ffill/bfill) and
  spatial 2D grids (iterative local 3x3 neighbor mean, fallback to global median).
- Derived terrain, fuel continuity, and distance features aligned to GridSpec.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, uniform_filter

from fireline.core.errors import SchemaValidationError
from fireline.core.grid import GridSpec
from fireline.data.schemas import DataQualityReport, ScenarioBundle, WeatherStep
from fireline.io.schema_validator import validate_grid_array


def _impute_grid_2d(arr: np.ndarray, *, name: str) -> tuple[np.ndarray, int]:
    """Impute NaN/Inf cells using local neighbor average, falling back to global median."""
    out = np.asarray(arr, dtype=np.float64).copy()
    bad_mask = ~np.isfinite(out)
    n_missing = int(bad_mask.sum())
    if n_missing == 0:
        return out, 0
    if bad_mask.all():
        raise SchemaValidationError(f"Grid layer '{name}' has zero finite values; cannot impute.")

    global_median = float(np.median(out[~bad_mask]))
    filled = out.copy()
    filled[bad_mask] = 0.0
    valid = (~bad_mask).astype(np.float64)

    for _ in range(4):
        still_bad = ~np.isfinite(out)
        if not still_bad.any():
            break
        num = uniform_filter(np.where(np.isfinite(out), out, 0.0), size=3, mode="nearest")
        den = uniform_filter((np.isfinite(out)).astype(np.float64), size=3, mode="nearest")
        can_fill = still_bad & (den > 0.0)
        out[can_fill] = num[can_fill] / den[can_fill]

    still_bad = ~np.isfinite(out)
    if still_bad.any():
        out[still_bad] = global_median
    return out, n_missing


def _clip_grid(arr: np.ndarray, low: float, high: float) -> tuple[np.ndarray, int]:
    out = arr.copy()
    outlier_mask = (out < low) | (out > high)
    n_clipped = int(outlier_mask.sum())
    if n_clipped:
        out = np.clip(out, low, high)
    return out, n_clipped


def _clean_weather_dataframe(
    df_raw: pd.DataFrame,
) -> tuple[tuple[WeatherStep, ...], dict[str, Any]]:
    required_cols = {
        "step_index",
        "wind_speed",
        "wind_from_deg",
        "temperature",
        "humidity_pct",
        "rainfall_mm",
    }
    missing_cols = required_cols - set(df_raw.columns)
    if missing_cols:
        raise SchemaValidationError(f"Weather CSV missing required columns: {sorted(missing_cols)}")

    df = df_raw.copy()
    raw_rows = len(df)

    # Sort deterministically before deduplicating by step_index.
    df["step_index"] = pd.to_numeric(df["step_index"], errors="raise").astype(int)
    df = df.sort_values("step_index", kind="mergesort")
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["step_index"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)

    unit_conversions: dict[str, int] = {"temp_F_to_C": 0, "wind_kmh_to_mps": 0, "wind_knots_to_mps": 0}

    # Standardize temperature to Celsius.
    temp = pd.to_numeric(df["temperature"], errors="coerce").astype(np.float64)
    if "temperature_unit" in df.columns:
        is_f = df["temperature_unit"].astype(str).str.strip().str.upper().isin({"F", "FAHRENHEIT"})
        unit_conversions["temp_F_to_C"] = int((is_f & temp.notna()).sum())
        temp = np.where(is_f, (temp - 32.0) * 5.0 / 9.0, temp)
    df["temperature_c"] = pd.Series(temp, dtype=np.float64)

    # Standardize wind speed to metres/second.
    wspd = pd.to_numeric(df["wind_speed"], errors="coerce").astype(np.float64)
    if "wind_speed_unit" in df.columns:
        units = df["wind_speed_unit"].astype(str).str.strip().str.lower()
        is_kmh = units.isin({"km/h", "kmh", "kph"})
        is_knots = units.isin({"kt", "kts", "knot", "knots"})
        unit_conversions["wind_kmh_to_mps"] = int((is_kmh & wspd.notna()).sum())
        unit_conversions["wind_knots_to_mps"] = int((is_knots & wspd.notna()).sum())
        wspd = np.where(is_kmh, wspd / 3.6, wspd)
        wspd = np.where(is_knots, wspd * 0.514444, wspd)
    df["wind_speed_mps"] = pd.Series(wspd, dtype=np.float64)

    df["wind_from_deg"] = pd.to_numeric(df["wind_from_deg"], errors="coerce").astype(np.float64) % 360.0
    df["humidity_pct"] = pd.to_numeric(df["humidity_pct"], errors="coerce").astype(np.float64)
    df["rainfall_mm"] = pd.to_numeric(df["rainfall_mm"], errors="coerce").astype(np.float64)

    # Count and impute missing numeric readings via temporal interpolation + edge fill.
    numeric_cols = ["wind_speed_mps", "wind_from_deg", "temperature_c", "humidity_pct", "rainfall_mm"]
    missing_imputed = 0
    for col in numeric_cols:
        missing_imputed += int(df[col].isna().sum())
        df[col] = df[col].interpolate(method="linear", limit_direction="both")
        if df[col].isna().any():
            raise SchemaValidationError(f"Weather column '{col}' is entirely missing; cannot impute.")

    # Clip documented physically plausible ranges.
    bounds = {
        "wind_speed_mps": (0.0, 45.0),
        "temperature_c": (-15.0, 60.0),
        "humidity_pct": (1.0, 100.0),
        "rainfall_mm": (0.0, 50.0),
    }
    outliers_clipped = 0
    for col, (lo, hi) in bounds.items():
        mask = (df[col] < lo) | (df[col] > hi)
        outliers_clipped += int(mask.sum())
        df[col] = df[col].clip(lo, hi)

    steps = tuple(
        WeatherStep(
            step_index=int(row.step_index),
            wind_speed_mps=float(row.wind_speed_mps),
            wind_from_deg=float(row.wind_from_deg) % 360.0,
            temperature_c=float(row.temperature_c),
            humidity_pct=float(row.humidity_pct),
            rainfall_mm=float(row.rainfall_mm),
        )
        for row in df.itertuples(index=False)
    )

    stats = {
        "raw_weather_rows": raw_rows,
        "clean_weather_rows": len(steps),
        "weather_duplicates_removed": duplicates_removed,
        "weather_missing_imputed": missing_imputed,
        "weather_outliers_clipped": outliers_clipped,
        "weather_unit_conversions": unit_conversions,
    }
    return steps, stats


def compute_terrain_derivatives(
    elevation_m: np.ndarray,
    cell_size_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute slope magnitude (rise/run) and downslope aspect (radians)."""
    dz_dr, dz_dc = np.gradient(elevation_m, cell_size_m)
    slope_mag = np.hypot(dz_dr, dz_dc)
    aspect_rad = np.arctan2(dz_dc, -dz_dr)
    return slope_mag.astype(np.float64), aspect_rad.astype(np.float64)


def load_and_preprocess_scenario(
    scenario_dir: Path | str,
    *,
    grid_spec: GridSpec | None = None,
) -> ScenarioBundle:
    """Load, clean, validate, and feature-engineer a scenario directory."""
    grid = grid_spec or GridSpec()
    sdir = Path(scenario_dir)
    meta_path = sdir / "metadata.json"
    layers_path = sdir / "raw_layers.npz"
    weather_path = sdir / "raw_weather.csv"

    for req in (meta_path, layers_path, weather_path):
        if not req.is_file():
            raise SchemaValidationError(f"Required scenario file missing: '{req}'.")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    source_type = str(meta.get("source_type", "unknown"))
    scenario_id = str(meta["scenario_id"])
    description = str(meta.get("description", ""))

    with np.load(layers_path, allow_pickle=False) as data:
        required_layers = {"elevation_m", "fuel_load", "moisture", "asset_priority"}
        missing_layers = required_layers - set(data.files)
        if missing_layers:
            raise SchemaValidationError(f"raw_layers.npz missing layers: {sorted(missing_layers)}")

        elev_raw = data["elevation_m"]
        fuel_raw = data["fuel_load"]
        moist_raw = data["moisture"]
        asset_raw = data["asset_priority"]
        road_raw = data["road_mask"] if "road_mask" in data.files else np.zeros(grid.shape, dtype=np.uint8)
        water_raw = data["water_mask"] if "water_mask" in data.files else np.zeros(grid.shape, dtype=np.uint8)
        rock_raw = data["rock_mask"] if "rock_mask" in data.files else np.zeros(grid.shape, dtype=np.uint8)

    grid_missing: dict[str, int] = {}
    grid_clipped: dict[str, int] = {}

    elev, m = _impute_grid_2d(elev_raw, name="elevation_m")
    grid_missing["elevation_m"] = m
    elev, c = _clip_grid(elev, -500.0, 4500.0)
    grid_clipped["elevation_m"] = c

    fuel, m = _impute_grid_2d(fuel_raw, name="fuel_load")
    grid_missing["fuel_load"] = m
    fuel, c = _clip_grid(fuel, 0.0, 1.0)
    grid_clipped["fuel_load"] = c

    moist, m = _impute_grid_2d(moist_raw, name="moisture")
    grid_missing["moisture"] = m
    moist, c = _clip_grid(moist, 0.0, 1.0)
    grid_clipped["moisture"] = c

    asset, m = _impute_grid_2d(asset_raw, name="asset_priority")
    grid_missing["asset_priority"] = m
    asset, c = _clip_grid(asset, 0.0, 1.0)
    grid_clipped["asset_priority"] = c

    road_mask = np.asarray(road_raw, dtype=bool)
    water_mask = np.asarray(water_raw, dtype=bool)
    rock_mask = np.asarray(rock_raw, dtype=bool)
    non_burnable = water_mask | rock_mask | (fuel <= 0.0)

    # Validate every grid layer strictly against GridSpec.
    for lname, arr in (
        ("elevation_m", elev),
        ("fuel_load", fuel),
        ("moisture", moist),
        ("asset_priority", asset),
        ("road_mask", road_mask),
        ("water_mask", water_mask),
        ("non_burnable_mask", non_burnable),
    ):
        validate_grid_array(arr, grid, name=lname)

    slope_mag, aspect_rad = compute_terrain_derivatives(elev, grid.cell_size_m)
    veg_continuity = uniform_filter(fuel, size=3, mode="nearest").astype(np.float64)

    dist_to_water_m = (
        distance_transform_edt(~water_mask) * grid.cell_size_m
        if water_mask.any()
        else np.full(grid.shape, grid.width_m, dtype=np.float64)
    )
    asset_binary = asset >= 0.25
    dist_to_asset_m = (
        distance_transform_edt(~asset_binary) * grid.cell_size_m
        if asset_binary.any()
        else np.full(grid.shape, grid.width_m, dtype=np.float64)
    )

    weather_df = pd.read_csv(weather_path)
    weather_steps, w_stats = _clean_weather_dataframe(weather_df)

    ignitions = tuple((int(r), int(c)) for r, c in meta["initial_ignitions"])
    depots = tuple((int(r), int(c)) for r, c in meta["depots"])
    for r, c_idx in ignitions + depots:
        grid.require_in_bounds(r, c_idx)

    # Ensure ignition cells are valid burnable starting points.
    for r, c_idx in ignitions:
        non_burnable[r, c_idx] = False

    report = DataQualityReport(
        scenario_id=scenario_id,
        source_type=source_type,
        raw_weather_rows=w_stats["raw_weather_rows"],
        clean_weather_rows=w_stats["clean_weather_rows"],
        weather_duplicates_removed=w_stats["weather_duplicates_removed"],
        weather_missing_imputed=w_stats["weather_missing_imputed"],
        weather_outliers_clipped=w_stats["weather_outliers_clipped"],
        weather_unit_conversions=w_stats["weather_unit_conversions"],
        grid_missing_imputed=grid_missing,
        grid_outliers_clipped=grid_clipped,
        notes=(
            "Weather duplicates resolved deterministically by keeping first sorted step_index.",
            "Grid NaNs imputed via iterative 3x3 neighbor mean with global median fallback.",
            "allow_pickle=False enforced on np.load for safe offline ingestion.",
        ),
    )

    return ScenarioBundle(
        scenario_id=scenario_id,
        source_type=source_type,
        description=description,
        elevation_m=elev,
        slope_mag=slope_mag,
        aspect_rad=aspect_rad,
        fuel_load=fuel,
        moisture=moist,
        veg_continuity=veg_continuity,
        asset_priority=asset,
        road_mask=road_mask,
        water_mask=water_mask,
        non_burnable_mask=non_burnable,
        dist_to_water_m=dist_to_water_m,
        dist_to_asset_m=dist_to_asset_m,
        initial_ignitions=ignitions,
        depots=depots,
        weather=weather_steps,
        quality_report=report,
        metadata=meta,
    )
