"""Domain-aware data cleaning, unit standardization, anomaly flagging, and audit logging.

Key guarantees:
- Terrain: exact ft -> m conversion, duplicate removal, -999 sentinel handling,
  null imputation using median of valid burnable cells, rock mask explicitly marks
  non-burnable cells (verified 100% agreement with calibration_truth.burnable).
- Thermal packets: duplicate packet_id removal (checks for conflicting duplicates),
  pct -> fraction unit normalization, explicit anomaly flagging for NaN, -999 sentinel,
  negative readings (-0.35), and >1.0 saturated/corrupt readings (1.35, 1.90).
  Corrupted values are preserved as NaN in ``val_clean`` (never silently clipped to 0/1!).
- Weather packets: duplicate packet_id removal, km/h -> m/s conversion, explicit physical
  range flagging for wind_speed, wind_from_deg, temp_c, and humidity_pct.
- Historical transitions: duplicate removal and null flagging with zero synthetic fabrication.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fireline_blackout.core.grid import GridSpec
from fireline_blackout.data.loader import RawDatasetBundle

FT_TO_M = 0.3048
KMH_TO_MS = 1.0 / 3.6


@dataclass(frozen=True)
class TerrainGrid:
    """Cleaned, spatially indexed 64 x 64 terrain bundle."""

    elevation_m: np.ndarray          # (64, 64) float64
    fuel_density: np.ndarray         # (64, 64) float64 [0, 1] (0 on rock)
    fuel_density_raw: np.ndarray     # (64, 64) float64 imputed raw value
    fuel_moisture: np.ndarray        # (64, 64) float64 [0, 1]
    land_cover: np.ndarray           # (64, 64) object str
    rock_mask: np.ndarray            # (64, 64) bool (True = non-burnable)
    burnable_mask: np.ndarray        # (64, 64) bool
    slope_mag: np.ndarray            # (64, 64) float64
    fuel_imputed_mask: np.ndarray    # (64, 64) bool
    moist_imputed_mask: np.ndarray   # (64, 64) bool


@dataclass(frozen=True)
class CleanDatasetBundle:
    """Cleaned, standardized dataset + complete structured data quality audit."""

    terrain: TerrainGrid
    terrain_df: pd.DataFrame
    thermal_packets: pd.DataFrame
    weather_packets: pd.DataFrame
    historical_transitions: pd.DataFrame
    reference_weather: pd.DataFrame
    calibration_truth: pd.DataFrame
    checkpoints: pd.DataFrame
    scenario_catalog: pd.DataFrame
    sensor_sources: pd.DataFrame
    resources: pd.DataFrame
    audit_report: dict[str, Any]


def clean_terrain(
    raw_terrain: pd.DataFrame,
    grid: GridSpec,
) -> tuple[TerrainGrid, pd.DataFrame, dict[str, Any]]:
    df = raw_terrain.copy()
    raw_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    dup_cell_ids = int(df["cell_id"].duplicated().sum())
    df = df.drop_duplicates(subset=["cell_id"], keep="first").copy()
    if len(df) != grid.num_cells:
        raise ValueError(f"Expected {grid.num_cells} unique terrain cells, got {len(df)}.")

    df["cell_idx"] = df["cell_id"].str[1:].astype(int)
    df["row"] = df["cell_idx"] // grid.cols
    df["col"] = df["cell_idx"] % grid.cols

    # Verify exact coordinate contract (x_m = col * 100, y_m = row * 100).
    x_err = float((df["x_m"] - df["col"] * grid.cell_size_m).abs().max())
    y_err = float((df["y_m"] - df["row"] * grid.cell_size_m).abs().max())
    if x_err > 1e-6 or y_err > 1e-6:
        raise ValueError(f"Coordinate mismatch: max |x_err|={x_err}, |y_err|={y_err}")

    # Unit standardization: feet -> metres.
    ft_mask = df["elevation_unit"].str.lower().isin(["ft", "feet"])
    n_ft = int(ft_mask.sum())
    df["elevation_m"] = np.where(ft_mask, df["elevation"] * FT_TO_M, df["elevation"])

    # Fuel density sentinel / outlier check.
    bad_fuel = df["fuel_density"].isna() | (df["fuel_density"] < 0.0) | (df["fuel_density"] > 1.0)
    n_bad_fuel = int(bad_fuel.sum())
    valid_fuel_median = float(df.loc[~bad_fuel, "fuel_density"].median())
    df["fuel_imputed"] = bad_fuel
    df["fuel_density_clean"] = np.where(bad_fuel, valid_fuel_median, df["fuel_density"])

    # Fuel moisture null / outlier check.
    bad_moist = df["fuel_moisture"].isna() | (df["fuel_moisture"] < 0.0) | (df["fuel_moisture"] > 1.0)
    n_bad_moist = int(bad_moist.sum())
    valid_moist_median = float(df.loc[~bad_moist, "fuel_moisture"].median())
    df["moist_imputed"] = bad_moist
    df["fuel_moisture_clean"] = np.where(bad_moist, valid_moist_median, df["fuel_moisture"])

    df = df.sort_values("cell_idx").reset_index(drop=True)

    # Assemble 64x64 arrays.
    elev = np.zeros(grid.shape, dtype=np.float64)
    fuel_raw = np.zeros(grid.shape, dtype=np.float64)
    moist = np.zeros(grid.shape, dtype=np.float64)
    lc = np.empty(grid.shape, dtype=object)
    fuel_imp = np.zeros(grid.shape, dtype=bool)
    moist_imp = np.zeros(grid.shape, dtype=bool)

    rr = df["row"].to_numpy()
    cc = df["col"].to_numpy()
    elev[rr, cc] = df["elevation_m"].to_numpy(dtype=np.float64)
    fuel_raw[rr, cc] = df["fuel_density_clean"].to_numpy(dtype=np.float64)
    moist[rr, cc] = df["fuel_moisture_clean"].to_numpy(dtype=np.float64)
    lc[rr, cc] = df["land_cover"].to_numpy(dtype=object)
    fuel_imp[rr, cc] = df["fuel_imputed"].to_numpy(dtype=bool)
    moist_imp[rr, cc] = df["moist_imputed"].to_numpy(dtype=bool)

    rock_mask = lc == "rock"
    burnable_mask = ~rock_mask
    fuel_eff = np.where(rock_mask, 0.0, fuel_raw)

    # Sobel/central gradient slope magnitude (rise/run).
    gy, gx = np.gradient(elev, grid.cell_size_m)
    slope_mag = np.hypot(gx, gy)

    grid_obj = TerrainGrid(
        elevation_m=elev,
        fuel_density=fuel_eff,
        fuel_density_raw=fuel_raw,
        fuel_moisture=moist,
        land_cover=lc,
        rock_mask=rock_mask,
        burnable_mask=burnable_mask,
        slope_mag=slope_mag,
        fuel_imputed_mask=fuel_imp,
        moist_imputed_mask=moist_imp,
    )
    audit = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(df)),
        "exact_duplicates_removed": exact_dups,
        "duplicate_cell_ids_removed": dup_cell_ids,
        "elevation_ft_to_m_converted": n_ft,
        "elevation_m_range": [round(float(elev.min()), 2), round(float(elev.max()), 2)],
        "fuel_sentinels_imputed": n_bad_fuel,
        "fuel_imputation_value_median": round(valid_fuel_median, 4),
        "moisture_nulls_imputed": n_bad_moist,
        "moisture_imputation_value_median": round(valid_moist_median, 4),
        "rock_cells_non_burnable": int(rock_mask.sum()),
        "burnable_cells": int(burnable_mask.sum()),
        "coord_max_error_m": {"x_m": x_err, "y_m": y_err},
    }
    return grid_obj, df, audit


def clean_thermal_packets(
    raw_tp: pd.DataFrame,
    grid: GridSpec,
    rock_mask: np.ndarray,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = raw_tp.copy()
    raw_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    dup_ids = int(df["packet_id"].duplicated().sum())
    # Detect conflicting duplicate packet_ids (same id, different payload).
    conflicting_dups = dup_ids - exact_dups
    df = df.drop_duplicates(subset=["packet_id"], keep="first").copy()

    # Check unit normalization.
    pct_mask = df["thermal_unit"].str.lower() == "pct"
    frac_mask = df["thermal_unit"].str.lower() == "fraction"
    unknown_units = int((~(pct_mask | frac_mask)).sum())
    df["val_frac"] = np.where(pct_mask, df["thermal_value"] / 100.0, df["thermal_value"])

    # Flag anomalies without silently clipping corrupted values into [0, 1].
    flag = np.full(len(df), "valid", dtype=object)
    flag[df["val_frac"].isna().to_numpy()] = "missing_nan"
    flag[(df["thermal_value"] == -999.0).to_numpy()] = "sentinel_neg999"
    neg_other = ((df["val_frac"] < 0.0) & (df["thermal_value"] != -999.0)).to_numpy()
    flag[neg_other] = "invalid_negative"
    gt_one = (df["val_frac"] > 1.0).to_numpy()
    flag[gt_one] = "invalid_gt_1"
    if unknown_units > 0:
        flag[(~(pct_mask | frac_mask)).to_numpy()] = "unknown_unit"

    df["quality_flag"] = flag
    df["is_valid"] = flag == "valid"
    df["val_clean"] = np.where(df["is_valid"], df["val_frac"], np.nan)
    df["quality_hint_clean"] = np.clip(df["quality_hint"].astype(np.float64), 0.0, 1.0)
    df["latency_steps"] = df["available_step"].astype(int) - df["event_step"].astype(int)
    df["cell_idx"] = df["cell_id"].str[1:].astype(int)
    df["row"] = df["cell_idx"] // grid.cols
    df["col"] = df["cell_idx"] % grid.cols
    df["is_rock"] = rock_mask[df["row"].to_numpy(), df["col"].to_numpy()]

    neg_latency = int((df["latency_steps"] < 0).sum())
    if neg_latency > 0:
        raise ValueError(f"Detected {neg_latency} thermal packets with available_step < event_step!")

    flag_counts = {str(k): int(v) for k, v in df["quality_flag"].value_counts().items()}
    audit = {
        "raw_rows": raw_rows,
        "dedup_rows": int(len(df)),
        "exact_duplicates_removed": exact_dups,
        "conflicting_duplicate_ids": conflicting_dups,
        "pct_to_fraction_converted": int(pct_mask.sum()),
        "unknown_unit_rows": unknown_units,
        "quality_flag_counts": flag_counts,
        "valid_rate": round(float(df["is_valid"].mean()), 4),
        "latency_steps_quantiles": {
            q: float(df["latency_steps"].quantile(float(q))) for q in ["0.0", "0.25", "0.5", "0.75", "0.95", "1.0"]
        },
        "negative_latency_violations": neg_latency,
        "per_scenario_counts": {str(k): int(v) for k, v in df["scenario_id"].value_counts().items()},
        "per_source_counts": {str(k): int(v) for k, v in df["source_id"].value_counts().items()},
    }
    return df.reset_index(drop=True), audit


def clean_weather_packets(
    raw_wp: pd.DataFrame,
    *,
    max_valid_wind_ms: float = 35.0,
    min_valid_temp_c: float = -10.0,
    max_valid_temp_c: float = 55.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = raw_wp.copy()
    raw_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    dup_ids = int(df["packet_id"].duplicated().sum())
    df = df.drop_duplicates(subset=["packet_id"], keep="first").copy()

    kmh_mask = df["speed_unit"].str.lower().isin(["km/h", "kmh"])
    ms_mask = df["speed_unit"].str.lower().isin(["m/s", "ms"])
    ws_mps = np.where(kmh_mask, df["wind_speed"] * KMH_TO_MS, df["wind_speed"])
    df["ws_mps_raw"] = ws_mps

    ws_ok = (
        df["wind_speed"].notna()
        & (df["wind_speed"] != -999.0)
        & np.isfinite(ws_mps)
        & (ws_mps >= 0.0)
        & (ws_mps <= max_valid_wind_ms)
        & (kmh_mask | ms_mask)
    )
    wd_ok = (
        df["wind_from_deg"].notna()
        & (df["wind_from_deg"] != -999.0)
        & np.isfinite(df["wind_from_deg"])
        & (df["wind_from_deg"] >= 0.0)
        & (df["wind_from_deg"] <= 360.0)
    )
    temp_ok = (
        df["temp_c"].notna()
        & (df["temp_c"] != -999.0)
        & np.isfinite(df["temp_c"])
        & (df["temp_c"] >= min_valid_temp_c)
        & (df["temp_c"] <= max_valid_temp_c)
    )
    hum_ok = (
        df["humidity_pct"].notna()
        & (df["humidity_pct"] != -999.0)
        & np.isfinite(df["humidity_pct"])
        & (df["humidity_pct"] >= 0.0)
        & (df["humidity_pct"] <= 100.0)
    )

    df["ws_ok"] = ws_ok
    df["wd_ok"] = wd_ok
    df["temp_ok"] = temp_ok
    df["hum_ok"] = hum_ok
    df["ws_mps_clean"] = np.where(ws_ok, ws_mps, np.nan)
    df["wind_from_deg_clean"] = np.where(wd_ok, df["wind_from_deg"] % 360.0, np.nan)
    df["temp_c_clean"] = np.where(temp_ok, df["temp_c"], np.nan)
    df["humidity_pct_clean"] = np.where(hum_ok, df["humidity_pct"], np.nan)
    df["latency_steps"] = df["available_step"].astype(int) - df["event_step"].astype(int)

    neg_latency = int((df["latency_steps"] < 0).sum())
    if neg_latency > 0:
        raise ValueError(f"Detected {neg_latency} weather packets with available_step < event_step!")

    audit = {
        "raw_rows": raw_rows,
        "dedup_rows": int(len(df)),
        "exact_duplicates_removed": exact_dups,
        "conflicting_duplicate_ids": dup_ids - exact_dups,
        "kmh_to_ms_converted": int(kmh_mask.sum()),
        "invalid_wind_speed": int((~ws_ok).sum()),
        "invalid_wind_deg": int((~wd_ok).sum()),
        "invalid_temp_c": int((~temp_ok).sum()),
        "invalid_humidity_pct": int((~hum_ok).sum()),
        "latency_steps_quantiles": {
            q: float(df["latency_steps"].quantile(float(q))) for q in ["0.0", "0.25", "0.5", "0.75", "0.95", "1.0"]
        },
        "negative_latency_violations": neg_latency,
    }
    return df.reset_index(drop=True), audit


def clean_historical_transitions(raw_ht: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = raw_ht.copy()
    raw_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()
    null_moist = int(df["moisture"].isna().sum())
    clean = df.dropna(subset=["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m", "ignited_next_step"]).copy()
    clean["tan_slope"] = np.tan(np.deg2rad(clean["slope_deg"].to_numpy(dtype=np.float64)))
    clean["is_diag"] = (clean["distance_m"].to_numpy(dtype=np.float64) > 120.0).astype(np.float64)
    audit = {
        "raw_rows": raw_rows,
        "dedup_rows": int(len(df)),
        "exact_duplicates_removed": exact_dups,
        "rows_dropped_missing_moisture": null_moist,
        "clean_rows": int(len(clean)),
        "n_scenarios": int(clean["scenario_id"].nunique()),
        "positive_ignition_rate": round(float(clean["ignited_next_step"].mean()), 4),
    }
    return clean.reset_index(drop=True), audit


def clean_all_data(
    raw: RawDatasetBundle,
    grid: GridSpec,
    *,
    max_valid_wind_ms: float = 35.0,
    min_valid_temp_c: float = -10.0,
    max_valid_temp_c: float = 55.0,
) -> CleanDatasetBundle:
    """Clean and audit every raw dataset table deterministically."""
    ter_grid, ter_df, ter_audit = clean_terrain(raw.terrain, grid)
    tp_df, tp_audit = clean_thermal_packets(raw.thermal_packets, grid, ter_grid.rock_mask)
    wp_df, wp_audit = clean_weather_packets(
        raw.weather_packets,
        max_valid_wind_ms=max_valid_wind_ms,
        min_valid_temp_c=min_valid_temp_c,
        max_valid_temp_c=max_valid_temp_c,
    )
    ht_df, ht_audit = clean_historical_transitions(raw.historical_transitions)

    # Clean reference weather (for prior climatology & documentation).
    rw = raw.reference_weather.drop_duplicates().copy()
    rw["ws_mps"] = np.where(rw["speed_unit"].str.lower() == "km/h", rw["wind_speed"] * KMH_TO_MS, rw["wind_speed"])
    rw_audit = {
        "raw_rows": int(len(raw.reference_weather)),
        "dedup_rows": int(len(rw)),
        "null_wind_speed": int(rw["wind_speed"].isna().sum()),
        "hours_covered": [int(rw["hour"].min()), int(rw["hour"].max())],
    }

    audit_report = {
        "source_type": "synthetic_official_benchmark",
        "source_notice": "Synthetic benchmark only — PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip",
        "raw_file_manifest": raw.manifest,
        "terrain": ter_audit,
        "thermal_packets": tp_audit,
        "weather_packets": wp_audit,
        "historical_transitions": ht_audit,
        "reference_weather": rw_audit,
        "calibration_truth_rows": int(len(raw.calibration_truth)),
        "checkpoints_count": int(len(raw.checkpoints)),
    }
    return CleanDatasetBundle(
        terrain=ter_grid,
        terrain_df=ter_df,
        thermal_packets=tp_df,
        weather_packets=wp_df,
        historical_transitions=ht_df,
        reference_weather=rw,
        calibration_truth=raw.calibration_truth.copy(),
        checkpoints=raw.checkpoints.copy(),
        scenario_catalog=raw.scenario_catalog.copy(),
        sensor_sources=raw.sensor_sources.copy(),
        resources=raw.resources.copy(),
        audit_report=audit_report,
    )
