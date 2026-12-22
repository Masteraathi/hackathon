"""Deterministic, physics-grounded SYNTHETIC scenario generator.

IMPORTANT (DRAGO Section 4.2):
All data emitted by this module is explicitly tagged ``source_type="synthetic"``.
It exists solely to develop, test, and benchmark the complete offline pipeline
before the official OOTY HACKS 2026 datasets are supplied. It MUST NEVER be
presented as real-world or official wildfire observations.

Raw files intentionally inject realistic data quality defects (duplicates,
missing values, mixed measurement units °F / km/h / knots, and sensor spikes)
so the preprocessing pipeline is genuinely exercised and audited.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.core.grid import GridSpec
from fireline.core.rng import RNGManager
from fireline.core.security import canonical_json_bytes
from fireline.io.artifact_store import atomic_write_bytes


@dataclass(frozen=True)
class SyntheticScenarioSpec:
    """Recipe controlling synthetic landscape and weather regime generation."""

    scenario_id: str
    description: str
    seed_offset: int
    n_steps: int
    base_wind_mps: float
    wind_from_start_deg: float
    wind_from_end_deg: float
    base_temp_c: float
    base_humidity_pct: float
    rain_probability: float
    base_moisture: float
    fuel_density_scale: float
    ignitions: tuple[tuple[int, int], ...]
    asset_centers: tuple[tuple[int, int, float], ...]
    depots: tuple[tuple[int, int], ...]
    inject_defects: bool = True


def _expand_ignition_fronts(
    centers: tuple[tuple[int, int], ...],
    grid: GridSpec,
) -> tuple[tuple[int, int], ...]:
    """Expand each ignition origin into a discovered 5-cell active fire front."""
    pts: set[tuple[int, int]] = set()
    for r, c in centers:
        for dr, dc in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if grid.in_bounds(nr, nc):
                pts.add((nr, nc))
    return tuple(sorted(pts))


SCENARIO_CATALOG: dict[str, SyntheticScenarioSpec] = {
    "ridge_wind_shift": SyntheticScenarioSpec(
        scenario_id="ridge_wind_shift",
        description="Synthetic ridge terrain with mid-event wind shift toward eastern settlement zone.",
        seed_offset=101,
        n_steps=48,
        base_wind_mps=8.2,
        wind_from_start_deg=245.0,
        wind_from_end_deg=295.0,
        base_temp_c=34.0,
        base_humidity_pct=22.0,
        rain_probability=0.02,
        base_moisture=0.20,
        fuel_density_scale=0.90,
        ignitions=((38, 18),),
        asset_centers=((34, 34, 4.5), (42, 42, 4.0)),
        depots=((56, 8), (8, 56)),
    ),
    "multi_ignition_dry_gust": SyntheticScenarioSpec(
        scenario_id="multi_ignition_dry_gust",
        description="Synthetic dual-ignition dry gust event testing multi-agent resource trade-offs.",
        seed_offset=202,
        n_steps=48,
        base_wind_mps=9.5,
        wind_from_start_deg=210.0,
        wind_from_end_deg=245.0,
        base_temp_c=37.0,
        base_humidity_pct=17.0,
        rain_probability=0.0,
        base_moisture=0.16,
        fuel_density_scale=0.94,
        ignitions=((46, 16), (20, 22)),
        asset_centers=((16, 36, 5.0), (38, 36, 4.5), (28, 32, 3.5)),
        depots=((58, 10), (58, 54)),
    ),
    "valley_asset_threat": SyntheticScenarioSpec(
        scenario_id="valley_asset_threat",
        description="Synthetic forested valley funneling fire uphill toward high-priority ridge assets.",
        seed_offset=303,
        n_steps=48,
        base_wind_mps=7.5,
        wind_from_start_deg=180.0,
        wind_from_end_deg=215.0,
        base_temp_c=32.0,
        base_humidity_pct=25.0,
        rain_probability=0.02,
        base_moisture=0.22,
        fuel_density_scale=0.88,
        ignitions=((48, 31),),
        asset_centers=((34, 33, 5.0), (24, 40, 4.0)),
        depots=((58, 56), (6, 8)),
    ),
    "plateau_crown_run": SyntheticScenarioSpec(
        scenario_id="plateau_crown_run",
        description="Synthetic dry plateau run under strong sustained westerly winds.",
        seed_offset=404,
        n_steps=48,
        base_wind_mps=10.8,
        wind_from_start_deg=270.0,
        wind_from_end_deg=260.0,
        base_temp_c=36.0,
        base_humidity_pct=19.0,
        rain_probability=0.0,
        base_moisture=0.17,
        fuel_density_scale=0.96,
        ignitions=((32, 12),),
        asset_centers=((32, 36, 5.0), (22, 42, 3.5)),
        depots=((56, 20), (8, 44)),
    ),
    "canyon_updraft": SyntheticScenarioSpec(
        scenario_id="canyon_updraft",
        description="Synthetic steep canyon with variable crosswind and late humidity recovery.",
        seed_offset=505,
        n_steps=48,
        base_wind_mps=7.8,
        wind_from_start_deg=140.0,
        wind_from_end_deg=200.0,
        base_temp_c=33.0,
        base_humidity_pct=24.0,
        rain_probability=0.04,
        base_moisture=0.22,
        fuel_density_scale=0.88,
        ignitions=((50, 44), (44, 18)),
        asset_centers=((34, 24, 4.5), (30, 42, 4.5)),
        depots=((58, 30), (6, 6)),
    ),
    "high_moisture_baseline": SyntheticScenarioSpec(
        scenario_id="high_moisture_baseline",
        description="Synthetic moderate-moisture control scenario with intermittent light rain.",
        seed_offset=606,
        n_steps=48,
        base_wind_mps=5.5,
        wind_from_start_deg=230.0,
        wind_from_end_deg=250.0,
        base_temp_c=27.0,
        base_humidity_pct=42.0,
        rain_probability=0.12,
        base_moisture=0.34,
        fuel_density_scale=0.78,
        ignitions=((34, 24),),
        asset_centers=((26, 38, 4.0), (40, 42, 3.5)),
        depots=((56, 12), (10, 52)),
    ),
}


def _smooth_gaussian_field(
    rr: np.ndarray,
    cc: np.ndarray,
    centers: list[tuple[float, float, float, float]],
) -> np.ndarray:
    field = np.zeros_like(rr, dtype=np.float64)
    for r0, c0, amp, sigma in centers:
        field += amp * np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / (2.0 * sigma * sigma))
    return field


def _generate_raw_layers(
    spec: SyntheticScenarioSpec,
    grid: GridSpec,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    rr, cc = np.mgrid[0 : grid.rows, 0 : grid.cols].astype(np.float64)

    # Complex synthetic topography (metres above sea level, inspired by highland ridges).
    elev = 1400.0 + _smooth_gaussian_field(
        rr,
        cc,
        [
            (16.0, 48.0, 520.0, 14.0),
            (42.0, 50.0, 390.0, 12.0),
            (24.0, 16.0, 290.0, 11.0),
            (32.0, 32.0, -180.0, 9.0),
        ],
    )
    elev += 45.0 * np.sin(rr / 7.5) * np.cos(cc / 9.0) + rng.normal(0.0, 6.0, size=grid.shape)

    # Synthetic winding river / lake corridor (non-burnable water).
    river_center = 28.0 + 6.0 * np.sin(rr / 11.0)
    water_mask = np.abs(cc - river_center) < 1.3
    # Keep a dry land bridge so ground units and fire corridors remain interesting.
    water_mask[(rr >= 28) & (rr <= 35)] = False
    lake = ((rr - 10.0) ** 2 / 14.0 + (cc - 28.0) ** 2 / 26.0) < 1.0
    water_mask |= lake

    # Synthetic rocky outcrops (high elevation peaks, non-burnable).
    rock_mask = elev > np.percentile(elev, 96.5)
    rock_mask &= ~water_mask

    # Synthetic access road network (connects west-east and north-south near depots).
    road_mask = np.zeros(grid.shape, dtype=bool)
    road_mask[54, 4:60] = True
    road_mask[10, 4:60] = True
    road_mask[10:55, 10] = True
    road_mask[10:55, 52] = True
    road_mask &= ~water_mask

    # Synthetic vegetation fuel load [0, 1].
    fuel = (
        0.52
        + 0.38 * np.sin((rr + 5.0) / 10.0) * np.cos((cc - 8.0) / 12.0)
        + rng.normal(0.0, 0.08, size=grid.shape)
    ) * spec.fuel_density_scale
    fuel = np.clip(fuel, 0.12, 1.0)
    fuel[water_mask | rock_mask] = 0.0
    fuel[road_mask] = np.minimum(fuel[road_mask], 0.18)

    # Synthetic fuel moisture [0, 1] (wetter near water and valleys).
    moisture = spec.base_moisture + 0.14 * np.exp(-np.abs(cc - river_center) / 6.0)
    moisture -= 0.06 * ((elev - elev.min()) / max(1.0, elev.max() - elev.min()))
    moisture += rng.normal(0.0, 0.03, size=grid.shape)
    moisture = np.clip(moisture, 0.05, 0.90)

    # Synthetic high-value asset priority map (e.g., settlements / infrastructure).
    asset = np.zeros(grid.shape, dtype=np.float64)
    for ar, ac, rad in spec.asset_centers:
        asset = np.maximum(asset, np.exp(-((rr - ar) ** 2 + (cc - ac) ** 2) / (2.0 * (rad * 0.65) ** 2)))
    asset[asset < 0.15] = 0.0
    asset[water_mask] = 0.0

    # Ensure ignition front cells are clear & valid.
    for ir, ic in _expand_ignition_fronts(spec.ignitions, grid):
        water_mask[ir, ic] = False
        rock_mask[ir, ic] = False
        fuel[ir, ic] = max(fuel[ir, ic], 0.78)
    for dr, dc in spec.depots:
        water_mask[dr, dc] = False
        rock_mask[dr, dc] = False
        road_mask[dr, dc] = True
        fuel[dr, dc] = 0.0

    return {
        "elevation_m": elev,
        "fuel_load": fuel,
        "moisture": moisture,
        "asset_priority": asset,
        "road_mask": road_mask.astype(np.uint8),
        "water_mask": water_mask.astype(np.uint8),
        "rock_mask": rock_mask.astype(np.uint8),
    }


def _generate_raw_weather_df(
    spec: SyntheticScenarioSpec,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for t in range(spec.n_steps):
        frac = t / max(1, spec.n_steps - 1)
        diurnal = float(np.sin(np.pi * frac))
        wind_spd = max(0.8, spec.base_wind_mps * (0.85 + 0.35 * diurnal) + rng.normal(0.0, 0.9))
        wind_dir = (
            spec.wind_from_start_deg
            + (spec.wind_from_end_deg - spec.wind_from_start_deg) * frac
            + rng.normal(0.0, 7.0)
        ) % 360.0
        temp_c = spec.base_temp_c + 3.0 * diurnal + rng.normal(0.0, 0.8)
        rh = float(np.clip(spec.base_humidity_pct - 6.0 * diurnal + rng.normal(0.0, 2.5), 5.0, 98.0))
        rain = float(rng.uniform(0.2, 2.5)) if rng.random() < spec.rain_probability else 0.0

        # Intentionally emit mixed units so preprocessing pipeline genuinely standardizes them.
        if spec.inject_defects and t % 7 == 3:
            temp_val, temp_unit = temp_c * 9.0 / 5.0 + 32.0, "F"
        else:
            temp_val, temp_unit = temp_c, "C"

        if spec.inject_defects and t % 6 == 2:
            spd_val, spd_unit = wind_spd * 3.6, "km/h"
        elif spec.inject_defects and t % 9 == 4:
            spd_val, spd_unit = wind_spd / 0.514444, "knots"
        else:
            spd_val, spd_unit = wind_spd, "m/s"

        rows.append(
            {
                "step_index": t,
                "timestamp_min": t * 10,
                "wind_speed": round(spd_val, 3),
                "wind_speed_unit": spd_unit,
                "wind_from_deg": round(wind_dir, 2),
                "temperature": round(temp_val, 3),
                "temperature_unit": temp_unit,
                "humidity_pct": round(rh, 2),
                "rainfall_mm": round(rain, 3),
                "source_type": "synthetic",
            }
        )

    df = pd.DataFrame(rows)
    if spec.inject_defects and len(df) >= 12:
        # Inject missing sensor readings.
        df.loc[4, "wind_speed"] = np.nan
        df.loc[9, "temperature"] = np.nan
        df.loc[11, "humidity_pct"] = np.nan
        # Inject physically impossible sensor spikes (outliers).
        df.loc[6, "humidity_pct"] = 145.0
        df.loc[8, "rainfall_mm"] = -3.0
        # Inject duplicate rows (simulating multi-station merge glitches).
        dups = df.iloc[[2, 7]].copy()
        df = pd.concat([df, dups], ignore_index=True)
        # Shuffle order slightly to verify temporal sorting.
        df = df.sample(frac=1.0, random_state=spec.seed_offset).reset_index(drop=True)
    return df


def generate_synthetic_scenario_files(
    output_root: Path | str,
    *,
    scenario_ids: tuple[str, ...] | None = None,
    master_seed: int = 2026,
    grid_spec: GridSpec | None = None,
) -> dict[str, Path]:
    """Write raw SYNTHETIC scenario bundles (with realistic defects) to ``output_root``.

    Returns mapping ``scenario_id -> scenario_dir``.
    """
    grid = grid_spec or GridSpec()
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    ids = scenario_ids or tuple(SCENARIO_CATALOG.keys())

    written: dict[str, Path] = {}
    for sid in ids:
        if sid not in SCENARIO_CATALOG:
            raise KeyError(f"Unknown synthetic scenario_id: {sid!r}")
        spec = SCENARIO_CATALOG[sid]
        rng = RNGManager(master_seed + spec.seed_offset).spawn(f"synthetic_{sid}")
        scen_dir = out_root / sid
        scen_dir.mkdir(parents=True, exist_ok=True)

        layers = _generate_raw_layers(spec, grid, rng)
        if spec.inject_defects:
            # Inject localized missingness and outlier spikes into raw grid rasters.
            elev_raw = layers["elevation_m"].copy()
            elev_raw[12, 14] = np.nan
            elev_raw[25, 30] = np.nan
            elev_raw[40, 20] = 9999.0  # sensor spike
            layers["elevation_m"] = elev_raw

            moist_raw = layers["moisture"].copy()
            moist_raw[18, 22] = np.nan
            moist_raw[33, 41] = 1.8  # invalid > 1.0 spike
            layers["moisture"] = moist_raw

        np.savez_compressed(scen_dir / "raw_layers.npz", **layers)

        weather_df = _generate_raw_weather_df(spec, rng)
        weather_df.to_csv(scen_dir / "raw_weather.csv", index=False)

        meta = {
            "scenario_id": spec.scenario_id,
            "source_type": "synthetic",
            "warning": "SYNTHETIC DATA FOR DEVELOPMENT/TESTING — NOT OFFICIAL OOTY HACKS DATASET",
            "description": spec.description,
            "master_seed": master_seed,
            "seed_offset": spec.seed_offset,
            "grid_spec": {
                "rows": grid.rows,
                "cols": grid.cols,
                "cell_size_m": grid.cell_size_m,
                "step_minutes": grid.step_minutes,
            },
            "n_steps": spec.n_steps,
            "initial_ignitions": [list(pt) for pt in _expand_ignition_fronts(spec.ignitions, grid)],
            "depots": [list(pt) for pt in spec.depots],
            "inject_defects": spec.inject_defects,
        }
        atomic_write_bytes(scen_dir / "metadata.json", canonical_json_bytes(meta))
        written[sid] = scen_dir

    index_payload = {
        "source_type": "synthetic",
        "scenarios": sorted(written.keys()),
        "master_seed": master_seed,
    }
    atomic_write_bytes(out_root / "synthetic_index.json", canonical_json_bytes(index_payload))
    return written


def read_raw_metadata(scenario_dir: Path) -> dict[str, Any]:
    return json.loads((scenario_dir / "metadata.json").read_text(encoding="utf-8"))
