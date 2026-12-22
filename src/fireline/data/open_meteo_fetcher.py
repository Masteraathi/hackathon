"""Fetch and cache real open terrain (Copernicus DEM GLO-90) and historical weather
(Open-Meteo ERA5 Archive) for the Nilgiris / Ooty region for offline replay.

Provenance & Licensing:
- Elevation: Copernicus DEM GLO-90 (2021), ~90 m DSM via Open-Meteo /v1/elevation.
  DOI: https://doi.org/10.5270/ESA-c5d3d65 (ESA free & open license).
- Weather: Open-Meteo Historical Weather Archive (ERA5 / ERA5-Land, CC BY 4.0).
  Attribution: "Weather data by Open-Meteo.com".
- Non-elevation static tactical layers (fuel proxy, moisture proxy, synthetic road/asset/depot
  placements, and ignition points) are explicitly labeled as ``derived_proxy`` /
  ``synthetic`` in metadata.json — never misrepresented as official survey rasters.

Runtime stays 100% offline: once cached under ``data/real_nilgiris/``, no network
calls are ever required to run preprocessing, training, evaluation, or the dashboard.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from fireline.core.grid import GridSpec
from fireline.core.security import canonical_json_bytes, compute_sha256
from fireline.io.artifact_store import atomic_write_bytes


@dataclass(frozen=True)
class RealSiteSpec:
    scenario_id: str
    region_name: str
    description: str
    center_lat: float
    center_lon: float
    start_date: str         # YYYY-MM-DD (UTC)
    end_date: str           # YYYY-MM-DD (UTC)
    n_steps: int            # 10-min intervals to extract (interpolated from hourly ERA5)
    ignitions: tuple[tuple[int, int], ...]
    depots: tuple[tuple[int, int], ...]
    asset_centers: tuple[tuple[int, int, float], ...]
    base_moisture_bias: float


REAL_SITES: dict[str, RealSiteSpec] = {
    "nilgiris_mudumalai_real": RealSiteSpec(
        scenario_id="nilgiris_mudumalai_real",
        region_name="Mudumalai Tiger Reserve perimeter, Nilgiris (TN)",
        description=(
            "Real Copernicus DEM GLO-90 elevation + real ERA5 historical dry-season weather "
            "(2024-03-11, Open-Meteo) over 6.4×6.4 km in Mudumalai, Nilgiris; fuel/assets/ignitions are explicit proxies."
        ),
        center_lat=11.5850,
        center_lon=76.5550,
        start_date="2024-03-11",
        end_date="2024-03-12",
        n_steps=48,
        ignitions=((38, 18), (37, 18), (39, 18), (38, 17), (38, 19)),
        depots=((56, 8), (8, 56)),
        asset_centers=((26, 40, 4.5), (42, 46, 4.0)),
        base_moisture_bias=0.18,
    ),
    "nilgiris_doddabetta_real": RealSiteSpec(
        scenario_id="nilgiris_doddabetta_real",
        region_name="Doddabetta / Ooty high ridge, Nilgiris (TN)",
        description=(
            "Real Copernicus DEM GLO-90 steep ridge elevation + real ERA5 historical weather "
            "(2024-03-15, Open-Meteo) over 6.4×6.4 km near Doddabetta, Ooty; fuel/assets/ignitions are explicit proxies."
        ),
        center_lat=11.4010,
        center_lon=76.7350,
        start_date="2024-03-15",
        end_date="2024-03-16",
        n_steps=48,
        ignitions=((44, 20), (43, 20), (45, 20), (44, 19), (44, 21)),
        depots=((58, 10), (8, 54)),
        asset_centers=((28, 36, 4.5), (20, 44, 4.0)),
        base_moisture_bias=0.21,
    ),
}


def _grid_lat_lon(site: RealSiteSpec, grid: GridSpec) -> tuple[np.ndarray, np.ndarray]:
    """Generate WGS84 lat/lon coordinates spaced exactly `grid.cell_size_m` apart."""
    # Local equirectangular approximation accurate to sub-metre over 6.4 km.
    m_per_deg_lat = 111132.92
    m_per_deg_lon = 111412.84 * math.cos(math.radians(site.center_lat))

    half_r = (grid.rows - 1) / 2.0
    half_c = (grid.cols - 1) / 2.0
    rows_idx = np.arange(grid.rows, dtype=np.float64)
    cols_idx = np.arange(grid.cols, dtype=np.float64)

    # Row 0 = north edge (highest latitude), row 63 = south edge.
    lats = site.center_lat + (half_r - rows_idx) * (grid.cell_size_m / m_per_deg_lat)
    lons = site.center_lon + (cols_idx - half_c) * (grid.cell_size_m / m_per_deg_lon)
    lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
    return lat_grid, lon_grid


def _fetch_elevation_grid(
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
    *,
    session: requests.Session,
    batch_size: int = 100,
    pause_seconds: float = 1.2,
    stride: int = 4,
) -> np.ndarray:
    """Fetch Copernicus DEM GLO-90 via Open-Meteo (<=100 coords/call) politely.

    Samples a 16x16 native lattice (only 3 API calls per site) and bilinearly
    interpolates to 64x64 via scipy.ndimage.zoom to stay well inside free-tier limits.
    """
    from scipy.ndimage import zoom

    sub_lat = lat_grid[::stride, ::stride]
    sub_lon = lon_grid[::stride, ::stride]
    lats_flat = sub_lat.reshape(-1)
    lons_flat = sub_lon.reshape(-1)
    total = len(lats_flat)
    elev_flat = np.empty(total, dtype=np.float64)

    url = "https://api.open-meteo.com/v1/elevation"
    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        lat_str = ",".join(f"{v:.5f}" for v in lats_flat[start:end])
        lon_str = ",".join(f"{v:.5f}" for v in lons_flat[start:end])
        resp = None
        for attempt in range(5):
            try:
                r = session.get(url, params={"latitude": lat_str, "longitude": lon_str}, timeout=25)
                if r.status_code == 429:
                    time.sleep(2.5 * (attempt + 1))
                    continue
                r.raise_for_status()
                body = r.json()
                if "elevation" not in body:
                    time.sleep(2.5 * (attempt + 1))
                    continue
                resp = body
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        if resp is None or "elevation" not in resp:
            raise RuntimeError(f"Open-Meteo elevation response invalid at batch {start}:{end}.")
        vals = resp["elevation"]
        if len(vals) != (end - start):
            raise RuntimeError(f"Expected {end - start} elevation values, got {len(vals)}.")
        elev_flat[start:end] = np.asarray(vals, dtype=np.float64)
        if pause_seconds > 0 and end < total:
            time.sleep(pause_seconds)

    sub_elev = elev_flat.reshape(sub_lat.shape)
    return zoom(sub_elev, zoom=(lat_grid.shape[0] / sub_elev.shape[0], lat_grid.shape[1] / sub_elev.shape[1]), order=1)


def _fetch_hourly_weather(site: RealSiteSpec, *, session: requests.Session) -> pd.DataFrame:
    """Fetch real ERA5 hourly weather from Open-Meteo Archive API (wind in m/s)."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": f"{site.center_lat:.5f}",
        "longitude": f"{site.center_lon:.5f}",
        "start_date": site.start_date,
        "end_date": site.end_date,
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
    }
    r = session.get(url, params=params, timeout=25)
    r.raise_for_status()
    payload = r.json()
    hourly = payload["hourly"]
    df = pd.DataFrame(
        {
            "time_utc": pd.to_datetime(hourly["time"], utc=True),
            "temperature_c": hourly["temperature_2m"],
            "humidity_pct": hourly["relative_humidity_2m"],
            "rainfall_mm": hourly["precipitation"],
            "wind_speed_mps": hourly["wind_speed_10m"],
            "wind_from_deg": hourly["wind_direction_10m"],
        }
    )
    return df


def _interpolate_weather_to_10min(df_hourly: pd.DataFrame, n_steps: int, *, start_hour_idx: int = 7) -> pd.DataFrame:
    """Interpolate real hourly ERA5 weather linearly to 10-minute intervals.

    Uses circular (sin/cos) interpolation for wind direction so 359° -> 1° wraps cleanly.
    Starts at ``start_hour_idx`` (07:00 UTC = 12:30 IST daytime peak burning window).
    """
    t_hr = np.arange(len(df_hourly), dtype=np.float64)
    target_t = start_hour_idx + np.arange(n_steps, dtype=np.float64) / 6.0
    target_t = np.clip(target_t, 0.0, len(df_hourly) - 1.0)

    temp = np.interp(target_t, t_hr, df_hourly["temperature_c"].to_numpy(dtype=np.float64))
    rh = np.interp(target_t, t_hr, df_hourly["humidity_pct"].to_numpy(dtype=np.float64))
    # Hourly precip divided by 6 gives 10-min equivalent rainfall.
    rain = np.interp(target_t, t_hr, df_hourly["rainfall_mm"].to_numpy(dtype=np.float64)) / 6.0
    wspd = np.interp(target_t, t_hr, df_hourly["wind_speed_mps"].to_numpy(dtype=np.float64))

    wdir_rad = np.deg2rad(df_hourly["wind_from_deg"].to_numpy(dtype=np.float64))
    sin_i = np.interp(target_t, t_hr, np.sin(wdir_rad))
    cos_i = np.interp(target_t, t_hr, np.cos(wdir_rad))
    wdir_deg = (np.rad2deg(np.arctan2(sin_i, cos_i))) % 360.0

    base_time = df_hourly["time_utc"].iloc[start_hour_idx]
    timestamps = [base_time + pd.Timedelta(minutes=10 * i) for i in range(n_steps)]

    return pd.DataFrame(
        {
            "step_index": np.arange(n_steps, dtype=int),
            "timestamp_min": np.arange(n_steps, dtype=int) * 10,
            "timestamp_utc": [ts.isoformat() for ts in timestamps],
            "wind_speed": np.round(wspd, 3),
            "wind_speed_unit": "m/s",
            "wind_from_deg": np.round(wdir_deg, 2),
            "temperature": np.round(temp, 3),
            "temperature_unit": "C",
            "humidity_pct": np.round(rh, 2),
            "rainfall_mm": np.round(rain, 4),
            "source_type": "open_meteo_era5_interpolated_10min",
        }
    )


def _derive_terrain_proxy_layers(
    site: RealSiteSpec,
    elev: np.ndarray,
    grid: GridSpec,
) -> dict[str, np.ndarray]:
    """Derive explicit, physically motivated proxy layers for un-sourced tactical fields."""
    rr, cc = np.mgrid[0 : grid.rows, 0 : grid.cols].astype(np.float64)
    dz_dr, dz_dc = np.gradient(elev, grid.cell_size_m)
    slope = np.hypot(dz_dr, dz_dc)
    elev_norm = (elev - elev.min()) / max(1.0, float(elev.max() - elev.min()))

    # Fuel proxy: lower/mid elevation forested slopes hold denser fuel than bare rocky ridges.
    fuel = np.clip(0.86 - 0.30 * np.clip(slope, 0.0, 1.0) - 0.14 * elev_norm, 0.25, 0.96)
    rock_mask = slope > 0.85
    # Local valley floor proxy for seasonal stream/moisture retention (no fake lake).
    water_mask = np.zeros(grid.shape, dtype=bool)
    fuel[rock_mask] = 0.0

    # Moisture proxy: slightly wetter in lower sheltered valleys, drier on exposed upper ridges.
    moisture = np.clip(site.base_moisture_bias + 0.10 * (1.0 - elev_norm) - 0.04 * np.clip(slope, 0.0, 1.0), 0.10, 0.60)

    # Explicit perimeter access road proxy crossing near depots for routing tests.
    road_mask = np.zeros(grid.shape, dtype=bool)
    road_mask[56, 6:58] = True
    road_mask[8, 6:58] = True
    road_mask[8:57, 8] = True
    road_mask[8:57, 54] = True
    fuel[road_mask] = np.minimum(fuel[road_mask], 0.20)

    asset = np.zeros(grid.shape, dtype=np.float64)
    for ar, ac, rad in site.asset_centers:
        asset = np.maximum(asset, np.exp(-((rr - ar) ** 2 + (cc - ac) ** 2) / (2.0 * (rad * 0.65) ** 2)))
    asset[asset < 0.15] = 0.0

    for ir, ic in site.ignitions:
        rock_mask[ir, ic] = False
        fuel[ir, ic] = max(fuel[ir, ic], 0.78)
    for dr, dc in site.depots:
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


def fetch_and_cache_real_sites(
    output_root: Path | str,
    *,
    site_ids: tuple[str, ...] | None = None,
    grid_spec: GridSpec | None = None,
) -> dict[str, Path]:
    """Download real Open-Meteo elevation + ERA5 weather and cache locally offline."""
    grid = grid_spec or GridSpec()
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    ids = site_ids or tuple(REAL_SITES.keys())
    written: dict[str, Path] = {}

    with requests.Session() as session:
        session.headers.update({"User-Agent": "THE-FIRELINE-OotyHacks2026/1.0 (non-commercial research)"})
        for sid in ids:
            site = REAL_SITES[sid]
            sdir = out_root / sid
            sdir.mkdir(parents=True, exist_ok=True)

            lat_grid, lon_grid = _grid_lat_lon(site, grid)
            elev = _fetch_elevation_grid(lat_grid, lon_grid, session=session)
            df_hourly = _fetch_hourly_weather(site, session=session)
            df_10min = _interpolate_weather_to_10min(df_hourly, site.n_steps, start_hour_idx=7)

            layers = _derive_terrain_proxy_layers(site, elev, grid)
            np.savez_compressed(sdir / "raw_layers.npz", **layers)
            df_hourly.to_csv(sdir / "raw_weather_hourly_era5.csv", index=False)
            df_10min.to_csv(sdir / "raw_weather.csv", index=False)

            meta: dict[str, Any] = {
                "scenario_id": site.scenario_id,
                "region_name": site.region_name,
                "source_type": "hybrid_real_dem_era5",
                "description": site.description,
                "attribution": {
                    "elevation": "Copernicus DEM GLO-90 (2021) via Open-Meteo.com; DOI: https://doi.org/10.5270/ESA-c5d3d65",
                    "weather": "Weather data by Open-Meteo.com (ERA5 Historical Archive, CC BY 4.0)",
                },
                "layer_provenance": {
                    "elevation_m": "real_copernicus_dem_glo90_16x16_bilinear_64x64",
                    "weather": "real_era5_hourly_interpolated_10min",
                    "fuel_load": "terrain_derived_proxy",
                    "moisture": "terrain_derived_proxy",
                    "asset_priority": "synthetic_tactical_overlay",
                    "road_mask": "synthetic_tactical_overlay",
                    "initial_ignitions": "synthetic_scenario_trigger",
                    "depots": "synthetic_tactical_overlay",
                },
                "bbox_wgs84": {
                    "lat_min": round(float(lat_grid.min()), 6),
                    "lat_max": round(float(lat_grid.max()), 6),
                    "lon_min": round(float(lon_grid.min()), 6),
                    "lon_max": round(float(lon_grid.max()), 6),
                    "center_lat": site.center_lat,
                    "center_lon": site.center_lon,
                },
                "elevation_stats_m": {
                    "min": round(float(elev.min()), 2),
                    "max": round(float(elev.max()), 2),
                    "mean": round(float(elev.mean()), 2),
                },
                "date_window_utc": f"{site.start_date} to {site.end_date}",
                "grid_spec": {
                    "rows": grid.rows,
                    "cols": grid.cols,
                    "cell_size_m": grid.cell_size_m,
                    "step_minutes": grid.step_minutes,
                },
                "n_steps": site.n_steps,
                "initial_ignitions": [list(pt) for pt in site.ignitions],
                "depots": [list(pt) for pt in site.depots],
                "sha256": {
                    "raw_layers.npz": compute_sha256(sdir / "raw_layers.npz"),
                    "raw_weather.csv": compute_sha256(sdir / "raw_weather.csv"),
                    "raw_weather_hourly_era5.csv": compute_sha256(sdir / "raw_weather_hourly_era5.csv"),
                },
            }
            atomic_write_bytes(sdir / "metadata.json", canonical_json_bytes(meta))
            written[sid] = sdir

    atomic_write_bytes(
        out_root / "real_index.json",
        canonical_json_bytes({"source_type": "hybrid_real_dem_era5", "scenarios": sorted(written.keys())}),
    )
    return written
