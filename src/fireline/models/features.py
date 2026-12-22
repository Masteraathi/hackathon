"""Leakage-safe, versioned physics-informed feature engineering (v2.0.0).

All 30 features are strictly observable at step t (before step t+1 ignitions occur).
Adds directional wind/slope neighbor-coupling, generic heat-flux proxy,
Magnus-Tetens vapor-pressure deficit (VPD), and effective dry-fuel interactions
with zero access to CA transition constants.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import convolve, maximum_filter

from fireline.core.grid import GridSpec
from fireline.data.schemas import CellState, ScenarioBundle, WeatherStep
from fireline.simulation.state import WildfireState

FEATURE_VERSION = "2.0.0"

FEATURE_NAMES: tuple[str, ...] = (
    # v1 base features (16)
    "fuel_load",
    "moisture",
    "veg_continuity",
    "elevation_norm",
    "slope_mag",
    "dist_to_water_km",
    "dist_to_asset_km",
    "wind_speed_mps",
    "temperature_c",
    "humidity_pct",
    "rainfall_mm",
    "burning_neighbor_frac",
    "max_neighbor_intensity",
    "wind_aligned_burning",
    "uphill_from_burning",
    "retardant",
    # v2 directional neighbor-interaction & atmospheric dryness features (14)
    "orth_burning_count",
    "diag_burning_count",
    "sum_wind_cos_burning",
    "sum_intensity_dist_burning",
    "sum_wind_push_burning",
    "max_wind_push_burning",
    "sum_slope_push_burning",
    "max_joint_wind_slope",
    "log_generic_heat_flux",
    "vapor_pressure_deficit_kpa",
    "effective_dry_fuel",
    "dry_fuel_x_heat_flux",
    "rain_active_flag",
    "retardant_x_fuel",
)

_NEIGHBOR_OFFSETS: tuple[tuple[int, int], ...] = (
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
)

_COUNT_KERNEL = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)


def extract_grid_features(
    state: WildfireState,
    scenario: ScenarioBundle,
    weather: WeatherStep,
    *,
    grid_spec: GridSpec | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(H, W, 30)` feature tensor and `(H, W)` active-frontier mask.

    Candidate mask selects UNBURNED burnable cells with >= 1 burning 8-neighbor.
    """
    grid = grid_spec or GridSpec()
    rows, cols = grid.shape
    burning = (state.fire_state == CellState.BURNING).astype(np.float64)
    intensity = state.intensity.astype(np.float64) * burning

    burning_neighbors = convolve(burning, _COUNT_KERNEL, mode="constant", cval=0.0)
    burning_neighbor_frac = burning_neighbors / 8.0
    max_nb_int = maximum_filter(intensity, size=3, mode="constant", cval=0.0)

    w_dr, w_dc = weather.wind_toward_rc
    w_spd = float(weather.wind_speed_mps)
    elev = scenario.elevation_m

    wind_align = np.full((rows, cols), -1.0, dtype=np.float64)
    uphill_from_burn = np.full((rows, cols), -1.0, dtype=np.float64)
    orth_burn_count = np.zeros((rows, cols), dtype=np.float64)
    diag_burn_count = np.zeros((rows, cols), dtype=np.float64)
    sum_cos_w = np.zeros((rows, cols), dtype=np.float64)
    sum_int_x_dist = np.zeros((rows, cols), dtype=np.float64)
    sum_wind_push = np.zeros((rows, cols), dtype=np.float64)
    max_wind_push = np.full((rows, cols), -1e9, dtype=np.float64)
    sum_slope_push = np.zeros((rows, cols), dtype=np.float64)
    max_joint_ws = np.full((rows, cols), -1e9, dtype=np.float64)
    generic_flux = np.zeros((rows, cols), dtype=np.float64)
    has_nb = np.zeros((rows, cols), dtype=bool)

    for dr, dc in _NEIGHBOR_OFFSETS:
        src_r0, src_r1 = max(0, -dr), rows - max(0, dr)
        src_c0, src_c1 = max(0, -dc), cols - max(0, dc)
        dst_r0, dst_r1 = max(0, dr), rows - max(0, -dr)
        dst_c0, dst_c1 = max(0, dc), cols - max(0, -dc)

        sb = burning[src_r0:src_r1, src_c0:src_c1] > 0.5
        if not sb.any():
            continue

        step_len = math.hypot(dr, dc)
        dist_w = 0.70710678 if step_len > 1.0 else 1.0
        cos_w = float(np.clip((w_dr * dr + w_dc * dc) / step_len, -1.0, 1.0))
        slope_tan = np.clip(
            (elev[dst_r0:dst_r1, dst_c0:dst_c1] - elev[src_r0:src_r1, src_c0:src_c1])
            / (grid.cell_size_m * step_len),
            -1.0,
            1.0,
        )
        si = intensity[src_r0:src_r1, src_c0:src_c1]
        sb_f = sb.astype(np.float64)

        cur_w = wind_align[dst_r0:dst_r1, dst_c0:dst_c1]
        wind_align[dst_r0:dst_r1, dst_c0:dst_c1] = np.where(sb, np.maximum(cur_w, cos_w), cur_w)
        cur_s = uphill_from_burn[dst_r0:dst_r1, dst_c0:dst_c1]
        uphill_from_burn[dst_r0:dst_r1, dst_c0:dst_c1] = np.where(sb, np.maximum(cur_s, slope_tan), cur_s)

        if step_len > 1.0:
            diag_burn_count[dst_r0:dst_r1, dst_c0:dst_c1] += sb_f
        else:
            orth_burn_count[dst_r0:dst_r1, dst_c0:dst_c1] += sb_f

        sum_cos_w[dst_r0:dst_r1, dst_c0:dst_c1] += sb_f * cos_w
        sum_int_x_dist[dst_r0:dst_r1, dst_c0:dst_c1] += sb_f * si * dist_w
        w_push = si * dist_w * w_spd * cos_w
        sum_wind_push[dst_r0:dst_r1, dst_c0:dst_c1] += np.where(sb, w_push, 0.0)
        cur_mw = max_wind_push[dst_r0:dst_r1, dst_c0:dst_c1]
        max_wind_push[dst_r0:dst_r1, dst_c0:dst_c1] = np.where(sb, np.maximum(cur_mw, w_push), cur_mw)
        s_push = si * dist_w * slope_tan
        sum_slope_push[dst_r0:dst_r1, dst_c0:dst_c1] += np.where(sb, s_push, 0.0)
        joint = (w_spd * (cos_w - 1.0) * 0.12 + 3.0 * slope_tan) + math.log(dist_w)
        cur_mj = max_joint_ws[dst_r0:dst_r1, dst_c0:dst_c1]
        max_joint_ws[dst_r0:dst_r1, dst_c0:dst_c1] = np.where(sb, np.maximum(cur_mj, joint), cur_mj)
        # Generic directional heat-flux decay proxy (independent of configured CA constants).
        flux_k = si * dist_w * np.exp(0.10 * w_spd * (cos_w - 1.0) + 2.5 * slope_tan)
        generic_flux[dst_r0:dst_r1, dst_c0:dst_c1] += np.where(sb, flux_k, 0.0)
        has_nb[dst_r0:dst_r1, dst_c0:dst_c1] |= sb

    uphill_from_burn = np.where(has_nb, uphill_from_burn, 0.0)
    max_wind_push = np.where(has_nb, max_wind_push, 0.0)
    max_joint_ws = np.where(has_nb, max_joint_ws, -5.0)

    elev_min = float(elev.min())
    elev_span = max(1.0, float(elev.max() - elev_min))
    elev_norm = (elev - elev_min) / elev_span

    moist = state.moisture.astype(np.float64)
    fuel = scenario.fuel_load
    ret = state.retardant.astype(np.float64)

    # Magnus-Tetens saturation vapor pressure (kPa) -> Vapor Pressure Deficit (VPD).
    temp = float(weather.temperature_c)
    rh = float(weather.humidity_pct)
    es_kpa = 0.6108 * math.exp((17.27 * temp) / (temp + 237.3))
    vpd_kpa = es_kpa * (1.0 - rh / 100.0)

    dry_fuel = fuel * (1.0 - moist)
    log_flux = np.log1p(np.maximum(0.0, generic_flux))
    rain_flag = 1.0 if weather.rainfall_mm > 0.0 else 0.0
    ones = np.ones((rows, cols), dtype=np.float64)

    feat_stack = np.stack(
        [
            fuel,
            moist,
            scenario.veg_continuity,
            elev_norm,
            scenario.slope_mag,
            scenario.dist_to_water_m / 1000.0,
            scenario.dist_to_asset_m / 1000.0,
            ones * w_spd,
            ones * temp,
            ones * rh,
            ones * weather.rainfall_mm,
            burning_neighbor_frac,
            max_nb_int,
            wind_align,
            uphill_from_burn,
            ret,
            orth_burn_count,
            diag_burn_count,
            sum_cos_w,
            sum_int_x_dist,
            sum_wind_push,
            max_wind_push,
            sum_slope_push,
            max_joint_ws,
            log_flux,
            ones * vpd_kpa,
            dry_fuel,
            dry_fuel * log_flux,
            ones * rain_flag,
            ret * fuel,
        ],
        axis=-1,
    )

    candidate_mask = (state.fire_state == CellState.UNBURNED) & (fuel > 0.0) & (burning_neighbors > 0.0)
    return feat_stack.astype(np.float32), candidate_mask
