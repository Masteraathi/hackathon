"""Robust causal weather filtering, unit-circle geometric median, and wind-shift detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

WindConvention = Literal["img_met", "met_std", "xy_math"]


@dataclass(frozen=True)
class WeatherEstimate:
    """Reconstructed atmospheric state at one discrete 10-minute step."""

    step: int
    wind_speed_mps: float
    wind_from_deg: float
    temp_c: float
    humidity_pct: float
    n_valid_stations: int
    ws_std_mps: float
    wd_spread_deg: float
    shift_detected: bool
    stale_steps: int


@dataclass(frozen=True)
class WeatherTimeline:
    """Full causal weather trajectory from step 0 to cutoff_step."""

    scenario_id: str
    cutoff_step: int
    estimates: tuple[WeatherEstimate, ...]
    wind_speed: np.ndarray          # (cutoff_step + 1,) float64
    wind_from_deg: np.ndarray       # (cutoff_step + 1,) float64 [0, 360)
    temp_c: np.ndarray              # (cutoff_step + 1,) float64
    humidity_pct: np.ndarray        # (cutoff_step + 1,) float64
    shift_steps: tuple[int, ...]
    outage_steps: tuple[int, ...]
    last_observed_step: int
    mean_station_count: float


def circular_diff_deg(a_deg: float, b_deg: float) -> float:
    """Signed shortest angular difference (a - b) in [-180, 180)."""
    return ((a_deg - b_deg + 180.0) % 360.0) - 180.0


def circular_geometric_median_deg(angles_deg: np.ndarray, *, max_iter: int = 25) -> tuple[float, float]:
    """Robust Weiszfeld geometric median on the unit circle.

    Returns ``(median_angle_deg in [0, 360), circular_dispersion_deg)``.
    """
    valid = angles_deg[np.isfinite(angles_deg)]
    if len(valid) == 0:
        return (90.0, 45.0)
    if len(valid) == 1:
        return (float(valid[0] % 360.0), 15.0)

    rad = np.deg2rad(valid)
    pts = np.column_stack([np.cos(rad), np.sin(rad)])
    mu = pts.mean(axis=0)
    norm = float(np.linalg.norm(mu))
    est = mu / norm if norm > 1e-8 else pts[0].copy()

    for _ in range(max_iter):
        diff = pts - est
        dists = np.linalg.norm(diff, axis=1)
        dists = np.maximum(dists, 1e-6)
        w = 1.0 / dists
        nxt = (pts * w[:, None]).sum(axis=0) / w.sum()
        n2 = float(np.linalg.norm(nxt))
        if n2 < 1e-8:
            break
        nxt = nxt / n2
        if np.linalg.norm(nxt - est) < 1e-6:
            est = nxt
            break
        est = nxt

    med_deg = float((np.rad2deg(np.arctan2(est[1], est[0])) + 360.0) % 360.0)
    # Robust circular MAD in degrees.
    ang_devs = np.abs(np.array([circular_diff_deg(float(a), med_deg) for a in valid]))
    spread_deg = float(np.clip(1.4826 * np.median(ang_devs), 5.0, 90.0))
    return (med_deg, spread_deg)


def robust_scalar_median(values: np.ndarray, fallback: float, min_val: float, max_val: float) -> tuple[float, float]:
    """MAD-trimmed robust median + robust scale estimate."""
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return (fallback, 0.0)
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    if len(v) >= 5 and mad > 1e-6:
        sigma = 1.4826 * mad
        keep = np.abs(v - med) <= 3.0 * sigma
        if keep.any():
            med = float(np.median(v[keep]))
            sigma = float(np.std(v[keep])) if keep.sum() > 1 else sigma
    else:
        sigma = float(np.std(v)) if len(v) > 1 else 0.0
    return (float(np.clip(med, min_val, max_val)), sigma)


def wind_from_deg_to_toward_rc(
    wind_from_deg: float,
    convention: WindConvention = "img_met",
) -> tuple[float, float]:
    """Convert meteorological ``wind_from_deg`` to unit vector ``(dr, dc)`` wind blows TOWARD.

    Empirical verification on CAL01 (PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip):
    - ``img_met`` (verified best: IoU 0.785, Brier 0.049 vs 0.088 for met_std):
      grid ``row = y_m/100`` increases southward, ``col = x_m/100`` increases eastward,
      so wind_to angle ``wt = (wind_from_deg + 180) % 360`` maps to
      ``(dr = +cos(wt), dc = +sin(wt))``.
    - ``met_std`` and ``xy_math`` are retained solely for ablation comparisons.
    """
    rad_wt = math.radians((wind_from_deg + 180.0) % 360.0)
    if convention == "img_met":
        return (math.cos(rad_wt), math.sin(rad_wt))
    if convention == "met_std":
        return (-math.cos(rad_wt), math.sin(rad_wt))
    if convention == "xy_math":
        return (math.sin(rad_wt), math.cos(rad_wt))
    raise ValueError(f"Unknown wind convention: {convention!r}")


def reconstruct_weather_timeline(
    weather_slice: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
    *,
    shift_detect_deg: float = 38.0,
    ewma_alpha_steady: float = 0.45,
    ewma_alpha_shift: float = 0.90,
    ref_weather: pd.DataFrame | None = None,
) -> WeatherTimeline:
    """Reconstruct strictly causal weather timeline [0..cutoff_step] with wind-shift snapping."""
    # Climatological fallback from core_reference/weather.csv (never leaks future scenario packets).
    fb_ws, fb_wd, fb_t, fb_h = 7.0, 75.0, 24.0, 45.0
    if ref_weather is not None and len(ref_weather):
        r0 = ref_weather[ref_weather["hour"] == 0]
        if len(r0):
            fb_ws = float(r0["ws_mps"].dropna().median())
            fb_wd, _ = circular_geometric_median_deg(r0["wind_from_deg"].dropna().to_numpy(dtype=np.float64))
            fb_t = float(r0["temp_c"].dropna().median())
            fb_h = float(r0["humidity_pct"].dropna().median())

    obs_by_step: dict[int, tuple[float, float, float, float, int, float, float]] = {}
    station_counts: list[int] = []

    if len(weather_slice):
        # Safety invariant: never inspect event_step > cutoff_step.
        ws_valid = weather_slice[weather_slice["event_step"] <= cutoff_step]
        for step, grp in ws_valid.groupby("event_step"):
            s_int = int(step)
            n_st = int(len(grp))
            station_counts.append(n_st)
            ws_vals = grp["ws_mps_clean"].to_numpy(dtype=np.float64)
            wd_vals = grp["wind_from_deg_clean"].to_numpy(dtype=np.float64)
            t_vals = grp["temp_c_clean"].to_numpy(dtype=np.float64)
            h_vals = grp["humidity_pct_clean"].to_numpy(dtype=np.float64)

            ws_med, ws_std = robust_scalar_median(ws_vals, fb_ws, 0.0, 35.0)
            wd_med, wd_spread = circular_geometric_median_deg(wd_vals) if np.isfinite(wd_vals).any() else (fb_wd, 45.0)
            t_med, _ = robust_scalar_median(t_vals, fb_t, -10.0, 55.0)
            h_med, _ = robust_scalar_median(h_vals, fb_h, 0.0, 100.0)
            obs_by_step[s_int] = (ws_med, wd_med, t_med, h_med, n_st, ws_std, wd_spread)

    obs_steps = sorted(obs_by_step.keys())
    mean_st = float(np.mean(station_counts)) if station_counts else 0.0
    outage_steps: list[int] = []
    shift_steps: list[int] = []

    # Build piecewise-regime-aware circular smoothed estimates at observed steps.
    smooth_obs: dict[int, tuple[float, float, float, float, int, float, float, bool]] = {}
    prev_ws, prev_wd, prev_t, prev_h = fb_ws, fb_wd, fb_t, fb_h
    initialized = False

    for s in obs_steps:
        ws_m, wd_m, t_m, h_m, n_st, ws_std, wd_spread = obs_by_step[s]
        if mean_st > 0 and n_st < 0.80 * mean_st:
            outage_steps.append(s)

        if not initialized:
            cur_ws, cur_wd, cur_t, cur_h = ws_m, wd_m, t_m, h_m
            shifted = False
            initialized = True
        else:
            d_ang = abs(circular_diff_deg(wd_m, prev_wd))
            shifted = d_ang >= shift_detect_deg
            if shifted:
                shift_steps.append(s)
            alpha = ewma_alpha_shift if shifted else ewma_alpha_steady
            # Circular EWMA for wind direction (snaps cleanly on shift!).
            vx = (1.0 - alpha) * math.cos(math.radians(prev_wd)) + alpha * math.cos(math.radians(wd_m))
            vy = (1.0 - alpha) * math.sin(math.radians(prev_wd)) + alpha * math.sin(math.radians(wd_m))
            cur_wd = (math.degrees(math.atan2(vy, vx)) + 360.0) % 360.0
            cur_ws = (1.0 - alpha) * prev_ws + alpha * ws_m
            cur_t = (1.0 - alpha) * prev_t + alpha * t_m
            cur_h = (1.0 - alpha) * prev_h + alpha * h_m

        smooth_obs[s] = (cur_ws, cur_wd, cur_t, cur_h, n_st, ws_std, wd_spread, shifted)
        prev_ws, prev_wd, prev_t, prev_h = cur_ws, cur_wd, cur_t, cur_h

    # Interpolate across every step 0..cutoff_step WITHOUT smoothing across detected wind shifts.
    estimates: list[WeatherEstimate] = []
    ws_arr = np.zeros(cutoff_step + 1, dtype=np.float64)
    wd_arr = np.zeros(cutoff_step + 1, dtype=np.float64)
    t_arr = np.zeros(cutoff_step + 1, dtype=np.float64)
    h_arr = np.zeros(cutoff_step + 1, dtype=np.float64)

    shift_set = set(shift_steps)
    last_obs = obs_steps[-1] if obs_steps else -1

    for t in range(cutoff_step + 1):
        if t in smooth_obs:
            ws_v, wd_v, t_v, h_v, n_st, ws_sd, wd_sp, sh = smooth_obs[t]
            est = WeatherEstimate(t, ws_v, wd_v, t_v, h_v, n_st, ws_sd, wd_sp, sh, 0)
        elif not obs_steps:
            est = WeatherEstimate(t, fb_ws, fb_wd, fb_t, fb_h, 0, 1.5, 40.0, False, t + 1)
        elif t < obs_steps[0]:
            s0 = obs_steps[0]
            ws_v, wd_v, t_v, h_v, n_st, ws_sd, wd_sp, _ = smooth_obs[s0]
            est = WeatherEstimate(t, ws_v, wd_v, t_v, h_v, 0, ws_sd, wd_sp, False, s0 - t)
        elif t > obs_steps[-1]:
            sl = obs_steps[-1]
            ws_v, wd_v, t_v, h_v, n_st, ws_sd, wd_sp, _ = smooth_obs[sl]
            est = WeatherEstimate(t, ws_v, wd_v, t_v, h_v, 0, ws_sd, wd_sp, False, t - sl)
        else:
            # Find bracketing observed steps.
            lo = max(s for s in obs_steps if s < t)
            hi = min(s for s in obs_steps if s > t)
            vlo = smooth_obs[lo]
            vhi = smooth_obs[hi]
            if hi in shift_set:
                # Hold pre-shift regime until shift step arrives (prevents smearing!).
                est = WeatherEstimate(t, vlo[0], vlo[1], vlo[2], vlo[3], 0, vlo[5], vlo[6], False, t - lo)
            else:
                frac = (t - lo) / float(hi - lo)
                d_ang = circular_diff_deg(vhi[1], vlo[1])
                wd_v = (vlo[1] + frac * d_ang) % 360.0
                ws_v = vlo[0] + frac * (vhi[0] - vlo[0])
                t_v = vlo[2] + frac * (vhi[2] - vlo[2])
                h_v = vlo[3] + frac * (vhi[3] - vlo[3])
                est = WeatherEstimate(t, ws_v, wd_v, t_v, h_v, 0, 0.5 * (vlo[5] + vhi[5]), 0.5 * (vlo[6] + vhi[6]), False, min(t - lo, hi - t))

        estimates.append(est)
        ws_arr[t] = est.wind_speed_mps
        wd_arr[t] = est.wind_from_deg
        t_arr[t] = est.temp_c
        h_arr[t] = est.humidity_pct

    return WeatherTimeline(
        scenario_id=scenario_id,
        cutoff_step=cutoff_step,
        estimates=tuple(estimates),
        wind_speed=ws_arr,
        wind_from_deg=wd_arr,
        temp_c=t_arr,
        humidity_pct=h_arr,
        shift_steps=tuple(shift_steps),
        outage_steps=tuple(outage_steps),
        last_observed_step=last_obs,
        mean_station_count=round(mean_st, 2),
    )


def summarize_weather_timeline(wt: WeatherTimeline) -> dict[str, Any]:
    """Serializable diagnostic summary of reconstructed weather and wind shifts."""
    cur = wt.estimates[-1]
    return {
        "scenario_id": wt.scenario_id,
        "cutoff_step": wt.cutoff_step,
        "last_observed_step": wt.last_observed_step,
        "stale_steps": int(cur.stale_steps),
        "current_wind_speed_mps": round(float(cur.wind_speed_mps), 2),
        "current_wind_from_deg": round(float(cur.wind_from_deg), 1),
        "current_temp_c": round(float(cur.temp_c), 2),
        "current_humidity_pct": round(float(cur.humidity_pct), 2),
        "current_wd_spread_deg": round(float(cur.wd_spread_deg), 1),
        "detected_wind_shifts": [
            {
                "step": int(s),
                "from_deg": round(float(wt.wind_from_deg[max(0, s - 1)]), 1),
                "to_deg": round(float(wt.wind_from_deg[s]), 1),
                "delta_deg": round(abs(circular_diff_deg(float(wt.wind_from_deg[s]), float(wt.wind_from_deg[max(0, s - 1)]))), 1),
            }
            for s in wt.shift_steps
        ],
        "outage_steps": [int(s) for s in wt.outage_steps],
        "mean_station_count": wt.mean_station_count,
    }
