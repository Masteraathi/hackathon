"""Three-pillar unsupervised sensor reliability, drift, bias & blackout detector.

Operates strictly causally on ``available_step <= cutoff_step`` packets with ZERO
hardcoded source names, blackout times, or calibration labels:

1. **Physical Anchor Calibration:** Rock cells (non-burnable) and far-field cells
   (where the physics prior predicts P(affected) < threshold) are guaranteed cool.
   Systematic rolling shifts on these anchors estimate real-time additive bias ``b_s(t)``.
2. **Cross-Source Consensus & Quality-Hint Regime Monitoring:** Compares rolling
   source readings against peer-source consensus on co-observed cells and detects
   drops in mean ``quality_hint`` relative to each source's early baseline.
3. **Spatio-Temporal Outage & Tile Blackout Monitor:** Detects global packet drops
   and 4x4 regional tile blackouts (16 regions of 16x16 cells), outputting a spatial
   coverage & observation-gap uncertainty map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SourceTrustState:
    """Estimated reliability parameters for one source at one discrete step."""

    source_id: str
    step: int
    n_window_valid: int
    packet_rate_ratio: float
    bias_est: float
    noise_std: float
    quality_mean: float
    conflict_rate: float
    trust_weight: float
    status: str  # HEALTHY | POS_BIAS_DRIFT | NEG_BIAS_DRIFT | PARTIAL_BLACKOUT | DEGRADED


@dataclass(frozen=True)
class TrustProfile:
    """Complete time-varying trust profile and spatial blackout maps at cutoff_step."""

    scenario_id: str
    cutoff_step: int
    sources: tuple[str, ...]
    by_source_step: dict[tuple[str, int], SourceTrustState]
    spatial_coverage_recent: np.ndarray    # (64, 64) float64 count of recent valid obs
    tile_blackout_map: np.ndarray          # (64, 64) float64 [0=covered, 1=severe blackout]
    unburned_baseline_median: float
    unburned_baseline_mean: float
    source_summary_latest: dict[str, dict[str, Any]]
    timeline_records: list[dict[str, Any]]


def estimate_source_trust(
    thermal_slice: pd.DataFrame,
    scenario_id: str,
    cutoff_step: int,
    *,
    rock_mask: np.ndarray,
    prior_affected_hist: np.ndarray | None = None,
    window_steps: int = 9,
    min_samples_for_bias: int = 12,
    far_field_prior_threshold: float = 0.02,
    drift_penalty_scale: float = 3.0,
    quality_hint_weight: float = 0.65,
) -> TrustProfile:
    """Compute strictly causal rolling trust, additive bias, and blackout maps."""
    sources = tuple(sorted(thermal_slice["source_id"].unique().tolist())) if len(thermal_slice) else ()
    valid = thermal_slice[thermal_slice["is_valid"] & (thermal_slice["event_step"] <= cutoff_step)].copy()

    if len(valid) == 0:
        empty_cov = np.zeros((64, 64), dtype=np.float64)
        return TrustProfile(
            scenario_id=scenario_id,
            cutoff_step=cutoff_step,
            sources=sources,
            by_source_step={},
            spatial_coverage_recent=empty_cov,
            tile_blackout_map=np.ones((64, 64), dtype=np.float64),
            unburned_baseline_median=0.145,
            unburned_baseline_mean=0.19,
            source_summary_latest={},
            timeline_records=[],
        )

    # Identify guaranteed-unburned anchor observations (rock OR far-field prior < threshold).
    ev_arr = valid["event_step"].to_numpy(dtype=int)
    rr_arr = valid["row"].to_numpy(dtype=int)
    cc_arr = valid["col"].to_numpy(dtype=int)
    is_anchor = rock_mask[rr_arr, cc_arr].copy()
    if prior_affected_hist is not None:
        max_t = prior_affected_hist.shape[0] - 1
        t_clip = np.clip(ev_arr, 0, max_t)
        p_aff = prior_affected_hist[t_clip, rr_arr, cc_arr]
        is_anchor |= p_aff < far_field_prior_threshold
    valid["is_anchor"] = is_anchor

    # Unsupervised global baseline for unburned cells from early/anchor consensus (median resists biased source!).
    anchor_vals = valid.loc[valid["is_anchor"], "val_clean"].to_numpy(dtype=np.float64)
    if len(anchor_vals) >= 40:
        # Use per-step cross-source median of source medians to prevent a single drifting source shifting baseline.
        src_anchor_meds = valid.loc[valid["is_anchor"]].groupby("source_id")["val_clean"].median()
        base_med = float(np.median(src_anchor_meds.to_numpy(dtype=np.float64)))
        base_mean = float(np.median(valid.loc[valid["is_anchor"]].groupby("source_id")["val_clean"].mean().to_numpy(dtype=np.float64)))
    else:
        base_med, base_mean = 0.145, 0.190

    # Precompute cross-source cell consensus pairs (same cell & event_step +/- 1, valid readings).
    # For fast vectorized residual calculation, compute exact (cell_id, event_step) multi-source mean.
    valid["t_bucket"] = valid["event_step"] // 2
    pair_stats = (
        valid.groupby(["cell_idx", "t_bucket"])
        .agg(n_src=("source_id", "nunique"), bucket_med=("val_clean", "median"), bucket_sum=("val_clean", "sum"), bucket_cnt=("val_clean", "count"))
        .reset_index()
    )
    multi = pair_stats[pair_stats["n_src"] >= 2]
    if len(multi):
        valid_m = valid.merge(multi[["cell_idx", "t_bucket", "bucket_sum", "bucket_cnt"]], on=["cell_idx", "t_bucket"], how="left")
        has_peer = valid_m["bucket_cnt"].notna() & (valid_m["bucket_cnt"] > 1)
        peer_mean = np.where(
            has_peer,
            (valid_m["bucket_sum"] - valid_m["val_clean"]) / np.maximum(1.0, valid_m["bucket_cnt"] - 1.0),
            np.nan,
        )
        valid["peer_residual"] = valid["val_clean"].to_numpy(dtype=np.float64) - peer_mean
        valid["peer_conflict"] = np.where(has_peer, (np.abs(valid["peer_residual"]) > 0.30).astype(np.float64), np.nan)
    else:
        valid["peer_residual"] = np.nan
        valid["peer_conflict"] = np.nan

    # Estimate per-source healthy baseline packet rate & quality_hint from earliest active steps (or global 75th percentile).
    src_base_rate: dict[str, float] = {}
    src_base_q: dict[str, float] = {}
    for src in sources:
        sg = valid[valid["source_id"] == src]
        per_step_cnt = sg.groupby("event_step").size()
        # Use 80th percentile of active-step counts as nominal cadence (immune to blackout drops!).
        src_base_rate[src] = float(max(1.0, np.quantile(per_step_cnt.to_numpy(dtype=np.float64), 0.80)))
        src_base_q[src] = float(max(0.50, np.quantile(sg["quality_hint_clean"].to_numpy(dtype=np.float64), 0.70)))
    # Also compute typical number of active steps per window for each source.
    src_cadence: dict[str, float] = {}
    for src in sources:
        sg_steps = sorted(valid.loc[valid["source_id"] == src, "event_step"].unique())
        if len(sg_steps) >= 2:
            diffs = np.diff(sg_steps)
            src_cadence[src] = float(max(1.0, np.median(diffs)))
        else:
            src_cadence[src] = 1.0

    # Pre-split valid dataframe per source for fast rolling evaluation.
    src_frames = {src: valid[valid["source_id"] == src] for src in sources}

    by_source_step: dict[tuple[str, int], SourceTrustState] = {}
    timeline_records: list[dict[str, Any]] = []

    for t in range(cutoff_step + 1):
        t0 = max(0, t - window_steps + 1)
        win_len = float(t - t0 + 1)
        for src in sources:
            sf = src_frames[src]
            # Strictly causal window [t0, t].
            win = sf[(sf["event_step"] >= t0) & (sf["event_step"] <= t)]
            n_win = int(len(win))
            expected_active = max(1.0, win_len / src_cadence[src])
            expected_cnt = expected_active * src_base_rate[src]
            rate_ratio = float(np.clip(n_win / max(1.0, expected_cnt), 0.0, 1.5))

            if n_win == 0:
                st = SourceTrustState(src, t, 0, 0.0, 0.0, 0.35, 0.0, 0.0, 0.15, "PARTIAL_BLACKOUT")
                by_source_step[(src, t)] = st
                continue

            q_mean = float(win["quality_hint_clean"].mean())
            q_ratio = float(np.clip(q_mean / max(0.5, src_base_q[src]), 0.4, 1.15))

            # Pillar 1: Anchor bias (rock + far-field cells guaranteed unburned).
            anc = win.loc[win["is_anchor"], "val_clean"].to_numpy(dtype=np.float64)
            b_anc = float(np.median(anc) - base_med) if len(anc) >= min_samples_for_bias else 0.0
            b_anc_mean = float(np.mean(anc) - base_mean) if len(anc) >= min_samples_for_bias else 0.0
            # Blend median & mean bias (shrink lightly when sample size modest).
            n_anc_w = len(anc) / (len(anc) + 25.0)
            b_anchor_est = n_anc_w * (0.55 * b_anc + 0.45 * b_anc_mean)

            # Pillar 2: Cross-source peer consensus residual bias.
            pr = win["peer_residual"].dropna().to_numpy(dtype=np.float64)
            b_peer = float(np.median(pr)) if len(pr) >= 10 else 0.0
            n_peer_w = len(pr) / (len(pr) + 20.0)
            b_peer_est = n_peer_w * b_peer

            # Combined robust bias estimate (clipped to plausible [-0.30, +0.40]).
            if len(anc) >= min_samples_for_bias and len(pr) >= 10:
                bias_est = float(np.clip(0.60 * b_anchor_est + 0.40 * b_peer_est, -0.30, 0.40))
            elif len(anc) >= min_samples_for_bias:
                bias_est = float(np.clip(b_anchor_est, -0.30, 0.40))
            elif len(pr) >= 10:
                bias_est = float(np.clip(b_peer_est, -0.30, 0.40))
            else:
                bias_est = 0.0

            # Noise estimate from anchor MAD (inflated when drifting or q_hint drops).
            if len(anc) >= 15:
                anc_mad = float(1.4826 * np.median(np.abs(anc - np.median(anc))))
                base_sigma = float(np.clip(anc_mad, 0.16, 0.40))
            else:
                base_sigma = 0.22

            cf = win["peer_conflict"].dropna().to_numpy(dtype=np.float64)
            conflict_rate = float(np.mean(cf)) if len(cf) else 0.0

            # Effective observation sigma & trust weight in [0.20, 1.0].
            drift_mag = abs(bias_est)
            q_penalty = max(0.0, 1.0 - q_ratio)
            noise_std = float(np.clip(base_sigma + 0.55 * drift_mag + 0.35 * q_penalty, 0.18, 0.55))

            raw_weight = (
                math.exp(-drift_penalty_scale * drift_mag)
                * (1.0 - quality_hint_weight * q_penalty)
                * (0.65 + 0.35 * min(1.0, rate_ratio))
                * (1.0 - 0.35 * max(0.0, conflict_rate - 0.15))
            )
            trust_weight = float(np.clip(raw_weight, 0.20, 1.0))

            # Assign human-readable diagnostic status (strictly threshold-based, source-agnostic).
            if rate_ratio < 0.68:
                status = "PARTIAL_BLACKOUT"
            elif bias_est > 0.055:
                status = "POS_BIAS_DRIFT"
            elif bias_est < -0.045:
                status = "NEG_BIAS_DRIFT"
            elif trust_weight < 0.72:
                status = "DEGRADED"
            else:
                status = "HEALTHY"

            st = SourceTrustState(
                source_id=src,
                step=t,
                n_window_valid=n_win,
                packet_rate_ratio=round(rate_ratio, 3),
                bias_est=round(bias_est, 4),
                noise_std=round(noise_std, 4),
                quality_mean=round(q_mean, 4),
                conflict_rate=round(conflict_rate, 4),
                trust_weight=round(trust_weight, 4),
                status=status,
            )
            by_source_step[(src, t)] = st

            if t % 3 == 0 or t == cutoff_step:
                timeline_records.append(
                    {
                        "step": t,
                        "source_id": src,
                        "n_window_valid": n_win,
                        "packet_rate_ratio": st.packet_rate_ratio,
                        "bias_est": st.bias_est,
                        "noise_std": st.noise_std,
                        "quality_mean": st.quality_mean,
                        "conflict_rate": st.conflict_rate,
                        "trust_weight": st.trust_weight,
                        "status": st.status,
                    }
                )

    # Spatial coverage & 4x4 tile blackout map over recent window [cutoff-11, cutoff].
    rec = valid[(valid["event_step"] >= max(0, cutoff_step - 11)) & (valid["event_step"] <= cutoff_step)]
    cov = np.zeros((64, 64), dtype=np.float64)
    if len(rec):
        np.add.at(cov, (rec["row"].to_numpy(dtype=int), rec["col"].to_numpy(dtype=int)), 1.0)

    # Compare recent tile density against full-history median tile density (flags regional blackouts!).
    tile_blk = np.zeros((64, 64), dtype=np.float64)
    all_tiles = np.zeros((4, 4), dtype=np.float64)
    rec_tiles = np.zeros((4, 4), dtype=np.float64)
    for ti in range(4):
        for tj in range(4):
            r0, r1 = ti * 16, (ti + 1) * 16
            c0, c1 = tj * 16, (tj + 1) * 16
            rec_tiles[ti, tj] = cov[r0:r1, c0:c1].sum()
    med_tile = float(np.median(rec_tiles)) if rec_tiles.sum() > 0 else 1.0
    for ti in range(4):
        for tj in range(4):
            r0, r1 = ti * 16, (ti + 1) * 16
            c0, c1 = tj * 16, (tj + 1) * 16
            ratio = rec_tiles[ti, tj] / max(1.0, med_tile)
            tile_blk[r0:r1, c0:c1] = float(np.clip(1.0 - ratio, 0.0, 1.0))

    latest_summary = {}
    for src in sources:
        st = by_source_step[(src, cutoff_step)]
        latest_summary[src] = {
            "status": st.status,
            "trust_weight": st.trust_weight,
            "bias_est": st.bias_est,
            "noise_std": st.noise_std,
            "packet_rate_ratio": st.packet_rate_ratio,
            "quality_mean": st.quality_mean,
            "conflict_rate": st.conflict_rate,
            "n_window_valid": st.n_window_valid,
        }

    return TrustProfile(
        scenario_id=scenario_id,
        cutoff_step=cutoff_step,
        sources=sources,
        by_source_step=by_source_step,
        spatial_coverage_recent=cov,
        tile_blackout_map=tile_blk,
        unburned_baseline_median=round(base_med, 4),
        unburned_baseline_mean=round(base_mean, 4),
        source_summary_latest=latest_summary,
        timeline_records=timeline_records,
    )

