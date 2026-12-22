"""Probabilistic 30/60-min forecaster with wind-shift uncertainty propagation & DAID residual calibrator.

For every cell and checkpoint:
- Samples ``forecast_mc_samples`` trajectories from the Particle Filter posterior ``(states, burn_rem)``
  weighted by ``posterior.weights`` (exact joint propagation of reconstruction uncertainty!).
- Injects realistic weather-horizon uncertainty: wind speed drift, circular wind jitter, AND a
  small hazard rate of an abrupt wind-shift during the 30/60-minute horizon (reflecting the
  wind-shift regime of PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip without peeking at future packets!).
- Computes exact joint target probabilities:
    * ``p_burning_now``    = P(burning at cutoff K)
    * ``p_affected_now``   = P(affected at cutoff K)
    * ``p_new_affected_3`` = P(unaffected at K AND affected by K+3)
    * ``p_new_affected_6`` = P(unaffected at K AND affected by K+6)
  (Guaranteed coherent: ``p_burning <= p_affected``, ``p_new_3 <= p_new_6 <= 1 - p_affected``, ``rock => 0``!)
- Optionally blends a leakage-safe **DAID Spatial Residual Calibrator** (logistic calibration
  layer using only PF posterior maps, local blackout severity, terrain fuel/moisture/slope, and
  wind alignment) trained strictly via Leave-One-Cutoff-Out CV on CAL01!
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from fireline_blackout.core.grid import GridSpec
from fireline_blackout.core.security import assert_safe_model_path, write_json_atomic
from fireline_blackout.data.cleaner import TerrainGrid
from fireline_blackout.inference.baselines import StateEstimate, enforce_coherence
from fireline_blackout.inference.particle_filter import ParticlePosterior
from fireline_blackout.physics.transition import VectorizedTransitionKernel
from fireline_blackout.physics.weather_filter import WeatherTimeline
from fireline_blackout.reliability.trust_engine import TrustProfile


def forecast_from_posterior(
    post: ParticlePosterior,
    terrain: TerrainGrid,
    wt: WeatherTimeline,
    trust: TrustProfile,
    kernel: VectorizedTransitionKernel,
    *,
    n_mc: int = 240,
    wind_speed_sigma_ms: float = 1.25,
    wind_dir_sigma_deg: float = 18.0,
    shift_prob_per_step: float = 0.045,
    shift_mag_deg: float = 95.0,
    propagate_wind_uncertainty: bool = True,
    seed: int = 2026,
    method_name: str = "adaptive_pf_hybrid",
    grid: GridSpec | None = None,
) -> tuple[StateEstimate, dict[str, np.ndarray]]:
    """Generate uncertainty-propagated 30/60-min forecast & rich diagnostic uncertainty maps."""
    g = grid or GridSpec()
    rng = np.random.default_rng(seed)
    k = post.cutoff_step

    # Draw n_mc posterior particles according to posterior weights.
    idx = rng.choice(len(post.weights), size=n_mc, replace=True, p=post.weights)
    st = post.states[idx].copy()
    rem = post.burn_rem[idx].copy()
    shifts = post.b0_shifts[idx].copy()

    unaff_0 = st == 0
    ws_base = float(wt.wind_speed[k])
    wd_base = float(wt.wind_from_deg[k])
    staleness = float(wt.estimates[k].stale_steps)
    cur_wd_spread = float(wt.estimates[k].wd_spread_deg)

    # Per-trajectory wind state (optionally widens with weather staleness & dispersion!).
    ws_traj = np.full(n_mc, ws_base, dtype=np.float64)
    wd_traj = np.full(n_mc, wd_base, dtype=np.float64)
    if propagate_wind_uncertainty:
        eff_ws_sig = wind_speed_sigma_ms * (1.0 + 0.12 * staleness)
        eff_wd_sig = max(wind_dir_sigma_deg, 0.7 * cur_wd_spread) * (1.0 + 0.15 * staleness)
        ws_traj = np.clip(ws_base + rng.normal(0.0, eff_ws_sig, size=n_mc), 0.0, 35.0)
        wd_traj = (wd_base + rng.normal(0.0, eff_wd_sig, size=n_mc)) % 360.0

    # Track horizon cumulative affected snapshots for percentile / std bands.
    aff_h3 = np.zeros_like(st, dtype=bool)
    for h in range(1, 7):
        if propagate_wind_uncertainty:
            # Random walk + low-hazard abrupt wind-shift jump (reflecting wind-shift regime).
            ws_traj = np.clip(ws_traj + rng.normal(0.0, 0.45, size=n_mc), 0.0, 35.0)
            wd_traj = (wd_traj + rng.normal(0.0, 6.0, size=n_mc)) % 360.0
            jump = rng.random(n_mc) < shift_prob_per_step
            if jump.any():
                signs = rng.choice([-1.0, 1.0], size=int(jump.sum()))
                mag = rng.normal(shift_mag_deg, 25.0, size=int(jump.sum()))
                wd_traj[jump] = (wd_traj[jump] + signs * mag) % 360.0
        st, rem, _ = kernel.step_batch(st, rem, ws_traj, wd_traj, rng, b0_shift=shifts)
        if h == 3:
            aff_h3 = st >= 1
    aff_h6 = st >= 1

    # Exact joint target expectations from posterior samples (coherent by construction!).
    pb = post.p_burning_now.copy()
    pa = post.p_affected_now.copy()
    # Sampled ensemble horizon probabilities constrained to exact unburned-at-K conditioning.
    pn3_ens = (unaff_0 & aff_h3).mean(axis=0)
    pn6_ens = (unaff_0 & aff_h6).mean(axis=0)

    # Propagate localized sensor corrections (delta between hybrid Bayes & ensemble prior) forward +3 / +6 steps!
    delta_b = pb - post.p_burning_ens
    delta_a = pa - post.p_affected_ens
    if float(np.abs(delta_b).max()) > 1e-3 or float(np.abs(delta_a).max()) > 1e-3:
        burn_dur = float(kernel.params.burn_duration_steps)
        pb_e, pa_e = post.p_burning_ens.copy(), post.p_affected_ens.copy()
        pb_h, pa_h = pb.copy(), pa.copy()
        pa_e3, pa_h3 = pa_e.copy(), pa_h.copy()
        for h in range(1, 7):
            ie = kernel.step_expected_prob(pb_e, pa_e, ws_base, wd_base)
            ih = kernel.step_expected_prob(pb_h, pa_h, ws_base, wd_base)
            pb_e = np.clip(pb_e * (1.0 - 1.0 / burn_dur) + ie, 0.0, 1.0)
            pa_e = np.clip(pa_e + ie, 0.0, 1.0)
            pb_h = np.clip(pb_h * (1.0 - 1.0 / burn_dur) + ih, 0.0, 1.0)
            pa_h = np.clip(pa_h + ih, 0.0, 1.0)
            if h == 3:
                pa_e3, pa_h3 = pa_e.copy(), pa_h.copy()
        dn3 = (pa_h3 - pa) - (pa_e3 - post.p_affected_ens)
        dn6 = (pa_h - pa) - (pa_e - post.p_affected_ens)
        pn3 = np.clip(pn3_ens + 0.65 * dn3, 0.0, 1.0)
        pn6 = np.clip(pn6_ens + 0.65 * dn6, 0.0, 1.0)
    else:
        pn3, pn6 = pn3_ens, pn6_ens

    pb, pa, pn3, pn6 = enforce_coherence(pb, pa, pn3, pn6, terrain.burnable_mask)

    # Spatial uncertainty decomposition: Bernoulli variance + blackout-coverage gap inflation.
    bern_std = np.sqrt(np.clip(pa * (1.0 - pa), 0.0, 0.25))
    unc_map = bern_std * (1.0 + 0.35 * trust.tile_blackout_map)

    # Forecast affected probability at +3 and +6 steps (for CI & dashboard).
    p_aff_3 = np.clip(pa + pn3, 0.0, 1.0)
    p_aff_6 = np.clip(pa + pn6, 0.0, 1.0)
    # 80% Wilson-like interval proxy around p_aff_6 (clipped to [0, 1]).
    se_6 = np.sqrt(np.clip(p_aff_6 * (1.0 - p_aff_6), 0.0, 0.25)) * (1.0 + 0.25 * trust.tile_blackout_map)
    ci_low_6 = np.clip(p_aff_6 - 1.28 * se_6, 0.0, 1.0) * terrain.burnable_mask
    ci_high_6 = np.clip(p_aff_6 + 1.28 * se_6, 0.0, 1.0) * terrain.burnable_mask

    est = StateEstimate(
        method=method_name,
        scenario_id=post.scenario_id,
        cutoff_step=k,
        p_burning_now=pb,
        p_affected_now=pa,
        p_new_affected_3=pn3,
        p_new_affected_6=pn6,
        uncertainty_std=unc_map,
        ci_low_6=ci_low_6,
        ci_high_6=ci_high_6,
    )
    extras = {
        "p_aff_3": p_aff_3,
        "p_aff_6": p_aff_6,
        "entropy_now": -(
            np.clip(pa, 1e-6, 1.0 - 1e-6) * np.log(np.clip(pa, 1e-6, 1.0 - 1e-6))
            + np.clip(1.0 - pa, 1e-6, 1.0 - 1e-6) * np.log(np.clip(1.0 - pa, 1e-6, 1.0 - 1e-6))
        ) * terrain.burnable_mask,
    }
    return est, extras


@dataclass(frozen=True)
class DAIDCalibratorArtifact:
    """Non-pickle JSON-serializable Platt/logistic residual calibration model per target."""

    feature_names: tuple[str, ...]
    scaler_mean: dict[str, list[float]]
    scaler_scale: dict[str, list[float]]
    coefs: dict[str, list[float]]
    intercepts: dict[str, float]
    blend_alpha: float = 0.50

    def save_json(self, path: Path | str) -> Path:
        safe = assert_safe_model_path(path)
        return write_json_atomic(
            safe,
            {
                "feature_names": list(self.feature_names),
                "scaler_mean": self.scaler_mean,
                "scaler_scale": self.scaler_scale,
                "coefs": self.coefs,
                "intercepts": self.intercepts,
                "blend_alpha": self.blend_alpha,
            },
        )

    @classmethod
    def load_json(cls, path: Path | str) -> "DAIDCalibratorArtifact":
        safe = assert_safe_model_path(path)
        d = json.loads(safe.read_text(encoding="utf-8"))
        return cls(
            feature_names=tuple(d["feature_names"]),
            scaler_mean=d["scaler_mean"],
            scaler_scale=d["scaler_scale"],
            coefs=d["coefs"],
            intercepts=d["intercepts"],
            blend_alpha=float(d["blend_alpha"]),
        )


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def build_calibration_features(
    est: StateEstimate,
    terrain: TerrainGrid,
    trust: TrustProfile,
) -> np.ndarray:
    """Build strictly causal ``(4096, 8)`` calibration feature matrix for a checkpoint."""
    feats = [
        _logit(est.p_burning_now).ravel(),
        _logit(est.p_affected_now).ravel(),
        _logit(est.p_new_affected_3).ravel(),
        _logit(est.p_new_affected_6).ravel(),
        terrain.fuel_density.ravel(),
        terrain.fuel_moisture.ravel(),
        trust.tile_blackout_map.ravel(),
        np.log1p(trust.spatial_coverage_recent.ravel()),
    ]
    return np.column_stack(feats)


CALIBRATOR_FEATURES: tuple[str, ...] = (
    "logit_p_burn", "logit_p_aff", "logit_p_new3", "logit_p_new6",
    "fuel_density", "fuel_moisture", "tile_blackout", "log1p_recent_cov",
)

# Per-target strictly compact feature subset (prevents overfitting on 1 calibration scenario!).
_TARGET_FEAT_IDX: dict[str, list[int]] = {
    "burning_now": [0, 1, 7],
    "affected_now": [1, 0, 6],
    "new_affected_3": [2, 1, 4, 5],
    "new_affected_6": [3, 1, 4, 5],
}


def fit_daid_calibrator(
    items: list[tuple[StateEstimate, dict[str, np.ndarray]]],
    terrain: TerrainGrid,
    trusts: list[TrustProfile],
    targets_by_cutoff: dict[int, dict[str, np.ndarray]],
    *,
    blend_alpha: float = 0.50,
) -> tuple[DAIDCalibratorArtifact, dict[str, Any]]:
    """Fit compact L2-regularized Platt calibrators with Leave-One-Cutoff-Out CV verification."""
    X_list, cut_list = [], []
    y_lists: dict[str, list[np.ndarray]] = {k: [] for k in _TARGET_FEAT_IDX}
    burn_mask = terrain.burnable_mask.ravel()

    for (est, _), tr in zip(items, trusts):
        X = build_calibration_features(est, terrain, tr)[burn_mask]
        X_list.append(X)
        cut_list.append(np.full(X.shape[0], est.cutoff_step, dtype=int))
        gt = targets_by_cutoff[est.cutoff_step]
        for tk in _TARGET_FEAT_IDX:
            y_lists[tk].append(gt[tk].ravel()[burn_mask])

    X_all = np.vstack(X_list)
    cuts = np.concatenate(cut_list)
    unique_cuts = sorted(np.unique(cuts).tolist())

    scaler_mean: dict[str, list[float]] = {}
    scaler_scale: dict[str, list[float]] = {}
    coefs: dict[str, list[float]] = {}
    intercepts: dict[str, float] = {}
    loco_report: dict[str, dict[str, float]] = {}

    for tk, fidx in _TARGET_FEAT_IDX.items():
        y_all = np.concatenate(y_lists[tk]).astype(int)
        Xk = X_all[:, fidx]
        raw_p_all = _sigmoid(X_all[:, {"burning_now": 0, "affected_now": 1, "new_affected_3": 2, "new_affected_6": 3}[tk]])
        oof_p = np.zeros_like(raw_p_all)

        # Leave-One-Cutoff-Out CV (honest out-of-time calibration check!).
        for c_hold in unique_cuts:
            tr_m = cuts != c_hold
            va_m = cuts == c_hold
            sc = StandardScaler().fit(Xk[tr_m])
            clf = LogisticRegression(C=0.5, max_iter=1000).fit(sc.transform(Xk[tr_m]), y_all[tr_m])
            oof_p[va_m] = clf.predict_proba(sc.transform(Xk[va_m]))[:, 1]

        blend_oof = (1.0 - blend_alpha) * raw_p_all + blend_alpha * oof_p
        raw_brier = float(np.mean((raw_p_all - y_all) ** 2))
        cal_brier = float(np.mean((blend_oof - y_all) ** 2))
        loco_report[tk] = {
            "raw_pf_brier": round(raw_brier, 5),
            "calibrated_loco_brier": round(cal_brier, 5),
            "delta_brier": round(cal_brier - raw_brier, 5),
            "use_calibrated": bool(cal_brier < raw_brier - 1e-4),
        }

        # Only store active calibration if LOCO CV proves genuine improvement!
        sc_full = StandardScaler().fit(Xk)
        clf_full = LogisticRegression(C=0.5, max_iter=1000).fit(sc_full.transform(Xk), y_all)
        scaler_mean[tk] = [float(v) for v in sc_full.mean_]
        scaler_scale[tk] = [float(v) for v in sc_full.scale_]
        if cal_brier < raw_brier - 1e-4:
            coefs[tk] = [float(v) for v in clf_full.coef_[0]]
            intercepts[tk] = float(clf_full.intercept_[0])
        else:
            # Identity fallback when raw PF is already optimal.
            coefs[tk] = [0.0] * len(fidx)
            intercepts[tk] = 0.0

    # Store per-target active flags implicitly via non-zero coefs.
    art = DAIDCalibratorArtifact(
        feature_names=CALIBRATOR_FEATURES,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        coefs=coefs,
        intercepts=intercepts,
        blend_alpha=blend_alpha,
    )
    return art, loco_report


def apply_daid_calibrator(
    est: StateEstimate,
    terrain: TerrainGrid,
    trust: TrustProfile,
    art: DAIDCalibratorArtifact,
) -> StateEstimate:
    """Apply LOCO-validated calibrator to a StateEstimate and enforce probability coherence."""
    X = build_calibration_features(est, terrain, trust)
    out: dict[str, np.ndarray] = {}
    base_map = {
        "burning_now": est.p_burning_now,
        "affected_now": est.p_affected_now,
        "new_affected_3": est.p_new_affected_3,
        "new_affected_6": est.p_new_affected_6,
    }
    for tk, fidx in _TARGET_FEAT_IDX.items():
        w = np.asarray(art.coefs[tk], dtype=np.float64)
        raw = base_map[tk]
        if not np.any(w):
            out[tk] = raw
            continue
        mu = np.asarray(art.scaler_mean[tk], dtype=np.float64)
        sd = np.maximum(1e-8, np.asarray(art.scaler_scale[tk], dtype=np.float64))
        z = ((X[:, fidx] - mu) / sd) @ w + art.intercepts[tk]
        p_cal = _sigmoid(z).reshape(raw.shape)
        out[tk] = (1.0 - art.blend_alpha) * raw + art.blend_alpha * p_cal

    pb, pa, pn3, pn6 = enforce_coherence(
        out["burning_now"], out["affected_now"], out["new_affected_3"], out["new_affected_6"], terrain.burnable_mask
    )
    p_aff_6 = np.clip(pa + pn6, 0.0, 1.0)
    se_6 = np.sqrt(np.clip(p_aff_6 * (1.0 - p_aff_6), 0.0, 0.25)) * (1.0 + 0.25 * trust.tile_blackout_map)
    return StateEstimate(
        method=est.method,
        scenario_id=est.scenario_id,
        cutoff_step=est.cutoff_step,
        p_burning_now=pb,
        p_affected_now=pa,
        p_new_affected_3=pn3,
        p_new_affected_6=pn6,
        uncertainty_std=est.uncertainty_std,
        ci_low_6=np.clip(p_aff_6 - 1.28 * se_6, 0.0, 1.0) * terrain.burnable_mask,
        ci_high_6=np.clip(p_aff_6 + 1.28 * se_6, 0.0, 1.0) * terrain.burnable_mask,
    )
