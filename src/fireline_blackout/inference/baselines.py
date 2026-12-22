"""Comparative baseline reconstruction & forecast estimators (DRAGO Rule #4: Baselines before claims).

Baselines implemented (all strictly causal, consuming CausalPacketSlice only):
1. ``raw_last_seen``: Naive last-observed thermal reading per cell (no dedup/trust/physics).
2. ``naive_equal_weight``: Exponentially decayed equal-weight average of all valid packets (ignores drift/outages/physics).
3. ``physics_open_loop``: HT-calibrated physics CA rolled out from initial ignition using filtered weather only (ignores thermal packets).
4. ``static_trust_bayes``: Recursive per-cell Bayesian filter with static equal source trust (ignores drift/bias & spatial physics coupling).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fireline_blackout.core.grid import GridSpec
from fireline_blackout.data.cleaner import TerrainGrid
from fireline_blackout.data.stream import CausalPacketSlice
from fireline_blackout.physics.transition import VectorizedTransitionKernel
from fireline_blackout.physics.weather_filter import WeatherTimeline


@dataclass(frozen=True)
class StateEstimate:
    """Common output contract across all baselines and the flagship particle filter."""

    method: str
    scenario_id: str
    cutoff_step: int
    p_burning_now: np.ndarray        # (64, 64) float64 [0, 1]
    p_affected_now: np.ndarray       # (64, 64) float64 [0, 1]
    p_new_affected_3: np.ndarray     # (64, 64) float64 [0, 1]
    p_new_affected_6: np.ndarray     # (64, 64) float64 [0, 1]
    uncertainty_std: np.ndarray      # (64, 64) float64 epistemic+aleatoric std of affected_now
    ci_low_6: np.ndarray             # (64, 64) float64 10th pct proxy for affected at +6
    ci_high_6: np.ndarray            # (64, 64) float64 90th pct proxy for affected at +6


def enforce_coherence(
    p_burn: np.ndarray,
    p_aff: np.ndarray,
    p_new3: np.ndarray,
    p_new6: np.ndarray,
    burnable: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enforce exact physical/probability coherence invariants on every cell."""
    pb = np.clip(p_burn, 0.0, 1.0) * burnable
    pa = np.clip(np.maximum(p_aff, pb), 0.0, 1.0) * burnable
    max_new = np.clip(1.0 - pa, 0.0, 1.0)
    n3 = np.clip(p_new3, 0.0, max_new) * burnable
    n6 = np.clip(np.maximum(p_new6, n3), 0.0, max_new) * burnable
    return pb, pa, n3, n6


def run_raw_last_seen(
    sl: CausalPacketSlice,
    terrain: TerrainGrid,
    grid: GridSpec | None = None,
) -> StateEstimate:
    """Baseline 1: last-observed thermal reading (clipped) per cell; zero temporal physics."""
    g = grid or GridSpec()
    pb = np.zeros(g.shape, dtype=np.float64)
    pa = np.zeros(g.shape, dtype=np.float64)
    if len(sl.thermal):
        df = sl.thermal.dropna(subset=["val_frac"]).sort_values(["event_step", "available_step"])
        vals = np.clip(df["val_frac"].to_numpy(dtype=np.float64), 0.0, 1.0)
        rr = df["row"].to_numpy(dtype=int)
        cc = df["col"].to_numpy(dtype=int)
        # Last value overwrites pb; historical max > 0.5 proxies affected.
        pb[rr, cc] = vals
        np.maximum.at(pa, (rr, cc), (vals > 0.55).astype(np.float64))
    pb, pa, n3, n6 = enforce_coherence(pb, pa, np.zeros(g.shape), np.zeros(g.shape), terrain.burnable_mask)
    unc = np.sqrt(np.clip(pa * (1.0 - pa), 0.0, 0.25))
    return StateEstimate("raw_last_seen", sl.scenario_id, sl.cutoff_step, pb, pa, n3, n6, unc, pa, pa)


def run_naive_equal_weight(
    sl: CausalPacketSlice,
    terrain: TerrainGrid,
    grid: GridSpec | None = None,
) -> StateEstimate:
    """Baseline 2: recency-decayed equal-weight average over valid packets (no bias correction)."""
    g = grid or GridSpec()
    k = sl.cutoff_step
    num_b = np.zeros(g.shape, dtype=np.float64)
    den_b = np.zeros(g.shape, dtype=np.float64)
    max_a = np.zeros(g.shape, dtype=np.float64)

    valid = sl.thermal[sl.thermal["is_valid"]] if len(sl.thermal) else sl.thermal
    if len(valid):
        age = np.clip(k - valid["event_step"].to_numpy(dtype=np.float64), 0.0, float(k))
        w = np.exp(-age / 3.5)
        v = valid["val_clean"].to_numpy(dtype=np.float64)
        rr = valid["row"].to_numpy(dtype=int)
        cc = valid["col"].to_numpy(dtype=int)
        np.add.at(num_b, (rr, cc), w * v)
        np.add.at(den_b, (rr, cc), w)
        # Soft cumulative affected score from smoothed high readings.
        p_hit = np.clip((v - 0.35) / 0.55, 0.0, 1.0)
        np.maximum.at(max_a, (rr, cc), p_hit)

    pb = np.where(den_b > 0, num_b / np.maximum(1e-9, den_b), 0.0)
    pa = np.maximum(pb, max_a)
    pb, pa, n3, n6 = enforce_coherence(pb, pa, np.zeros(g.shape), np.zeros(g.shape), terrain.burnable_mask)
    unc = np.where(den_b > 0, np.sqrt(np.clip(pa * (1.0 - pa), 0.0, 0.25)), 0.35)
    return StateEstimate("naive_equal_weight", sl.scenario_id, k, pb, pa, n3, n6, unc, pa, pa)


def run_physics_open_loop(
    scenario_id: str,
    cutoff_step: int,
    terrain: TerrainGrid,
    wt: WeatherTimeline,
    kernel: VectorizedTransitionKernel,
    init_rc: tuple[int, int] = (31, 31),
    *,
    n_particles: int = 120,
    seed: int = 101,
    grid: GridSpec | None = None,
) -> tuple[StateEstimate, np.ndarray]:
    """Baseline 3: pure open-loop physics CA rollout (zero thermal packet assimilation).

    Also returns ``prior_affected_hist`` of shape ``(cutoff_step + 1, 64, 64)`` for
    unsupervised far-field anchor identification in ``trust_engine.py``.
    """
    g = grid or GridSpec()
    rng = np.random.default_rng(seed)
    st = np.zeros((n_particles, g.rows, g.cols), dtype=np.int8)
    rem = np.zeros((n_particles, g.rows, g.cols), dtype=np.int8)
    st[:, init_rc[0], init_rc[1]] = 1
    rem[:, init_rc[0], init_rc[1]] = kernel.params.burn_duration_steps

    hist_aff = np.zeros((cutoff_step + 1, g.rows, g.cols), dtype=np.float32)
    hist_aff[0] = (st >= 1).mean(axis=0)

    for t in range(1, cutoff_step + 1):
        st, rem, _ = kernel.step_batch(st, rem, float(wt.wind_speed[t - 1]), float(wt.wind_from_deg[t - 1]), rng)
        hist_aff[t] = (st >= 1).mean(axis=0)

    pb_now = (st == 1).mean(axis=0)
    pa_now = (st >= 1).mean(axis=0)

    # Forecast 3 & 6 steps with frozen current weather (no shift propagation in baseline).
    st_f, rem_f = st.copy(), rem.copy()
    ws_cur = float(wt.wind_speed[cutoff_step])
    wd_cur = float(wt.wind_from_deg[cutoff_step])
    unaff_0 = st == 0
    aff_3 = np.zeros_like(st, dtype=bool)
    for h in range(1, 7):
        st_f, rem_f, _ = kernel.step_batch(st_f, rem_f, ws_cur, wd_cur, rng)
        if h == 3:
            aff_3 = st_f >= 1
    aff_6 = st_f >= 1
    pn3 = (unaff_0 & aff_3).mean(axis=0)
    pn6 = (unaff_0 & aff_6).mean(axis=0)

    pb_now, pa_now, pn3, pn6 = enforce_coherence(pb_now, pa_now, pn3, pn6, terrain.burnable_mask)
    unc = np.sqrt(np.clip(pa_now * (1.0 - pa_now), 0.0, 0.25))
    return (
        StateEstimate("physics_open_loop", scenario_id, cutoff_step, pb_now, pa_now, pn3, pn6, unc, pa_now, np.clip(pa_now + pn6, 0.0, 1.0)),
        hist_aff,
    )


def run_static_trust_bayes(
    sl: CausalPacketSlice,
    terrain: TerrainGrid,
    wt: WeatherTimeline,
    kernel: VectorizedTransitionKernel,
    init_rc: tuple[int, int] = (31, 31),
    *,
    grid: GridSpec | None = None,
) -> StateEstimate:
    """Baseline 4: cell-independent Bayesian filter with static equal source trust (no drift correction)."""
    g = grid or GridSpec()
    k = sl.cutoff_step
    p_burn = np.zeros(g.shape, dtype=np.float64)
    p_aff = np.zeros(g.shape, dtype=np.float64)
    p_burn[init_rc[0], init_rc[1]] = 1.0
    p_aff[init_rc[0], init_rc[1]] = 1.0

    # Group valid packets by event_step.
    obs_by_t: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if len(sl.thermal):
        val = sl.thermal[sl.thermal["is_valid"]]
        for t, grp in val.groupby("event_step"):
            obs_by_t[int(t)] = (
                grp["row"].to_numpy(dtype=int),
                grp["col"].to_numpy(dtype=int),
                grp["val_clean"].to_numpy(dtype=np.float64),
            )

    burn_dur = float(kernel.params.burn_duration_steps)
    for t in range(1, k + 1):
        # Predict step via mean-field transition.
        p_ign = kernel.step_expected_prob(p_burn, p_aff, float(wt.wind_speed[t - 1]), float(wt.wind_from_deg[t - 1]))
        p_burn = np.clip(p_burn * (1.0 - 1.0 / burn_dur) + p_ign, 0.0, 1.0)
        p_aff = np.clip(p_aff + p_ign, 0.0, 1.0)

        # Static Gaussian likelihood update (no debiasing, no trust downweighting).
        if t in obs_by_t:
            rr, cc, vv = obs_by_t[t]
            # L(v|burn) vs L(v|not burn) with static parameters
            l_b = 0.90 * np.exp(-0.5 * ((vv - 0.76) / 0.24) ** 2) + 0.10
            l_u = 0.90 * np.exp(-0.5 * ((vv - 0.20) / 0.22) ** 2) + 0.10
            prior = np.clip(p_burn[rr, cc], 1e-4, 1.0 - 1e-4)
            # Mild update exponent avoids overconfident single-packet flips.
            lr = (l_b / l_u) ** 0.45
            post = (prior * lr) / (prior * lr + (1.0 - prior))
            # Update incrementally in case multiple packets hit same cell.
            p_burn[rr, cc] = post
            p_aff[rr, cc] = np.maximum(p_aff[rr, cc], post)

    # Forecast 3 & 6 steps via mean-field recursion.
    pb_f, pa_f = p_burn.copy(), p_aff.copy()
    pa_3 = pa_f.copy()
    ws_cur = float(wt.wind_speed[k])
    wd_cur = float(wt.wind_from_deg[k])
    for h in range(1, 7):
        p_ign = kernel.step_expected_prob(pb_f, pa_f, ws_cur, wd_cur)
        pb_f = np.clip(pb_f * (1.0 - 1.0 / burn_dur) + p_ign, 0.0, 1.0)
        pa_f = np.clip(pa_f + p_ign, 0.0, 1.0)
        if h == 3:
            pa_3 = pa_f.copy()

    pn3 = np.clip(pa_3 - p_aff, 0.0, 1.0)
    pn6 = np.clip(pa_f - p_aff, 0.0, 1.0)
    pb, pa, pn3, pn6 = enforce_coherence(p_burn, p_aff, pn3, pn6, terrain.burnable_mask)
    unc = np.sqrt(np.clip(pa * (1.0 - pa), 0.0, 0.25))
    return StateEstimate("static_trust_bayes", sl.scenario_id, k, pb, pa, pn3, pn6, unc, pa, pa_f)
