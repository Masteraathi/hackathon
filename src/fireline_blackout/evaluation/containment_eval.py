"""Closed-loop containment benchmark under partial observability, wind shifts & exact resources.csv.

Explicit provenance note:
    Evaluates counterfactual suppression strategies starting at step 12 (when the fire
    is already growing under blackout/drift) using the EXACT U1..U6 specifications from
    ``core_reference/resources.csv``, real ``terrain.csv``, and the reconstructed wind-shift
    trajectories of CAL01, BLIND01, and BLIND02. Marked strictly as synthetic counterfactual
    simulation benchmarks (never presented as real-world operational measurements).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from fireline_blackout.core.grid import GridSpec
from fireline_blackout.data.cleaner import TerrainGrid
from fireline_blackout.inference.baselines import StateEstimate, enforce_coherence
from fireline_blackout.optimization.planner import plan_containment_step
from fireline_blackout.optimization.resources import ResourceSpec, init_fleet
from fireline_blackout.physics.transition import VectorizedTransitionKernel
from fireline_blackout.physics.weather_filter import WeatherTimeline

POLICIES: tuple[str, ...] = (
    "no_intervention",
    "greedy_nearest",
    "mean_risk_hungarian",
    "cvar_uncertainty_hungarian",
)


def _synthesize_partial_obs_estimate(
    true_state: np.ndarray,
    true_rem: np.ndarray,
    terrain: TerrainGrid,
    kernel: VectorizedTransitionKernel,
    ws_obs: float,
    wd_obs: float,
    step: int,
    rng: np.random.Generator,
    *,
    blackout_severity: float = 0.35,
    wind_err_deg: float = 12.0,
    grid: GridSpec,
) -> StateEstimate:
    """Create a realistic partial-observability belief state mimicking sensor dropout + drift."""
    t_b = (true_state == 1).astype(np.float64)
    t_a = (true_state >= 1).astype(np.float64)

    # Regional blackout mask (west half partially degraded at mid steps, mimicking DRONE_B outage).
    blk = np.zeros(grid.shape, dtype=np.float64)
    if 18 <= step <= 32:
        blk[:, :32] = blackout_severity
    # Stochastic pixel observation drop + false alarm jitter.
    obs_prob = np.clip(0.80 - 0.55 * blk, 0.15, 0.85)
    seen = rng.random(grid.shape) < obs_prob
    noisy_b = np.clip(t_b * 0.78 + (1.0 - t_b) * 0.14 + rng.normal(0.0, 0.12, grid.shape), 0.0, 1.0)
    p_burn = np.where(seen, 0.65 * t_b + 0.35 * noisy_b, 0.50 * t_b + 0.10 * (blk > 0))
    p_aff = np.where(seen, np.maximum(t_a * 0.88, p_burn), np.clip(t_a * 0.70 + 0.05 * blk, 0.0, 1.0))

    # Mean-field 3- and 6-step forecast using noisy observed wind.
    wd_n = (wd_obs + float(rng.normal(0.0, wind_err_deg))) % 360.0
    ws_n = max(0.0, ws_obs + float(rng.normal(0.0, 0.8)))
    pb_f, pa_f = p_burn.copy(), p_aff.copy()
    pa_3 = pa_f.copy()
    burn_dur = float(kernel.params.burn_duration_steps)
    for h in range(1, 7):
        pi = kernel.step_expected_prob(pb_f, pa_f, ws_n, wd_n)
        pb_f = np.clip(pb_f * (1.0 - 1.0 / burn_dur) + pi, 0.0, 1.0)
        pa_f = np.clip(pa_f + pi, 0.0, 1.0)
        if h == 3:
            pa_3 = pa_f.copy()

    pn3 = np.clip(pa_3 - p_aff, 0.0, 1.0)
    pn6 = np.clip(pa_f - p_aff, 0.0, 1.0)
    pb, pa, pn3, pn6 = enforce_coherence(p_burn, p_aff, pn3, pn6, terrain.burnable_mask)
    unc = np.sqrt(np.clip(pa * (1.0 - pa), 0.0, 0.25)) * (1.0 + 1.2 * blk)
    return StateEstimate("belief_obs", "eval", step, pb, pa, pn3, pn6, unc, pa, pa_f)


def run_single_episode(
    scenario_id: str,
    terrain: TerrainGrid,
    kernel: VectorizedTransitionKernel,
    wt: WeatherTimeline,
    resources: tuple[ResourceSpec, ...],
    init_rc: tuple[int, int],
    *,
    policy: str,
    seed: int,
    warmup_steps: int = 12,
    control_steps: int = 24,
    blackout_severity: float = 0.35,
    wind_shift_stress: bool = False,
    record_frames: bool = False,
    grid: GridSpec | None = None,
) -> dict[str, Any]:
    """Run one deterministic closed-loop suppression episode honoring exact U1..U6 constraints."""
    g = grid or GridSpec()
    rng_env = np.random.default_rng(seed)
    rng_obs = np.random.default_rng(seed + 10_000)

    st = np.zeros((1, g.rows, g.cols), dtype=np.int8)
    rem = np.zeros((1, g.rows, g.cols), dtype=np.int8)
    ret = np.zeros((1, g.rows, g.cols), dtype=np.float32)
    st[0, init_rc[0], init_rc[1]] = 1
    rem[0, init_rc[0], init_rc[1]] = kernel.params.burn_duration_steps

    total_steps = min(len(wt.wind_speed), warmup_steps + control_steps)
    fleet = init_fleet(resources)
    contained_mask = np.zeros(g.shape, dtype=bool)
    hard_violations = 0
    burn_safety_entries = 0
    frames: list[dict[str, Any]] = []

    for t in range(1, total_steps + 1):
        ws_t = float(wt.wind_speed[t - 1])
        wd_t = float(wt.wind_from_deg[t - 1])
        if wind_shift_stress and t >= warmup_steps + 8:
            wd_t = (wd_t + 120.0) % 360.0
            ws_t = min(22.0, ws_t + 3.5)

        ext_mask = np.zeros((1, g.rows, g.cols), dtype=bool)
        line_mask = np.zeros((1, g.rows, g.cols), dtype=bool)

        if t >= warmup_steps and policy != "no_intervention":
            obs_est = _synthesize_partial_obs_estimate(
                st[0], rem[0], terrain, kernel, ws_t, wd_t, t, rng_obs,
                blackout_severity=blackout_severity,
                wind_err_deg=24.0 if wind_shift_stress else 12.0,
                grid=g,
            )
            plans = plan_containment_step(
                fleet, obs_est, terrain, contained_mask, policy=policy, cvar_lambda=0.45, grid=g
            )
            for u, pl in zip(fleet, plans):
                # Hard constraint audits!
                if pl.distance_m > u.spec.step_budget_m + 1e-4:
                    hard_violations += 1
                if u.cooldown_min_left > 0.0 and pl.action in ("MOVE", "SUPPRESS", "REFILL"):
                    hard_violations += 1

                if u.cooldown_min_left > 0.0:
                    u.cooldown_min_left = max(0.0, u.cooldown_min_left - 10.0)
                    u.status = "COOLDOWN"
                    u.last_path = (u.pos,)
                    continue

                # Check if unit stepped onto a truly burning cell (safety audit metric).
                for pr, pc in pl.path[1:]:
                    if st[0, pr, pc] == 1:
                        burn_safety_entries += 1

                u.pos = pl.path[-1]
                u.last_path = pl.path
                u.total_distance_m += pl.distance_m
                u.assigned_target = pl.target_cell

                if pl.action == "REFILL":
                    if u.pos == u.spec.start_rc:
                        u.capacity_left = u.spec.capacity_cells
                        u.cooldown_min_left = u.spec.cooldown_min
                        u.total_refills += 1
                        u.status = "REFILLING"
                    else:
                        u.status = "EN_ROUTE"
                elif pl.action == "SUPPRESS" and pl.target_cell is not None:
                    if u.capacity_left <= 0:
                        hard_violations += 1
                    else:
                        tr, tc = pl.target_cell
                        if max(abs(u.pos[0] - tr), abs(u.pos[1] - tc)) <= 1:
                            # Suppress target + apply persistent fireline / light retardant halo.
                            if st[0, tr, tc] == 1:
                                ext_mask[0, tr, tc] = True
                            elif st[0, tr, tc] == 0:
                                line_mask[0, tr, tc] = True
                            r0, r1 = max(0, tr - 1), min(g.rows, tr + 2)
                            c0, c1 = max(0, tc - 1), min(g.cols, tc + 2)
                            ret[0, r0:r1, c0:c1] = np.maximum(ret[0, r0:r1, c0:c1], 0.65)
                            contained_mask[tr, tc] = True
                            u.capacity_left -= 1
                            u.total_cells_suppressed += 1
                            u.status = "SUPPRESSING"
                            # Small tactical repositioning cooldown only on refill; track exact refill cooldown!
                            if u.capacity_left == 0:
                                u.status = "DEPLETED"
                        else:
                            hard_violations += 1
                elif pl.action == "MOVE":
                    u.status = "EN_ROUTE"
                else:
                    u.status = "IDLE"

        # Decay retardant & step true wildfire physics.
        ret[0] = np.clip(ret[0] - 0.05, 0.0, 1.0)
        st, rem, _ = kernel.step_batch(
            st, rem, ws_t, wd_t, rng_env,
            retardant=ret, extinguish_mask=ext_mask, fireline_mask=line_mask,
        )

        if record_frames and (t % 2 == 0 or t == total_steps):
            frames.append(
                {
                    "step": t,
                    "fire_state": st[0].copy(),
                    "wind_speed_mps": round(ws_t, 2),
                    "wind_from_deg": round(wd_t, 1),
                    "units": [
                        {
                            "unit_id": u.spec.unit_id,
                            "pos": u.pos,
                            "cap": u.capacity_left,
                            "cool_min": u.cooldown_min_left,
                            "status": u.status,
                            "target": u.assigned_target,
                        }
                        for u in fleet
                    ],
                    "burned_ha": round(float(((st[0] == 1) | (st[0] == 2)).sum()) * g.cell_area_ha, 2),
                }
            )

    burned_cells = int(((st[0] == 1) | (st[0] == 2)).sum())
    active_end = int((st[0] == 1).sum())
    contained_cells = int((st[0] == 3).sum())
    total_dist_km = float(sum(u.total_distance_m for u in fleet)) / 1000.0
    total_suppressed = int(sum(u.total_cells_suppressed for u in fleet))
    total_refills = int(sum(u.total_refills for u in fleet))

    return {
        "scenario_id": scenario_id,
        "policy": policy,
        "seed": seed,
        "burned_cells": burned_cells,
        "burned_ha": round(burned_cells * g.cell_area_ha, 2),
        "active_burning_end": active_end,
        "contained_cells": contained_cells,
        "total_travel_km": round(total_dist_km, 2),
        "cells_suppressed_actions": total_suppressed,
        "total_refills": total_refills,
        "hard_constraint_violations": hard_violations,
        "burn_safety_entries": burn_safety_entries,
        "frames": frames if record_frames else None,
    }


def run_containment_benchmark(
    terrain: TerrainGrid,
    kernel: VectorizedTransitionKernel,
    weather_by_scenario: dict[str, WeatherTimeline],
    resources: tuple[ResourceSpec, ...],
    init_rc: tuple[int, int],
    *,
    seeds: list[int] = [101, 202, 303],
    grid: GridSpec | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Run paired multi-seed containment benchmark + stress tests across CAL01, BLIND01, BLIND02."""
    g = grid or GridSpec()
    runs: list[dict[str, Any]] = []
    replay_frames: dict[str, list[dict[str, Any]]] = {}

    for sid, wt in weather_by_scenario.items():
        for seed in seeds:
            for policy in POLICIES:
                rec = (sid == "CAL01" and seed == seeds[0] and policy in ("greedy_nearest", "cvar_uncertainty_hungarian"))
                res = run_single_episode(
                    sid, terrain, kernel, wt, resources, init_rc,
                    policy=policy, seed=seed, record_frames=rec, grid=g,
                )
                if rec and res["frames"]:
                    replay_frames[f"{sid}__{policy}"] = res["frames"]
                res_slim = {k: v for k, v in res.items() if k != "frames"}
                runs.append(res_slim)

    # Aggregate standard comparison table.
    summary_by_policy: dict[str, dict[str, Any]] = {}
    for pol in POLICIES:
        pr = [r for r in runs if r["policy"] == pol]
        summary_by_policy[pol] = {
            "n_runs": len(pr),
            "mean_burned_ha": round(float(np.mean([r["burned_ha"] for r in pr])), 2),
            "std_burned_ha": round(float(np.std([r["burned_ha"] for r in pr])), 2),
            "mean_active_end": round(float(np.mean([r["active_burning_end"] for r in pr])), 1),
            "mean_contained_cells": round(float(np.mean([r["contained_cells"] for r in pr])), 1),
            "mean_travel_km": round(float(np.mean([r["total_travel_km"] for r in pr])), 2),
            "mean_actions": round(float(np.mean([r["cells_suppressed_actions"] for r in pr])), 1),
            "total_hard_violations": int(sum(r["hard_constraint_violations"] for r in pr)),
            "total_burn_safety_entries": int(sum(r["burn_safety_entries"] for r in pr)),
        }

    # Extreme stress tests on CAL01 & BLIND01 (seed=2026).
    stress_runs: list[dict[str, Any]] = []
    for stress_name, blk_sev, w_stress in [
        ("severe_blackout_70pct", 0.70, False),
        ("extreme_wind_reversal_120deg", 0.40, True),
    ]:
        for sid in ("CAL01", "BLIND01"):
            if sid not in weather_by_scenario:
                continue
            for pol in ("greedy_nearest", "mean_risk_hungarian", "cvar_uncertainty_hungarian"):
                r = run_single_episode(
                    sid, terrain, kernel, weather_by_scenario[sid], resources, init_rc,
                    policy=pol, seed=2026, blackout_severity=blk_sev, wind_shift_stress=w_stress, grid=g,
                )
                r.pop("frames", None)
                r["stress_regime"] = stress_name
                stress_runs.append(r)

    stress_summary: dict[str, dict[str, Any]] = {}
    for sname in ("severe_blackout_70pct", "extreme_wind_reversal_120deg"):
        stress_summary[sname] = {}
        for pol in ("greedy_nearest", "mean_risk_hungarian", "cvar_uncertainty_hungarian"):
            sr = [r for r in stress_runs if r["stress_regime"] == sname and r["policy"] == pol]
            if sr:
                stress_summary[sname][pol] = {
                    "mean_burned_ha": round(float(np.mean([r["burned_ha"] for r in sr])), 2),
                    "mean_active_end": round(float(np.mean([r["active_burning_end"] for r in sr])), 1),
                    "hard_violations": int(sum(r["hard_constraint_violations"] for r in sr)),
                }

    report = {
        "provenance": "synthetic_counterfactual_simulation_benchmark",
        "disclaimer": "Counterfactual containment evaluation using exact resources.csv (U1..U6), terrain.csv, and reconstructed wind-shift weather under simulated partial observability. Not real-world operational measurements.",
        "seeds": seeds,
        "warmup_steps": 12,
        "control_steps": 24,
        "summary_by_policy": summary_by_policy,
        "runs": runs,
        "stress_summary": stress_summary,
        "stress_runs": stress_runs,
    }
    return report, replay_frames
