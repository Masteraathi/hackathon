"""Extreme-condition robustness stress tests (DRAGO Sections 4.4 & 8).

Stress regimes tested with identical paired seeds:
1. ``sudden_wind_shift_gust``: 90° wind shift & +4.5 m/s gust starting at step 8.
2. ``reduced_fleet_50pct``: only 3 units (1 ENGINE, 1 HOTSHOT, 1 AIRTANKER).
3. ``noisy_weather_sensors``: Gaussian noise injected into weather fed to planner/ML
   while the true fire evolves under uncorrupted physical weather.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from fireline.agents.types import UnitSpec, build_default_fleet
from fireline.core.grid import GridSpec
from fireline.core.rng import RNGManager
from fireline.data.schemas import ScenarioBundle, WeatherStep
from fireline.optimization.constrained import ConstrainedHungarianPlanner
from fireline.optimization.greedy_baseline import GreedyNearestPlanner
from fireline.optimization.rolling_horizon import RollingHorizonMPCPlanner
from fireline.simulation.ca_kernel import PhysicsCAKernel
from fireline.simulation.params import CAParameters
from fireline.simulation.runner import run_simulation


def _apply_wind_shift_gust(scenario: ScenarioBundle, *, shift_step: int = 8) -> ScenarioBundle:
    shifted = []
    for w in scenario.weather:
        if w.step_index >= shift_step:
            shifted.append(
                replace(
                    w,
                    wind_from_deg=(w.wind_from_deg + 90.0) % 360.0,
                    wind_speed_mps=min(28.0, w.wind_speed_mps + 4.5),
                    humidity_pct=max(6.0, w.humidity_pct - 6.0),
                )
            )
        else:
            shifted.append(w)
    return replace(scenario, weather=tuple(shifted), scenario_id=f"{scenario.scenario_id}__wind_shift")


def _reduced_fleet(depots: tuple[tuple[int, int], ...]) -> tuple[UnitSpec, ...]:
    full = build_default_fleet(depots)
    # Keep 1 of each unit kind: ENG-1, HOT-1, AIR-1 (50% capacity).
    return tuple(u for u in full if u.unit_id in {"ENG-1", "HOT-1", "AIR-1"})


class _NoisyRiskWrapper:
    """Wraps a risk predictor with degraded/noisy weather sensor observations."""

    def __init__(self, base_predictor: Any, seed: int) -> None:
        self._base = base_predictor
        self._rng = RNGManager(seed).spawn("sensor_noise")

    def predict_risk_map(self, state, scenario, weather: WeatherStep, *, grid_spec=None):
        noisy_w = replace(
            weather,
            wind_speed_mps=max(0.0, weather.wind_speed_mps + float(self._rng.normal(0.0, 2.5))),
            wind_from_deg=(weather.wind_from_deg + float(self._rng.normal(0.0, 25.0))) % 360.0,
            temperature_c=weather.temperature_c + float(self._rng.normal(0.0, 3.0)),
            humidity_pct=float(np.clip(weather.humidity_pct + self._rng.normal(0.0, 10.0), 1.0, 100.0)),
        )
        if self._base is not None:
            return self._base.predict_risk_map(state, scenario, noisy_w, grid_spec=grid_spec)
        return PhysicsCAKernel(grid_spec=grid_spec).compute_ignition_probability_map(state, scenario, noisy_w)


def run_stress_tests(
    scenarios: dict[str, ScenarioBundle],
    *,
    risk_predictor: Any = None,
    seed: int = 2026,
    max_steps: int = 36,
    ca_params: CAParameters | None = None,
    grid_spec: GridSpec | None = None,
) -> dict[str, Any]:
    """Run all 3 extreme-condition stress tests across available scenarios."""
    grid = grid_spec or GridSpec()
    # Select up to 3 diverse scenarios (include real Nilgiris sites when present).
    preferred = [
        sid
        for sid in ("nilgiris_mudumalai_real", "nilgiris_doddabetta_real", "plateau_crown_run", "multi_ignition_dry_gust")
        if sid in scenarios
    ]
    chosen_ids = preferred[:3] if preferred else sorted(scenarios.keys())[:3]

    results: list[dict[str, Any]] = []
    for sid in chosen_ids:
        scen = scenarios[sid]
        tests = [
            ("sudden_wind_shift_gust", _apply_wind_shift_gust(scen), None, risk_predictor),
            ("reduced_fleet_50pct", scen, _reduced_fleet(scen.depots), risk_predictor),
            ("noisy_weather_sensors", scen, None, _NoisyRiskWrapper(risk_predictor, seed=seed)),
        ]
        for stress_name, stress_scen, fleet, pred in tests:
            for planner in (
                GreedyNearestPlanner(),
                ConstrainedHungarianPlanner(use_ml=True),
                RollingHorizonMPCPlanner(horizon_steps=2),
            ):
                run = run_simulation(
                    stress_scen,
                    planner,
                    seed=seed,
                    max_steps=max_steps,
                    ca_params=ca_params,
                    grid_spec=grid,
                    fleet=fleet,
                    risk_predictor=pred if planner.name in {"optimized_ml_hungarian", "rolling_horizon_mpc"} else None,
                )
                results.append(
                    {
                        "scenario_id": sid,
                        "stress_test": stress_name,
                        "policy_name": planner.name,
                        "burned_area_ha": run.metrics["burned_area_ha"],
                        "containment_time_min": run.metrics["containment_time_min"],
                        "contained_flag": run.metrics["contained_flag"],
                        "protected_assets_pct": run.metrics["protected_assets_pct"],
                        "travel_distance_km": run.metrics["total_travel_distance_km"],
                        "payload_used": run.metrics["payload_used"],
                        "constraint_violations": run.metrics["constraint_violations"],
                    }
                )

    # Summarize per stress regime.
    summary: dict[str, dict[str, Any]] = {}
    for stress_name in ("sudden_wind_shift_gust", "reduced_fleet_50pct", "noisy_weather_sensors"):
        rows_g = [r for r in results if r["stress_test"] == stress_name and r["policy_name"] == "greedy_nearest"]
        rows_o = [r for r in results if r["stress_test"] == stress_name and r["policy_name"] == "optimized_ml_hungarian"]
        rows_m = [r for r in results if r["stress_test"] == stress_name and r["policy_name"] == "rolling_horizon_mpc"]
        if not rows_g or not rows_o:
            continue
        g_burn = float(np.mean([r["burned_area_ha"] for r in rows_g]))
        o_burn = float(np.mean([r["burned_area_ha"] for r in rows_o]))
        m_burn = float(np.mean([r["burned_area_ha"] for r in rows_m])) if rows_m else None
        summary[stress_name] = {
            "n_scenarios": len(rows_o),
            "greedy_mean_burned_ha": round(g_burn, 2),
            "opt_mean_burned_ha": round(o_burn, 2),
            "mpc_mean_burned_ha": round(m_burn, 2) if m_burn is not None else None,
            "burned_area_pct_change": round(100.0 * (o_burn - g_burn) / g_burn, 2) if g_burn > 0 else None,
            "mpc_burned_area_pct_change": round(100.0 * (m_burn - g_burn) / g_burn, 2) if (m_burn is not None and g_burn > 0) else None,
            "greedy_mean_assets_pct": round(float(np.mean([r["protected_assets_pct"] for r in rows_g])), 2),
            "opt_mean_assets_pct": round(float(np.mean([r["protected_assets_pct"] for r in rows_o])), 2),
            "mpc_mean_assets_pct": round(float(np.mean([r["protected_assets_pct"] for r in rows_m])), 2) if rows_m else None,
            "total_violations": int(sum(r["constraint_violations"] for r in rows_g + rows_o + rows_m)),
        }

    return {
        "seed": seed,
        "scenarios_tested": chosen_ids,
        "summary": summary,
        "runs": results,
    }
