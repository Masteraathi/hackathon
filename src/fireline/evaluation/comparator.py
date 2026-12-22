"""Paired multi-scenario, multi-seed evaluation harness (baseline vs optimised vs ablation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.core.grid import GridSpec
from fireline.core.security import canonical_json_bytes
from fireline.data.schemas import ScenarioBundle
from fireline.io.artifact_store import atomic_write_bytes, build_manifest
from fireline.models.predictor import FireRiskPredictor
from fireline.optimization.constrained import ConstrainedHungarianPlanner
from fireline.optimization.greedy_baseline import GreedyNearestPlanner, NoInterventionPlanner
from fireline.optimization.rolling_horizon import RollingHorizonMPCPlanner
from fireline.simulation.params import CAParameters
from fireline.simulation.runner import SimulationRun, run_simulation


def _pct_change(opt_val: float, base_val: float) -> float | None:
    if base_val == 0.0:
        return None
    return round(100.0 * (opt_val - base_val) / base_val, 2)


def run_paired_evaluation(
    scenarios: dict[str, ScenarioBundle],
    output_dir: Path | str,
    *,
    seeds: tuple[int, ...] = (101, 202, 303),
    max_steps: int = 36,
    risk_predictor: FireRiskPredictor | None = None,
    ca_params: CAParameters | None = None,
    grid_spec: GridSpec | None = None,
) -> dict[str, Any]:
    """Compare all 4 policies under bit-identical initial conditions and paired RNG seeds."""
    grid = grid_spec or GridSpec()
    params = ca_params or CAParameters()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    planners = [
        NoInterventionPlanner(),
        GreedyNearestPlanner(),
        ConstrainedHungarianPlanner(use_ml=False, name="hungarian_no_ml"),
        ConstrainedHungarianPlanner(use_ml=True, name="optimized_ml_hungarian"),
        RollingHorizonMPCPlanner(horizon_steps=2, name="rolling_horizon_mpc"),
    ]

    records: list[dict[str, Any]] = []
    # Cache one representative replay bundle per scenario for instant offline dashboard load.
    replay_dir = out_dir / "replays"
    replay_dir.mkdir(parents=True, exist_ok=True)
    saved_replays: list[str] = []

    for sid in sorted(scenarios.keys()):
        scen = scenarios[sid]
        for seed in seeds:
            runs_by_policy: dict[str, SimulationRun] = {}
            for planner in planners:
                sim_run = run_simulation(
                    scen,
                    planner,
                    seed=seed,
                    max_steps=max_steps,
                    ca_params=params,
                    grid_spec=grid,
                    risk_predictor=risk_predictor,
                )
                row = dict(sim_run.metrics)
                row["seed"] = seed
                row["replay_hash"] = sim_run.replay_hash
                records.append(row)
                runs_by_policy[planner.name] = sim_run

            # Save compressed replay snapshots for the first seed only (keeps runs/ compact).
            if seed == seeds[0]:
                for pname, sim_run in runs_by_policy.items():
                    if pname not in {"no_intervention", "greedy_nearest", "optimized_ml_hungarian", "rolling_horizon_mpc"}:
                        continue
                    key = f"{sid}__{pname}"
                    np.savez_compressed(
                        replay_dir / f"{key}.npz",
                        fire_states=np.stack([s.fire_state for s in sim_run.snapshots], axis=0),
                        risk_maps=np.stack([s.risk_map for s in sim_run.snapshots], axis=0),
                        retardant=np.stack([s.retardant for s in sim_run.snapshots], axis=0),
                        burned_curve=np.array(
                            [s.counts["burning"] + s.counts["burned_out"] for s in sim_run.snapshots],
                            dtype=np.int32,
                        ),
                        burning_curve=np.array([s.counts["burning"] for s in sim_run.snapshots], dtype=np.int32),
                        contained_curve=np.array([s.counts["contained"] for s in sim_run.snapshots], dtype=np.int32),
                    )
                    saved_replays.append(key)

    df = pd.DataFrame(records)
    df.to_csv(out_dir / "evaluation_runs.csv", index=False)

    # Aggregate means/stds by policy.
    summary_by_policy: dict[str, dict[str, Any]] = {}
    for pname, grp in df.groupby("policy_name", sort=True):
        summary_by_policy[str(pname)] = {
            "n_runs": int(len(grp)),
            "mean_burned_area_ha": round(float(grp["burned_area_ha"].mean()), 2),
            "std_burned_area_ha": round(float(grp["burned_area_ha"].std(ddof=0)), 2),
            "mean_burned_pct": round(float(grp["burned_pct"].mean()), 3),
            "mean_containment_time_min": round(float(grp["containment_time_min"].mean()), 1),
            "containment_rate_pct": round(float(100.0 * grp["contained_flag"].mean()), 1),
            "mean_protected_assets_pct": round(float(grp["protected_assets_pct"].mean()), 2),
            "mean_travel_distance_km": round(float(grp["total_travel_distance_km"].mean()), 2),
            "mean_payload_used": round(float(grp["payload_used"].mean()), 2),
            "total_constraint_violations": int(grp["constraint_violations"].sum()),
            "mean_runtime_seconds": round(float(grp["runtime_seconds"].mean()), 4),
        }

    base = summary_by_policy["greedy_nearest"]
    opt = summary_by_policy["optimized_ml_hungarian"]
    no_int = summary_by_policy["no_intervention"]

    deltas_vs_greedy = {
        "burned_area_pct_change": _pct_change(opt["mean_burned_area_ha"], base["mean_burned_area_ha"]),
        "containment_time_pct_change": _pct_change(
            opt["mean_containment_time_min"], base["mean_containment_time_min"]
        ),
        "protected_assets_pp_change": round(
            opt["mean_protected_assets_pct"] - base["mean_protected_assets_pct"], 2
        ),
        "travel_distance_pct_change": _pct_change(
            opt["mean_travel_distance_km"], base["mean_travel_distance_km"]
        ),
        "payload_pct_change": _pct_change(opt["mean_payload_used"], base["mean_payload_used"]),
    }
    deltas_vs_no_intervention = {
        "burned_area_pct_change": _pct_change(opt["mean_burned_area_ha"], no_int["mean_burned_area_ha"]),
        "protected_assets_pp_change": round(
            opt["mean_protected_assets_pct"] - no_int["mean_protected_assets_pct"], 2
        ),
    }

    source_types = sorted({s.source_type for s in scenarios.values()})
    summary: dict[str, Any] = {
        "source_type": source_types[0] if len(source_types) == 1 else "mixed",
        "scenarios": sorted(scenarios.keys()),
        "seeds": list(seeds),
        "max_steps": max_steps,
        "horizon_minutes": max_steps * grid.step_minutes,
        "ml_model_id": risk_predictor.model_card["model_id"] if risk_predictor is not None else None,
        "summary_by_policy": summary_by_policy,
        "deltas_opt_vs_greedy": deltas_vs_greedy,
        "deltas_opt_vs_no_intervention": deltas_vs_no_intervention,
        "saved_replays": sorted(saved_replays),
        "data_quality_reports": {sid: scenarios[sid].quality_report.to_dict() for sid in sorted(scenarios.keys())},
    }

    atomic_write_bytes(out_dir / "evaluation_summary.json", canonical_json_bytes(summary))
    manifest = build_manifest(
        run_id="latest_eval",
        master_seed=seeds[0],
        grid_spec={"rows": grid.rows, "cols": grid.cols, "cell_size_m": grid.cell_size_m, "step_minutes": grid.step_minutes},
        config_payload={"ca_params": params.model_dump(), "seeds": list(seeds), "max_steps": max_steps},
        model_sha256=(
            {risk_predictor.model_card["model_id"]: risk_predictor.model_card["artifact_sha256"]}
            if risk_predictor is not None
            else {}
        ),
        extra={"source_type": summary["source_type"], "scenarios": summary["scenarios"]},
    )
    atomic_write_bytes(out_dir / "manifest.json", canonical_json_bytes(manifest.to_dict()))
    return summary
