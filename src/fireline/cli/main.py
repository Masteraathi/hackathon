"""Offline CLI for THE FIRELINE: generate, fetch-real, train, evaluate, stress, export-adaption, all."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from fireline.copilot.adaption_exporter import export_adaption_bundle
from fireline.core.security import canonical_json_bytes
from fireline.data.open_meteo_fetcher import fetch_and_cache_real_sites
from fireline.data.preprocessing import load_and_preprocess_scenario
from fireline.data.synthetic_generator import generate_synthetic_scenario_files
from fireline.data.validation import audit_scenarios
from fireline.evaluation.comparator import run_paired_evaluation
from fireline.evaluation.stress_tests import run_stress_tests
from fireline.io.artifact_store import atomic_write_bytes
from fireline.models.predictor import FireRiskPredictor
from fireline.models.trainer import build_training_dataset, train_and_evaluate_models

DEFAULT_SYNTH_DIR = Path("data/synthetic")
DEFAULT_REAL_DIR = Path("data/real_nilgiris")
DEFAULT_MODEL_DIR = Path("models/local_daid")
DEFAULT_RUN_DIR = Path("runs/latest_eval")
DEFAULT_ADAPTION_DIR = Path("runs/adaption_export")


def _load_scenarios_combined(synth_dir: Path, real_dir: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = {}
    s_idx = synth_dir / "synthetic_index.json"
    if s_idx.is_file():
        for sid in sorted(json.loads(s_idx.read_text(encoding="utf-8"))["scenarios"]):
            loaded[sid] = load_and_preprocess_scenario(synth_dir / sid)

    r_idx = real_dir / "real_index.json"
    if r_idx.is_file():
        for sid in sorted(json.loads(r_idx.read_text(encoding="utf-8"))["scenarios"]):
            loaded[sid] = load_and_preprocess_scenario(real_dir / sid)

    if not loaded:
        raise FileNotFoundError(
            "No scenarios found under data/synthetic or data/real_nilgiris. "
            "Run 'generate' and/or 'fetch-real' first."
        )
    return loaded


def cmd_generate(args: argparse.Namespace) -> None:
    written = generate_synthetic_scenario_files(args.data_dir, master_seed=args.seed)
    print(f"[SYNTHETIC] Generated {len(written)} counterfactual scenarios under '{args.data_dir}'.")


def cmd_fetch_real(args: argparse.Namespace) -> None:
    written = fetch_and_cache_real_sites(args.real_dir)
    print(f"[REAL DEM+ERA5] Cached {len(written)} Nilgiris sites under '{args.real_dir}'.")


def cmd_train(args: argparse.Namespace) -> None:
    scenarios = _load_scenarios_combined(args.data_dir, args.real_dir)
    dataset = build_training_dataset(
        scenarios,
        master_seed=args.seed,
        max_steps=36,
        repeats_per_scenario=4,
    )
    # Disjoint scenario-grouped splits: keep real Nilgiris test scenario completely unseen if present!
    all_ids = set(scenarios.keys())
    val_s = ("canyon_updraft",) if "canyon_updraft" in all_ids else (sorted(all_ids)[-2],)
    if "nilgiris_mudumalai_real" in all_ids:
        test_s = ("nilgiris_mudumalai_real",)
    else:
        test_s = ("plateau_crown_run",)
    train_s = tuple(sorted(all_ids - set(val_s) - set(test_s)))

    card = train_and_evaluate_models(
        dataset,
        args.model_dir,
        train_scenarios=train_s,
        val_scenarios=val_s,
        test_scenarios=test_s,
        master_seed=args.seed,
        run_group_cv=True,
    )
    sel = card["selected_model"]
    tm = card["model_comparison"][sel]["test_metrics"]
    cv = card["model_comparison"][sel]["group_cv"]
    print(
        f"[DAID] Selected '{sel}' ({card['serialization']}) -> '{args.model_dir}' | "
        f"CV AUROC={cv.get('auroc_mean')}±{cv.get('auroc_std')} | "
        f"Holdout({test_s[0]}) AUROC={tm['auroc']}, AUPRC={tm['auprc']}, F1={tm['f1']}, Brier={tm['brier_score']}"
    )
    print(f"  All evaluated models: {list(card['model_comparison'].keys())}")
    if card.get("exported_native_models"):
        print(f"  Native non-pickle exports: {list(card['exported_native_models'].keys())}")


def cmd_evaluate(args: argparse.Namespace) -> None:
    scenarios = _load_scenarios_combined(args.data_dir, args.real_dir)
    predictor = FireRiskPredictor(args.model_dir) if (args.model_dir / "model_card.json").is_file() else None
    seeds = tuple(int(s) for s in args.seeds.split(","))
    summary = run_paired_evaluation(
        scenarios,
        args.run_dir,
        seeds=seeds,
        max_steps=args.max_steps,
        risk_predictor=predictor,
    )

    # DRAGO data validation audit.
    val_s = ("canyon_updraft",) if "canyon_updraft" in scenarios else ()
    test_s = ("nilgiris_mudumalai_real",) if "nilgiris_mudumalai_real" in scenarios else ("plateau_crown_run",)
    train_s = tuple(sorted(set(scenarios.keys()) - set(val_s) - set(test_s)))
    audit = audit_scenarios(scenarios, train_ids=train_s, val_ids=val_s, test_ids=test_s)
    atomic_write_bytes(args.run_dir / "data_validation_report.json", canonical_json_bytes(audit))

    # Extreme-condition robustness stress tests.
    stress = run_stress_tests(
        scenarios,
        risk_predictor=predictor,
        seed=args.seed,
        max_steps=args.max_steps,
    )
    atomic_write_bytes(args.run_dir / "stress_tests.json", canonical_json_bytes(stress))

    # Adaption Labs offline SITREP & multilingual alert JSONL export.
    runs_records = pd.read_csv(args.run_dir / "evaluation_runs.csv").to_dict(orient="records")
    adapt_meta = export_adaption_bundle(summary, runs_records, args.adaption_dir)

    print(f"[EVAL] Completed paired evaluation across {len(scenarios)} scenarios -> '{args.run_dir}'")
    for pname, metrics in summary["summary_by_policy"].items():
        print(
            f"  - {pname:24s} | burned={metrics['mean_burned_area_ha']:6.2f} ha | "
            f"contain={metrics['mean_containment_time_min']:5.1f} min ({metrics['containment_rate_pct']:5.1f}%) | "
            f"assets={metrics['mean_protected_assets_pct']:5.2f}% | "
            f"dist={metrics['mean_travel_distance_km']:5.2f} km | "
            f"violations={metrics['total_constraint_violations']}"
        )
    print("  Deltas (opt vs greedy):", summary["deltas_opt_vs_greedy"])
    print(f"[STRESS] Completed 3 extreme regimes -> '{args.run_dir / 'stress_tests.json'}'")
    for sname, sinfo in stress["summary"].items():
        print(
            f"  - {sname:24s} | greedy={sinfo['greedy_mean_burned_ha']:6.2f} ha | "
            f"opt={sinfo['opt_mean_burned_ha']:6.2f} ha ({sinfo['burned_area_pct_change']}%) | "
            f"violations={sinfo['total_violations']}"
        )
    print(
        f"[ADAPTION] Exported {adapt_meta['n_sitrep_examples']} SITREP SFT pairs & "
        f"{adapt_meta['n_alert_seeds']} alert seeds -> '{args.adaption_dir}'"
    )


def cmd_all(args: argparse.Namespace) -> None:
    cmd_generate(args)
    if not (args.real_dir / "real_index.json").is_file():
        print("[INFO] No cached real Nilgiris data found; run 'fetch-real' first if online.")
    cmd_train(args)
    cmd_evaluate(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fireline", description="THE FIRELINE offline CLI")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_SYNTH_DIR)
    parser.add_argument("--real-dir", type=Path, default=DEFAULT_REAL_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--adaption-dir", type=Path, default=DEFAULT_ADAPTION_DIR)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--seeds", type=str, default="101,202,303")
    parser.add_argument("--max-steps", type=int, default=36)

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate", help="Generate synthetic counterfactual scenarios")
    sub.add_parser("fetch-real", help="Fetch and cache real Nilgiris Copernicus DEM + ERA5 weather")
    sub.add_parser("train", help="Train DAID models (LogReg/RF/HGB + LightGBM/XGBoost) with GroupKFold CV")
    sub.add_parser("evaluate", help="Run paired evaluation, data audit, stress tests & Adaption export")
    sub.add_parser("all", help="Run generate -> train -> evaluate -> stress -> export")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    handlers = {
        "generate": cmd_generate,
        "fetch-real": cmd_fetch_real,
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "all": cmd_all,
    }
    handlers[args.command](args)


if __name__ == "__main__":
    main()
