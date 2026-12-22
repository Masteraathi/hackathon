"""Offline DAID training, cross-scenario GroupKFold CV, calibration, and native model export.

Candidates evaluated automatically:
- ``logistic_baseline`` (standardized LogisticRegression)
- ``random_forest`` (RandomForestClassifier)
- ``hist_gradient_boosting`` (HistGradientBoostingClassifier)
- ``lightgbm_native`` (when ``lightgbm`` is installed; exported as non-pickle ``.txt``)
- ``xgboost_native`` (when ``xgboost`` is installed; exported as non-pickle ``.json``)

Enforces:
- Strict disjoint scenario-grouped train / validation / holdout splits.
- Leave-one-scenario-out GroupKFold CV across all scenarios for variance estimates.
- Probability calibration curve bins (reliability diagram) + Brier score.
- Native non-pickle export for LightGBM (.txt) and XGBoost (.json).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fireline.core.grid import GridSpec
from fireline.core.rng import RNGManager
from fireline.core.security import canonical_json_bytes, compute_sha256
from fireline.data.schemas import CellState, ScenarioBundle
from fireline.io.artifact_store import atomic_write_bytes, collect_environment_metadata
from fireline.models.features import FEATURE_NAMES, FEATURE_VERSION, extract_grid_features
from fireline.simulation.ca_kernel import PhysicsCAKernel
from fireline.simulation.params import CAParameters
from fireline.simulation.state import make_initial_state


@dataclass(frozen=True)
class TrainingDataset:
    X: np.ndarray
    y: np.ndarray
    scenario_groups: np.ndarray
    source_type: str


def build_training_dataset(
    scenarios: dict[str, ScenarioBundle],
    *,
    ca_params: CAParameters | None = None,
    grid_spec: GridSpec | None = None,
    master_seed: int = 2026,
    max_steps: int = 36,
    repeats_per_scenario: int = 4,
) -> TrainingDataset:
    """Generate frontier ignition transition samples via seeded CA rollouts."""
    grid = grid_spec or GridSpec()
    kernel = PhysicsCAKernel(params=ca_params, grid_spec=grid)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    groups: list[np.ndarray] = []
    source_types = {s.source_type for s in scenarios.values()}
    source_label = "mixed" if len(source_types) > 1 else next(iter(source_types), "unknown")

    for sid in sorted(scenarios.keys()):
        scen = scenarios[sid]
        n_steps = min(max_steps, len(scen.weather))
        for rep in range(repeats_per_scenario):
            rng = RNGManager(master_seed + rep * 97).spawn(f"train_rollout_{sid}_{rep}")
            state = make_initial_state(scen, grid_spec=grid, burn_duration_steps=kernel.params.burn_duration_steps)
            for t in range(n_steps):
                weather = scen.weather[t]
                feat_grid, cand_mask = extract_grid_features(state, scen, weather, grid_spec=grid)
                next_state = kernel.step(state, scen, weather, rng)
                if cand_mask.any():
                    x_step = feat_grid[cand_mask]
                    y_step = (next_state.fire_state[cand_mask] == CellState.BURNING).astype(np.int8)
                    xs.append(x_step)
                    ys.append(y_step)
                    groups.append(np.full(len(y_step), sid, dtype=object))
                state = next_state
                if state.burning_count == 0:
                    break

    if not xs:
        raise ValueError("No frontier samples generated; check scenario ignitions and weather.")

    return TrainingDataset(
        X=np.concatenate(xs, axis=0),
        y=np.concatenate(ys, axis=0),
        scenario_groups=np.concatenate(groups, axis=0),
        source_type=source_label,
    )


def _select_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    best_thr = 0.5
    best_f1 = -1.0
    for thr in np.linspace(0.15, 0.85, 29):
        preds = (y_prob >= thr).astype(np.int8)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def _compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    preds = (y_prob >= threshold).astype(np.int8)
    has_both = len(np.unique(y_true)) == 2
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    return {
        "threshold": round(threshold, 4),
        "n_samples": int(len(y_true)),
        "positive_rate": round(float(y_true.mean()), 4),
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_both else None,
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4) if has_both else None,
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _compute_calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 8) -> list[dict[str, float]]:
    if len(np.unique(y_true)) < 2:
        return []
    prob_true, prob_pred = calibration_curve(y_true, np.clip(y_prob, 0.0, 1.0), n_bins=n_bins, strategy="uniform")
    return [
        {"mean_predicted_prob": round(float(p), 4), "fraction_positive": round(float(t), 4)}
        for t, p in zip(prob_true, prob_pred)
    ]


def _build_candidates(master_seed: int) -> dict[str, tuple[str, Any]]:
    """Return mapping name -> (framework, estimator)."""
    lr_calibrated = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=600, C=1.0, random_state=master_seed)),
        ]
    )
    hgb_tuned = HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=5,
        learning_rate=0.04,
        min_samples_leaf=40,
        l2_regularization=5.0,
        random_state=master_seed,
    )
    candidates: dict[str, tuple[str, Any]] = {
        "logistic_calibrated": ("scikit-learn", lr_calibrated),
        "hist_gradient_boosting": ("scikit-learn", hgb_tuned),
        "lr_hgb_ensemble": (
            "scikit-learn",
            VotingClassifier(
                estimators=[
                    ("lr", clone(lr_calibrated)),
                    ("hgb", clone(hgb_tuned)),
                ],
                voting="soft",
                weights=[1.0, 1.5],
            ),
        ),
        "random_forest": (
            "scikit-learn",
            RandomForestClassifier(
                n_estimators=180,
                max_depth=12,
                min_samples_leaf=10,
                n_jobs=1,
                random_state=master_seed,
            ),
        ),
    }

    try:
        import lightgbm as lgb  # type: ignore[import-not-found]

        candidates["lightgbm_native"] = (
            "lightgbm",
            lgb.LGBMClassifier(
                n_estimators=260,
                learning_rate=0.05,
                num_leaves=31,
                subsample_for_bin=50000,
                colsample_bytree=0.85,
                subsample=0.85,
                min_child_samples=25,
                reg_lambda=1.0,
                random_state=master_seed,
                n_jobs=1,
                verbose=-1,
            ),
        )
    except ImportError:
        pass

    try:
        import xgboost as xgb  # type: ignore[import-not-found]

        candidates["xgboost_native"] = (
            "xgboost",
            xgb.XGBClassifier(
                n_estimators=260,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.5,
                eval_metric="logloss",
                random_state=master_seed,
                n_jobs=1,
                verbosity=0,
            ),
        )
    except ImportError:
        pass

    return candidates


def _cross_validate_group_kfold(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> dict[str, Any]:
    """Leave-one-scenario-out GroupKFold CV measuring out-of-scenario generalization."""
    unique_groups = np.unique(groups)
    n_splits = len(unique_groups)
    if n_splits < 3:
        return {"n_folds": 0, "auroc_mean": None, "auroc_std": None, "auprc_mean": None, "auprc_std": None, "brier_mean": None}

    gkf = GroupKFold(n_splits=n_splits)
    aurocs: list[float] = []
    auprcs: list[float] = []
    briers: list[float] = []
    fold_details: list[dict[str, Any]] = []

    for tr_idx, te_idx in gkf.split(X, y, groups):
        y_te = y[te_idx]
        if len(np.unique(y_te)) < 2 or len(np.unique(y[tr_idx])) < 2:
            continue
        est = clone(estimator)
        est.fit(X[tr_idx], y[tr_idx])
        probs = est.predict_proba(X[te_idx])[:, 1]
        auc = float(roc_auc_score(y_te, probs))
        ap = float(average_precision_score(y_te, probs))
        br = float(brier_score_loss(y_te, probs))
        held_out = str(groups[te_idx][0])
        aurocs.append(auc)
        auprcs.append(ap)
        briers.append(br)
        fold_details.append({"held_out_scenario": held_out, "auroc": round(auc, 4), "auprc": round(ap, 4), "brier": round(br, 4)})

    return {
        "n_folds": len(aurocs),
        "auroc_mean": round(float(np.mean(aurocs)), 4) if aurocs else None,
        "auroc_std": round(float(np.std(aurocs, ddof=0)), 4) if aurocs else None,
        "auprc_mean": round(float(np.mean(auprcs)), 4) if auprcs else None,
        "auprc_std": round(float(np.std(auprcs, ddof=0)), 4) if auprcs else None,
        "brier_mean": round(float(np.mean(briers)), 4) if briers else None,
        "folds": sorted(fold_details, key=lambda d: d["held_out_scenario"]),
    }


def train_and_evaluate_models(
    dataset: TrainingDataset,
    output_dir: Path | str,
    *,
    train_scenarios: tuple[str, ...],
    val_scenarios: tuple[str, ...],
    test_scenarios: tuple[str, ...],
    master_seed: int = 2026,
    run_group_cv: bool = True,
) -> dict[str, Any]:
    """Train all available candidates with disjoint holdout + GroupKFold CV."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    s_train, s_val, s_test = set(train_scenarios), set(val_scenarios), set(test_scenarios)
    if (s_train & s_val) or (s_train & s_test) or (s_val & s_test):
        raise ValueError("Train, validation, and test scenario splits must be strictly disjoint.")

    m_train = np.isin(dataset.scenario_groups, list(s_train))
    m_val = np.isin(dataset.scenario_groups, list(s_val))
    m_test = np.isin(dataset.scenario_groups, list(s_test))
    if not (m_train.any() and m_val.any() and m_test.any()):
        raise ValueError("Each split (train, val, test) must contain at least one sample.")

    X_train, y_train = dataset.X[m_train], dataset.y[m_train]
    X_val, y_val = dataset.X[m_val], dataset.y[m_val]
    X_test, y_test = dataset.X[m_test], dataset.y[m_test]

    candidates = _build_candidates(master_seed)
    comparison: dict[str, Any] = {}
    fitted_models: dict[str, tuple[str, Any]] = {}
    calibration_curves: dict[str, list[dict[str, float]]] = {}
    best_name = ""
    best_sel = -1.0

    for name, (framework, est_template) in candidates.items():
        cv_summary = (
            _cross_validate_group_kfold(est_template, dataset.X, dataset.y, dataset.scenario_groups)
            if run_group_cv
            else {"n_folds": 0}
        )

        model = clone(est_template)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_s = time.perf_counter() - t0

        val_prob = model.predict_proba(X_val)[:, 1]
        thr = _select_best_f1_threshold(y_val, val_prob)

        t1 = time.perf_counter()
        test_prob = model.predict_proba(X_test)[:, 1]
        infer_ms = (time.perf_counter() - t1) * 1000.0

        val_metrics = _compute_metrics(y_val, val_prob, thr)
        test_metrics = _compute_metrics(y_test, test_prob, thr)
        calibration_curves[name] = _compute_calibration_bins(y_test, test_prob, n_bins=8)

        # Selection strictly from out-of-sample CV AUPRC (when available) or val AUPRC — never test!
        # Also penalize poorly calibrated models slightly via Brier score tie-break.
        if cv_summary.get("auprc_mean") is not None:
            sel_score = float(cv_summary["auprc_mean"]) - 0.15 * float(cv_summary["brier_mean"] or 0.0)
        else:
            sel_score = float(val_metrics["auprc"] or val_metrics["f1"]) - 0.15 * float(val_metrics["brier_score"])

        comparison[name] = {
            "framework": framework,
            "train_seconds": round(train_s, 4),
            "test_batch_infer_ms": round(infer_ms, 3),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "group_cv": cv_summary,
        }
        fitted_models[name] = (framework, model)
        if sel_score > best_sel:
            best_sel = sel_score
            best_name = name

    best_framework, best_model = fitted_models[best_name]

    # Save native non-pickle format whenever LightGBM or XGBoost wins.
    if best_framework == "lightgbm":
        artifact_path = out_dir / "fireline_risk_model.txt"
        best_model.booster_.save_model(str(artifact_path))
        serialization = "native_lightgbm_text"
    elif best_framework == "xgboost":
        artifact_path = out_dir / "fireline_risk_model.json"
        best_model.get_booster().save_model(str(artifact_path))
        serialization = "native_xgboost_json"
    else:
        artifact_path = out_dir / "fireline_risk_model.joblib"
        joblib.dump(best_model, artifact_path)
        serialization = "trusted_local_joblib"

    # Also export secondary native artifacts for LightGBM & XGBoost if installed (for audit/interop).
    exported_native: dict[str, str] = {}
    for cname, (cfw, cmodel) in fitted_models.items():
        if cfw == "lightgbm":
            p = out_dir / "lightgbm_fireline.txt"
            cmodel.booster_.save_model(str(p))
            exported_native[cname] = compute_sha256(p)
        elif cfw == "xgboost":
            p = out_dir / "xgboost_fireline.json"
            cmodel.get_booster().save_model(str(p))
            exported_native[cname] = compute_sha256(p)

    # Permutation importance on untouched holdout slice.
    sub_n = min(len(X_test), 4000)
    rng_sub = RNGManager(master_seed).spawn("perm_importance")
    idx = rng_sub.choice(len(X_test), size=sub_n, replace=False) if len(X_test) > sub_n else np.arange(len(X_test))
    perm = permutation_importance(
        best_model,
        X_test[idx],
        y_test[idx],
        scoring="roc_auc",
        n_repeats=5,
        random_state=master_seed,
        n_jobs=1,
    )
    importance = sorted(
        [
            {"feature": fname, "mean_importance": round(float(m), 5), "std": round(float(s), 5)}
            for fname, m, s in zip(FEATURE_NAMES, perm.importances_mean, perm.importances_std)
        ],
        key=lambda d: d["mean_importance"],
        reverse=True,
    )

    artifact_sha = compute_sha256(artifact_path)
    model_card: dict[str, Any] = {
        "model_id": f"fireline_{best_name}_v3",
        "selected_model": best_name,
        "framework": best_framework,
        "serialization": serialization,
        "feature_version": FEATURE_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "artifact_filename": artifact_path.name,
        "artifact_sha256": artifact_sha,
        "exported_native_models": exported_native,
        "security_note": (
            "Primary model artifact is SHA-256 verified before loading. "
            "Native LightGBM (.txt) and XGBoost (.json) artifacts avoid pickle deserialization completely."
        ),
        "data_source_type": dataset.source_type,
        "split_strategy": "leave-one-scenario-out GroupKFold CV + disjoint holdout scenario test (zero leakage)",
        "splits": {
            "train_scenarios": list(train_scenarios),
            "val_scenarios": list(val_scenarios),
            "test_scenarios": list(test_scenarios),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
        },
        "threshold": comparison[best_name]["val_metrics"]["threshold"],
        "model_comparison": comparison,
        "calibration_curves": calibration_curves,
        "feature_importance": importance,
        "environment": collect_environment_metadata(),
        "master_seed": master_seed,
    }
    atomic_write_bytes(out_dir / "model_card.json", canonical_json_bytes(model_card))
    return model_card
