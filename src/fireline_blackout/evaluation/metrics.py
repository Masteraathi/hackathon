"""Comprehensive probabilistic & spatial verification metrics for wildfire forecasting."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score


def compute_binary_metrics(y_true: np.ndarray, p_pred: np.ndarray, *, threshold: float = 0.5) -> dict[str, float]:
    """Compute AUROC, AUPRC, Brier, LogLoss, ECE, F1, IoU, and Dice on burnable cells."""
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.clip(np.asarray(p_pred, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
    pred = (p >= threshold).astype(int)

    inter = int(((pred == 1) & (y == 1)).sum())
    union = int(((pred == 1) | (y == 1)).sum())
    iou = float(inter / union) if union > 0 else 1.0
    dice = float(2.0 * inter / max(1, int(pred.sum() + y.sum()))) if (pred.sum() + y.sum()) > 0 else 1.0

    # Expected Calibration Error (10 equal-width bins).
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        m = (p >= lo) & (p < hi if i < 9 else p <= hi)
        if m.any():
            ece += (m.sum() / len(p)) * abs(float(p[m].mean()) - float(y[m].mean()))

    has_both = (y.min() != y.max())
    return {
        "n_cells": int(len(y)),
        "pos_count": int(y.sum()),
        "pos_rate": round(float(y.mean()), 5),
        "auroc": round(float(roc_auc_score(y, p)), 5) if has_both else 0.0,
        "auprc": round(float(average_precision_score(y, p)), 5) if has_both else 0.0,
        "brier": round(float(brier_score_loss(y, p)), 5),
        "logloss": round(float(log_loss(y, p, labels=[0, 1])), 5),
        "ece": round(float(ece), 5),
        "f1": round(float(f1_score(y, pred, zero_division=0)), 5),
        "iou": round(iou, 5),
        "dice": round(dice, 5),
        "pred_expected_count": round(float(p.sum()), 1),
    }


def reliability_diagram_bins(y_true: np.ndarray, p_pred: np.ndarray, *, n_bins: int = 10) -> list[dict[str, float]]:
    y = np.asarray(y_true, dtype=int).ravel()
    p = np.clip(np.asarray(p_pred, dtype=np.float64).ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if m.any():
            out.append(
                {
                    "bin_lo": round(float(lo), 2),
                    "bin_hi": round(float(hi), 2),
                    "count": int(m.sum()),
                    "mean_pred": round(float(p[m].mean()), 4),
                    "empirical_rate": round(float(y[m].mean()), 4),
                }
            )
    return out
