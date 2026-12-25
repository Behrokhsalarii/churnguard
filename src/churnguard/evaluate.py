"""Evaluation utilities: metrics, CV harness, uncertainty, thresholds.

Protocol invariants enforced here:

* Model selection uses cross-validation on the TRAINING portion only.
* The held-out test set is evaluated once, after the model, its calibration
  and its operating threshold are frozen.
* Uncertainty is reported (bootstrap CIs), not just point estimates, so the
  reader can tell a real improvement from noise.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

ModelFactory = Callable[[np.ndarray], object]
"""Factory: given the fold-training labels, return a fresh classifier.

Factories (rather than pre-built estimators) let class-weight-like
parameters such as XGBoost's ``scale_pos_weight`` be computed from the
fold-training labels only -- never from validation labels.
"""


def compute_metrics(y_true, proba, threshold: float) -> dict[str, float]:
    """Full metric set at a frozen threshold, from probabilities."""
    y_true = np.asarray(y_true)
    proba = np.clip(np.asarray(proba, dtype=float), 1e-9, 1 - 1e-9)
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "log_loss": float(log_loss(y_true, proba, labels=[0, 1])),
        "brier": float(brier_score_loss(y_true, proba)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "mcc": float(matthews_corrcoef(y_true, pred)),
        "flagged_share": float(pred.mean()),
    }


def repeated_cv(
    factories: dict[str, ModelFactory],
    X: pd.DataFrame,
    y: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    make_pipeline_fn: Callable,
) -> pd.DataFrame:
    """Run every factory over identical folds; return per-fold metrics.

    The threshold used inside CV (0.5) is only a reporting convention for
    fold-level F1/precision/recall; selection uses the threshold-free
    ``pr_auc``. The operational threshold is chosen separately afterwards.
    """
    rows: list[dict] = []
    y_arr = np.asarray(y)
    for name, factory in factories.items():
        for fold, (tr_idx, va_idx) in enumerate(cv_splits):
            estimator = factory(y_arr[tr_idx])
            pipe = make_pipeline_fn(estimator)
            pipe.fit(X.iloc[tr_idx], y_arr[tr_idx])
            proba = pipe.predict_proba(X.iloc[va_idx])[:, 1]
            metrics = compute_metrics(y_arr[va_idx], proba, threshold=0.5)
            metrics.update({"model": name, "fold": fold})
            rows.append(metrics)
    return pd.DataFrame(rows)


def summarise_cv(per_fold: pd.DataFrame, primary: str = "pr_auc") -> pd.DataFrame:
    """Mean +/- std across folds, sorted by the primary metric."""
    grouped = per_fold.groupby("model")
    summary = grouped.agg(
        **{f"{m}_mean": (m, "mean") for m in ["pr_auc", "roc_auc", "brier", "log_loss"]},
        **{f"{m}_std": (m, "std") for m in ["pr_auc", "roc_auc"]},
        n_fits=("fold", "count"),
    ).reset_index()
    return summary.sort_values(f"{primary}_mean", ascending=False).reset_index(drop=True)


def bootstrap_ci(
    y_true,
    proba,
    *,
    n_replicates: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, tuple[float, float]]:
    """Percentile bootstrap CIs for ROC-AUC and PR-AUC on a fixed test set."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    roc_vals, pr_vals = [], []
    for _ in range(n_replicates):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        roc_vals.append(roc_auc_score(y_true[idx], proba[idx]))
        pr_vals.append(average_precision_score(y_true[idx], proba[idx]))
    lo = alpha / 2
    hi = 1 - alpha / 2
    return {
        "roc_auc": (float(np.quantile(roc_vals, lo)), float(np.quantile(roc_vals, hi))),
        "pr_auc": (float(np.quantile(pr_vals, lo)), float(np.quantile(pr_vals, hi))),
    }


def select_threshold_by_cost(
    y_true,
    proba,
    *,
    cost_fn: float = 10.0,
    cost_fp: float = 1.0,
    offer_success_rate: float = 0.25,
    n_grid: int = 400,
) -> tuple[float, float]:
    """Threshold minimising expected business cost on OOF predictions.

    Economic model (all values in "offer-cost units", replace with the
    operator's finance numbers before operational use)::

        contact a customer     -> pay cost_fp (the retention offer)
        contacted churner      -> offer saves them with probability
                                  ``offer_success_rate``; otherwise the
                                  gross loss ``cost_fn`` is still incurred
        uncontacted churner    -> gross loss ``cost_fn``

        expected cost = FP*cost_fp
                      + TP*(cost_fp + (1-success)*cost_fn)
                      + FN*cost_fn

    Returns ``(threshold, total_expected_cost)``.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    grid = np.quantile(proba, np.linspace(0.01, 0.99, n_grid))
    grid = np.unique(np.concatenate([[0.05], grid, [0.95]]))
    best_thr, best_cost = float(grid[0]), np.inf
    for thr in grid:
        pred = proba >= thr
        tp = int(np.sum(pred & (y_true == 1)))
        fp = int(np.sum(pred & (y_true == 0)))
        fn = int(np.sum((~pred) & (y_true == 1)))
        cost = fp * cost_fp + tp * (cost_fp + (1.0 - offer_success_rate) * cost_fn) \
            + fn * cost_fn
        if cost < best_cost:
            best_thr, best_cost = float(thr), float(cost)
    return best_thr, best_cost


def threshold_sensitivity(
    y_true, proba, gross_loss: float = 10.0, success_rate: float = 0.25
) -> pd.DataFrame:
    """How the threshold moves when the business assumptions are wrong."""
    scenarios = [
        ("loss=5, success=25%", 5.0, 0.25),
        ("loss=10, success=15%", gross_loss, 0.15),
        ("loss=10, success=25% (base)", gross_loss, success_rate),
        ("loss=10, success=40%", gross_loss, 0.40),
        ("loss=20, success=25%", 20.0, 0.25),
    ]
    rows = []
    for label, loss, success in scenarios:
        thr, cost = select_threshold_by_cost(
            y_true, proba, cost_fn=loss, cost_fp=1.0, offer_success_rate=success
        )
        m = compute_metrics(y_true, proba, thr)
        rows.append({
            "scenario": label,
            "gross_loss_offers": loss,
            "offer_success_rate": success,
            "threshold": thr,
            "expected_cost": cost,
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "flagged_share": m["flagged_share"],
        })
    return pd.DataFrame(rows)


def expected_cost_curves(y_true, proba) -> pd.DataFrame:
    """Expected-cost-per-1,000 curves over a threshold grid (for plotting)."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    grid = np.unique(np.quantile(proba, np.linspace(0.01, 0.99, 200)))
    scenarios = {
        "cost_loss5_s25": (5.0, 0.25),
        "cost_loss10_s15": (10.0, 0.15),
        "cost_loss10_s25": (10.0, 0.25),
        "cost_loss10_s40": (10.0, 0.40),
        "cost_loss20_s25": (20.0, 0.25),
    }
    rows = []
    scale = 1000.0 / len(y_true)
    for thr in grid:
        pred = proba >= thr
        tp = int(np.sum(pred & (y_true == 1)))
        fp = int(np.sum(pred & (y_true == 0)))
        fn = int(np.sum((~pred) & (y_true == 1)))
        row = {"threshold": float(thr)}
        for label, (loss, success) in scenarios.items():
            row[label] = (
                fp + tp * (1.0 + (1.0 - success) * loss) + fn * loss
            ) * scale
        rows.append(row)
    return pd.DataFrame(rows)


def lift_table(y_true, proba, fractions=(0.05, 0.10, 0.20, 0.30, 0.50)) -> pd.DataFrame:
    """Cumulative churner capture when contacting the highest-risk fraction."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    order = np.argsort(-proba)
    y_sorted = y_true[order]
    total_pos = y_true.sum()
    base_rate = y_true.mean()
    rows = []
    for frac in fractions:
        k = int(round(frac * len(y_true)))
        caught = int(y_sorted[:k].sum())
        rows.append({
            "contacted_fraction": frac,
            "churners_caught_share": caught / total_pos if total_pos else 0.0,
            "precision_in_contacted": caught / k if k else 0.0,
            "lift": (caught / k) / base_rate if k and base_rate else 0.0,
        })
    return pd.DataFrame(rows)


def subgroup_metrics(
    raw: pd.DataFrame, y_true, proba, threshold: float
) -> pd.DataFrame:
    """Performance slices that a responsible deployment must inspect.

    Cell2Cell has no gender column; the slices available are household age
    band, marital status and occupation -- proxies that can reveal uneven
    error rates across customer segments.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    age_band = pd.cut(
        raw["AgeHH1"],
        bins=[-np.inf, 34, 54, np.inf],
        labels=["AgeHH1 <=34", "AgeHH1 35-54", "AgeHH1 >=55"],
    ).astype(object)
    age_band[raw["AgeHH1"].isna()] = "AgeHH1 missing"
    slices = {
        "all_customers": pd.Series(["all"] * len(raw), index=raw.index),
        "age_band": age_band,
        "marital_status": raw["MaritalStatus"].astype(object),
        "occupation": raw["Occupation"].astype(object),
        "prizm_segment": raw["PrizmCode"].astype(object),
    }
    rows = []
    for slice_name, keys in slices.items():
        key_series = pd.Series(np.asarray(keys, dtype=object))
        for level, idx in key_series.groupby(key_series, sort=True).groups.items():
            positions = np.asarray(idx)
            if len(positions) < 100 or len(np.unique(y_true[positions])) < 2:
                continue
            rows.append({
                "slice": slice_name,
                "level": str(level),
                "n": int(len(positions)),
                "churn_rate": float(y_true[positions].mean()),
                "pr_auc": float(average_precision_score(y_true[positions], proba[positions])),
                "recall_at_threshold": float(
                    recall_score(y_true[positions], pred[positions], zero_division=0)
                ),
                "flag_rate": float(pred[positions].mean()),
            })
    return pd.DataFrame(rows).sort_values(["slice", "level"]).reset_index(drop=True)


def confusion_counts(y_true, proba, threshold: float) -> dict[str, int]:
    """TP/FP/TN/FN as plain business-readable counts."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"true_positives": int(tp), "false_positives": int(fp),
            "true_negatives": int(tn), "false_negatives": int(fn)}


def calibrated_oof_probabilities(
    make_fitted_pipeline: Callable[[int], object],
    X: pd.DataFrame,
    y: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Out-of-fold CALIBRATED probabilities on the training portion.

    ``make_fitted_pipeline(seed)`` must return an unfitted pipeline; each
    fold is trained on the fold-train part, calibrated with inner CV, and
    used to predict the held-out fold. The assembled OOF vector is the only
    honest basis for threshold selection.
    """
    from sklearn.calibration import CalibratedClassifierCV

    y_arr = np.asarray(y)
    oof = np.zeros(len(y_arr), dtype=float)
    for tr_idx, va_idx in splits:
        base = make_fitted_pipeline(int(tr_idx[0]))
        calibrated = CalibratedClassifierCV(base, method="isotonic", cv=3)
        calibrated.fit(X.iloc[tr_idx], y_arr[tr_idx])
        oof[va_idx] = calibrated.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


__all__ = [
    "compute_metrics", "repeated_cv", "summarise_cv", "bootstrap_ci",
    "select_threshold_by_cost", "threshold_sensitivity",
    "expected_cost_curves", "lift_table", "subgroup_metrics",
    "confusion_counts", "calibrated_oof_probabilities",
]
