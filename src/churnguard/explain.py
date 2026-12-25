"""Model explanation at the level a retention manager can act on.

Two complementary views, both computed on RAW features:

1. **Permutation importance on raw columns.** One raw column at a time is
   shuffled in held-out data and the PR-AUC drop is measured. Because the
   shuffle happens before the pipeline, the result is automatically grouped
   (all one-hot expansions of a raw feature move together), model-agnostic,
   and expressed in business units ("shuffling CurrentEquipmentDays costs
   us X PR-AUC"). This is the primary evidence.

2. **Grouped SHAP** (tree models only). SHAP values on the preprocessed
   matrix are aggregated back to raw features, and per-customer positive
   contributions are translated into plain-language reasons for the API/CLI.
   SHAP cross-checks the permutation ranking; it is never the sole evidence,
   because raw tree importances are known to be biased.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from churnguard.data import DROPPED_COLUMNS, PREDICTOR_COLUMNS
from churnguard.pipeline import grouped_feature_name, numeric_columns_after_cleaning

log = logging.getLogger(__name__)

_TREE_CLASS_NAMES = {
    "XGBClassifier", "LGBMClassifier", "RandomForestClassifier",
    "ExtraTreesClassifier", "GradientBoostingClassifier",
}


def is_tree_model(pipeline) -> bool:
    """True if the fitted classifier supports TreeExplainer-style SHAP."""
    base = _base_pipeline(pipeline)
    clf = base.named_steps["classifier"]
    return type(clf).__name__ in _TREE_CLASS_NAMES


def _unwrapped_classifier(pipeline):
    return _base_pipeline(pipeline).named_steps["classifier"]


def _base_pipeline(pipeline):
    """The underlying preprocessing Pipeline inside a calibrated wrapper.

    Handles both shapes used in this project: a plain sklearn Pipeline
    (``named_steps`` present) and a ``CalibratedClassifierCV`` wrapping one
    (``calibrated_classifiers_[0].estimator`` is the fitted inner pipeline).
    """
    if hasattr(pipeline, "calibrated_classifiers_"):
        return pipeline.calibrated_classifiers_[0].estimator
    return pipeline


def _positive_class_shap(raw_values) -> np.ndarray:
    """Normalise the many SHAP output shapes to (n_samples, n_features)."""
    if isinstance(raw_values, list):  # older SHAP: [class0, class1]
        arr = np.asarray(raw_values[1], dtype=float)
    else:
        arr = np.asarray(raw_values, dtype=float)
        if arr.ndim == 3:  # (n, features, classes) or (classes, n, features)
            if arr.shape[0] == 2 and arr.shape[2] != 2:
                arr = arr[1]
            else:
                arr = arr[:, :, 1] if arr.shape[2] == 2 else arr[:, :, -1]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def shap_matrix(pipeline, X_raw: pd.DataFrame):
    """Return (positive-class SHAP matrix, preprocessed feature names)."""
    import shap

    base = _base_pipeline(pipeline)
    # The preprocessor alone expects CLEANED columns; the cleaner must run
    # first or raw strings such as HandsetPrice="Unknown" reach np.asarray(float).
    cleaned = base.named_steps["cleaner"].transform(X_raw)
    preprocessor = base.named_steps["preprocessor"]
    transformed = preprocessor.transform(cleaned)
    if hasattr(transformed, "toarray"):
        matrix = transformed.toarray()
    else:
        matrix = np.asarray(transformed, dtype=float)
    names = list(preprocessor.get_feature_names_out())
    clf = _unwrapped_classifier(pipeline)
    explainer = shap.TreeExplainer(clf)
    values = _positive_class_shap(explainer(matrix).values)
    if values.shape[1] != matrix.shape[1]:
        raise ValueError(
            f"SHAP shape mismatch: values {values.shape} vs matrix {matrix.shape}"
        )
    return values, names


def grouped_shap_importance(
    pipeline, X_raw: pd.DataFrame, top_n: int = 20
) -> pd.DataFrame:
    """Mean |SHAP| aggregated back to raw predictor names."""
    values, names = shap_matrix(pipeline, X_raw)
    numeric_cols = numeric_columns_after_cleaning()
    grouped: dict[str, float] = {}
    for j, name in enumerate(names):
        base = grouped_feature_name(str(name), numeric_cols)
        grouped[base] = grouped.get(base, 0.0) + float(np.abs(values[:, j]).mean())
    out = (
        pd.Series(grouped, name="mean_abs_shap")
        .sort_values(ascending=False)
        .head(top_n)
        .rename_axis("feature").reset_index()
    )
    out["share"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    return out


def customer_reasons(pipeline, raw_row: pd.DataFrame, top_k: int = 5) -> list[dict]:
    """Plain-language top risk-increasing factors for one raw customer.

    Positive grouped SHAP contributions are ranked; each is returned with
    the customer's raw value so a retention agent can see *why* this
    customer was flagged and what conversation to have.
    """
    if not is_tree_model(pipeline):
        return []
    try:
        values, names = shap_matrix(pipeline, raw_row)
    except Exception as exc:  # explanations must never break scoring
        log.warning("SHAP explanation unavailable: %s", exc)
        return []
    numeric_cols = numeric_columns_after_cleaning()
    grouped: dict[str, float] = {}
    for j, name in enumerate(names):
        base = grouped_feature_name(str(name), numeric_cols)
        grouped[base] = grouped.get(base, 0.0) + float(values[0, j])
    ranked = sorted(grouped.items(), key=lambda kv: kv[1], reverse=True)
    reasons = []
    for feature, contribution in ranked:
        if contribution <= 0 or len(reasons) >= top_k:
            continue
        if feature not in raw_row.columns:
            continue
        value = raw_row.iloc[0][feature]
        reasons.append({
            "feature": feature,
            "value": None if pd.isna(value) else str(value),
            "effect": "increases churn risk",
            "shap_value": round(contribution, 4),
        })
    return reasons


def permutation_importance_raw(
    pipeline,
    X_raw: pd.DataFrame,
    y: np.ndarray,
    *,
    columns: list[str] | None = None,
    n_repeats: int = 5,
    max_rows: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """PR-AUC drop when each raw column is shuffled (held-out rows only)."""
    rng = np.random.default_rng(seed)
    X = X_raw.reset_index(drop=True)
    y = np.asarray(y)
    if len(X) > max_rows:
        idx = rng.choice(len(X), size=max_rows, replace=False)
        X, y = X.iloc[idx].reset_index(drop=True), y[idx]
    cols = columns or [c for c in PREDICTOR_COLUMNS if c not in DROPPED_COLUMNS]
    baseline = average_precision_score(y, pipeline.predict_proba(X)[:, 1])
    rows = []
    for col in cols:
        if col not in X.columns:
            continue
        drops = []
        original = X[col].to_numpy(copy=True)
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[col] = rng.permutation(original)
            score = average_precision_score(
                y, pipeline.predict_proba(shuffled)[:, 1]
            )
            drops.append(baseline - score)
        rows.append({
            "feature": col,
            "pr_auc_drop_mean": float(np.mean(drops)),
            "pr_auc_drop_std": float(np.std(drops)),
            "baseline_pr_auc": float(baseline),
        })
    return (
        pd.DataFrame(rows)
        .sort_values("pr_auc_drop_mean", ascending=False)
        .reset_index(drop=True)
    )
