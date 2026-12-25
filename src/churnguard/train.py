"""End-to-end training with a leakage-free, test-blind protocol.

Protocol (each step is also narrated in the notebook and README):

1. Load + validate the raw Cell2Cell cohort; stratified 80/20 split.
2. Repeated stratified CV on the TRAINING portion only:
   - main comparison of six model families (unweighted), incl. a
     Dummy base-rate baseline;
   - an imbalance ablation for the winning family
     (no weighting vs class weighting) under identical folds.
3. RandomizedSearchCV tuning of the ACTUAL winning family/strategy
   (scoring = average precision, 5-fold CV on training data only).
4. Calibrated out-of-fold probabilities on the training portion ->
   operating threshold chosen by explicit business cost
   (FN : FP = configured ratio, default 5:1) + sensitivity table.
5. Final model = tuned pipeline calibrated with isotonic regression
   (5-fold ``CalibratedClassifierCV``), refit on all training data.
6. The held-out test set is now touched for the FIRST and only time:
   metrics, bootstrap CIs, confusion counts in business units, lift,
   subgroup slices, permutation importance (raw columns), grouped SHAP.
7. Artefacts: model joblib + provenance metadata, metrics JSON/CSV
   tables, figures, and a batch-scoring summary over the unlabelled
   20,000-customer holdout file (deployment simulation; no labels exist
   there, so no metric is claimed from it).

Run: ``python -m churnguard.train`` (full) or ``--fast`` (smoke run with
reduced repeats/search/bootstrap, used by CI).
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
from datetime import UTC, datetime
from importlib import metadata as importlib_metadata
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)

from churnguard.config import Config, load_config  # noqa: E402
from churnguard.data import (  # noqa: E402
    encode_target,
    load_raw,
    sha256_file,
)
from churnguard.evaluate import (  # noqa: E402
    bootstrap_ci,
    calibrated_oof_probabilities,
    compute_metrics,
    confusion_counts,
    expected_cost_curves,
    lift_table,
    repeated_cv,
    select_threshold_by_cost,
    subgroup_metrics,
    summarise_cv,
    threshold_sensitivity,
)
from churnguard.explain import (  # noqa: E402
    grouped_shap_importance,
    is_tree_model,
    permutation_importance_raw,
)
from churnguard.models import make_model_factories, tuning_search_space  # noqa: E402
from churnguard.pipeline import make_pipeline  # noqa: E402
from churnguard.predict import risk_tier  # noqa: E402

log = logging.getLogger(__name__)

NAVY = "#0f2a44"
TEAL = "#0e9a8b"
RED = "#d64545"
GREY = "#7a8aa0"


def _style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    log.info("Wrote %s", path)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def fig_cv_comparison(summary: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(summary))
    ax.bar(x, summary["pr_auc_mean"], yerr=summary["pr_auc_std"],
           color=TEAL, edgecolor=NAVY, capsize=4,
           error_kw={"elinewidth": 1.2})
    ax.set_xticks(x)
    ax.set_xticklabels(summary["model"], rotation=25, ha="right")
    ax.set_ylabel("CV PR-AUC (mean ± std)")
    ax.set_title("Model comparison — repeated stratified CV on training data only")
    ax.set_ylim(0, max(0.85, float((summary["pr_auc_mean"] + summary["pr_auc_std"]).max()) * 1.08))
    for xi, v in zip(x, summary["pr_auc_mean"], strict=True):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=9, color=NAVY)
    _save(fig, path)


def fig_roc_pr(y_test, proba, path: Path) -> None:
    from sklearn.metrics import auc

    fpr, tpr, _ = roc_curve(y_test, proba)
    precision, recall, _ = precision_recall_curve(y_test, proba)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(fpr, tpr, color=RED, lw=2, label=f"AUC = {auc(fpr, tpr):.3f}")
    axes[0].plot([0, 1], [0, 1], ls="--", color=GREY)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curve (held-out test)")
    axes[0].legend(loc="lower right")
    axes[1].plot(recall, precision, color=TEAL, lw=2,
                 label=f"PR-AUC = {auc(recall, precision):.3f}")
    base = float(np.mean(y_test))
    axes[1].axhline(base, ls="--", color=GREY, label=f"Base rate = {base:.3f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision–recall curve (held-out test)")
    axes[1].legend(loc="upper right")
    _save(fig, path)


def fig_calibration(y_true, proba, path: Path, n_bins: int = 10) -> None:
    df = pd.DataFrame({"y": y_true, "p": proba})
    df["bin"] = pd.qcut(df["p"], n_bins, duplicates="drop")
    grouped = df.groupby("bin", observed=True).agg(
        predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")
    ).reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot([0, 1], [0, 1], ls="--", color=GREY, label="Perfect calibration")
    ax.plot(grouped["predicted"], grouped["observed"], marker="o",
            color=NAVY, lw=2, label="Calibrated model")
    ax.set_xlabel("Mean predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration on held-out test (isotonic, decile bins)")
    ax.legend()
    _save(fig, path)


def fig_lift(lift: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(lift["contacted_fraction"] * 100, lift["churners_caught_share"] * 100,
            marker="o", color=RED, lw=2, label="Model ranking")
    ax.plot([0, 100], [0, 100], ls="--", color=GREY, label="Random contacting")
    ax.set_xlabel("Share of customer base contacted (%)")
    ax.set_ylabel("Share of all churners caught (%)")
    ax.set_title("Lift chart — held-out test")
    ax.legend(loc="upper left")
    _save(fig, path)


def fig_threshold_cost(costs: pd.DataFrame, chosen: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    palette = [NAVY, TEAL, RED, "#e8a020", "#5b4a8a", "#8a5a00"]
    for i, col in enumerate(c for c in costs.columns if c != "threshold"):
        ratio = col.replace("cost_", "").replace("_", " ")
        ax.plot(costs["threshold"], costs[col], label=ratio,
                lw=1.6, color=palette[i % len(palette)])
    ax.axvline(chosen, color=RED, ls="--", lw=1.5,
               label=f"Chosen threshold = {chosen:.3f} (base scenario)")
    ax.set_xlabel("Churn-probability threshold")
    ax.set_ylabel("Expected cost per 1,000 customers (offer units)")
    ax.set_title("Threshold choice on out-of-fold training predictions")
    ax.legend(ncol=2, fontsize=8, loc="upper right")
    ax.set_xlim(costs["threshold"].min(), costs["threshold"].max())
    _save(fig, path)


def fig_importance(df: pd.DataFrame, value_col: str, title: str, path: Path,
                   top_n: int = 15, xlabel: str = "") -> None:
    sub = df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, max(3.5, 0.42 * len(sub))))
    ax.barh(sub["feature"], sub[value_col], color=TEAL, edgecolor=NAVY)
    ax.set_xlabel(xlabel or value_col)
    ax.set_title(title)
    _save(fig, path)


def fig_churn_by_tenure_band(raw: pd.DataFrame, y: pd.Series, path: Path) -> None:
    band = pd.cut(raw["MonthsInService"], bins=[0, 6, 12, 18, 24, 36, 72],
                  labels=["<=6", "7-12", "13-18", "19-24", "25-36", ">36"])
    stats = y.groupby(band, observed=True).agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(stats.index.astype(str), stats["mean"] * 100, color=NAVY, edgecolor="white")
    ax.set_xlabel("MonthsInService band (descriptive, full labelled cohort)")
    ax.set_ylabel("Churn rate (%)")
    ax.set_title("Churn is not concentrated in new customers in this cohort")
    for i, (rate, n) in enumerate(zip(stats["mean"], stats["count"], strict=True)):
        ax.text(i, rate * 100 + 0.4, f"{rate:.1%}\n(n={n:,})", ha="center", fontsize=8)
    ax.set_ylim(0, max(stats["mean"] * 100) * 1.25)
    _save(fig, path)


# --------------------------------------------------------------------------
# Protocol steps
# --------------------------------------------------------------------------
def make_cv_splits(y: pd.Series, cfg: Config) -> list[tuple[np.ndarray, np.ndarray]]:
    cv = RepeatedStratifiedKFold(
        n_splits=cfg.cv_splits,
        n_repeats=cfg.effective_cv_repeats,
        random_state=cfg.seed,
    )
    return list(cv.split(np.zeros(len(y)), np.asarray(y)))


def run_ablation(
    winner: str,
    splits,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: Config,
) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Compare weighting strategies for the winning family, same folds."""
    frames = []
    for strategy in ("none", "balanced"):
        factories = make_model_factories(strategy, cfg.seed)
        if winner not in factories:
            continue
        per_fold = repeated_cv(
            {winner: factories[winner]}, X_train, y_train, splits, make_pipeline
        )
        per_fold["strategy"] = strategy
        frames.append(per_fold)
    per_fold_all = pd.concat(frames, ignore_index=True)
    # Strategy means (not per-model): the ablation question is weighting only.
    stats = (
        per_fold_all.groupby("strategy")
        .agg(pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
             roc_auc_mean=("roc_auc", "mean"), brier_mean=("brier", "mean"))
        .reset_index()
    )
    chosen = str(stats.sort_values("pr_auc_mean", ascending=False)
                 .iloc[0]["strategy"])
    log.info("Ablation for %s -> chosen strategy: %s\n%s", winner, chosen, stats)
    return chosen, per_fold_all, stats


def tune_winner(
    winner: str, strategy: str, X_train: pd.DataFrame, y_train: pd.Series, cfg: Config
):
    """RandomizedSearchCV (average precision) on training data only."""
    factory = make_model_factories(strategy, cfg.seed)[winner]
    base_estimator = factory(np.asarray(y_train))
    pipe = make_pipeline(base_estimator)
    search = RandomizedSearchCV(
        pipe,
        param_distributions=tuning_search_space(winner),
        n_iter=cfg.effective_tuning_candidates,
        scoring="average_precision",
        cv=StratifiedKFold(cfg.cv_splits, shuffle=True, random_state=cfg.seed),
        n_jobs=-1,
        refit=True,
        random_state=cfg.seed,
    )
    # Avoid nested parallelism: outer search parallelises, estimator single-threaded.
    try:
        pipe.set_params(**{"classifier__n_jobs": 1}) \
            if "n_jobs" in pipe.named_steps["classifier"].get_params() else None
    except Exception:  # noqa: BLE001 - thread setting is an optimisation only
        pass
    search.fit(X_train, y_train)
    try:  # restore full parallelism for the sequential final/calibration fits
        if "n_jobs" in search.best_estimator_.named_steps["classifier"].get_params():
            search.best_estimator_.set_params(classifier__n_jobs=-1)
    except Exception:  # noqa: BLE001
        pass
    log.info("Tuning %s (%s): best CV PR-AUC=%.4f params=%s",
             winner, strategy, search.best_score_, search.best_params_)
    return search


def library_versions() -> dict[str, str]:
    versions = {}
    for pkg in ("scikit-learn", "numpy", "pandas", "xgboost", "lightgbm",
                "shap", "joblib", "fastapi", "pydantic"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            versions[pkg] = "not installed"
    versions["python"] = platform.python_version()
    return versions


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def run_training(cfg: Config, *, skip_holdout: bool = False) -> dict:
    _style()
    root = cfg.root
    reports = root / cfg.reports_dir
    figures = reports / "figures"
    reports.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    # --- 1. Load, validate, split -------------------------------------
    raw = load_raw(root / cfg.train_path, require_target=True)
    y_all = encode_target(raw)
    X_train, X_test, y_train, y_test, raw_train, raw_test = train_test_split(
        raw.drop(columns=["Churn"]), y_all, raw,
        test_size=cfg.test_size, random_state=cfg.seed, stratify=y_all,
    )
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    raw_test = raw_test.reset_index(drop=True)
    log.info("Train %d (churn %.3f) | Test %d (churn %.3f)",
             len(X_train), y_train.mean(), len(X_test), y_test.mean())

    # --- 2. Repeated CV on training portion only -----------------------
    splits = make_cv_splits(y_train, cfg)
    factories_none = make_model_factories("none", cfg.seed)
    per_fold = repeated_cv(factories_none, X_train, y_train, splits, make_pipeline)
    cv_summary = summarise_cv(per_fold, cfg.primary_metric)
    log.info("CV summary:\n%s", cv_summary.to_string(index=False))
    real_models = cv_summary[cv_summary["model"] != "Dummy (base rate)"]
    winner = str(real_models.iloc[0]["model"])

    # --- 2b. Imbalance ablation for the winner -------------------------
    chosen_strategy, ablation_folds, ablation_stats = run_ablation(
        winner, splits, X_train, y_train, cfg
    )

    # --- 3. Tune the winning family/strategy ---------------------------
    search = tune_winner(winner, chosen_strategy, X_train, y_train, cfg)
    best_pipe = search.best_estimator_
    best_params = {k.replace("classifier__", ""): v
                   for k, v in search.best_params_.items()}

    # --- 4. Calibrated OOF on train -> business threshold --------------
    oof_splits = list(StratifiedKFold(
        cfg.cv_splits, shuffle=True, random_state=cfg.seed
    ).split(X_train, y_train))

    def _make_fresh(_seed: int):
        from sklearn.base import clone

        return make_pipeline(clone(best_pipe.named_steps["classifier"]))

    oof_proba = calibrated_oof_probabilities(_make_fresh, X_train, y_train, oof_splits)
    threshold, oof_cost = select_threshold_by_cost(
        y_train, oof_proba,
        cost_fn=cfg.cost_false_negative, cost_fp=cfg.cost_false_positive,
        offer_success_rate=cfg.offer_success_rate,
    )
    sensitivity = threshold_sensitivity(
        y_train, oof_proba,
        gross_loss=cfg.cost_false_negative, success_rate=cfg.offer_success_rate,
    )
    cost_curves = expected_cost_curves(y_train, oof_proba)
    log.info("Chosen threshold %.4f (OOF expected cost %.1f)", threshold, oof_cost)

    # --- 5. Final fit: tuned pipeline + isotonic calibration -----------
    final_model = CalibratedClassifierCV(best_pipe, method="isotonic", cv=cfg.cv_splits)
    final_model.fit(X_train, y_train)

    # --- 6. ONE evaluation pass over the held-out test set -------------
    proba_test = final_model.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test, proba_test, threshold)
    ci = bootstrap_ci(y_test, proba_test,
                      n_replicates=cfg.effective_bootstrap, seed=cfg.seed)
    confusion = confusion_counts(y_test, proba_test, threshold)
    lift = lift_table(y_test, proba_test)
    subgroups = subgroup_metrics(raw_test, y_test, proba_test, threshold)
    log.info("Test metrics: %s", json.dumps(test_metrics, indent=2))
    log.info("Confusion (business counts): %s", confusion)

    # Explanations (held-out rows only; never used for selection).
    perm = permutation_importance_raw(
        final_model, X_test, np.asarray(y_test),
        n_repeats=2 if cfg.fast else 3,
        max_rows=1500 if cfg.fast else 3000,
        seed=cfg.seed,
    )
    shap_df = None
    if is_tree_model(best_pipe):
        try:
            shap_df = grouped_shap_importance(
                best_pipe, X_test.sample(n=min(2000, len(X_test)),
                                         random_state=cfg.seed)
            )
        except Exception as exc:  # SHAP is secondary evidence; never fatal
            log.warning("Grouped SHAP unavailable: %s", exc)

    # --- 7. Deployment simulation on the unlabelled holdout ------------
    holdout_summary = None
    holdout_path = root / cfg.holdout_path
    if not skip_holdout and holdout_path.is_file():
        holdout_raw = load_raw(holdout_path, require_target=False)
        holdout_proba = final_model.predict_proba(holdout_raw)[:, 1]
        tiers = pd.Series([risk_tier(p) for p in holdout_proba]).value_counts()
        holdout_summary = {
            "n_customers": int(len(holdout_raw)),
            "mean_churn_probability": float(holdout_proba.mean()),
            "median_churn_probability": float(np.median(holdout_proba)),
            "flagged_at_threshold_share": float((holdout_proba >= threshold).mean()),
            "risk_tier_counts": {str(k): int(v) for k, v in tiers.items()},
            "note": "Unlabelled file: distribution check only, no metric claimed.",
        }
        log.info("Holdout scoring summary: %s", holdout_summary)

    # --- Artefacts ------------------------------------------------------
    model_path = root / cfg.model_path
    metadata_path = root / cfg.metadata_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)
    metadata = {
        "model_version": "1.0.0",
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "selected_model": winner,
        "imbalance_strategy": chosen_strategy,
        "best_params": best_params,
        "threshold": threshold,
        "threshold_policy": {
            "cost_false_negative": cfg.cost_false_negative,
            "cost_false_positive": cfg.cost_false_positive,
            "offer_success_rate": cfg.offer_success_rate,
            "selected_on": "calibrated out-of-fold predictions, training portion only",
        },
        "primary_metric": cfg.primary_metric,
        "test_metrics": test_metrics,
        "bootstrap_ci_95": {k: list(v) for k, v in ci.items()},
        "confusion_counts_test": confusion,
        "dataset": {
            "train_file": str(cfg.train_path),
            "sha256": sha256_file(root / cfg.train_path),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "train_churn_rate": float(y_train.mean()),
            "test_churn_rate": float(y_test.mean()),
        },
        "cv_protocol": {
            "splits": cfg.cv_splits,
            "repeats": cfg.effective_cv_repeats,
            "test_touched_once_after_freeze": True,
        },
        "library_versions": library_versions(),
        "fast_mode": bool(cfg.fast),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    per_fold.to_csv(reports / "cv_results.csv", index=False)
    cv_summary.to_csv(reports / "cv_summary.csv", index=False)
    ablation_folds.to_csv(reports / "ablation_results.csv", index=False)
    ablation_stats.to_csv(reports / "ablation_summary.csv", index=False)
    sensitivity.to_csv(reports / "threshold_sensitivity.csv", index=False)
    lift.to_csv(reports / "lift_table.csv", index=False)
    subgroups.to_csv(reports / "subgroup_metrics.csv", index=False)
    perm.to_csv(reports / "permutation_importance.csv", index=False)
    if shap_df is not None:
        shap_df.to_csv(reports / "shap_importance.csv", index=False)
    if holdout_summary is not None:
        (reports / "holdout_scoring_summary.json").write_text(
            json.dumps(holdout_summary, indent=2), encoding="utf-8")

    metrics = {
        "selected_model": winner,
        "imbalance_strategy": chosen_strategy,
        "best_params": best_params,
        "tuning_cv_pr_auc": float(search.best_score_),
        "threshold": threshold,
        "oof_expected_cost": oof_cost,
        "test_metrics": test_metrics,
        "bootstrap_ci_95": {k: list(v) for k, v in ci.items()},
        "confusion_counts_test": confusion,
        "cv_summary": cv_summary.to_dict(orient="records"),
        "ablation_summary": ablation_stats.to_dict(orient="records"),
        "threshold_sensitivity": sensitivity.to_dict(orient="records"),
        "lift": lift.to_dict(orient="records"),
        "subgroups": subgroups.to_dict(orient="records"),
        "permutation_top10": perm.head(10).to_dict(orient="records"),
        "shap_top10": (shap_df.head(10).to_dict(orient="records")
                       if shap_df is not None else []),
        "holdout_scoring_summary": holdout_summary,
        "fast_mode": bool(cfg.fast),
    }
    (reports / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")

    # Figures (all generated from the artefacts above, never hand-made).
    fig_cv_comparison(cv_summary, figures / "cv_comparison.png")
    fig_roc_pr(np.asarray(y_test), proba_test, figures / "roc_pr_test.png")
    fig_calibration(np.asarray(y_test), proba_test, figures / "calibration_test.png")
    fig_lift(lift, figures / "lift_test.png")
    fig_threshold_cost(cost_curves, threshold, figures / "threshold_cost_oof.png")
    fig_importance(perm, "pr_auc_drop_mean",
                   "Permutation importance — PR-AUC drop (raw columns, test rows)",
                   figures / "permutation_importance.png",
                   xlabel="PR-AUC drop when the raw column is shuffled")
    if shap_df is not None:
        fig_importance(shap_df, "mean_abs_shap",
                       "Grouped SHAP importance (raw features)",
                       figures / "shap_grouped_importance.png",
                       xlabel="mean |SHAP| aggregated to the raw feature")
    fig_churn_by_tenure_band(raw, y_all, figures / "churn_by_tenure_band.png")

    log.info("Done. Model -> %s | Metrics -> %s", model_path, reports / "metrics.json")
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--fast", action="store_true",
                        help="smoke protocol: 1 CV repeat, fewer search draws")
    parser.add_argument("--skip-holdout", action="store_true",
                        help="skip scoring the unlabelled holdout file")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, fast=args.fast)
    metrics = run_training(cfg, skip_holdout=args.skip_holdout)
    tm = metrics["test_metrics"]
    print("\n=== FINAL HELD-OUT TEST RESULTS (touched once) ===")
    print(f"Selected model : {metrics['selected_model']} "
          f"(imbalance strategy: {metrics['imbalance_strategy']})")
    print(f"Threshold      : {metrics['threshold']:.4f} "
          f"(gross loss {cfg.cost_false_negative:g} offers, "
          f"success {cfg.offer_success_rate:.0%})")
    print(f"PR-AUC  {tm['pr_auc']:.4f}   ROC-AUC {tm['roc_auc']:.4f}   "
          f"Brier {tm['brier']:.4f}   LogLoss {tm['log_loss']:.4f}")
    print(f"F1 @{metrics['threshold']:.3f} {tm['f1']:.4f}   "
          f"Precision {tm['precision']:.4f}   Recall {tm['recall']:.4f}")
    print(f"Confusion: {metrics['confusion_counts_test']}")


if __name__ == "__main__":
    main()
