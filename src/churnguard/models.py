"""Model factories.

A *factory* is a callable ``make_estimator(y_fold_train) -> estimator``.
Factories exist (instead of pre-built estimators) for one rigorous reason:
parameters that depend on the class balance -- XGBoost's
``scale_pos_weight`` above all -- must be computed from the labels of the
training fold being fitted, never from validation labels and never from a
pre-split full dataset. The CV harness in ``evaluate.py`` honours that by
construction.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

ModelFactory = Callable[[np.ndarray], object]

STRATEGIES = ("none", "balanced")


def _pos_weight(y: np.ndarray) -> float:
    y = np.asarray(y)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    return n_neg / max(n_pos, 1)


def make_model_factories(strategy: str = "none", seed: int = 42) -> dict[str, ModelFactory]:
    """Fresh-estimator factories for every candidate model family.

    ``strategy="balanced"`` applies class weighting (the imbalance handling
    selected by ablation in ``train.py``); ``"none"`` is the unweighted
    reference. The DummyClassifier (always predict the majority base rate)
    is included so every improvement is measured against doing nothing.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; expected {STRATEGIES}")
    balanced = strategy == "balanced"
    cw = "balanced" if balanced else None

    def dummy(_y: np.ndarray) -> DummyClassifier:
        return DummyClassifier(strategy="prior")

    def logistic(_y: np.ndarray) -> LogisticRegression:
        return LogisticRegression(max_iter=1000, C=1.0, class_weight=cw,
                                  random_state=seed)

    def random_forest(_y: np.ndarray) -> RandomForestClassifier:
        return RandomForestClassifier(
            n_estimators=250, min_samples_leaf=2, class_weight=cw,
            n_jobs=-1, random_state=seed,
        )

    def hist_gradient_boosting(_y: np.ndarray) -> HistGradientBoostingClassifier:
        return HistGradientBoostingClassifier(
            max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=0.1, class_weight=cw, random_state=seed,
        )

    def xgboost(y: np.ndarray) -> XGBClassifier:
        return XGBClassifier(
            n_estimators=350, max_depth=4, learning_rate=0.06,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            scale_pos_weight=_pos_weight(y) if balanced else 1.0,
            eval_metric="logloss", tree_method="hist",
            n_jobs=-1, random_state=seed,
        )

    def lightgbm(_y: np.ndarray) -> LGBMClassifier:
        return LGBMClassifier(
            n_estimators=350, num_leaves=31, learning_rate=0.06,
            subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
            class_weight=cw, verbose=-1, n_jobs=-1, random_state=seed,
        )

    return {
        "Dummy (base rate)": dummy,
        "Logistic Regression": logistic,
        "Random Forest": random_forest,
        "HistGradientBoosting": hist_gradient_boosting,
        "XGBoost": xgboost,
        "LightGBM": lightgbm,
    }


def tuning_search_space(model_name: str) -> dict:
    """Randomized-search distributions for the winning model family.

    Defined per family so the search tunes the model that actually won the
    cross-validation comparison -- never a hard-coded favourite.
    """
    from scipy.stats import loguniform, randint, uniform

    spaces = {
        "Logistic Regression": {
            "classifier__C": loguniform(0.01, 10.0),
        },
        "Random Forest": {
            "classifier__n_estimators": [250, 400, 600],
            "classifier__max_depth": [None, 10, 16, 24],
            "classifier__min_samples_leaf": [1, 2, 5],
            "classifier__max_features": ["sqrt", 0.5],
        },
        "HistGradientBoosting": {
            "classifier__max_iter": [200, 350, 500],
            "classifier__learning_rate": loguniform(0.02, 0.15),
            "classifier__max_leaf_nodes": [15, 31, 63],
            "classifier__l2_regularization": loguniform(0.01, 10.0),
        },
        "XGBoost": {
            "classifier__n_estimators": randint(250, 700),
            "classifier__max_depth": randint(3, 8),
            "classifier__learning_rate": loguniform(0.02, 0.15),
            "classifier__subsample": uniform(0.7, 0.3),
            "classifier__colsample_bytree": uniform(0.7, 0.3),
            "classifier__reg_lambda": loguniform(0.1, 10.0),
            "classifier__min_child_weight": randint(1, 10),
        },
        "LightGBM": {
            "classifier__n_estimators": randint(250, 700),
            "classifier__num_leaves": randint(15, 127),
            "classifier__learning_rate": loguniform(0.02, 0.15),
            "classifier__subsample": uniform(0.7, 0.3),
            "classifier__colsample_bytree": uniform(0.7, 0.3),
            "classifier__reg_lambda": loguniform(0.1, 10.0),
        },
    }
    if model_name not in spaces:
        raise ValueError(f"No tuning space defined for {model_name!r}")
    return spaces[model_name]
