"""Leakage-free feature cleaning and preprocessing transformers.

Design contract
---------------
``RawFeatureCleaner`` is the FIRST step of every pipeline in this project.
It turns a *raw* Cell2Cell frame (with CustomerID, ServiceArea and an
optional Churn column, string-typed numerics, sentinel values) into a tidy
model-ready frame with a fixed column order. All *learned* statistics
(winsorisation bounds, medians, modes, scaling, categories) are fitted by
downstream transformers on training folds only -- never on a full dataset
before splitting. That ordering is the single most important methodological
property of this codebase.

Semantic (non-learned) repairs applied by the cleaner, each justified by the
data dictionary rather than by fitting anything:

* ``HandsetPrice`` mixes numbers-as-text with the literal ``"Unknown"``
  (57% of rows). Non-numeric entries become NaN and are median-imputed
  downstream (with a missingness indicator).
* ``CreditRating`` is an ordinal scale stored as text
  (``1-Highest`` ... ``7-Lowest``). It is mapped to 1..7 by a fixed semantic
  mapping, so no information is learned from the target or the sample.
* ``AgeHH2 == 0`` cannot be an age; in 51% of households it encodes "no
  second adult". Zeros become NaN so the downstream missingness indicator
  captures exactly that household-composition signal.
* ``ServiceArea`` (747 sparse geography codes) and ``CustomerID`` are
  dropped; ``PrizmCode`` retains the urbanicity signal at 4 levels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone

from churnguard.data import DROPPED_COLUMNS, PREDICTOR_COLUMNS

CREDIT_RATING_ORDER = {
    "1-Highest": 1,
    "2-High": 2,
    "3-Good": 3,
    "4-Medium": 4,
    "5-Low": 5,
    "6-VeryLow": 6,
    "7-Lowest": 7,
}


class RawFeatureCleaner(BaseEstimator, TransformerMixin):
    """Repair raw Cell2Cell records into a fixed-order modelling frame.

    Stateless with respect to learned statistics (safe to fit on any fold):
    it coerces types, applies the fixed semantic repairs documented in the
    module docstring, adds any missing predictor column as all-NaN (so a
    scoring caller may omit fields it genuinely does not have -- downstream
    imputers handle them), and drops identifiers / the target.
    """

    def fit(self, X: pd.DataFrame, y=None) -> RawFeatureCleaner:
        self.feature_names_in_ = np.array(PREDICTOR_COLUMNS, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        out = pd.DataFrame(index=df.index)
        for col in PREDICTOR_COLUMNS:
            if col in DROPPED_COLUMNS:
                continue
            out[col] = df[col] if col in df.columns else np.nan

        # HandsetPrice: numeric text or "Unknown" -> float / NaN.
        out["HandsetPrice"] = pd.to_numeric(out["HandsetPrice"], errors="coerce")
        # CreditRating: fixed ordinal mapping (unknown labels -> NaN).
        out["CreditRating"] = out["CreditRating"].map(CREDIT_RATING_ORDER)
        out["CreditRating"] = pd.to_numeric(out["CreditRating"], errors="coerce")
        # AgeHH2 sentinel: 0 means "no second adult", not age zero.
        out["AgeHH2"] = pd.to_numeric(out["AgeHH2"], errors="coerce").replace(0, np.nan)

        # Everything else that is numeric in the raw file -> numeric.
        numeric_cols = [
            c for c in out.columns
            if c not in ("ChildrenInHH", "HandsetRefurbished", "HandsetWebCapable",
                         "TruckOwner", "RVOwner", "Homeownership", "BuysViaMailOrder",
                         "RespondsToMailOffers", "OptOutMailings", "NonUSTravel",
                         "OwnsComputer", "HasCreditCard", "NewCellphoneUser",
                         "NotNewCellphoneUser", "OwnsMotorcycle",
                         "MadeCallToRetentionTeam", "PrizmCode", "Occupation",
                         "MaritalStatus")
        ]
        for col in numeric_cols:
            out[col] = pd.to_numeric(out[col], errors="coerce")

        self.feature_names_out_ = list(out.columns)
        return out

    def get_feature_names_out(
        self, input_features=None
    ) -> np.ndarray:
        return np.array(self.feature_names_out_, dtype=object)


class ClipQuantiles(BaseEstimator, TransformerMixin):
    """Winsorise each column at quantiles learned on the training fold.

    Several Cell2Cell behavioural fields (e.g. ``PercChangeMinutes``, range
    roughly -3875..+5192) contain extreme outliers that would otherwise
    dominate linear models and scaling. Bounds are fitted per training fold,
    so validation/test extremes cannot leak into training.
    """

    def __init__(self, lower_q: float = 0.001, upper_q: float = 0.999):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None) -> ClipQuantiles:
        arr = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(arr, self.lower_q, axis=0)
        self.upper_ = np.nanquantile(arr, self.upper_q, axis=0)
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
        return self

    def transform(self, X):
        arr = np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)
        if hasattr(X, "columns"):
            return pd.DataFrame(arr, columns=X.columns, index=X.index)
        return arr

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = input_features
        if names is None and hasattr(self, "feature_names_in_"):
            names = self.feature_names_in_
        return np.array(names, dtype=object)


def fresh_cleaner() -> RawFeatureCleaner:
    """Return a new cleaner instance (never share fitted objects)."""
    return clone(RawFeatureCleaner())
