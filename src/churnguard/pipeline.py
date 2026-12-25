"""Pipeline construction: one factory, fresh objects, no shared state.

Every model in this project is a scikit-learn ``Pipeline`` whose first step
is :class:`~churnguard.features.RawFeatureCleaner`, so the raw-input
contract (feed a raw Cell2Cell CSV row, get a churn probability) holds for
training, cross-validation, the CLI scorer and the HTTP API alike.

Preprocessing inside each fold:

* numeric: winsorise (0.1%/99.9% bounds learned on the fold) -> median
  imputation WITH a missingness indicator (missingness is informative in
  this cohort: e.g. ``AgeHH2`` and ``HandsetPrice``) -> robust scaling
  (median/IQR; insensitive to the heavy tails that survive winsorisation).
* categorical: constant imputation (``"Missing"``) -> one-hot encoding with
  ``handle_unknown="ignore"`` so unseen levels at scoring time are safe.

Imbalance strategy: class weighting (``class_weight="balanced"`` or the
XGBoost equivalent ``scale_pos_weight``), selected per model family by a
controlled ablation inside the training portion (see ``train.py``). Plain
SMOTE after one-hot encoding is deliberately NOT used anywhere: it would
fabricate fractional categories (e.g. 0.37 x "Rural"), and with a business
threshold tuned afterwards, weighting + calibration dominates it here.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from churnguard.features import ClipQuantiles, RawFeatureCleaner

CATEGORICAL_COLUMNS = [
    "ChildrenInHH", "HandsetRefurbished", "HandsetWebCapable", "TruckOwner",
    "RVOwner", "Homeownership", "BuysViaMailOrder", "RespondsToMailOffers",
    "OptOutMailings", "NonUSTravel", "OwnsComputer", "HasCreditCard",
    "NewCellphoneUser", "NotNewCellphoneUser", "OwnsMotorcycle",
    "MadeCallToRetentionTeam", "PrizmCode", "Occupation", "MaritalStatus",
]


def make_preprocessor(numeric_columns: list[str]) -> ColumnTransformer:
    """Fresh preprocessor for one pipeline (call per model, never share)."""
    numeric_pipe = Pipeline(steps=[
        ("clip", ClipQuantiles(lower_q=0.001, upper_q=0.999)),
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", RobustScaler()),
    ])
    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_columns),
            ("cat", categorical_pipe, CATEGORICAL_COLUMNS),
        ],
        verbose_feature_names_out=False,
    )


def numeric_columns_after_cleaning() -> list[str]:
    """Predictor columns the cleaner emits as numeric (fit-free, by schema)."""
    from churnguard.data import PREDICTOR_COLUMNS
    from churnguard.features import CREDIT_RATING_ORDER  # noqa: F401  (schema doc)

    return [c for c in PREDICTOR_COLUMNS
            if c not in CATEGORICAL_COLUMNS and c != "ServiceArea"]


def make_pipeline(estimator) -> Pipeline:
    """Wrap any classifier in the standard raw->probability pipeline."""
    return Pipeline(steps=[
        ("cleaner", RawFeatureCleaner()),
        ("preprocessor", make_preprocessor(numeric_columns_after_cleaning())),
        ("classifier", estimator),
    ])


def cleaned_feature_names() -> list[str]:
    """Column order emitted by RawFeatureCleaner (for permutation studies)."""
    return [c for c in numeric_columns_after_cleaning()] + list(CATEGORICAL_COLUMNS)


def grouped_feature_name(encoded_name: str, numeric_columns: list[str]) -> str:
    """Map an encoded feature name back to its raw predictor (for SHAP).

    One-hot expansion with ``verbose_feature_names_out=False`` yields names
    like ``PrizmCode_Suburban``; numeric/imputer-indicator names pass through
    unchanged (indicators get a ``missingindicator_`` suffix from sklearn).
    """
    for col in sorted(numeric_columns, key=len, reverse=True):
        if encoded_name == col or encoded_name.startswith(col + "_"):
            return col
    for col in sorted(CATEGORICAL_COLUMNS, key=len, reverse=True):
        if encoded_name == col or encoded_name.startswith(col + "_"):
            return col
    return encoded_name
