"""Schema validation and the raw-input cleaning contract."""
import numpy as np
import pandas as pd
import pytest

from churnguard.data import PREDICTOR_COLUMNS, validate_raw
from churnguard.features import RawFeatureCleaner


def _minimal_raw(n: int = 3) -> pd.DataFrame:
    df = pd.DataFrame({c: [np.nan] * n for c in PREDICTOR_COLUMNS})
    df["CustomerID"] = range(1, n + 1)
    df["Churn"] = ["Yes", "No", "No"][:n]
    df["HandsetPrice"] = ["Unknown", "30", "150"][:n]
    df["CreditRating"] = ["1-Highest", "5-Low", "9-Invalid"][:n]
    df["AgeHH2"] = [0, 42, 0][:n]
    df["ServiceArea"] = ["NYC001", "DAL002", "SF003"][:n]
    return df


def test_validate_accepts_complete_raw_frame():
    validate_raw(_minimal_raw(), require_target=True)


def test_validate_rejects_missing_column():
    df = _minimal_raw().drop(columns=["MonthlyRevenue"])
    with pytest.raises(ValueError, match="MonthlyRevenue"):
        validate_raw(df, require_target=True)


def test_validate_rejects_bad_target_values():
    df = _minimal_raw()
    df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(ValueError, match="Yes/No"):
        validate_raw(df, require_target=True)


def test_validate_rejects_duplicate_ids():
    df = _minimal_raw()
    df.loc[1, "CustomerID"] = df.loc[0, "CustomerID"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_raw(df, require_target=True)


def test_cleaner_repairs_semantics_and_drops_identifiers():
    cleaned = RawFeatureCleaner().fit_transform(_minimal_raw())
    assert "CustomerID" not in cleaned.columns
    assert "ServiceArea" not in cleaned.columns
    assert "Churn" not in cleaned.columns
    # HandsetPrice: "Unknown" -> NaN, numeric text -> float.
    assert np.isnan(cleaned["HandsetPrice"].iloc[0])
    assert cleaned["HandsetPrice"].iloc[1] == 30.0
    # CreditRating: fixed ordinal mapping; unknown label -> NaN.
    assert cleaned["CreditRating"].iloc[0] == 1
    assert cleaned["CreditRating"].iloc[1] == 5
    assert np.isnan(cleaned["CreditRating"].iloc[2])
    # AgeHH2 sentinel 0 ("no second adult") -> NaN, real ages kept.
    assert np.isnan(cleaned["AgeHH2"].iloc[0])
    assert cleaned["AgeHH2"].iloc[1] == 42


def test_cleaner_tolerates_absent_optional_columns():
    df = _minimal_raw().drop(columns=["Churn", "CustomerID", "HandsetPrice"])
    cleaned = RawFeatureCleaner().fit_transform(df)
    assert "HandsetPrice" in cleaned.columns
    assert cleaned["HandsetPrice"].isna().all()
