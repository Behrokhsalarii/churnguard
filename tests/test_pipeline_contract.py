"""The deployed pipeline must score RAW frames -- that is the whole point.

These tests train a small pipeline on a subsample of the real cohort and
then score: (a) the raw fixture file with identifiers/target present,
(b) the same rows with Churn removed (the scoring-time situation), and
(c) rows with most predictors missing (imputation path). All must return
valid probabilities without the caller doing any cleaning.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from churnguard.data import encode_target, load_raw
from churnguard.pipeline import make_pipeline
from churnguard.predict import score_dataframe

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data/raw/cell2celltrain.csv"
FIXTURE = ROOT / "tests/fixtures/sample_raw.csv"


@pytest.fixture(scope="module")
def small_pipeline():
    if not TRAIN_CSV.is_file():
        pytest.skip("raw cohort not present (see data/raw/SOURCE.md)")
    df = load_raw(TRAIN_CSV, require_target=True)
    sample = df.sample(n=3000, random_state=42)
    y = encode_target(sample)
    pipe = make_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    pipe.fit(sample.drop(columns=["Churn"]), y)
    return pipe


def test_scores_raw_fixture_with_ids_and_target(small_pipeline):
    raw = pd.read_csv(FIXTURE, low_memory=False)
    proba = small_pipeline.predict_proba(raw)[:, 1]
    assert proba.shape == (len(raw),)
    assert np.all((proba >= 0) & (proba <= 1))


def test_scores_without_target_column(small_pipeline):
    raw = pd.read_csv(FIXTURE, low_memory=False).drop(columns=["Churn"])
    proba = small_pipeline.predict_proba(raw)[:, 1]
    assert np.all((proba >= 0) & (proba <= 1))


def test_scores_sparse_customer_with_missing_fields(small_pipeline):
    raw = pd.read_csv(FIXTURE, low_memory=False).head(2)
    sparse = raw.copy()
    for col in ["MonthlyRevenue", "MonthlyMinutes", "CustomerCareCalls",
                "CurrentEquipmentDays", "HandsetPrice", "CreditRating"]:
        sparse[col] = np.nan
    proba = small_pipeline.predict_proba(sparse)[:, 1]
    assert np.all((proba >= 0) & (proba <= 1))


def test_score_dataframe_decision_fields(small_pipeline):
    raw = pd.read_csv(FIXTURE, low_memory=False)
    metadata = {"threshold": 0.5, "model_version": "test-0"}
    out = score_dataframe(small_pipeline, metadata, raw)
    assert list(out["CustomerID"]) == list(raw["CustomerID"])
    assert set(out["risk_tier"]) <= {"Low", "Medium", "High", "Critical"}
    assert out["flag_for_retention"].tolist() == (
        out["churn_probability"] >= 0.5
    ).tolist()


def test_artifact_round_trip(tmp_path, small_pipeline):
    path = tmp_path / "model.joblib"
    joblib.dump(small_pipeline, path)
    loaded = joblib.load(path)
    raw = pd.read_csv(FIXTURE, low_memory=False)
    np.testing.assert_allclose(
        loaded.predict_proba(raw)[:, 1],
        small_pipeline.predict_proba(raw)[:, 1],
    )
