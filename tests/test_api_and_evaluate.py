"""HTTP contract tests and pure-function evaluation checks."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from churnguard.api import create_app
from churnguard.data import PREDICTOR_COLUMNS, encode_target, load_raw
from churnguard.evaluate import lift_table, select_threshold_by_cost
from churnguard.pipeline import make_pipeline
from churnguard.predict import risk_tier

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    train_csv = ROOT / "data/raw/cell2celltrain.csv"
    if not train_csv.is_file():
        pytest.skip("raw cohort not present (see data/raw/SOURCE.md)")
    df = load_raw(train_csv, require_target=True)
    sample = df.sample(n=3000, random_state=42)
    pipe = make_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    pipe.fit(sample.drop(columns=["Churn"]), encode_target(sample))
    tmp = tmp_path_factory.mktemp("artefacts")
    model_path = tmp / "model.joblib"
    meta_path = tmp / "metadata.json"
    joblib.dump(pipe, model_path)
    meta_path.write_text(json.dumps(
        {"model_version": "test-1", "threshold": 0.5, "primary_metric": "pr_auc"}
    ), encoding="utf-8")
    return TestClient(create_app(model_path, meta_path))


def _fixture_payload() -> dict:
    raw = pd.read_csv(ROOT / "tests/fixtures/sample_raw.csv", low_memory=False)
    row = raw.iloc[0]
    payload = {}
    for col in PREDICTOR_COLUMNS:
        value = row[col]
        payload[col] = None if pd.isna(value) else (
            str(value) if isinstance(value, str) else float(value)
        )
    payload["CustomerID"] = int(row["CustomerID"])
    return payload


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["threshold"] == 0.5


def test_predict_full_customer(client):
    resp = client.post("/predict", json=_fixture_payload())
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_tier"] in {"Low", "Medium", "High", "Critical"}
    assert body["customer_id"] is not None


def test_predict_partial_customer_reports_missing_fields(client):
    resp = client.post("/predict", json={"MonthlyRevenue": 55.0,
                                         "MonthsInService": 9})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["n_missing_fields"] == len(PREDICTOR_COLUMNS) - 2


def test_predict_rejects_unknown_fields(client):
    resp = client.post("/predict", json={"not_a_column": 1})
    assert resp.status_code == 422


def test_predict_batch(client):
    payload = {"customers": [_fixture_payload(), {"MonthlyRevenue": 20.0}]}
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200, resp.text
    assert len(resp.json()) == 2


def test_threshold_selection_respects_cost_asymmetry():
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    p = np.array([0.05, 0.4, 0.45, 0.6, 0.35, 0.2, 0.8, 0.1])
    thr_balanced, _ = select_threshold_by_cost(y, p, cost_fn=1.0, cost_fp=1.0)
    thr_fn_heavy, _ = select_threshold_by_cost(y, p, cost_fn=10.0, cost_fp=1.0)
    # Penalising missed churners more must never raise the threshold.
    assert thr_fn_heavy <= thr_balanced + 1e-9


def test_lift_table_captures():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    lift = lift_table(y, p, fractions=(0.2,))
    assert lift.iloc[0]["churners_caught_share"] == 1.0
    assert lift.iloc[0]["lift"] == 5.0  # 100% precision vs 20% base rate


def test_risk_tier_bands():
    assert risk_tier(0.05) == "Low"
    assert risk_tier(0.20) == "Medium"
    assert risk_tier(0.40) == "High"
    assert risk_tier(0.80) == "Critical"
