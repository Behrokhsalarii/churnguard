"""FastAPI scoring service.

Endpoints
---------
GET  /health          liveness + model/threshold identity
GET  /model-card      provenance metadata of the loaded artefact
POST /predict         score ONE customer (raw Cell2Cell fields)
POST /predict/batch   score a list of customers

Contract notes
--------------
* Request bodies use RAW field names and raw value conventions (e.g.
  ``CreditRating="2-High"``, ``HandsetPrice="Unknown"``); the trained
  pipeline performs all cleaning, exactly as in batch scoring.
* Every predictor field is optional in the payload. A field the caller
  genuinely does not have (missing key or ``null``) is median/mode-imputed
  by the pipeline and counted in ``n_missing_fields`` -- callers can see
  when a score rests on imputation rather than evidence.
* Unknown fields are rejected (422) so silent schema drift fails loudly.
* ``CustomerID`` is an opaque pass-through identifier: echoed back, never
  used as a feature.

Run: ``uvicorn churnguard.api:app --host 0.0.0.0 --port 8000``
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from churnguard.data import PREDICTOR_COLUMNS
from churnguard.predict import load_artifact, risk_tier

log = logging.getLogger(__name__)

# Field types by raw column. Numeric-as-text columns (HandsetPrice,
# CreditRating) stay strings at the API boundary, mirroring the CSV.
_STRING_FIELDS = {
    "ChildrenInHH", "HandsetRefurbished", "HandsetWebCapable", "TruckOwner",
    "RVOwner", "Homeownership", "BuysViaMailOrder", "RespondsToMailOffers",
    "OptOutMailings", "NonUSTravel", "OwnsComputer", "HasCreditCard",
    "NewCellphoneUser", "NotNewCellphoneUser", "OwnsMotorcycle",
    "MadeCallToRetentionTeam", "PrizmCode", "Occupation", "MaritalStatus",
    "ServiceArea", "HandsetPrice", "CreditRating",
}


def _customer_model() -> type[BaseModel]:
    from pydantic import create_model

    field_definitions: dict = {}
    for col in PREDICTOR_COLUMNS:
        annotation = str | None if col in _STRING_FIELDS else float | None
        field_definitions[col] = (annotation, Field(default=None))
    field_definitions["CustomerID"] = (str | int | None, Field(default=None))
    return create_model(
        "CustomerIn",
        __config__=ConfigDict(extra="forbid"),
        **field_definitions,
    )


CustomerIn = _customer_model()


class PredictionOut(BaseModel):
    customer_id: str | int | None = None
    churn_probability: float
    risk_tier: str
    flag_for_retention: bool
    threshold: float
    model_version: str
    n_missing_fields: int
    top_reasons: list[dict] = Field(default_factory=list)


class BatchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    customers: list[CustomerIn]


def create_app(model_path: Path, metadata_path: Path) -> FastAPI:
    """Application factory (tests inject fixture artefacts through here)."""
    model, metadata = load_artifact(model_path, metadata_path)
    threshold = float(metadata["threshold"])
    app = FastAPI(
        title="ChurnGuard API",
        version=str(metadata.get("model_version", "1.0.0")),
        description="Calibrated telecom churn scoring. See /model-card.",
    )
    app.state.model = model
    app.state.metadata = metadata

    def _score_one(customer: CustomerIn) -> PredictionOut:
        payload = customer.model_dump()
        customer_id = payload.pop("CustomerID", None)
        raw = pd.DataFrame([{c: payload.get(c) for c in PREDICTOR_COLUMNS}])
        # n_missing counts raw fields the caller did not supply at all.
        n_missing = int(sum(1 for c in PREDICTOR_COLUMNS if payload.get(c) is None))
        proba = float(model.predict_proba(raw)[:, 1][0])
        reasons: list[dict] = []
        try:
            from churnguard.explain import customer_reasons

            reasons = customer_reasons(model, raw, top_k=5)
        except Exception as exc:  # explanations must never break scoring
            log.warning("Explanation skipped: %s", exc)
        return PredictionOut(
            customer_id=customer_id,
            churn_probability=round(proba, 6),
            risk_tier=risk_tier(proba),
            flag_for_retention=proba >= threshold,
            threshold=threshold,
            model_version=str(metadata.get("model_version", "unknown")),
            n_missing_fields=n_missing,
            top_reasons=reasons,
        )

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model_version": metadata.get("model_version", "unknown"),
            "threshold": threshold,
            "primary_metric": metadata.get("primary_metric", "pr_auc"),
        }

    @app.get("/model-card")
    def model_card() -> dict:
        return metadata

    @app.post("/predict", response_model=PredictionOut)
    def predict(customer: CustomerIn) -> PredictionOut:
        return _score_one(customer)

    @app.post("/predict/batch", response_model=list[PredictionOut])
    def predict_batch(payload: BatchIn) -> list[PredictionOut]:
        return [_score_one(c) for c in payload.customers]

    return app


def _default_app() -> FastAPI:
    from churnguard.config import find_repo_root

    root = find_repo_root()
    return create_app(root / "models/churn_model.joblib",
                      root / "models/model_metadata.json")


# Module-level app for `uvicorn churnguard.api:app`. Artefact loading is
# deferred until first use via a lazy proxy so that importing this module
# (e.g. during docs/tests collection) never fails on a fresh clone where
# the model has not been trained yet.
class _LazyApp:
    _app: FastAPI | None = None

    def _ensure(self) -> FastAPI:
        if self._app is None:
            self._app = _default_app()
        return self._app

    def __getattr__(self, name):
        return getattr(self._ensure(), name)

    def __call__(self, *args, **kwargs):
        return self._ensure()(*args, **kwargs)


app = _LazyApp()  # type: ignore[assignment]
