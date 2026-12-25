"""Batch scoring CLI and shared scoring helpers.

The CLI is the production batch path a retention team would run monthly::

    python -m churnguard.predict --input customers.csv --output scores.csv

``customers.csv`` is a RAW Cell2Cell-schema export (the ``Churn`` column is
optional and ignored if present; identifiers pass through untouched). Each
output row carries the calibrated churn probability, a risk tier for
triage, whether the customer crosses the frozen retention threshold, and
-- with ``--explain`` -- the top raw-feature reasons for the flag.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from churnguard.config import load_config
from churnguard.data import EXPECTED_COLUMNS, ID_COLUMN, load_raw

log = logging.getLogger(__name__)


def risk_tier(probability: float) -> str:
    """Operational triage bands over the calibrated probability.

    Bands are a presentation device for queue ordering; the binding
    decision is ``flag_for_retention`` (probability >= frozen threshold
    stored in the model metadata). Thresholds below are policy choices,
    documented in the README/model card -- recalibrate them per operator.
    """
    if probability >= 0.60:
        return "Critical"
    if probability >= 0.35:
        return "High"
    if probability >= 0.15:
        return "Medium"
    return "Low"


def score_dataframe(
    model,
    metadata: dict,
    raw: pd.DataFrame,
    *,
    explain: bool = False,
) -> pd.DataFrame:
    """Score a raw frame; return one row per customer with decision fields."""
    threshold = float(metadata["threshold"])
    proba = model.predict_proba(raw)[:, 1]
    out = pd.DataFrame({
        ID_COLUMN: raw[ID_COLUMN].values if ID_COLUMN in raw.columns
        else range(1, len(raw) + 1),
        "churn_probability": proba,
        "risk_tier": [risk_tier(p) for p in proba],
        "flag_for_retention": proba >= threshold,
        "threshold": threshold,
        "model_version": metadata.get("model_version", "unknown"),
    })
    if explain:
        from churnguard.explain import customer_reasons

        reasons = []
        for i in range(len(raw)):
            row_reasons = customer_reasons(model, raw.iloc[[i]], top_k=3)
            reasons.append("; ".join(
                f"{r['feature']}={r['value']} (+{r['shap_value']:.3f})"
                for r in row_reasons
            ))
        out["top_reasons"] = reasons
    return out


def load_artifact(model_path: Path, metadata_path: Path) -> tuple[object, dict]:
    """Load the fitted pipeline and its provenance metadata."""
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="raw CSV to score")
    parser.add_argument("--output", type=Path, required=True, help="scores CSV to write")
    parser.add_argument("--explain", action="store_true",
                        help="add top SHAP reasons (slower, tree models only)")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--fast", action="store_true",
                        help="accepted for symmetry with train; scoring is unchanged")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    model, metadata = load_artifact(cfg.root / cfg.model_path,
                                    cfg.root / cfg.metadata_path)
    # require_target=False: a scoring export need not (and should not) carry
    # labels; predictor-schema validation still applies.
    raw = load_raw(args.input, require_target=False)
    missing = [c for c in EXPECTED_COLUMNS if c not in raw.columns and c != "Churn"]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    scored = score_dataframe(model, metadata, raw, explain=args.explain)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    log.info("Scored %d customers -> %s", len(scored), args.output)
    print(scored.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
