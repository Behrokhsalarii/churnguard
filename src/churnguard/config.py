"""Configuration loading.

All experiment-defining choices (seed, split, cross-validation protocol,
primary metric, business-cost assumptions) live in ``config/config.yaml`` so
that a run is reproducible from the repository contents alone. Nothing about
the protocol is hard-coded deep inside training code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from ``start`` (default: this file) until ``config/`` is found."""
    here = (start or Path(__file__)).resolve()
    for parent in [here, *here.parents]:
        if (parent / "config" / "config.yaml").is_file():
            return parent
    raise FileNotFoundError("Could not locate config/config.yaml above " + str(here))


@dataclass(frozen=True)
class Config:
    """Typed view over config.yaml."""

    root: Path
    seed: int = 42
    test_size: float = 0.20
    cv_splits: int = 5
    cv_repeats: int = 2
    primary_metric: str = "pr_auc"
    cost_false_negative: float = 10.0  # gross loss == 10 offer costs
    offer_success_rate: float = 0.25  # P(offer saves a would-be churner)
    cost_false_positive: float = 1.0
    tuning_candidates: int = 20
    bootstrap_replicates: int = 1000
    train_path: Path = Path("data/raw/cell2celltrain.csv")
    holdout_path: Path = Path("data/raw/cell2cellholdout.csv")
    model_path: Path = Path("models/churn_model.joblib")
    metadata_path: Path = Path("models/model_metadata.json")
    reports_dir: Path = Path("reports")
    fast: bool = False
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def effective_cv_repeats(self) -> int:
        return 1 if self.fast else self.cv_repeats

    @property
    def effective_tuning_candidates(self) -> int:
        return 4 if self.fast else self.tuning_candidates

    @property
    def effective_bootstrap(self) -> int:
        return 200 if self.fast else self.bootstrap_replicates


def load_config(path: Path | None = None, *, fast: bool = False) -> Config:
    """Load config.yaml (or ``path`` if given) and resolve paths against the root."""
    if path is None:
        root = find_repo_root()
        path = root / "config" / "config.yaml"
    else:
        path = Path(path)
        root = find_repo_root(path.parent if path.parent != Path("") else None)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def _p(key: str, default: str) -> Path:
        return Path(data.get("paths", {}).get(key, default))

    return Config(
        root=root,
        seed=int(data.get("seed", 42)),
        test_size=float(data.get("test_size", 0.20)),
        cv_splits=int(data.get("cv_splits", 5)),
        cv_repeats=int(data.get("cv_repeats", 2)),
        primary_metric=str(data.get("primary_metric", "pr_auc")),
        cost_false_negative=float(data.get("costs", {}).get("false_negative", 10.0)),
        offer_success_rate=float(data.get("costs", {}).get("offer_success_rate", 0.25)),
        cost_false_positive=float(data.get("costs", {}).get("false_positive", 1.0)),
        tuning_candidates=int(data.get("tuning_candidates", 20)),
        bootstrap_replicates=int(data.get("bootstrap_replicates", 1000)),
        train_path=_p("train_csv", "data/raw/cell2celltrain.csv"),
        holdout_path=_p("holdout_csv", "data/raw/cell2cellholdout.csv"),
        model_path=_p("model", "models/churn_model.joblib"),
        metadata_path=_p("metadata", "models/model_metadata.json"),
        reports_dir=_p("reports_dir", "reports"),
        fast=fast,
        raw=data,
    )
