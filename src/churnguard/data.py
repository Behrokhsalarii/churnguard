"""Raw-data loading, validation and (re)download for the Cell2Cell cohort.

Dataset provenance (see ``data/raw/SOURCE.md`` for full details):

* Cell2Cell telecom churn competition data, compiled by the Teradata Center
  for CRM at Duke University (Neslin et al., 2006).
* ``cell2celltrain.csv``: 51,047 labelled customer records (28.8% churn).
* ``cell2cellholdout.csv``: 20,000 unlabelled records with the identical
  schema. It is used ONLY as a deployment simulation (batch scoring), never
  for fitting or metric estimation, because it carries no labels.

The raw schema is part of the public contract of this project: the trained
pipeline accepts a raw frame in exactly this shape (with the ``Churn``
column optional at scoring time).
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

TARGET = "Churn"
ID_COLUMN = "CustomerID"
# High-cardinality geography code (747 distinct areas). It is dropped inside
# the pipeline's cleaning step -- see features.RawFeatureCleaner -- because
# one-hot encoding 747 sparse codes adds variance without a defensible
# business interpretation. The urbanicity signal it proxies is retained via
# the low-cardinality ``PrizmCode`` column.
DROPPED_COLUMNS = [ID_COLUMN, "ServiceArea"]

EXPECTED_COLUMNS = [
    "CustomerID", "Churn", "MonthlyRevenue", "MonthlyMinutes",
    "TotalRecurringCharge", "DirectorAssistedCalls", "OverageMinutes",
    "RoamingCalls", "PercChangeMinutes", "PercChangeRevenues",
    "DroppedCalls", "BlockedCalls", "UnansweredCalls", "CustomerCareCalls",
    "ThreewayCalls", "ReceivedCalls", "OutboundCalls", "InboundCalls",
    "PeakCallsInOut", "OffPeakCallsInOut", "DroppedBlockedCalls",
    "CallForwardingCalls", "CallWaitingCalls", "MonthsInService",
    "UniqueSubs", "ActiveSubs", "ServiceArea", "Handsets", "HandsetModels",
    "CurrentEquipmentDays", "AgeHH1", "AgeHH2", "ChildrenInHH",
    "HandsetRefurbished", "HandsetWebCapable", "TruckOwner", "RVOwner",
    "Homeownership", "BuysViaMailOrder", "RespondsToMailOffers",
    "OptOutMailings", "NonUSTravel", "OwnsComputer", "HasCreditCard",
    "RetentionCalls", "RetentionOffersAccepted", "NewCellphoneUser",
    "NotNewCellphoneUser", "ReferralsMadeBySubscriber", "IncomeGroup",
    "OwnsMotorcycle", "AdjustmentsToCreditRating", "HandsetPrice",
    "MadeCallToRetentionTeam", "CreditRating", "PrizmCode", "Occupation",
    "MaritalStatus",
]

PREDICTOR_COLUMNS = [c for c in EXPECTED_COLUMNS if c not in (ID_COLUMN, TARGET)]

# Public mirrors of the original competition files. The copies committed in
# data/raw/ are the canonical inputs; --download exists so a fresh clone can
# re-fetch and hash-verify them independently.
DOWNLOAD_URLS = {
    "cell2celltrain.csv": (
        "https://raw.githubusercontent.com/janebunr/Cell2Cell/master/"
        "Data%20files/cell2celltrain.csv"
    ),
    "cell2cellholdout.csv": (
        "https://raw.githubusercontent.com/janebunr/Cell2Cell/master/"
        "Data%20files/cell2cellholdout.csv"
    ),
}
EXPECTED_SHA256 = {
    "cell2celltrain.csv":
        "3f6b8ff0b8e8f5975aa0de9f1f54967e6c8cb867a9bec6cbb64f4c8990f9a645",
    "cell2cellholdout.csv":
        "f47654035b3651fae82af63c04d70093b9d22d49e7f3a496161738fa0cf6fb4b",
}


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_raw(
    df: pd.DataFrame, *, require_target: bool = True, name: str = "input"
) -> pd.DataFrame:
    """Fail loudly and early on schema problems; return the frame unchanged.

    Raises:
        ValueError: if required columns are missing, IDs are duplicated, or
            a present target contains values other than Yes/No.
    """
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if require_target:
        if missing:
            raise ValueError(f"{name}: missing required columns: {missing}")
    else:
        missing_predictors = [c for c in PREDICTOR_COLUMNS if c not in df.columns]
        if missing_predictors:
            raise ValueError(
                f"{name}: missing predictor columns: {missing_predictors}"
            )
    if ID_COLUMN in df.columns and df[ID_COLUMN].duplicated().any():
        raise ValueError(f"{name}: duplicate {ID_COLUMN} values found")
    if TARGET in df.columns:
        observed = set(df[TARGET].dropna().unique()) - {"Yes", "No"}
        if observed:
            raise ValueError(
                f"{name}: {TARGET} must be Yes/No, found {sorted(map(str, observed))}"
            )
    return df


def load_raw(path: Path, *, require_target: bool = True) -> pd.DataFrame:
    """Read a raw Cell2Cell CSV and validate its schema."""
    df = pd.read_csv(path, low_memory=False)
    validate_raw(df, require_target=require_target, name=str(path))
    log.info("Loaded %s: %s rows x %s cols", path, len(df), df.shape[1])
    return df


def encode_target(df: pd.DataFrame) -> pd.Series:
    """Map the Yes/No churn label to 1/0."""
    return (df[TARGET] == "Yes").astype(int)


def download_data(dest_dir: Path) -> dict[str, str]:
    """Download both Cell2Cell files and verify their SHA-256 hashes."""
    import urllib.request

    dest_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for filename, url in DOWNLOAD_URLS.items():
        dest = dest_dir / filename
        log.info("Downloading %s", url)
        urllib.request.urlretrieve(url, dest)  # noqa: S310 - fixed https URLs above
        digest = sha256_file(dest)
        expected = EXPECTED_SHA256[filename]
        if digest != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: got {digest}, expected {expected}"
            )
        hashes[filename] = digest
    return hashes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch + verify data")
    parser.add_argument(
        "--dest", type=Path, default=Path("data/raw"), help="output directory"
    )
    parser.add_argument("--check", action="store_true", help="validate local files")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.download:
        hashes = download_data(args.dest)
        for name, digest in hashes.items():
            print(f"{digest}  {name}")
    if args.check:
        for filename in DOWNLOAD_URLS:
            path = args.dest / filename
            df = load_raw(path, require_target=(filename == "cell2celltrain.csv"))
            print(f"{path}: {df.shape} sha256={sha256_file(path)}")


if __name__ == "__main__":
    main()
