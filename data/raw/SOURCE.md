# Data source and provenance

## Cell2Cell telecom churn cohort (primary data)

- **What:** Real customer records from a U.S. telecom operator, compiled by
  the Teradata Center for CRM at Duke University for the Cell2Cell churn
  competition (Neslin et al., 2006). Each row is one customer at a single
  snapshot in time; `Churn = Yes` means the customer churned in the period
  immediately following the snapshot. Behavioural, billing, equipment and
  household fields are aggregates over the period *before* the snapshot --
  i.e. exactly the fields a CRM/billing system can supply at scoring time.
- **Files committed in this directory:**
  - `cell2celltrain.csv` — 51,047 labelled rows × 58 columns
    (36,336 `No` / 14,711 `Yes`; churn rate 28.82%).
    SHA-256 `3f6b8ff0b8e8f5975aa0de9f1f54967e6c8cb867a9bec6cbb64f4c8990f9a645`
  - `cell2cellholdout.csv` — 20,000 rows, identical schema, `Churn` entirely
    missing (unlabelled scoring file, competition holdout).
    SHA-256 `f47654035b3651fae82af63c04d70093b9d22d49e7f3a496161738fa0cf6fb4b`
- **Upstream:** Kaggle dataset `jpacse/datasets-for-churn-telecom`
  (requires a Kaggle account); public mirror used by
  `python -m churnguard.data --download`:
  `https://raw.githubusercontent.com/janebunr/Cell2Cell/master/Data%20files/`
- **Reference:** Neslin, S. A. et al. (2006). "Defection Detection:
  Measuring and Understanding the Predictive Accuracy of Customer Churn
  Models." *Journal of Marketing Research*, 43(2), 204-211.
- **Licence / reuse note:** The files are redistributed here unchanged for
  research, teaching and portfolio demonstration. Check the upstream terms
  before any commercial reuse. The MIT licence in this repository covers
  the *code*, not the data.
- **Vintage limitation (important):** tariffs, handsets and channels date
  from the early 2000s. The *method* and the behavioural drivers transfer
  to modern U.S. and Gulf operators; the fitted coefficients must be
  recalibrated on a company's current CRM/billing extract before any
  operational use. See "Limitations" in the README.
- **Privacy:** no names or contact details exist in this cohort;
  `CustomerID` is an opaque integer, dropped before modelling and only
  ever echoed back as a pass-through key at scoring time.

## Test fixture

`tests/fixtures/sample_raw.csv` contains 6 rows in raw schema (identifiers
remapped to 9000001+) used exclusively by the contract tests.
