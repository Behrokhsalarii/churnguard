# Model Card — ChurnGuard 1.0.0

Machine-readable source of truth: `models/model_metadata.json`
(training timestamp, dataset SHA-256, protocol, library versions,
best hyperparameters, threshold, full test metrics).

## Model details

- **Task:** binary churn prediction — probability that a telecom customer
  churns in the period following a monthly snapshot.
- **Model:** XGBoost classifier (`max_depth=6`, `learning_rate≈0.030`,
  `n_estimators=440`, `min_child_weight=6`, `reg_lambda≈4.84`,
  `subsample≈0.835`, `colsample_bytree≈0.828`, no class weighting) inside
  the standard leakage-free pipeline (clean → winsorise → median-impute
  with indicator → robust scale / one-hot), wrapped in isotonic
  calibration (5-fold `CalibratedClassifierCV`).
- **Selection:** best mean PR-AUC under repeated stratified CV
  (5×2) on the training portion; tuning by randomized search optimising
  average precision on training CV only.
- **Operating threshold:** 0.3886, chosen on calibrated out-of-fold
  training predictions minimising expected cost under stated assumptions
  (gross loss = 10 offer costs, offer save rate = 25%). See README §4 for
  sensitivity — replace assumptions with the operator's finance numbers.

## Intended use

- Monthly retention campaign prioritisation for telecom operators
  (batch CLI / API), and as a reference protocol implementation.
- **Out of scope:** pricing, credit, or any automated adverse action
  toward a customer; direct deployment without recalibration on the
  operator's current data (training cohort is early-2000s U.S. Cell2Cell).

## Performance (held-out test, 10,210 customers, evaluated once)

| Metric | Value |
|---|---:|
| PR-AUC | 0.4644 (95% CI [0.4479, 0.4839]) |
| ROC-AUC | 0.6829 (95% CI [0.6718, 0.6939]) |
| Brier | 0.1870 |
| Precision / Recall / F1 @ 0.389 | 0.4900 / 0.3674 / 0.4200 |
| Flagged share | 21.6% |

Subgroup performance (age band, marital status, occupation, PRIZM
segment) is reported in `reports/subgroup_metrics.csv` and README §6;
older householders show lower recall at the global threshold — monitor
in production, do not set segment thresholds without legal/ethical review.

## Data

- Cell2Cell labelled cohort: 51,047 customers, 28.82% churn
  (Duke University / Teradata Center for CRM; Neslin et al. 2006).
  Train/test split stratified, seed 42: 40,837 / 10,210.
- Predictors: behavioural usage/billing aggregates, care contacts,
  tenure, equipment, household and segment fields. `CustomerID` and the
  747-code `ServiceArea` are excluded by design.
- The 20,000-row unlabelled holdout file was scored once as a deployment
  simulation (mean probability 0.289, 21.7% flagged); no metric is
  claimed from unlabelled data.

## Limitations and monitoring

- Vintage cohort; snapshot (not survival) labels; no uplift modelling.
- Recalibrate on current operator data; monitor input drift (PSI),
  calibration (Brier/reliability), and subgroup recall monthly; retrain
  on a rolling window through the unchanged protocol in
  `src/churnguard/train.py`.
- Pickle artefact requires the pinned library versions in
  `requirements.txt` to load safely.
