# ChurnGuard — Telecom Churn Prediction, End to End

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.5-green.svg)](https://xgboost.readthedocs.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-serving-009688.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)
[![CI](https://github.com/Behrokhsalarii/churnguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Behrokhsalarii/churnguard/actions/workflows/ci.yml)

**Which customers will leave next month, how confident are we, and which
ones should a retention team contact first?** ChurnGuard answers with a
calibrated churn probability, a business-cost operating threshold, and
per-customer reasons a retention agent can act on — trained on
**51,047 real telecom customer records** with a leakage-free protocol
whose every number in this README is produced by executed code in this
repository.

<div dir="rtl" lang="ar">

**ملخص تنفيذي:** يساعد هذا المشروع مشغّلي الاتصالات في الولايات المتحدة
ومنطقة الخليج العربي (مثل STC وزين وموبايلي وe& وOoredoo وفيرايزون
وT-Mobile) على تحديد العملاء الأكثر عرضة للمغادرة قبل حدوثها، بحيث
يوجّه فريق الاحتفاظ بالعملاء ميزانية الحملات الشهرية إلى من يرجّح
إنقاذهم وإلى الوقت المناسب للتواصل معهم. يحوّل النموذج بيانات الاستخدام
والفواتير ومدة الخدمة وعمر المعدّات إلى احتمالية مغادرة معايرة قابلة
للتفسير، مع مراجعة لأداء الشرائح المختلفة من العملاء. النموذج الحالي
مدرّب على بيانات Cell2Cell التاريخية لإثبات المنهجية، ويجب إعادة
معايرته على بيانات المشغّل الحالية قبل أي استخدام تشغيلي.

</div>

---

## TL;DR — frozen held-out test results (touched once)

| Metric | Value | 95% bootstrap CI |
|---|---:|---:|
| **PR-AUC (primary)** | **0.4644** | [0.4479, 0.4839] |
| ROC-AUC | 0.6829 | [0.6718, 0.6939] |
| Brier score ↓ | 0.1870 | — |
| Log loss ↓ | 0.5562 | — |
| Precision @ threshold 0.389 | 0.4900 | — |
| Recall @ threshold 0.389 | 0.3674 | — |
| F1 @ threshold 0.389 | 0.4200 | — |
| Flagged share of base | 21.6% | — |

Base rate (Dummy) PR-AUC is **0.2882** — the model lifts ranking quality
by ~61% over doing nothing. On the 10,210 held-out customers, the frozen
threshold catches **1,081 of 2,942 churners** (recall 36.7%) while
spending **1,125 offers** on customers who would have stayed
(precision 49.0%). Contacting only the **top 10%** riskiest captures
**19.9%** of all churners at 57.3% precision (lift 1.99×); the top 5%
runs at 62.2% precision (lift 2.16×).

![ROC and precision-recall curves](reports/figures/roc_pr_test.png)

![Lift chart](reports/figures/lift_test.png)

---

## 1. The business decision

A retention team does not need a classifier; it needs a **monthly contact
queue under a budget**. ChurnGuard is built around exactly that decision:

1. **Score** every subscriber with a *calibrated* probability (a 0.40
   must mean ≈40% of such customers really churn — ranking alone is not
   enough to spend money).
2. **Flag** customers above an operating threshold derived from offer
   economics (§4), not an arbitrary 0.5.
3. **Explain** each flag with the top raw-feature reasons (usage collapse,
   equipment age, …) so the agent opens the right conversation.
4. **Audit** performance by customer segment before anyone trusts the queue.

The same scoring contract serves three surfaces: a **batch CLI** for the
monthly campaign file, a **FastAPI service** for in-product scoring, and
the **executed notebook** that reproduces the full analysis.

### Why this transfers to U.S. and Gulf operators

The predictors are universal CRM/billing quantities, not one carrier's
quirks:

| Cell2Cell field | Modern CRM/billing equivalent (U.S. / Gulf operators) |
|---|---|
| `PercChangeMinutes`, `PercChangeRevenues` | Usage/revenue trend vs. previous period (CDR & billing marts) |
| `MonthlyMinutes`, `MonthlyRevenue`, `TotalRecurringCharge` | Current usage volume and monthly bill |
| `CustomerCareCalls`, `MadeCallToRetentionTeam`, `RetentionCalls` | Care contacts / save-team interactions (CRM tickets) |
| `MonthsInService`, `CurrentEquipmentDays` | Tenure and device age (provisioning & device registry) |
| `DroppedCalls`, `BlockedCalls`, `DroppedBlockedCalls` | Network quality complaints/experience counters |
| `UniqueSubs`, `ActiveSubs`, `Handsets` | Lines/devices on the account (family & multi-play plans) |
| `CreditRating`, `IncomeGroup` | Credit/billing risk tier, segment (requires local policy review) |
| `PrizmCode` | Urbanicity segment (rural/suburban/town/other) |

The fitted coefficients come from an early-2000s U.S. cohort and **must be
recalibrated on the operator's current extract** — the method, contract
and protocol transfer; the weights do not. Honest scoping like this is
what separates a portfolio piece from a tutorial copy.

---

## 2. Data — real records, committed, hash-verified

- **Cell2Cell** (Duke University, Teradata Center for CRM; Neslin et al.,
  2006): 51,047 labelled customers × 58 columns, churn rate **28.82%**,
  plus a 20,000-customer unlabelled file with the identical schema used
  only as a deployment-scoring simulation.
- Both CSVs are committed under `data/raw/` so a fresh clone trains
  offline. Provenance, SHA-256 hashes and the licence note live in
  [`data/raw/SOURCE.md`](data/raw/SOURCE.md); re-fetch and verify with
  `python -m churnguard.data --download`.
- Every predictor was audited for availability in the unlabelled holdout
  (identical schema, zero labels) — i.e. everything the model uses exists
  at scoring time. No feature is a post-outcome artefact (strongest
  single correlate with churn is only |r| ≈ 0.10).
- `ServiceArea` (747 sparse geography codes) is dropped by design;
  `PrizmCode` keeps the urbanicity signal. `CustomerID` is a pass-through
  key, never a feature.

---

## 3. Methodology — leakage-free by construction

```
raw frame ─► RawFeatureCleaner ─► winsorise ─► median-impute (+indicator) ─► robust scale   [numeric]
                                 └► constant-impute ─► one-hot (ignore unknowns)            [categorical]
                                  └► classifier ─► isotonic calibration ─► cost threshold
```

- **Semantic repairs inside the pipeline** (nothing learned from data):
  `HandsetPrice` text `"Unknown"` → NaN; `CreditRating` text → fixed
  ordinal 1–7; `AgeHH2 == 0` sentinel ("no second adult", 51% of rows)
  → NaN so the imputation indicator captures household composition.
- **All learned statistics** (winsorisation bounds, medians, modes,
  categories, scaling) are fitted **on training folds only**, by fresh
  pipeline objects per fit. There is no pre-split fitting anywhere.
- **Selection:** repeated stratified CV (5 folds × 2 repeats) on the
  40,837-row training portion only; the 10,210-row test set is touched
  **once**, after model, calibration and threshold are frozen.
- **Primary metric:** PR-AUC (average precision) — the right target at
  28.8% prevalence; ROC-AUC, Brier and log-loss are reported alongside.
- **Imbalance:** class weighting chosen by a controlled ablation on
  identical folds. For the winner (XGBoost), weighting *hurt*
  calibration (Brier 0.220 vs 0.187) with no PR-AUC gain — so the final
  model is unweighted and the imbalance is handled by calibration +
  cost-based thresholding. Plain SMOTE after one-hot encoding is
  deliberately not used (it fabricates fractional categories).
- **Tuning:** randomized search (12 draws, 5-fold CV, PR-AUC) over the
  family that actually won CV → XGBoost, CV PR-AUC 0.4689
  (`max_depth=6, learning_rate≈0.030, n_estimators=440, …`).
- **Calibration:** isotonic regression via 5-fold `CalibratedClassifierCV`
  on the tuned pipeline; reliability is plotted (§4), Brier 0.1870.

### Cross-validation leaderboard (training portion, mean ± std)

| Model | PR-AUC | ROC-AUC | Brier |
|---|---:|---:|---:|
| **XGBoost (selected)** | 0.4672 ± 0.0114 | 0.6841 | 0.1868 |
| LightGBM | 0.4627 ± 0.0101 | 0.6796 | 0.1877 |
| HistGradientBoosting | 0.4605 ± 0.0108 | 0.6796 | 0.1878 |
| Random Forest | 0.4460 ± 0.0100 | 0.6701 | 0.1901 |
| Logistic Regression | 0.3868 ± 0.0116 | 0.6184 | 0.1980 |
| Dummy (base rate) | 0.2882 ± 0.0000 | 0.5000 | 0.2051 |

XGBoost, LightGBM and HistGradientBoosting are within ~1 std of each
other — the honest reading is "gradient boosting wins; the specific
library is secondary", which is why the tuned XGBoost (best point PR-AUC
and Brier) was frozen rather than a favourite hard-coded in advance.

![CV comparison](reports/figures/cv_comparison.png)

---

## 4. Threshold economics and expected value

The threshold (**0.389**) was chosen on *calibrated out-of-fold training
predictions* by minimising expected cost under stated assumptions
(units: one retention offer = 1; a lost customer = 10 gross units; a
contacted would-be churner is saved with probability 25%):

```
expected cost = FP·1 + TP·(1 + 0.75·10) + FN·10
```

Sensitivity is the point of the exercise — the threshold is an economic
decision, and reasonable people disagree about the inputs:

| Scenario | Threshold | Precision | Recall | Flagged |
|---|---:|---:|---:|---:|
| Loss 5 offers, 25% save rate | 0.950 | 1.000 | 0.000 | ~0% |
| Loss 10, 15% save rate | 0.633 | 0.723 | 0.038 | 1.5% |
| **Loss 10, 25% (base case)** | **0.389** | **0.497** | **0.347** | **20.2%** |
| Loss 10, 40% save rate | 0.255 | 0.380 | 0.752 | 57.0% |
| Loss 20, 25% save rate | 0.214 | 0.353 | 0.852 | 69.5% |

*(Sensitivity metrics are on out-of-fold training predictions.)*

**Worked example (illustrative prices, frozen test confusion):** flagging
2,206 of 10,210 customers costs 2,206 offers; if an offer costs $25 and a
saved customer is worth $250 gross at a 25% save rate, expected saves =
1,081 × 0.25 ≈ 270 customers ≈ $67,600 of gross value against $55,150 of
offer spend — **+$12,450 per 10,210 customers** under these stated
assumptions. Replace the assumptions with an operator's measured offer
cost, save rate and margin; the machinery (OOF cost curves in the
notebook) is the deliverable.

![Threshold cost curves](reports/figures/threshold_cost_oof.png)
![Calibration](reports/figures/calibration_test.png)

---

## 5. What drives churn — and what to do about it

**Permutation importance on raw columns (primary evidence)** — PR-AUC drop
when one raw field is shuffled in held-out data:

| Rank | Field | PR-AUC drop |
|---:|---|---:|
| 1 | `PercChangeMinutes` (usage trend) | 0.0763 ± 0.0093 |
| 2 | `MonthlyMinutes` (usage volume) | 0.0719 ± 0.0026 |
| 3 | `MonthsInService` (tenure) | 0.0333 ± 0.0017 |
| 4 | `CurrentEquipmentDays` (device age) | 0.0313 ± 0.0016 |
| 5 | `TotalRecurringCharge` (recurring bill) | 0.0149 ± 0.0031 |

**Grouped SHAP (cross-check)** ranks device age first (17.6% of mean
|SHAP|), then usage volume, tenure and usage trend. Where the lenses
disagree (device age vs. tenure), the fields are correlated — devices are
usually renewed around tenure milestones — so we report both and base
actions on the permutation evidence.

![Permutation importance](reports/figures/permutation_importance.png)
![Grouped SHAP](reports/figures/shap_grouped_importance.png)

**Playbook for a retention team** (hypotheses to test, not causal claims):

1. **Usage-collapse early warning.** A sharp month-on-month minutes drop
   is the strongest signal and is observable weeks before contract end —
   trigger a save play (plan-fit review, network check) on the *trend*,
   not just the level.
2. **Low-engagement subscribers.** Very low monthly minutes at a fixed
   recurring charge suggests plan mismatch; a right-sizing conversation
   beats a blind discount.
3. **Device-age upgrades.** Long-owned equipment interacts with tenure;
   pair at-risk, long-tenure customers with upgrade offers before renewal.
4. **Care-call monitoring.** Customers reaching the retention team churn
   at 45% in this cohort — every such contact is a save attempt that
   deserves structured follow-up, not a closed ticket.

None of these is licensed by correlation alone: each should be validated
with a randomised offer experiment (uplift) before scaling spend.

---

## 6. Fairness and subgroup audit

Global-threshold performance by segment (held-out test; full table in
`reports/subgroup_metrics.csv`). There is no gender field in Cell2Cell;
available slices still reveal uneven error rates worth monitoring:

| Slice | n | Churn | PR-AUC | Recall@thr | Flag rate |
|---|---:|---:|---:|---:|---:|
| AgeHH1 ≤34 | 4,818 | 30.8% | 0.475 | 0.407 | 25.5% |
| AgeHH1 35–54 | 3,966 | 28.0% | 0.469 | 0.346 | 19.6% |
| AgeHH1 ≥55 | 1,233 | 24.2% | 0.398 | 0.251 | 12.7% |
| Marital: No | 2,477 | 26.3% | 0.423 | 0.327 | 18.9% |
| Marital: Unknown | 3,948 | 30.1% | 0.482 | 0.419 | 25.5% |
| Marital: Yes | 3,785 | 29.1% | 0.472 | 0.335 | 19.3% |

Older householders are caught less often at the global threshold
(recall 0.25 vs 0.41). That is a **monitoring obligation**, not a licence
for segment-specific thresholds without legal/ethical review: thresholds
stay global here, segment performance is tracked in production, and gaps
are investigated as data-drift or feature-coverage problems first.

## 7. Deployment simulation on 20,000 unlabelled customers

Scoring the competition holdout file (no labels exist, so **no metric is
claimed** — this checks distribution stability only): mean predicted
probability **0.289** vs. 0.288 base rate, 21.7% flagged at the frozen
threshold, tier mix Critical 476 / High 5,366 / Medium 10,958 / Low 3,200.
Prediction distribution matches the labelled cohort — no sign of the
scoring path behaving differently in the wild.

---

## 8. Quickstart

```bash
git clone https://github.com/Behrokhsalarii/churnguard.git
cd churnguard
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .

python -m churnguard.data --check      # schema + SHA-256 of the committed data
python -m churnguard.train             # full protocol (~10 min on 2 cores; --fast for smoke)
pytest -q                              # unit + raw-contract + API tests
```

**Score a batch (monthly campaign file):**

```bash
python -m churnguard.predict --input tests/fixtures/sample_raw.csv \
    --output scores.csv --explain
```

**Serve the API:**

```bash
uvicorn churnguard.api:app --host 0.0.0.0 --port 8000
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' \
    --data @docs/example_customer.json
```

**Or with Docker:**

```bash
docker build -t churnguard .
docker run -p 8000:8000 churnguard
```

**Notebook:** `notebooks/ChurnGuard_EndToEnd.ipynb` is committed executed
(top-to-bottom, outputs embedded). Re-run it with
`jupyter nbconvert --to notebook --execute --inplace notebooks/ChurnGuard_EndToEnd.ipynb`
(`CHURNGUARD_FAST=1` for the CI smoke protocol).

API contract: `POST /predict` accepts one raw customer (all predictor
fields optional — missing fields are imputed and counted in
`n_missing_fields`; unknown fields are rejected with 422) and returns
`churn_probability`, `risk_tier`, `flag_for_retention` at the frozen
threshold, and the top SHAP `top_reasons`. Interactive docs at `/docs`;
provenance at `/model-card`. CI builds the Docker image and smoke-tests
`/health` inside it.

---

## 9. Project structure

```
churnguard/
├── config/config.yaml              # every protocol choice, in one place
├── data/raw/                       # Cell2Cell CSVs (committed) + SOURCE.md (hashes, licence)
├── src/churnguard/
│   ├── data.py                     # schema validation, hashing, download CLI
│   ├── features.py                 # RawFeatureCleaner, ClipQuantiles (fold-fitted)
│   ├── pipeline.py                 # one fresh pipeline factory for all surfaces
│   ├── models.py                   # fold-aware model factories + tuning spaces
│   ├── evaluate.py                 # CV harness, bootstrap CIs, cost threshold, lift, subgroups
│   ├── explain.py                  # raw-column permutation importance + grouped SHAP
│   ├── train.py                    # the full protocol (selection → calibration → one test pass)
│   ├── predict.py                  # batch CLI + shared scoring helpers
│   └── api.py                      # FastAPI: /health, /model-card, /predict[/batch]
├── notebooks/ChurnGuard_EndToEnd.ipynb   # executed end-to-end analysis
├── models/churn_model.joblib + model_metadata.json
├── reports/metrics.json, *.csv, figures/*.png
├── tests/                          # schema, cleaning, raw-contract, API, threshold tests
├── docs/MODEL_CARD.md, example_customer.json
├── Dockerfile / .github/workflows/ci.yml (lint · test · train-smoke · notebook · docker)
└── requirements.txt / requirements-dev.txt / pyproject.toml
```

## 10. Reproducibility

- Seed 42 everywhere (split, CV, search, bootstrap, permutation).
- Exact pins in `requirements.txt` (Python 3.12/3.13); library versions
  are stamped into `models/model_metadata.json` at training time.
- Data integrity: SHA-256 verified (`python -m churnguard.data --check`).
- In this environment the CLI training run and a clean notebook execution
  reproduced the headline test metrics **exactly at 4 decimal places**.
  Full protocol ≈ 10 minutes on 2 cores (≈ 5 min under `--fast` CI mode);
  cross-version reruns may differ in the third decimal — the committed
  `metrics.json` is the record of the shipped artefact.

## 11. Limitations and responsible use

1. **Vintage:** early-2000s U.S. tariffs/devices. Recalibrate before any
   operational use on a modern base (see §1).
2. **Snapshot, not survival:** one row per customer; no join dates, so no
   out-of-time validation or hazard modelling is possible from this file.
3. **Risk ≠ persuadability:** precision ≈ 0.49 at the threshold means
   half of contacted customers would have stayed anyway; uplift
   modelling with randomised offers is the next investment, not a bigger
   classifier.
4. **Assumed economics:** offer cost / save rate / gross loss are stated
   placeholders for an operator's finance numbers (§4).
5. **Drift:** monitor input PSI, calibration and subgroup recall monthly;
   retrain on a rolling window through the same protocol.
6. **No automated adverse action:** scores prioritise retention
   conversations only — never sole-basis pricing, credit or service
   decisions.

Details: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and notebook §13.

## 12. References

- Neslin, S. A. et al. (2006). *Defection Detection: Measuring and
  Understanding the Predictive Accuracy of Customer Churn Models.*
  Journal of Marketing Research, 43(2), 204–211. (Cell2Cell cohort.)
- Lundberg, S. M. & Lee, S.-I. (2017). *A Unified Approach to
  Interpreting Model Predictions.* NeurIPS 30. (SHAP.)
- Chawla, N. V. et al. (2002). *SMOTE: Synthetic Minority Over-sampling
  Technique.* JAIR 16, 321–357. (Considered; deliberately not used after
  encoding — see §3.)
- scikit-learn documentation — pipelines, calibrated probabilities,
  repeated stratified CV, average precision.

## Licence

MIT for the code (see `LICENSE`). The Cell2Cell data files are
redistributed unchanged for research/teaching under their upstream terms
— see `data/raw/SOURCE.md`; verify before commercial reuse.
