# Customer Churn Prediction

An end-to-end churn-risk ranking model on the IBM Telco Customer Churn sample: 7,043 customers, 19
features, a stratified train/validation/test split created **before** any target-related analysis, and
one held-out test read at the end. The selected model — a logistic regression with balanced class
weights (`C=0.01`) refit inside one `clean → features → preprocessor → model` pipeline — reaches **test
PR-AUC 0.646417 (95% CI 0.599562–0.693685)** against a no-skill floor of 0.265436 (the test churn rate),
and **ROC-AUC 0.843460 (0.821216–0.864531)** on 1,409 rows it was scored on exactly once. Every figure on
this page is quoted verbatim from a committed report — at the precision that report uses, never re-rounded
— so any number here can be searched for in `reports/`; the only exception is the sample-row output in
*Usage*, which is the printed output of the command shown beside it.

That is the honest headline: a real ranking signal on one sample, measured once. It is **not** a churn
forecast. The dataset is a cross-sectional snapshot with no dates, so none of the 8 availability
hypotheses is verified — no column is shown to be recorded before the churn event — and every number here
is retrospective classification, not a prediction of future churn.

**Contents:** [Objective](#objective) · [Data and source](#data-and-source) · [Setup](#setup) ·
[Pipeline and leakage protocol](#pipeline-and-leakage-protocol) · [Results](#results) · [Usage](#usage) ·
[Reproducibility](#reproducibility) · [Project structure](#project-structure) ·
[Limitations](#limitations) · [What I would do next](#what-i-would-do-next) · [License](#license)

## Objective

Learn practical machine learning and build a portfolio project whose decisions are defensible rather
than merely good-looking. The business framing is a **retention contact list**: a team can only work a
finite list, so the useful artefact is a *ranking* of customers by observed churn risk plus a documented
cut for who gets contacted. Two consequences follow:

- **PR-AUC is the headline metric.** It ignores true negatives and its no-skill floor *is* the churn
  prevalence (measured dummy floor 0.265306 on validation), so it reads directly as lift over contacting
  customers at random.
- **Accuracy is rejected.** With 26.54% churn, a constant "no churn" prediction already scores 0.7346
  while flagging nobody. Precision and recall carry the asymmetric cost: a missed churner is a lost
  customer, a wasted contact costs one campaign touch.

The metric definitions and their failure modes are encoded in `src/evaluation.py` and rendered into
`reports/metrics.md`, so prose and code cannot drift apart.

## Data and source

- **Dataset:** IBM Telco Customer Churn (IBM Sample Data Sets), distributed via
  [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).
- **Shape:** 7,043 rows × 21 columns; target `Churn` = 1,869 Yes / 5,174 No (**26.54%**); no duplicate
  rows or IDs, no constant columns; 11 blank `TotalCharges` strings, all with `tenure == 0`, handled by a
  documented cleaning rule, not dropped.
- **Split:** stratified on `Churn`, `random_state=42` — 4,507 train / 1,127 validation / 1,409 test rows,
  26.5% churn in every split.

**Licensing is ambiguous, and that is recorded rather than assumed.** The Kaggle page attaches no
open-source license, the IBM page states none, and IBM's reference repository is Apache 2.0 — the licence
commonly cited as covering the sample data. This project works under an Apache 2.0 attribution assumption
for non-commercial educational use, which is **not legal advice**, and the raw file is **not
redistributed**: it is git-ignored and you must supply it yourself. Full reasoning:
`reports/data_source.md`.

## Setup

Verified with Python **3.14.10** (scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5, joblib 1.6.0 — the
versions recorded in `reports/model_card.md`).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Two inputs are git-ignored and must exist locally:

| Path | How to get it |
| --- | --- |
| `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Download from the Kaggle link above. Expected SHA-256 `88be4b93…61358a` (`reports/data_source.md`). |
| `data/processed/split_indices.csv` | **Created automatically** by the split module if absent; regeneration is byte-identical (SHA-256 `e9f5e59d…4261ac`). |

## Pipeline and leakage protocol

Each stage is a module with its own `main()`, its own committed report and its own tests. The order is
deliberate and is never re-run out of sequence:

| Stage | Module | What it fixes or produces |
| --- | --- | --- |
| 1. Split | `src/split.py` | Stratified indices, persisted **before** any target analysis |
| 2. Clean | `src/data.py` | Rules R1–R8: `TotalCharges` parsing, `tenure == 0` repair, domain guards |
| 3. Features | `src/features.py` | 4 admitted engineered features, 4 documented rejections |
| 4. Preprocess | `src/preprocessing.py` | `ColumnTransformer` (47 model columns), canonical pipeline |
| 5. Compare | `src/modeling.py` | 5-fold CV, five specifications, three imbalance strategies |
| 6. Tune | `src/tuning.py` | 3 families × 8 candidates, selection metric `average_precision` |
| 7. Evaluate | `src/evaluation.py` | Metric justification, validation ROC/PR/confusion figures |
| 8. Threshold | `src/threshold.py` | F2 (beta = 2) cut on validation probabilities → `0.368587` |
| 9. Explain | `src/importance.py` | Coefficients + validation permutation importance |
| 10. Final | `src/final_evaluation.py` | Validation error analysis, then the **single** test read |
| 11. Serve | `src/predict.py` | Serialised pipeline + threshold, `predict_churn` |

The rules that make the numbers mean something:

- **Split first.** The split exists before any target-related EDA, feature choice or model decision, and
  later stages load it from the saved indices instead of re-splitting.
- **Train-only fitting.** Scaler means, scales and the one-hot vocabulary come from the 4,507 training
  rows only. A fitted-parameter fingerprint is asserted unchanged after validation and test rows are
  transformed, and after every validation label is flipped.
- **Whole pipeline refit per fold.** Every CV fold and grid point refits cleaning, features, preprocessing
  and estimator, so no fold sees another fold's parameters.
- **Threshold on validation, never on test.** The cut maximises F2 on the 1,127 validation rows against an
  objective fixed before the curve was computed.
- **The test split was read once**, at stage 10, after the model and threshold were frozen. No other module
  loads a test row; `tests/test_leakage.py` plus AST guards enforce it.

## Results

One fit on 4,507 training rows, one scoring pass over 1,409 test rows, at the validation-derived
threshold. Source: `reports/final_evaluation.md` sections 3.1–3.4.

| Item | Value |
| --- | --- |
| Model | `tuned_logistic_regression` (`C=0.01`, `class_weight=balanced`) |
| Threshold | `0.368587` (F2 with beta = 2, chosen on validation) |
| Test PR-AUC | **0.646417** (95% CI 0.599562–0.693685) |
| Test ROC-AUC | **0.843460** (95% CI 0.821216–0.864531) |
| Recall | 0.893048 (95% CI 0.858289–0.922460) |
| Precision | 0.445928 (95% CI 0.425095–0.466392) |
| Confusion (n = 1,409) | TP 334 / FP 415 / FN 40 / TN 620 |
| No-skill floor | PR-AUC 0.265436 (= test prevalence), ROC-AUC 0.500000 |

The headline PR-AUC is **+0.380980 above the no-skill floor**, the only way a PR-AUC should be read. The
model flags 749 of 1,409 test rows (0.531583) — a broad contact list, not a short one, because F2 prices a
missed churner above a wasted touch. Two qualifiers belong next to it:

- **Validation 0.674360 → test 0.646417.** The validation column is the row set the threshold was chosen
  on, so it carries selection optimism; the test column is the only estimate produced without any choice
  being made on it. Intervals are a 2,000-draw stratified bootstrap with `random_state=42` and cover
  sampling variability only.
- **The test split was read once.** There is no repeated-holdout variance estimate and no second chance:
  no metric, threshold, feature or hyperparameter was revisited afterwards.

## Usage

Rebuild the artifact — it fits the frozen configuration once on the training rows, recomputes the
threshold on validation, and writes `models/` plus `reports/model_card.md`:

```bash
.venv/bin/python -m src.predict build
```

```text
model:      tuned_logistic_regression
params:     C=0.01|class_weight=balanced
threshold:  0.368587 (fbeta, beta = 2.0; recomputed on validation, not hardcoded)
validation: PR-AUC 0.674360, ROC-AUC 0.852023, precision 0.450085, recall 0.889632
```

It then reports the artifact path with its SHA-256 and the model-card digest. Score the documented
illustrative row:

```bash
.venv/bin/python -m src.predict --sample
```

```text
churn_probability: 0.900473
churn_prediction:  1 (contact at probability >= threshold)
```

Or from Python, with a dict of the 19 feature columns (`customerID` and `Churn` are ignored if present;
an unknown category or a missing feature raises `PredictionError`):

```python
from src.predict import predict_churn

customer = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
    "tenure": 2, "PhoneService": "Yes", "MultipleLines": "Yes",
    "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
    "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
    "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 85.0, "TotalCharges": 170.0,
}
row = predict_churn(customer)
print(f"churn_probability: {row['churn_probability'].iloc[0]:.6f}")
print(f"churn_prediction:  {int(row['churn_prediction'].iloc[0])}")
print(f"threshold:         {row['threshold'].iloc[0]:.6f}")
```

```text
churn_probability: 0.900473
churn_prediction:  1
threshold:         0.368587
```

`predict_churn` returns one row per input with `churn_probability`, `churn_prediction`
(`probability >= threshold`) and the threshold echoed, so the decision is auditable. The scoring path
reuses the training cleaning rules, so a text `TotalCharges`, a padded category or a stray `Churn` column
cannot change the meaning of a row.

### Interactive demo

One customer per form, scored with the same pipeline and the same artifact threshold:

```bash
.venv/bin/streamlit run app.py
```

It shows the probability (as a percentage and on the 0–1 scale), the class with the threshold that
produced it, the contact decision, and the three most important columns labelled as *associations*.
A retrospective scoring demo on one cross-sectional snapshot: same limitation as the model card — not a
forecast, and the app reads no test-split row.

## Reproducibility

One command per committed artefact. The two cross-validation searches are the slow steps; the rest take
seconds.

```bash
.venv/bin/python -m src.split            # data/processed/split_indices.csv
.venv/bin/python -m src.modeling         # reports/model_comparison.csv
.venv/bin/python -m src.tuning           # reports/tuning_results.csv
.venv/bin/python -m src.evaluation       # reports/metrics.md + 3 validation figures
.venv/bin/python -m src.threshold        # reports/threshold_analysis.md + threshold_curve.csv
.venv/bin/python -m src.importance       # reports/feature_importance.md + .csv
.venv/bin/python -m src.final_evaluation # reports/final_evaluation.md + 2 figures
.venv/bin/python -m src.predict build    # models/churn_pipeline.{joblib,json} + model_card.md
```

**Byte-identical claim.** Each generator writes with fixed rounding (6 decimals), integer counts,
deterministic ordering and no timestamp, then prints the SHA-256 of the file it wrote. Re-running the list
above reproduces `model_comparison.csv`, `tuning_results.csv`, `metrics.md`, `threshold_analysis.md`,
`threshold_curve.csv`, `feature_importance.md`, `feature_importance.csv`, `final_evaluation.md` and
`model_card.md` byte for byte, and `git status reports/` stays empty — so a changed digest is a hard
failure, not a hash to update. The narrative reports (`data_source.md`, `split_summary.md`, `eda.md`) are
hand-written from the notebooks, not generated.

**Honest exceptions.** PNG bytes are *not* claimed identical (the encoder may embed version metadata)
although the plotted arrays are deterministic, and the `joblib` artifact is not claimed byte-identical
across environments or library versions — the *predictions* must be identical across rebuilds, which
`tests/test_predict.py` asserts. `random_state=42` is used wherever a random state applies: the split, CV
folds, grid search, bootstrap, oversampler and every randomised estimator. No measured statistic is frozen
in `src/`; measured values live in `reports/` and `tests/`.

```bash
.venv/bin/pytest -q                        # full suite
.venv/bin/pytest -q tests/test_predict.py  # usage path
```

## Project structure

```text
src/             the 11 stage modules of the table above + shared reporting helpers
tests/           15 pytest modules: units, leakage controls, integration
reports/         8 .md + 4 .csv of versioned evidence; figures/ holds git-ignored PNGs
notebooks/       01_eda.ipynb, 02_modeling.ipynb -- executed and versioned
models/          churn_pipeline.{joblib,json} -- git-ignored, rebuilt by one command
data/raw/        dataset -- git-ignored, not redistributed (licensing)
data/processed/  split_indices.csv -- git-ignored, regenerated deterministically
```

Git-ignored paths are derived or redistributable artefacts, never evidence: `data/raw/*` (licensing),
`data/processed/*` (derived), `models/*` (binaries are rebuilt, not versioned) and `reports/figures/*`
(regenerated PNGs). The versioned evidence is the reports, the notebooks and the source.

## Limitations

These are not fine print; they bound every claim in this README.

- **Retrospective, not prospective.** The dataset is a **cross-sectional snapshot** with no signup,
  snapshot or churn date, so every number describes discrimination within one sample. Nothing here
  forecasts future churn, and no score is a churn probability for a customer you have not observed.
- **0 of 8 availability hypotheses are verified.** Without timestamps the file cannot show that any
  feature was recorded *before* the churn event. Availability is argued per feature, never proven; the
  add-on block in particular can be dropped *as part of* leaving (`reports/eda.md` sections 7 and 9.1).
- **Selection optimism is carried, not removed.** Hyperparameters were chosen on training-only CV and the
  model plus threshold on validation. Nested CV was not run, so the test PR-AUC is out-of-sample for the
  *fit* but not for the *design*.
- **One validation fold and one test read.** The bootstrap intervals describe the sampling variability of
  this sample given the frozen model and threshold; they say nothing about another period or the
  modelling procedure.
- **No calibration guarantee.** The decile check in `reports/final_evaluation.md` is descriptive;
  probabilities are used as a ranking and a fixed cut, not as certified churn probabilities.
- **A reproducible artifact, not a deployment.** No monitoring, drift detection, retraining schedule or
  serving path exists; the `joblib` file is rebuilt by one command and its SHA-256 identifies one file.
- **Association only.** Importance and coefficients describe one fitted model on one snapshot; a large
  importance does not mean that intervening on that column changes churn.

## What I would do next

1. **Nested CV** for an unbiased estimate of the whole selection procedure, instead of carrying selection
   optimism into the reported number.
2. **Calibration** (reliability curve plus isotonic or Platt scaling fitted inside the CV folds) so the cut
   is a decision about probabilities rather than about an arbitrary scale.
3. **Temporal validation with real timestamps** — features frozen at a defined scoring date, churn observed
   in a later window — the only way to turn "discriminative on this sample" into a prospective claim.
4. **A cost curve instead of a single F2 threshold**: net benefit across a range of campaign budgets rather
   than one assumed cost ratio.
5. **Monitoring and a retraining trigger** (score drift, churn-rate drift, label delay) once there is a
   stream of rows rather than one snapshot.

## License

The original code and documentation in this repository are released under the **MIT License** — see
[`LICENSE`](LICENSE) for the full text.

That license covers only what was authored here. **It does not cover third-party datasets or
third-party software**: the IBM Telco Customer Churn sample is not redistributed in this repository
and is not MIT-licensed, and every dependency keeps its own terms. [`NOTICE`](NOTICE) states the
scope precisely and records the data provenance. No rights to the dataset are granted or implied by
this repository's license.
