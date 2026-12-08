# Error analysis and final test evaluation (T4.4)

This report closes Phase 4. It reviews the designated candidate's errors on the **validation split** and then performs the project's **single test-set read**: the model and the threshold were frozen on training and validation evidence before that read, so the test numbers below are the one honest held-out estimate the project has.

> **Scope.** Validation error analysis on **1,127** rows (299 churners, prevalence 0.265306); final test evaluation on **1,409** rows (374 churners, prevalence 0.265436). The model is fitted on the **4,507** training rows only. The test split is read **once**, scored **once** and is never used for tuning, feature selection or threshold choice.

> **Standing classification.** Retrospective classification on a cross-sectional snapshot: the dataset has no signup, snapshot or churn date, so no column is verified to be recorded before the churn event (0 of 8 availability hypotheses, `reports/eda.md` section 7). Every number here describes one sample and is **not a forecast** of future churn.

## 1. Pre-registration (fixed before the test rows were read)

`pre_registration_plan()` is a pure function of the validation artifacts: it takes no test frame and records that no test row had been read when it was fixed. The test evaluation is then checked against this plan, so the report cannot present a metric, an interval method or a baseline chosen after the fact.

| item | value |
| --- | --- |
| model | `tuned_logistic_regression` |
| decision threshold | 0.368587 |
| threshold provenance | validation split only; objective fbeta (beta = 2.0), objective value 0.744264 |
| validation evidence | 1,127 rows, prevalence 0.265306 |
| test metrics to report | `pr_auc`, `roc_auc`, `accuracy`, `precision`, `recall`, `f1`, `f2`, `lift_at_10pct`, `recall_at_10pct`, `flagged_share` |
| bootstrap | 2,000 stratified resamples, `random_state=42`, threshold fixed, percentile interval at level 0.95 |
| bootstrap metrics | `pr_auc`, `roc_auc`, `recall`, `precision` |
| comparison baselines | `dummy_prior` -- prior floor (PR-AUC = prevalence, ROC-AUC = 0.5); `threshold_0.5` -- inherited 0.5 cut |
| test rows read when the plan was fixed | 0 |
| further tuning after the plan | none |

## 2. Validation error analysis (validation rows only)

`Logistic regression (T3.5 tuned)` at the validation-derived threshold **0.368587**: a customer is flagged when `probability >= threshold`. The four cells are read as in `reports/metrics.md`: a missed churner (FN) is a lost customer, a wasted contact (FP) costs one campaign touch.

| cell | count | share of rows | meaning |
| --- | --- | --- | --- |
| TP | 266 | 0.2360 | a churner on the contact list |
| FN | 33 | 0.0293 | a missed churner: the customer is lost without an attempt |
| FP | 325 | 0.2884 | contacted but would not have churned: one wasted touch each |
| TN | 503 | 0.4463 | retained and not contacted |

At this operating point the model flags **591** of 1,127 validation rows (0.5244), reaching 266 churners and missing 33; precision is 0.450085 and recall is 0.889632.

### 2.1 Who is reached and who is missed (FN vs TP)

| cell | n | mean predicted probability | median predicted probability | tenure mean (months) | tenure median | MonthlyCharges mean | TotalCharges mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TP | 266 | 0.716497 | 0.753453 | 16.29 | 10.00 | 78.00 | 1456.50 |
| FN | 33 | 0.235982 | 0.243826 | 46.39 | 53.00 | 66.15 | 3710.39 |
| FP | 325 | 0.577377 | 0.565050 | 24.32 | 21.00 | 71.95 | 2076.59 |
| TN | 503 | 0.158504 | 0.134344 | 47.10 | 51.00 | 55.51 | 2941.92 |

**Who is systematically missed.** The missed churners (FN) have a mean predicted probability of 0.235982 against 0.716497 for the churners the model reached, so on this fold the misses sit lower in the ranking than the churners the model reached. Their mean tenure is 46.39 months against 16.29 for reached churners, and their new-customer share (tenure <= 6 months) is 0.0606 against 0.4173 for the reached churners. That is a description of this fold, not a property of the model, and it is the segment-level caveat in section 5.

### 2.2 Who is contacted unnecessarily (FP vs TN)

| cell | n | new-customer share | Contract=Month-to-month | InternetService=Fiber optic | PaymentMethod=Electronic check | OnlineSecurity=No |
| --- | --- | --- | --- | --- | --- | --- |
| TP | 266 | 0.4173 | 0.9474 | 0.7594 | 0.6692 | 0.8271 |
| FN | 33 | 0.0606 | 0.2121 | 0.3939 | 0.1818 | 0.4545 |
| FP | 325 | 0.2462 | 0.8492 | 0.5938 | 0.4431 | 0.7138 |
| TN | 503 | 0.0298 | 0.1332 | 0.2167 | 0.1054 | 0.1769 |

The 325 wasted contacts are not a random slice of the retained customers: every FP share in the table lies between the TN and TP shares of the same segment, which is what a probability ranking produces when the risk segments are shared. Read the shares as descriptive composition of one fold, not as segment risk estimates.

### 2.3 Calibration by predicted-probability decile

All 1,127 validation rows ranked by ascending predicted probability and split into 10 equal-count deciles (sizes differ by at most one row). `gap` is the observed churn rate minus the mean predicted probability, so a positive gap means the model under-predicts that decile.

| decile | rows | mean predicted | observed churn rate | churners | gap |
| --- | --- | --- | --- | --- | --- |
| 1 | 113 | 0.050007 | 0.017699 | 2 | -0.032307 |
| 2 | 113 | 0.093425 | 0.008850 | 1 | -0.084576 |
| 3 | 113 | 0.151201 | 0.044248 | 5 | -0.106954 |
| 4 | 113 | 0.235506 | 0.150442 | 17 | -0.085064 |
| 5 | 113 | 0.341479 | 0.123894 | 14 | -0.217585 |
| 6 | 113 | 0.434724 | 0.185841 | 21 | -0.248883 |
| 7 | 113 | 0.550216 | 0.309735 | 35 | -0.240482 |
| 8 | 112 | 0.666676 | 0.366071 | 41 | -0.300604 |
| 9 | 112 | 0.762239 | 0.687500 | 77 | -0.074739 |
| 10 | 112 | 0.856440 | 0.767857 | 86 | -0.088583 |

The deciles sum to 1,127 rows. The table is a descriptive calibration check on one sample: it does not certify that the probabilities are calibrated for a campaign budget, and the top decile is still small enough that its observed rate is noisy.

## 3. Final test evaluation (single read)

One fit on the 4,507 training rows, one scoring pass over the 1,409 test rows, at the **validation-derived** threshold 0.368587. The hyperparameters are the committed T3.5 selection `C=0.01|class_weight=balanced`; nothing was re-tuned, re-selected or re-thresholded after the test rows were scored.

### 3.1 Headline metrics with bootstrap intervals

| metric | estimate | 95% interval low | 95% interval high |
| --- | --- | --- | --- |
| `pr_auc` | 0.646417 | 0.599562 | 0.693685 |
| `roc_auc` | 0.843460 | 0.821216 | 0.864531 |
| `recall` | 0.893048 | 0.858289 | 0.922460 |
| `precision` | 0.445928 | 0.425095 | 0.466392 |

The intervals are a 2,000-draw stratified percentile bootstrap of the test rows with the threshold held fixed (`random_state=42`). They describe the sampling variability of this test sample given the frozen model and threshold; they are not a confidence interval for the modelling procedure and say nothing about another period.

| metric | estimate |
| --- | --- |
| `accuracy` | 0.677076 |
| `f1` | 0.594835 |
| `f2` | 0.743875 |
| `lift_at_10pct` | 2.752057 |
| `recall_at_10pct` | 0.275401 |
| `flagged_share` | 0.531583 |

Only the four pre-registered metrics get an interval. Adding an interval to a metric after seeing the test rows would be post hoc, so the rest are reported as point estimates.

### 3.2 Confusion counts at the frozen threshold

| cell | count | share of rows | meaning |
| --- | --- | --- | --- |
| TP | 334 | 0.2370 | a churner on the contact list |
| FN | 40 | 0.0284 | a missed churner |
| FP | 415 | 0.2945 | a wasted contact |
| TN | 620 | 0.4400 | retained and not contacted |

The four cells sum to 1,409. The model flags 749 rows (0.5316 of the test split), so the operating point is a broad contact list rather than a short one.

### 3.3 Capacity at the fixed 10% slice

A retention team that can work only the top 10% of rows ranked by predicted probability can contact `k = round(0.10 * 1,409) = 141` test customers. Inside that slice recall is 0.275401 and lift over a random list of the same size is 2.752057. On validation the same slice holds 113 rows, with recall 0.290970 and lift 2.901974. The slice size is a protocol rule fixed in advance, not an optimum.

### 3.4 Dummy floor and the inherited 0.5 cut

| reference | PR-AUC | ROC-AUC |
| --- | --- | --- |
| `tuned_logistic_regression` at 0.368587 | 0.646417 | 0.843460 |
| dummy prior (no-skill floor) | 0.265436 | 0.500000 |

The dummy floor is the derived no-skill reference: a prior-only predictor emits one constant probability, so its PR-AUC is the test prevalence (0.265436) and its ROC-AUC is 0.500000 by definition -- the identity is measured on the validation split in `reports/metrics.md` and derived here so the test rows are scored once, not twice. The model's PR-AUC is 0.380980 above that floor, which is the only way a PR-AUC should be read.

| operating point | flagged | precision | recall | F1 | F2 |
| --- | --- | --- | --- | --- | --- |
| validation-derived 0.368587 | 749 | 0.445928 | 0.893048 | 0.594835 | 0.743875 |
| inherited 0.50 | 572 | 0.513986 | 0.786096 | 0.621564 | 0.710832 |

The 0.5 row is the inherited, untuned cut T4.1 reported; it is shown for continuity and is not a candidate. The difference between the two rows is a cost trade-off, not an improvement.

### 3.5 Validation and test side by side

| metric | validation | test |
| --- | --- | --- |
| rows | 1,127 | 1,409 |
| churners | 299 | 374 |
| prevalence | 0.265306 | 0.265436 |
| `pr_auc` | 0.674360 | 0.646417 |
| `roc_auc` | 0.852023 | 0.843460 |
| `precision` | 0.450085 | 0.445928 |
| `recall` | 0.889632 | 0.893048 |
| `f1` | 0.597753 | 0.594835 |
| `f2` | 0.744264 | 0.743875 |
| flagged share | 0.5244 | 0.5316 |

The two splits differ in size and prevalence, so the rate columns are comparable but a difference of a few thousandths is not evidence. The validation column is the row set the threshold was chosen on and therefore carries that selection optimism; the test column is the only estimate produced without any choice being made on it.

## 4. Figures

- `reports/figures/validation_error_analysis.png` -- calibration by predicted-probability decile and the predicted-probability distribution of reached (TP) versus missed (FN) churners, on validation.
- `reports/figures/confusion_matrix_test.png` -- the test confusion matrix at the validation-derived threshold, with the PR-AUC/ROC-AUC comparison against the no-skill references.

Each figure carries the banner "validation (1,127 rows) - retrospective, not a forecast" or "test (1,409 rows) - retrospective, not a forecast" and is rendered with `dpi=150`, `bbox_inches="tight"` and a fixed colour per series. The plotted data are deterministic; the PNG bytes are not claimed to be byte-identical. `reports/figures/*` is git-ignored by a pre-existing rule, so the figures are reproducible artifacts rather than versioned files.

## 5. Limitations

- **Single test-set read.** The test split was read once, scored once and never used to choose anything, so there is no repeated-holdout variance estimate. The bootstrap intervals describe this sample only.
- **Selection optimism is carried, not removed.** The hyperparameters were chosen on training CV (T3.5) and the model and threshold on validation (T4.2), so the test number is out-of-sample for the *fit* but not for the *design*. Nested CV was not run.
- **Segment-level caveat.** The FN/TP and FP/TN profiles describe one 1,127-row validation fold with no confidence interval: a segment holding a handful of rows is noise, and none of those shares is a population estimate or a statement about a customer group's risk.
- **Retrospective, not a forecast.** 0 of 8 availability hypotheses are verified and the dataset is a cross-sectional snapshot, so no number here is temporal or prospective.
- **No calibration guarantee.** The decile table is descriptive; the probabilities are used as a ranking and as a fixed cut, not as certified churn probabilities.
- **No further tuning.** The threshold is frozen, and no model, feature or hyperparameter is revisited. T5.1/T5.2 own serialising the fitted pipeline and refactoring, and T5.3 owns the README that quotes these numbers.

## 6. Reproducibility

```bash
.venv/bin/python -m src.final_evaluation
.venv/bin/pytest -q tests/test_final_evaluation.py
```

The report is byte-identical on re-run (no timestamp, fixed rounding at 6 decimals, integer counts, deterministic row order). The threshold is recomputed from the validation rows on every run and is never stored as a constant.
