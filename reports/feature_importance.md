# Feature importance of the fitted churn models (T4.3)

This report explains **which columns the fitted models actually use** and how much of each model's ranking rests on them. It explains the model T4.2 designated for the final evaluation, and uses the two tuned tree families as a cross-check. It selects nothing: no model, threshold, feature or hyperparameter is changed here.

> **Scope.** Every model is fitted once on the **4,507** training rows and explained on the **1,127** validation rows (299 churners, prevalence 0.265306). **No test row was loaded, selected or scored by this task**; T4.4 owns the single, final test evaluation.

> **Standing classification.** Retrospective classification on a cross-sectional snapshot: the dataset has no signup, snapshot or churn date, so no column is verified to be recorded before the churn event (0 of 8 availability hypotheses verified, `reports/eda.md` section 7). Everything below is a **retrospective association within one fitted model**, not a causal effect and **not a forecast** of future churn.

## 1. Which model is explained, and with which method

The designated candidate is the output of T4.2's pre-specified rule (`designate_candidate` in `src/threshold.py`: rank the three T3.5 tuned pipelines by validation PR-AUC, keep the ones inside one fold standard deviation of the best, take the structurally simplest). Recomputed here rather than assumed:

| pool model | validation PR-AUC | within the band | designated |
| --- | --- | --- | --- |
| `tuned_logistic_regression` | 0.674360 | yes | **yes** |
| `tuned_random_forest` | 0.660608 | no | no |
| `tuned_gradient_boosting` | 0.669820 | yes | no |

Designated candidate: **`tuned_logistic_regression`** (best validation PR-AUC 0.674360, band 0.011370, floor 0.662990). The importance methods are chosen per model class, because no single number is meaningful for both a linear model and an ensemble of trees:

| model | method | what it measures | why it fits this model | where it is measured |
| --- | --- | --- | --- | --- |
| `tuned_logistic_regression` | `coefficient` | signed coefficient per encoded column (log-odds units) | a logistic regression is exactly additive in the encoded columns, so a coefficient is the model's own contribution, not an approximation | the fitted parameters (fitted on training rows only) |
| `tuned_logistic_regression` | `permutation_average_precision` | drop in average precision when one column is shuffled | puts the linear model on the same yardstick as the trees, so the two methods can be compared | 1,127 validation rows (out-of-sample) |
| `tuned_random_forest`, `tuned_gradient_boosting` | `permutation_average_precision` | drop in average precision when one column is shuffled | the question a reader has is how well the model ranks unseen customers, which is what this measures | 1,127 validation rows (out-of-sample) |
| `tuned_random_forest`, `tuned_gradient_boosting` | `native_impurity` | mean impurity decrease while growing the trees | **contrast only**: in-sample, and biased toward high-cardinality/continuous columns | the training rows the trees were grown on |

The model matrix has **47 encoded columns** for 21 source columns, so every table below aggregates the one-hot levels back to their source column (section 4).

## 2. The designated candidate: signed coefficients

**Sign convention, used everywhere in this report: a positive coefficient means the encoded column pushes the predicted churn probability up** (it raises the log-odds of `Churn = 1`, the positive class); a negative coefficient pushes the predicted probability down. The class order is asserted in `coefficient_table`, so a model fitted with reversed classes cannot silently invert every sign.

Top 15 source columns of `tuned_logistic_regression`, aggregated over their encoded columns:

| rank | source column | aggregated importance | direction | mixed sign | encoded columns | admitted as |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `Contract` | 0.983255 | down | yes | 3 | source |
| 2 | `InternetService` | 0.589833 | down | yes | 3 | source |
| 3 | `tenure` | 0.551961 | down | no | 1 | billing |
| 4 | `OnlineSecurity` | 0.432217 | down | yes | 3 | source |
| 5 | `TechSupport` | 0.419964 | down | yes | 3 | source |
| 6 | `new_customer_flag` | 0.396127 | up | no | 1 | engineered |
| 7 | `PaymentMethod` | 0.365541 | down | yes | 4 | source |
| 8 | `MultipleLines` | 0.292942 | down | yes | 3 | source |
| 9 | `MonthlyCharges` | 0.273562 | up | no | 1 | billing |
| 10 | `StreamingTV` | 0.262751 | down | yes | 3 | source |
| 11 | `StreamingMovies` | 0.251178 | down | yes | 3 | source |
| 12 | `PaperlessBilling` | 0.249302 | down | yes | 2 | source |
| 13 | `OnlineBackup` | 0.226467 | down | yes | 3 | source |
| 14 | `Dependents` | 0.226151 | down | yes | 2 | source |
| 15 | `PhoneService` | 0.157741 | down | yes | 2 | source |

Reading the top of the table: the largest aggregated magnitude is `Contract` (0.983255, direction down), `InternetService` (0.589833, direction down), `tenure` (0.551961, direction down). The direction is the sign of the **sum of the encoded coefficients** of that source column; `mixed sign = yes` means the levels of that column do not all point the same way, so the signed sum is a net direction rather than a statement about every level.

**Scale caveat (required).** The magnitude is scale-dependent and is therefore only comparable **within one encoded column set**. The continuous billing block (`tenure`, `MonthlyCharges`) passes through the training split's `StandardScaler`, so those coefficients are per training standard deviation; the binary flags and the one-hot levels are 0/1 indicators, so those coefficients are per level. No attempt is made to convert them to a common scale, and a raw coefficient is not a percentage or a probability.

## 3. Cross-check: out-of-sample permutation importance

Permutation importance is measured with `sklearn.inspection.permutation_importance`, `scoring="average_precision"` (the project's headline ranking metric, `reports/metrics.md` section 3), `n_repeats=10` and `random_state=42`, **on the 1,127 validation rows**. Each encoded column is shuffled in turn and the drop in average precision is recorded, so the value is the loss in out-of-sample ranking quality when that column's information is destroyed. Nothing is refitted, and the fitted-parameter fingerprint is asserted unchanged across the scoring call, so the validation rows cannot enter a fit.

**Why not the model's own `feature_importances_`?** That number is the mean impurity decrease recorded while the trees were **grown on the training rows**: it is in-sample, and it favours high-cardinality and continuous columns, which offer more candidate split points and therefore more chances to reduce impurity regardless of how much information they carry. Permutation on held-out rows answers the question that matters instead: does the ranking of unseen customers depend on this column? The native values are reported below only so the bias is visible.

Top 15 source columns of `tuned_logistic_regression` by permutation importance (no direction: the measure is a non-negative loss):

| rank | source column | aggregated importance | direction | mixed sign | encoded columns | admitted as |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `tenure` | 0.098390 | - | no | 1 | billing |
| 2 | `MonthlyCharges` | 0.019924 | - | no | 1 | billing |
| 3 | `Contract` | 0.017754 | - | no | 3 | source |
| 4 | `new_customer_flag` | 0.013956 | - | no | 1 | engineered |
| 5 | `PaperlessBilling` | 0.009673 | - | no | 2 | source |
| 6 | `StreamingMovies` | 0.006987 | - | no | 3 | source |
| 7 | `MultipleLines` | 0.006925 | - | no | 3 | source |
| 8 | `TechSupport` | 0.006196 | - | no | 3 | source |
| 9 | `InternetService` | 0.004997 | - | no | 3 | source |
| 10 | `PaymentMethod` | 0.004788 | - | no | 4 | source |
| 11 | `addon_count` | 0.004743 | - | no | 1 | engineered |
| 12 | `Dependents` | 0.003731 | - | no | 2 | source |
| 13 | `OnlineSecurity` | 0.003238 | - | yes | 3 | source |
| 14 | `OnlineBackup` | 0.003073 | - | no | 3 | source |
| 15 | `StreamingTV` | 0.003006 | - | yes | 3 | source |

Agreement between the two methods on the designated candidate: Spearman rank correlation of the aggregated importances = **0.745455** over all 21 source columns. A coefficient and a permutation drop are different quantities (one is a signed log-odds contribution, the other a loss in average precision), so the correlation is a consistency check, not an identity: where they disagree, the model's ranking uses a column differently from what its coefficient magnitude suggests.

### `tuned_random_forest` -- permutation importance (top 15)

| rank | source column | aggregated importance | direction | mixed sign | encoded columns | admitted as |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `tenure` | 0.054730 | - | no | 1 | billing |
| 2 | `Contract` | 0.033810 | - | no | 3 | source |
| 3 | `InternetService` | 0.017592 | - | yes | 3 | source |
| 4 | `Partner` | 0.010108 | - | no | 2 | source |
| 5 | `Dependents` | 0.009436 | - | no | 2 | source |
| 6 | `new_customer_flag` | 0.008055 | - | no | 1 | engineered |
| 7 | `MultipleLines` | 0.007667 | - | yes | 3 | source |
| 8 | `StreamingTV` | 0.006785 | - | no | 3 | source |
| 9 | `StreamingMovies` | 0.004939 | - | yes | 3 | source |
| 10 | `OnlineSecurity` | 0.004872 | - | yes | 3 | source |
| 11 | `OnlineBackup` | 0.004665 | - | no | 3 | source |
| 12 | `DeviceProtection` | 0.004215 | - | yes | 3 | source |
| 13 | `gender` | 0.003053 | - | no | 2 | source |
| 14 | `PaymentMethod` | 0.001863 | - | no | 4 | source |
| 15 | `PaperlessBilling` | 0.001808 | - | no | 2 | source |

**Contrast with the model-native impurity importance.** The two methods share 12 of the top 15 source columns, and the Spearman rank correlation of the aggregated values is **0.440260**. 3 source column(s) appear in only one of the two lists, which is the disagreement the bias produces. The native top 15 is:

| rank | source column | aggregated importance | direction | mixed sign | encoded columns | admitted as |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `Contract` | 0.186455 | - | no | 3 | source |
| 2 | `tenure` | 0.138367 | - | no | 1 | billing |
| 3 | `OnlineSecurity` | 0.088315 | - | no | 3 | source |
| 4 | `InternetService` | 0.084437 | - | no | 3 | source |
| 5 | `MonthlyCharges` | 0.076563 | - | no | 1 | billing |
| 6 | `TechSupport` | 0.071435 | - | no | 3 | source |
| 7 | `new_customer_flag` | 0.058052 | - | no | 1 | engineered |
| 8 | `PaymentMethod` | 0.054679 | - | no | 4 | source |
| 9 | `OnlineBackup` | 0.033639 | - | no | 3 | source |
| 10 | `DeviceProtection` | 0.028082 | - | no | 3 | source |
| 11 | `PaperlessBilling` | 0.024302 | - | no | 2 | source |
| 12 | `addon_count` | 0.022250 | - | no | 1 | engineered |
| 13 | `StreamingTV` | 0.020709 | - | no | 3 | source |
| 14 | `StreamingMovies` | 0.019194 | - | no | 3 | source |
| 15 | `MultipleLines` | 0.018569 | - | no | 3 | source |

The native list is in-sample and impurity-biased, so a column that appears there and not in the permutation list is a column the trees split on often without the held-out ranking depending on it; the reverse is a column whose information the ranking uses even though the trees did not spend much impurity reduction on it. The permutation column is the one this report reads.

### `tuned_gradient_boosting` -- permutation importance (top 15)

| rank | source column | aggregated importance | direction | mixed sign | encoded columns | admitted as |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `tenure` | 0.151039 | - | no | 1 | billing |
| 2 | `Contract` | 0.060189 | - | no | 3 | source |
| 3 | `InternetService` | 0.034062 | - | no | 3 | source |
| 4 | `MonthlyCharges` | 0.030544 | - | no | 1 | billing |
| 5 | `MultipleLines` | 0.023148 | - | yes | 3 | source |
| 6 | `OnlineSecurity` | 0.012988 | - | no | 3 | source |
| 7 | `TechSupport` | 0.012797 | - | no | 3 | source |
| 8 | `PaymentMethod` | 0.011218 | - | no | 4 | source |
| 9 | `PaperlessBilling` | 0.008567 | - | no | 2 | source |
| 10 | `OnlineBackup` | 0.004927 | - | no | 3 | source |
| 11 | `StreamingMovies` | 0.002549 | - | no | 3 | source |
| 12 | `StreamingTV` | 0.001125 | - | no | 3 | source |
| 13 | `Dependents` | 0.000881 | - | yes | 2 | source |
| 14 | `SeniorCitizen` | 0.000715 | - | no | 1 | source |
| 15 | `addon_count` | 0.000693 | - | no | 1 | engineered |

**Contrast with the model-native impurity importance.** The two methods share 15 of the top 15 source columns, and the Spearman rank correlation of the aggregated values is **0.980469**. The two lists happen to agree on this model and sample, which does not make the native number unbiased: the in-sample/impurity bias is a property of the method, not of this one comparison. The native top 15 is:

| rank | source column | aggregated importance | direction | mixed sign | encoded columns | admitted as |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `Contract` | 0.376066 | - | no | 3 | source |
| 2 | `tenure` | 0.211618 | - | no | 1 | billing |
| 3 | `InternetService` | 0.118660 | - | no | 3 | source |
| 4 | `OnlineSecurity` | 0.085547 | - | no | 3 | source |
| 5 | `TechSupport` | 0.069355 | - | no | 3 | source |
| 6 | `MonthlyCharges` | 0.045656 | - | no | 1 | billing |
| 7 | `PaymentMethod` | 0.040079 | - | no | 4 | source |
| 8 | `MultipleLines` | 0.012959 | - | no | 3 | source |
| 9 | `PaperlessBilling` | 0.010760 | - | no | 2 | source |
| 10 | `OnlineBackup` | 0.009011 | - | no | 3 | source |
| 11 | `StreamingTV` | 0.006304 | - | no | 3 | source |
| 12 | `StreamingMovies` | 0.003620 | - | no | 3 | source |
| 13 | `SeniorCitizen` | 0.003380 | - | no | 1 | source |
| 14 | `Dependents` | 0.002377 | - | no | 2 | source |
| 15 | `addon_count` | 0.002036 | - | no | 1 | engineered |

The native list is in-sample and impurity-biased, so a column that appears there and not in the permutation list is a column the trees split on often without the held-out ranking depending on it; the reverse is a column whose information the ranking uses even though the trees did not spend much impurity reduction on it. The permutation column is the one this report reads.

## 4. How one-hot columns are aggregated back to source columns

The model matrix is one-hot encoded, so a source column such as `Contract` owns several encoded columns (`nominal__Contract_Month-to-month`, `nominal__Contract_One year`, `nominal__Contract_Two year`). The readable tables above aggregate them:

1. the `ColumnTransformer` group prefix (`continuous__` / `binary__` / `nominal__`, added by `verbose_feature_names_out=True`) is stripped;
2. the remainder is matched to the **longest** documented input column that equals it or is followed by `_`, so `nominal__PaymentMethod_Credit card (automatic)` maps to `PaymentMethod`; an unmatched name raises instead of inventing a column;
3. the **aggregated importance is the sum** of the per-encoded-column importances (the ranking magnitude), and the **direction of a signed column is the sign of the sum of its signed coefficients**, with `mixed sign` flagging a column whose levels disagree;
4. `admitted as` records why the column is in the matrix: `engineered` for a T2.3 admitted feature (`src/features.py` `ADMITTED_FEATURES`), `billing` for a T2.4 selected billing column (`SELECTED_BILLING_COLUMNS`), `source` otherwise.

`mixed sign` needs one clarification per method. A **coefficient** is signed, so mixed sign means the levels of that column point in opposite directions and the signed sum is only a net direction. A **permutation drop** is non-negative by intent but not by arithmetic: a repeat can shuffle a column into a marginally better validation ranking by chance, so a negative mean means *the shuffle did not hurt this sample*, and mixed sign flags a column where some encoded levels' mean drop is negative. Such a value is noise around zero, not evidence of a protective column.

The **raw per-encoded-column values are committed** as `reports/feature_importance.csv` (one row per model, method and encoded column, six decimals, byte-identical on re-run), so every aggregated number above can be audited and re-summed.

## 5. Correlated columns split the credit (required caveat)

Permutation importance splits credit arbitrarily between correlated or redundant columns: when two columns carry the same information, shuffling one leaves the other intact, the model barely loses ranking quality, and **a genuinely useful column can look unimportant because its information is duplicated elsewhere**. The same applies to a linear model, where collinear columns share one coefficient between them.

This project deliberately keeps admitted features rather than dropping them for high pairwise correlation: `implied_avg_price` is a near-duplicate of `MonthlyCharges` (Pearson 0.995 on the training split, `reports/eda.md` section 7.6) and stays admitted, and the billing column combination was settled empirically on training-only cross-validation (`src/preprocessing.py`, T2.4), never on the test split. Under the selected configuration only `tenure` and `MonthlyCharges` of that block reach the model, but the principle is unchanged: **high pairwise correlation is a flag, not a drop rule**, so the numbers here describe this fitted model on this sample rather than a ranking of business levers. A low importance is not evidence that a column is useless, and a high importance is not evidence that it is indispensable.

## 6. What this is not: no causal reading (required)

A large importance does **not** mean that intervening on that column would change churn. These are the internal weights of one fitted model on one cross-sectional snapshot: they say which columns the model's ranking rests on, not what happens to a customer if a column changes. The dataset has no treatment, no counterfactual, no time ordering and no churn date, and 0 of 8 feature-availability hypotheses are verified (`reports/eda.md` section 7), so an association may even reflect information recorded at or after the churn event. **This is retrospective association, not a causal effect and not a forecast.** No statement in this report may be read as a causal claim about a column, or as a claim that changing a column would lower a customer's churn risk.

## 7. Limitations

- **One 1,127-row validation fold, one fit per model.** The permutation values are a single noisy estimate; the reported spread is the within-column repeat variation, not a confidence interval, and small differences between neighbouring rows are not evidence.
- **Importance is not stability.** A different seed, fold or resample would move these numbers; nothing here is a significance test.
- **The explained hyperparameters carry T3.5's selection optimism.** They were selected on the same five training folds they were scored on (`reports/tuning_results.csv`), so the model being explained is itself the winner of a search.
- **Aggregation is a choice.** Summing one-hot levels into their source column is readable and auditable, but a source column's levels can have opposite effects (`mixed sign`), and the raw CSV keeps the unaggregated values for that reason.
- **No calibration, no causal identification, no temporal validity.** Importance says nothing about whether the predicted probabilities are calibrated, nothing about causal identification, and nothing about future churn.
- **The test split was never touched.** No row of it was loaded, selected or scored here; T4.4 owns its single use.

## 8. Reproducibility

```bash
.venv/bin/python -m src.importance
.venv/bin/pytest -q tests/test_importance.py
```

The report and `reports/feature_importance.csv` are byte-identical on re-run: no timestamp, fixed rounding at 6 decimals, `\n` line endings, a fixed row order (model, method, source column, encoded feature) and `random_state=42` on every randomised step. No measured importance is stored in `src/`; the values are recomputed every run and re-derived by the test suite.
