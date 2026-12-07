# Decision threshold on validation data (T4.2)

This report selects one decision threshold per model from predicted probabilities on the **validation split**, against an objective fixed in `src/threshold.py` before the curve was computed. It is the decision T4.1 left open when it recorded the inherited 0.5 cut as *a description of one operating point, not a tuned value*.

> **Scope.** Validation rows only: **1,127** rows (299 churners, prevalence 0.265306). Every model was fitted once on the **4,507** training rows and only scored on validation. **No test row was loaded, selected or scored by this task**; T4.4 owns the single, final test evaluation.

> **Standing classification.** Retrospective classification on a cross-sectional snapshot: the dataset has no signup, snapshot or churn date, so no column is verified to be recorded before the churn event (0 of 8 availability hypotheses, `reports/eda.md` section 7). A threshold chosen on this sample is a within-sample operating point, **not a forecast** of future churn.

## 1. The documented objective: F-beta with beta = 2

The threshold is the candidate that maximises **F-beta with beta = 2** (`fbeta`, i.e. `sklearn.metrics.fbeta_score(beta=2)`) on the churn class:

```
F_beta = (1 + beta^2) * TP / ((1 + beta^2) * TP + beta^2 * FN + FP)
```

With `beta = 2` (`SELECTION_BETA = 2.0`) a **false negative is weighted four times as heavily as a false positive** in the squared cost term, so recall is weighted twice as heavily as precision. The reasoning is the cost asymmetry `reports/metrics.md` section 4 already records:

- a **missed churner (FN)** is a lost customer plus their future revenue;
- a **wasted contact (FP)** costs one campaign touch.

A missed customer is worth more than a wasted touch, so the two errors are not symmetric and F1's implicit 1:1 pricing is the wrong default for a retention budget. `beta = 2` is the smallest conventional value that expresses *recall matters roughly twice as much*. It was **fixed before the validation curve was computed**, no other beta was tried and beta is not tuned on any data: it is a **rule parameter of the campaign**, not a measured statistic. Precision, recall, F1, F2, the four confusion counts and the flagged count are reported for every candidate, but the objective maximises F2 alone -- accuracy is rejected as a decision metric for the reasons `reports/metrics.md` section 2 records.

This is the reason the threshold is chosen on **validation** scores and not on training-fit scores or on the test split: the threshold is a *decision rule* consuming out-of-sample scores and a cost ratio. Training scores would pick the cut that best memorises the fitted rows; the test split would turn the final evaluation into a self-fulfilling number.

## 2. Search method and tie-breaking

The candidate set is every **distinct observed predicted probability** unioned with every point of a **0.001 lattice** on [0, 1] (0.000, 0.001, ..., 1.000), deduplicated and sorted: **2,128 candidates** for the designated candidate. The search is therefore exhaustive over a documented finite set -- no optimiser, no start point, no step size that could stop early, and no cut that a different initialisation would have missed. A 0.001 lattice is deterministic and finer than the data can justify.

**Tie-breaking.** On an exact F2 tie the **larger** threshold wins. Two cuts that produce the identical confusion matrix have the identical objective value, so the choice is not about the metric: the larger cut contacts fewer customers for the same measured benefit, which is cheaper for the campaign and less intrusive for the customer. The rule is applied mechanically (the maximum threshold among the tied candidates).

Decision rule at a threshold: a customer is contacted when `probability >= threshold`. Counts and shares below are over the 1,127 validation rows.

## 3. The designated candidate (and why it is not called the final model)

Every compared model gets its own selected threshold (section 7), but exactly one is the **`designated_candidate`** that T4.4 must evaluate. The rule is pre-specified, uses validation data only and re-tunes nothing:

1. the candidate pool is the **three T3.5 tuned pipelines** -- the configurations T3.5 already committed; the five T3.3 specifications and the dummy floor are reported for context, not as candidates;
2. the pool is ranked by **validation PR-AUC**, which is threshold-free, so the ranking does not depend on the threshold being chosen here;
3. the "within noise" band is **one fold standard deviation** of the best family's selected PR-AUC, read from the committed `reports/tuning_results.csv` (a training-CV spread, deliberately generous when applied to a validation difference);
4. among the pool models inside that band, the **structurally simplest** family wins -- logistic regression (one linear function of the 45 preprocessed columns) < gradient boosting (100 shallow depth-2 trees) < random forest (300 depth-8 bagged trees).

| pool model | validation PR-AUC | fold std (T3.5 selected row) | within band | parsimony rank |
| --- | --- | --- | --- | --- |
| tuned_logistic_regression | 0.674360 | 0.011370 | yes | 0 |
| tuned_gradient_boosting | 0.669820 |  | yes | 1 |
| tuned_random_forest | 0.660608 |  | no | 2 |

Best validation PR-AUC: `tuned_logistic_regression` **0.674360**; band = 1 x 0.011370 = 0.011370, so the floor is **0.662990**. Inside the band: `tuned_logistic_regression`, `tuned_gradient_boosting`. Designated candidate: **`tuned_logistic_regression`**.

It is called the *designated candidate*, not the *final model*: T4.4 owns the final evaluation and the final claim. Choosing it here would otherwise smuggle a model decision past the threshold task.

## 4. Threshold curve for `tuned_logistic_regression`

The full candidate curve -- 2,128 rows, one per candidate threshold, with precision, recall, F1, F2, the four confusion counts and the flagged count -- is committed as **`reports/threshold_curve.csv`** (6 decimals, byte-identical on re-run), so the evidence behind the chosen point is versioned and inspectable instead of being summarised away. A coarse slice is reproduced here; the chosen row is **bold** where the slice reaches it.

| threshold | flagged | flagged share | TP | FP | FN | precision | recall | F1 | F2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.050 | 1,071 | 0.9503 | 298 | 773 | 1 | 0.278245 | 0.996656 | 0.435036 | 0.657256 |
| 0.100 | 944 | 0.8376 | 297 | 647 | 2 | 0.314619 | 0.993311 | 0.477876 | 0.693925 |
| 0.150 | 845 | 0.7498 | 296 | 549 | 3 | 0.350296 | 0.989967 | 0.517483 | 0.725135 |
| 0.200 | 775 | 0.6877 | 289 | 486 | 10 | 0.372903 | 0.966555 | 0.538175 | 0.733130 |
| 0.250 | 712 | 0.6318 | 280 | 432 | 19 | 0.393258 | 0.936455 | 0.553907 | 0.733753 |
| 0.300 | 664 | 0.5892 | 274 | 390 | 25 | 0.412651 | 0.916388 | 0.569055 | 0.736559 |
| 0.350 | 609 | 0.5404 | 266 | 343 | 33 | 0.436782 | 0.889632 | 0.585903 | 0.736842 |
| 0.400 | 548 | 0.4862 | 257 | 291 | 42 | 0.468978 | 0.859532 | 0.606848 | 0.736812 |
| 0.450 | 485 | 0.4303 | 244 | 241 | 55 | 0.503093 | 0.816054 | 0.622449 | 0.725758 |
| 0.500 | 437 | 0.3878 | 235 | 202 | 64 | 0.537757 | 0.785953 | 0.638587 | 0.719535 |
| 0.550 | 396 | 0.3514 | 223 | 173 | 76 | 0.563131 | 0.745819 | 0.641727 | 0.700377 |
| 0.600 | 350 | 0.3106 | 209 | 141 | 90 | 0.597143 | 0.698997 | 0.644068 | 0.675938 |
| 0.650 | 301 | 0.2671 | 194 | 107 | 105 | 0.644518 | 0.648829 | 0.646667 | 0.647963 |
| 0.700 | 239 | 0.2121 | 168 | 71 | 131 | 0.702929 | 0.561873 | 0.624535 | 0.585366 |
| 0.750 | 183 | 0.1624 | 137 | 46 | 162 | 0.748634 | 0.458194 | 0.568465 | 0.496737 |
| 0.800 | 125 | 0.1109 | 96 | 29 | 203 | 0.768000 | 0.321070 | 0.452830 | 0.363361 |
| 0.850 | 60 | 0.0532 | 49 | 11 | 250 | 0.816667 | 0.163880 | 0.272981 | 0.195064 |
| 0.900 | 11 | 0.0098 | 10 | 1 | 289 | 0.909091 | 0.033445 | 0.064516 | 0.041425 |
| 0.950 | 0 | 0.0000 | 0 | 0 | 299 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

A finer window around the chosen threshold (every 0.001 lattice point, plus the chosen value itself):

| threshold | flagged | flagged share | TP | FP | FN | precision | recall | F1 | F2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.365000 | 595 | 0.5280 | 266 | 329 | 33 | 0.447059 | 0.889632 | 0.595078 | 0.742602 |
| 0.366000 | 595 | 0.5280 | 266 | 329 | 33 | 0.447059 | 0.889632 | 0.595078 | 0.742602 |
| 0.367000 | 592 | 0.5253 | 266 | 326 | 33 | 0.449324 | 0.889632 | 0.597082 | 0.743848 |
| 0.368000 | 592 | 0.5253 | 266 | 326 | 33 | 0.449324 | 0.889632 | 0.597082 | 0.743848 |
| **0.368587** | 591 | 0.5244 | 266 | 325 | 33 | 0.450085 | 0.889632 | 0.597753 | 0.744264 |
| 0.369000 | 590 | 0.5235 | 265 | 325 | 34 | 0.449153 | 0.886288 | 0.596175 | 0.741881 |
| 0.370000 | 589 | 0.5226 | 265 | 324 | 34 | 0.449915 | 0.886288 | 0.596847 | 0.742297 |
| 0.371000 | 586 | 0.5200 | 264 | 322 | 35 | 0.450512 | 0.882943 | 0.596610 | 0.740741 |
| 0.372000 | 586 | 0.5200 | 264 | 322 | 35 | 0.450512 | 0.882943 | 0.596610 | 0.740741 |
| 0.373000 | 585 | 0.5191 | 264 | 321 | 35 | 0.451282 | 0.882943 | 0.597285 | 0.741157 |

Read the curve as a trade-off, not as a score: as the threshold falls, the flagged list grows, recall rises and precision falls. F2 peaks where the recall gained by one more contact stops paying for the precision it costs. On this curve 1 candidate reach the maximal F2; when several do, the larger-threshold rule keeps the cheapest of them.

## 5. The chosen threshold and its resulting metrics

For **`tuned_logistic_regression`** the selected threshold is **0.368587** (objective `fbeta`, beta = 2.0, F2 = 0.744264).

| metric | value | reading |
| --- | --- | --- |
| threshold | 0.368587 | contact when probability >= threshold |
| objective | fbeta | maximised at beta = 2.0 |
| F2 | 0.744264 | recall-weighted F-measure |
| F1 | 0.597753 | equal-cost summary (not maximised) |
| precision | 0.450085 | hit rate of the contact list |
| recall | 0.889632 | share of churners reached |
| TP | 266 | churners on the contact list |
| FP | 325 | wasted touches |
| FN | 33 | missed churners |
| TN | 503 | retained, not contacted |
| flagged | 591 | rows the rule contacts |
| flagged share | 0.5244 | of the 1,127 validation rows |

The four confusion cells sum to 1,127.

**Capacity view.** A retention team works a finite list. The fixed capacity slice used by T4.1 is the top 10% of validation rows = `round(0.10 x 1,127)` = **113** contacts. The F2-optimal operating point flags **591** rows (0.5244 of the sample), i.e. 5.23x that slice. The objective prices a wasted touch so cheaply that it is willing to overrun a 10% budget; if campaign capacity is a hard constraint rather than a cost, the operating point to use is the top-k ranking reported in `reports/metrics.md` section 5, and the threshold view here is the cost-based alternative.

## 6. What moving from 0.5 to 0.368587 buys and sells

Same model, same scores, two cuts. The inherited default (0.50) is what T4.1 reported; the selected threshold is what the documented objective prefers.

| operating point | threshold | flagged | TP | FP | FN | TN | precision | recall | F1 | F2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| inherited default | 0.50 | 437 | 235 | 202 | 64 | 626 | 0.537757 | 0.785953 | 0.638587 | 0.719535 |
| **selected (F2)** | **0.368587** | **591** | **266** | **325** | **33** | **503** | **0.450085** | **0.889632** | **0.597753** | **0.744264** |

In absolute counts the move

- **buys** 31 more churners reached and 31 fewer missed churners (FN 64 -> 33);
- **sells** 123 additional wasted contacts (FP 202 -> 325), i.e. +154 contacts in total (437 -> 591);
- precision moves 0.537757 -> 0.450085, recall 0.785953 -> 0.889632, F1 0.638587 -> 0.597753, F2 0.719535 -> 0.744264.

That is the whole trade: the objective is not a better model, it is a different price for the two errors. The threshold is a property of the campaign's cost ratio, not of the model.

## 7. Every model at its own selected threshold

Each model has its own probability scale (class weighting and different learners move it), so each gets its own F2-optimal cut. The thresholds are therefore **not comparable across models**; the PR-AUC column is the threshold-free quantity that is. Hyperparameters are in `reports/metrics.md` section 7.

| model | role | threshold | flagged | flagged share | precision | recall | F1 | F2 | PR-AUC | designated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `logistic_regression` | baseline | 0.146563 | 623 | 0.5528 | 0.434992 | 0.906355 | 0.587852 | 0.744915 | 0.674039 | no |
| `tuned_logistic_regression` | tuned | 0.368587 | 591 | 0.5244 | 0.450085 | 0.889632 | 0.597753 | 0.744264 | 0.674360 | **yes** |
| `random_forest` | baseline | 0.103333 | 704 | 0.6247 | 0.393466 | 0.926421 | 0.552343 | 0.728947 | 0.606515 | no |
| `tuned_random_forest` | tuned | 0.144345 | 669 | 0.5936 | 0.418535 | 0.936455 | 0.578512 | 0.750670 | 0.660608 | no |
| `gradient_boosting` | baseline | 0.142048 | 617 | 0.5475 | 0.442464 | 0.913043 | 0.596070 | 0.752896 | 0.665445 | no |
| `tuned_gradient_boosting` | tuned | 0.135841 | 626 | 0.5555 | 0.437700 | 0.916388 | 0.592432 | 0.751921 | 0.669820 | no |
| `extra_trees` | baseline | 0.090000 | 677 | 0.6007 | 0.394387 | 0.892977 | 0.547131 | 0.712760 | 0.550310 | no |
| `dummy_prior` | floor | 0.265365 | 1,127 | 1.0000 | 0.265306 | 1.000000 | 0.419355 | 0.643564 | 0.265306 | no |

The dummy floor has no ranking, so its "optimal" threshold is meaningless and is reported only to keep the table complete; its PR-AUC is the prevalence itself. The designated row is the one T4.4 evaluates.

## 8. Limitations and what happens next

- **One 1,127-row validation fold.** The selected threshold is a single noisy estimate with no confidence interval; a difference of a few contacts between neighbouring candidates is not evidence.
- **The validation split is now spent.** T4.1 used it to report metrics and this task now *chooses* on it, so the operating point inherits the optimism of a selection made on the rows it is scored on. Any further change judged on these rows (another model, another feature, another beta, a different tie-break) re-uses the same evidence and compounds that optimism.
- **T4.4 must evaluate the designated candidate plus this threshold once on the test split, with no further tuning** on validation or test. No test row has been touched here, so that evaluation remains a single, honest use of the held-out data.
- **F2 encodes an assumed cost ratio**, not a measured one. The campaign's true cost of a missed customer versus a wasted touch is not in this dataset, so `beta = 2` is a documented assumption: a different budget implies a different threshold.
- **No calibration analysis.** The cut is taken on each model's own probability scale; whether those numbers are calibrated probabilities is unverified, which is another reason the thresholds are not comparable across models.
- **0 of 8 availability hypotheses verified** and a cross-sectional snapshot: this is retrospective classification, not a forecast, and no temporal or prospective validity is claimed.

## 9. Reproducibility

```bash
.venv/bin/python -m src.threshold
.venv/bin/pytest -q tests/test_threshold.py
```

The report and `reports/threshold_curve.csv` are byte-identical on re-run: no timestamp, fixed rounding at 6 decimals, integer counts, deterministic model and candidate order. No measured score and no measured threshold is stored as a constant in `src/` -- the value is recomputed every run and pinned by the test suite instead.
