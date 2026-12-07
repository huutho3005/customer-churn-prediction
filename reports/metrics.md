# Evaluation metrics and diagnostic plots (T4.1)

This report fixes **how** a churn model is measured on the validation split, before any threshold is tuned (T4.2) or any final evaluation is run (T4.4). It is the written form of the justification encoded in `src/evaluation.py`; the metric table below is generated from `metric_definitions()`, so prose and code cannot drift apart.

> **Scope.** Validation rows only. Every model was fitted on the 4,507 training rows and scored once on the 1,127 validation rows. The **test split is not used anywhere in this report**; T4.4 owns the single final test evaluation.

> **Standing classification.** Everything here is retrospective classification on a cross-sectional snapshot. The dataset has no signup, snapshot or churn date, so no column is verified to be recorded before the churn event (0 of 8 availability hypotheses, `reports/eda.md` section 7). These are discrimination numbers on one sample, **not a forecast** of future churn.

## 1. Protocol

- Training rows used for fitting: **4,507** (churn prevalence 0.2654).
- Validation rows scored: **1,127** (churn prevalence **0.2653**).
- Models compared: **8** -- the three T3.5 tuned pipelines, the five T3.3 unweighted specifications and the dummy prior floor. Tuned and baseline rows are paired by family so the effect of tuning is readable.
- Decision threshold for the label-based metrics: **0.50**, inherited from `src.modeling.DECISION_THRESHOLD`. It is **not tuned** here (T4.2 owns that decision).
- No model, hyperparameter, feature or threshold is selected by this report; it is descriptive evidence for the later decisions.

## 2. Why accuracy is rejected

Only 26.54% of the training rows churned, so a constant 'no churn' prediction scores 0.7346 accuracy while flagging zero customers. Accuracy therefore cannot tell a useful contact list from an empty one: it is dominated by the retained majority and it prices a missed churner and a wasted contact identically. It is reported below only as a descriptive denominator.

## 3. Why PR-AUC is the headline and ROC-AUC alone flatters

Both AUCs are threshold-free and are reported for every model. They answer different questions:

- **PR-AUC** ignores true negatives by construction and has a measured floor equal to the prevalence. The dummy floor here is **0.265306**, which is the validation prevalence (0.265306); every PR-AUC must be read **relative to that floor**, never as a bare number. A real model must beat it.
- **ROC-AUC** is dominated by the large retained class: the dummy floor is exactly 0.500000 (a prior predictor has no ranking), and a fixed false-positive *rate* corresponds to a very different absolute number of wasted contacts at this prevalence. A model can therefore look strong on ROC-AUC while the high-score region a campaign actually works is weak, which is why ROC-AUC is the continuity metric (it is comparable with T3.3/T3.4) and not the decision metric.

**Consequence:** the retention decision is read from PR-AUC plus recall and precision at a worked operating point, with ROC-AUC as a secondary sanity check. No single number is treated as sufficient.

## 4. Why recall and precision carry the retention cost

The two error types are not symmetric:

- A **missed churner (FN)** is a lost customer and their future revenue. Recall measures how much of the redeemable churn the contact list reaches.
- A **wasted contact (FP)** costs one campaign touch (a call, a discount, an email). Precision measures the hit rate of the list that is actually worked.

Neither can be optimised alone: recall rises to 1.0 by flagging everyone, precision rises to 1.0 by flagging almost nobody. F1 is reported as a compact summary, but it assumes the two costs are equal, which a retention budget does not justify.

## 5. Why a capacity metric matters for a contact-list workflow

A retention team cannot call every customer, so the ranking is only useful if it is good **inside the slice that is worked**. The capacity metrics fix that slice at the top 10% of validation rows ranked by predicted probability: `k = round(0.10 * 1,127) = 113` rows. This slice size is a protocol rule fixed in advance, not an optimum.

- `lift_at_10pct` = precision inside the slice divided by the prevalence: how many times richer the worked slice is than contacting the same number of customers at random.
- `recall_at_10pct` = share of all churners captured inside the slice: the coverage of the campaign at that fixed effort.

Tied predicted probabilities are broken by row order with a stable sort, so the values are deterministic; with continuous scores ties are rare and the effect is immaterial.

A random ranking has lift about 1.0 by construction, and the dummy prior row shows the tie-break caveat in practice: it predicts one constant probability, so its 'top' slice is arbitrary and its measured lift (0.933969) is noise from the row order, not signal. The capacity metrics are only meaningful for a model that actually ranks customers.

## 6. Metric definitions

| metric | threshold-free | definition | why it fits churn | failure mode |
| --- | --- | --- | --- | --- |
| roc_auc | yes | Probability that a randomly chosen churner is scored above a randomly chosen retained customer, over every possible threshold. | A threshold-free summary of how well the model orders customers by risk, comparable with the T3.3/T3.4 results and across imbalance strategies, so it is the continuity metric of the project. | The retained majority dominates the score: a model can show a strong AUC while the high-score region a retention team actually works is poor, and a fixed false-positive rate is a very different absolute number of wasted contacts at a 26/74 prevalence. |
| pr_auc | yes | Average precision: the step-function integral of precision over recall (sum of precision_i times the recall step at i), computed from the ranking with no threshold. | It measures only the minority class the campaign acts on, and its no-skill floor is the prevalence itself, so it reads as how much better than a random contact list the model ranks; that is why it is the headline ranking metric of the project. | It is prevalence-dependent, so a value cannot be compared across populations or time windows with a different base rate; it ignores true negatives by design, and with a few hundred positives it is noisy enough that small differences are not evidence. |
| lift_at_10pct | yes | Precision inside the top 10 percent of validation rows ranked by predicted probability, divided by the prevalence; the slice size is k = round(0.10 * n_eval_rows) rows. | A retention team can only contact a capacity-limited slice, so lift states how many times richer that slice is than a random selection of the same size, which is the number a campaign plan can budget. | The 10 percent is a protocol choice, not an optimum: the metric ignores everything below the cut, is unstable for small k, and breaks tied probabilities by row order. |
| recall_at_10pct | yes | Share of all validation churners captured inside the top 10 percent of rows ranked by predicted probability (k = round(0.10 * n)). | It translates the ranking into campaign coverage at a fixed effort, which is exactly the question a capacity-constrained retention plan asks before it books the calls. | It inherits the arbitrary slice size, can look high while precision inside the same slice is modest, and is not comparable across different prevalence without the base rate. |
| accuracy | no | Share of all validation rows whose hard label (probability >= threshold) equals the observed label. | Only as a descriptive denominator: it states how much of the scored population is called correctly, which is why it is reported and explicitly rejected as the metric that ranks models for a retention campaign. | Under the 73.5/26.5 imbalance a constant 'no churn' prediction already scores the majority share while flagging nobody, so accuracy cannot separate a useful contact list from an empty one. |
| precision | no | Of the customers the model flags for contact at the threshold, the share that actually churned: TP / (TP + FP). | The retention budget is finite and every contact has a cost, so precision is the hit rate of the list the team actually works and a low value means most of the campaign is wasted effort. | It can be pushed to 1.0 by flagging almost nobody, so it must be read with recall; at a fixed cut it describes one operating point rather than the ranking quality. |
| recall | no | Of the customers who actually churned, the share the model flags: TP / (TP + FN). | A missed churner is a lost customer and lost future revenue, so recall measures how much of the redeemable churn the contact list actually reaches. | It can be pushed to 1.0 by flagging everyone, which destroys precision and overruns any contact capacity, and it says nothing about how well retained customers are ranked. |
| f1 | no | Harmonic mean of precision and recall at the threshold; high only when both are high. | A single compact summary of the two retention costs when no campaign capacity is known, useful for a quick comparison of operating points. | It treats a missed churner and a wasted contact as equally costly, ignores true negatives and the campaign size, and can rank a model with a worse contact list above a better-ranking one. |

## 7. Measured validation metrics

One fit per model on the 4,507 training rows, scored on the 1,127 validation rows. All values rounded to 6 decimals; the label-based columns use the inherited 0.50 threshold.

| model | role | params | `roc_auc` | `pr_auc` | `lift_at_10pct` | `recall_at_10pct` | `accuracy` | `precision` | `recall` | `f1` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | baseline | `C=1.0\|class_weight=None` | 0.851865 | 0.674039 | 2.835262 | 0.284281 | 0.824312 | 0.718615 | 0.555184 | 0.626415 |
| tuned_logistic_regression | tuned | `C=0.01\|class_weight=balanced` | 0.852023 | 0.674360 | 2.901974 | 0.290970 | 0.763975 | 0.537757 | 0.785953 | 0.638587 |
| random_forest | baseline | `n_estimators=300\|max_depth=None\|min_samples_leaf=1` | 0.820006 | 0.606515 | 2.768550 | 0.277592 | 0.788820 | 0.628692 | 0.498328 | 0.555970 |
| tuned_random_forest | tuned | `n_estimators=300\|max_depth=8\|min_samples_leaf=1` | 0.848295 | 0.660608 | 2.768550 | 0.277592 | 0.811890 | 0.700461 | 0.508361 | 0.589147 |
| gradient_boosting | baseline | `n_estimators=100\|learning_rate=0.1\|max_depth=3` | 0.849975 | 0.665445 | 2.735194 | 0.274247 | 0.803017 | 0.680751 | 0.484950 | 0.566406 |
| tuned_gradient_boosting | tuned | `n_estimators=100\|learning_rate=0.1\|max_depth=2` | 0.851043 | 0.669820 | 2.868618 | 0.287625 | 0.810115 | 0.697674 | 0.501672 | 0.583658 |
| extra_trees | baseline | `n_estimators=300` | 0.789629 | 0.550310 | 2.568414 | 0.257525 | 0.767524 | 0.574297 | 0.478261 | 0.521898 |
| dummy_prior | floor | `prior` | 0.500000 | 0.265306 | 0.933969 | 0.093645 | 0.734694 | 0.000000 | 0.000000 | 0.000000 |

The dummy floor is the reference for both threshold-free AUCs: its PR-AUC is the prevalence (0.265306) and its ROC-AUC is 0.500000.

## 8. Reading a confusion matrix at the inherited threshold

Illustration: `tuned_logistic_regression` (chosen by name, not by score, so this cannot be read as selecting a winner).

| cell | count | share of rows | meaning |
| --- | --- | --- | --- |
| TN | 626 | 0.5555 | retained and not contacted |
| FP | 202 | 0.1792 | contacted but would not have churned: one wasted touch each |
| FN | 64 | 0.0568 | a missed churner: the customer is lost without an attempt |
| TP | 235 | 0.2085 | a churner on the contact list |

The four cells sum to 1,127. At this operating point precision is 0.537757 and recall is 0.785953: 202 wasted contacts for 235 reached churners, while 64 churners are missed. Moving that balance is exactly what T4.2's threshold choice trades off; it is not a property of the metric.

One reading caveat belongs here: the illustrative model is the T3.5 logistic regression with balanced class weights, whose objective pushes predicted probabilities up. Its 0.5 cut therefore flags far more customers than the unweighted specification does (T3.4 recorded the same operating-point shift). The cells describe that probability scale, not a better ranking, which is why the threshold-free columns above are the ones used to compare models.

## 9. Threshold caveat

The 0.5 cut is inherited, not chosen. It is applied unchanged to every model so the label-based columns are comparable, but it is not a business optimum and no campaign capacity was used to pick it. Precision, recall, F1 and the confusion counts are therefore a **description of one operating point**, not a verdict on the ranking. **T4.2** owns the threshold decision on validation probabilities against a documented objective, and T4.4 owns the final test evaluation.

## 10. Figures

- `reports/figures/roc_curve_validation.png` -- ROC curves for every compared model with the no-skill diagonal (AUC 0.5). Read it as ranking quality over all thresholds, not as the campaign's operating point.
- `reports/figures/precision_recall_curve_validation.png` -- precision-recall curves with the prevalence floor (average precision of a random contact list). The distance above that floor is the usable signal.
- `reports/figures/confusion_matrix_validation.png` -- confusion matrices at the inherited 0.5 threshold, with counts, row shares and precision/recall per model.

Each figure overlays every compared model, carries the banner "validation (1,127 rows) - retrospective, not a forecast" and is rendered with `dpi=150`, `bbox_inches="tight"`, a fixed colour per model and no seaborn randomness. The plotted arrays are reproducible bit-for-bit; the PNG bytes are not claimed to be byte-identical (the encoder may embed version metadata).

## 11. Limitations

- **One 1,127-row fold.** The validation set is a single sample (1,127 rows, 299 churners). No confidence interval is computed here, so a small difference between two models is not evidence.
- **Selection optimism carried from T3.5.** The tuned hyperparameters were selected on the same five training folds they were scored on, so the tuned rows inherit that optimism. Nested CV was not run; these are descriptive numbers, not an unbiased estimate of the selection procedure.
- **0 of 8 availability hypotheses verified.** Feature availability is argued, never proven, so an association may reflect information recorded at or after churn. No result here is causal.
- **Cross-sectional snapshot.** No signup, snapshot or churn date exists, so nothing is temporal or prospective: these numbers are not a forecast.
- **No calibration analysis.** Probabilities are treated as a ranking only; the 0.5 cut assumes they are usable as probabilities, which is unverified.
- **The test split was never touched.** No row of it was loaded, selected or scored by this task; T4.4 owns its single use.

## 12. Reproducibility

```bash
.venv/bin/python -m src.evaluation
.venv/bin/pytest -q tests/test_evaluation.py
```

The report is byte-identical on re-run (no timestamp, fixed rounding at 6 decimals, deterministic model and metric order). Figures are written to `reports/figures/` and their data arrays are reproducible; PNG bytes may differ.
