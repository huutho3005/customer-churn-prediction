# Exploratory Data Analysis — Training Split Findings (T1.4)

**Scope.** All numbers below come from the **training split only**: 4,507 rows, 3,311
retained (`Churn = No`, 73.46%) and 1,196 churned (`Churn = Yes`, 26.54%). Validation
and test rows were never loaded. The split was created once in T1.1 and reused;
figures and tables are in `notebooks/01_eda.ipynb`.

**What this document is.** A summary of *associations* observed in one cross-sectional
snapshot. It is not a causal analysis, and no feature was removed, transformed
permanently, or modelled at this stage.

**What this document is not.** A forecast. The snapshot has no dates, so nothing here
establishes that these features were known *before* a customer churned, and no rate below is
a probability of churning in a future window. §7 states the assumption explicitly; the
project is a **retrospective classification** exercise unless prospective validity can be
established.

---

## 1. Correlation analysis (reviewed and completed)

### 1.1 Numerical features — Pearson (linear) and Spearman (monotone)

| | tenure | MonthlyCharges | TotalCharges | churn (1 = Yes) |
| --- | --- | --- | --- | --- |
| tenure | 1.00 | 0.26 | **0.83** | **−0.35** |
| MonthlyCharges | 0.26 | 1.00 | 0.65 | **0.19** |
| TotalCharges | 0.83 | 0.65 | 1.00 | **−0.20** |
| churn (1 = Yes) | −0.35 | 0.19 | −0.20 | 1.00 |

Spearman (rank) coefficients, computed in the same notebook cell: tenure ↔ TotalCharges
**0.90**, tenure ↔ churn **−0.36**, MonthlyCharges ↔ churn 0.19, TotalCharges ↔ churn −0.23.
These are the observed values only. Similar Pearson and Spearman coefficients **do not prove**
a broadly monotone relationship: both are single summary numbers, and neither can establish
monotonicity across the entire distribution (a relationship can be monotone in some regions
and reverse in others while producing similar aggregate coefficients). No formal outlier test
was run on these columns, so this report makes no claim about individual extreme records.

Figure: `reports/figures/numeric_correlation.png`.

### 1.2 Categorical features — Cramér's V with churn (bias-corrected)

| Feature | V | Reading | Feature | V | Reading |
| --- | --- | --- | --- | --- | --- |
| Contract | **0.412** | strong | StreamingMovies | 0.227 | moderate |
| OnlineSecurity | 0.349 | moderate | StreamingTV | 0.226 | moderate |
| TechSupport | 0.343 | moderate | PaperlessBilling | 0.188 | weak |
| InternetService | 0.325 | moderate | Dependents | 0.177 | weak |
| PaymentMethod | 0.299 | moderate | Partner | 0.154 | weak |
| OnlineBackup | 0.293 | moderate | SeniorCitizen | 0.142 | weak |
| DeviceProtection | 0.279 | moderate | MultipleLines | 0.039 | negligible |
| | | | PhoneService, gender | **0.000** | negligible |

### 1.3 Redundancy between features (not about churn)

| Pair | Cramér's V | Why it matters |
| --- | --- | --- |
| PhoneService ↔ MultipleLines | **1.000** | perfectly determined; one is enough |
| StreamingTV ↔ StreamingMovies | 0.772 | near-duplicate bundles |
| InternetService ↔ OnlineSecurity / TechSupport | 0.725 | shared "no internet" sentinel |
| OnlineSecurity ↔ TechSupport | 0.732 | same add-on block |
| DeviceProtection ↔ StreamingMovies | 0.740 | same add-on block |

The block of six add-on columns shares the sentinel `No internet service`, which is
why their pairwise V sits around 0.72–0.77. This is a **feature-engineering** problem
(see §9), not evidence that any add-on causes churn.

---

## 2. Five evidence-based insights

### Insight 1 — Churn is concentrated among customers with short tenure

**Evidence.** Median tenure: **10 months** among churners vs **37 months** among
retained customers (Cohen's d = −0.84, large). Churn rate by tenure quintile:

| Tenure | n | Churn rate |
| --- | --- | --- |
| 0–6 months | 962 | **51.8%** |
| 7–19 months | 862 | 34.2% |
| 20–39 months | 888 | 21.7% |
| 40–61 months | 929 | 16.8% |
| 62–72 months | 866 | **6.2%** |

Figures: `numeric_features_by_churn.png`, `numeric_binned_churn_rates.png`.

**How to read this — it is not a survival curve.** The figure is a **cross-sectional**
comparison: among customers whose current `tenure` is 0–6 months, **51.8% have
`Churn = Yes`** in this snapshot. That is an observed rate for a group, and it is **not** the
probability that a new customer leaves within their first six months. The dataset has no
signup date, no churn date and no observation window, so it cannot measure time-to-churn, and
it cannot show that risk falls *as* tenure grows. A customer with `tenure = 3` who churned and
a customer with `tenure = 3` who stayed are both counted in the same bin; the data does not
say when either decision happened. Measuring the within-six-months probability would need a
longitudinal cohort table, which this project does not have.

**Business implication (associational).** Short-tenure customers carry the highest observed
churn rate in this data, so a retention programme weighted toward them would target the group
with the largest measured exposure rather than the largest customer count. The 962 customers
with tenure ≤ 6 months are the largest such group in the training split. Whether intervening
earlier changes the outcome is untested here.

**Retention hypotheses to test.** A structured first-90-days programme (welcome call,
setup check-in, usage milestone nudges); a short "early renewal" incentive before month
6; measuring time-to-first-support-ticket as an onboarding quality signal. Each is a
*hypothesis about a mechanism*, not a result of this analysis — testing any of them requires
an experiment with a defined entry cohort and a follow-up window.

### Insight 2 — Contract type separates churn more than any other feature

**Evidence.** Month-to-month **42.7%** (n = 2,500) vs one year **11.0%** (n = 918) vs
two year **2.6%** (n = 1,089) — a **40.1 pp** gap, the largest of any feature, and the
highest Cramér's V with churn (0.412). Figure: `categorical_churn_account.png`.

**Business implication.** Contract length is the strongest single split in the data.
Customers on two-year contracts churn at roughly one-sixteenth the rate of
month-to-month customers, and the two-year group is large enough (n = 1,089) that this
is not a small-sample artefact.

**Retention hypotheses to test.** Price a month-to-month premium explicitly and offer a
migration path to annual terms; test a mid-contract "upgrade to annual" offer at month
3–6 (the band where Insight 1 shows the highest observed churn rate, not a measured risk
peak); check whether contract length is a *cause* of
retention or a *symptom* of customers who were already committed (see §5).

### Insight 3 — Churn is revenue-concentrated: higher bills and fiber plans churn more

**Evidence.** Median MonthlyCharges **79.75** among churners vs **64.20** among
retained (d = +0.45). Churn by internet type: fiber optic **42.2%** (n = 1,966), DSL
**18.7%** (n = 1,571), no internet **7.5%** (n = 970). Churners are 26.5% of customers
but account for **30.5%** of total monthly charges in the training split. Churn does **not**
rise monotonically across price quintiles (9.5% → 24.8% → 28.7% → **36.8%** → 33.0%), so the
relationship flattens at the top end rather than being linear.

Figures: `numeric_features_by_churn.png`, `numeric_binned_churn_rates.png`,
`categorical_churn_account.png`.

**Business implication.** Losing a churner costs more revenue than the headcount share
suggests, and the exposure sits in the high-bill fiber segment — exactly the customers
whose subscription is most valuable. Retention budget should be weighted by revenue,
not by customer count.

**Retention hypotheses to test.** A value review for fiber customers above ~$80/month
(speed/feature audit vs price); proactive good-will credit or plan right-sizing before
renewal; separating "price too high" from "service quality" complaints, which this
dataset cannot distinguish.

### Insight 4 — Customers without support/security add-ons churn far more often

**Evidence.** OnlineSecurity: no **41.9%** (n = 2,241) vs yes **14.3%** (n = 1,296).
TechSupport: no **41.7%** (n = 2,227) vs yes **14.9%** (n = 1,310). OnlineBackup 40.2%
vs 21.3%; DeviceProtection 39.0% vs 22.4%. V = 0.35 / 0.34 / 0.29 / 0.28.
Figure: `categorical_churn_services.png`.

**Business implication.** Add-on adoption and retention move together, and the "no
add-on" groups are large (2,000+ customers each), so this is a practical targeting
audience rather than a niche.

**Retention hypotheses to test.** Free or discounted 3-month trials of security/support
for new customers; bundling support into fiber onboarding; using add-on adoption as an
engagement proxy in the risk score. **Caveat:** these columns are heavily entangled with
contract type and internet type (§5), so a trial is needed before claiming the add-on
itself retains customers.

### Insight 5 — Manual payment and paperless billing track higher churn

**Evidence.** PaymentMethod: electronic check **45.1%** (n = 1,510) vs mailed check
19.6% (n = 1,043), bank transfer 16.6% (n = 993), credit card **15.2%** (n = 961) — a
29.9 pp gap. PaperlessBilling: yes **33.4%** (n = 2,686) vs no **16.4%** (n = 1,821).
Figure: `categorical_churn_account.png`.

**Business implication.** Electronic-check customers churn at nearly three times the
rate of automatic-payment customers. Manual payment is either a friction point or a
marker of low engagement — both are actionable, but for different reasons.

**Retention hypotheses to test.** An autopay incentive (small recurring discount);
detecting and fixing failed/retried payments; A/B testing whether moving a customer to
autopay reduces churn *or* whether low-intent customers simply self-select into manual
payment. The dataset does not record payment failures, so involuntary churn cannot be
separated here.

### What does **not** look predictive

`gender` (26.9% vs 26.2%, 0.8 pp, V = 0.000), `PhoneService` (26.7% vs 25.0%, 1.7 pp,
V = 0.000) and `MultipleLines` (28.8% vs 24.8%, 4.0 pp, V = 0.039) show essentially no
separation. They are retained for now (no feature removal in Phase 1) but should not be
expected to carry signal in Phase 3.

---

## 3. Highest-risk segments in the training split

| Segment | n | Churn rate |
| --- | --- | --- |
| Month-to-month **and** fiber optic | 1,361 | **55.1%** |
| Month-to-month **and** electronic check | 1,192 | **53.4%** |
| tenure ≤ 6 months **and** month-to-month | 920 | 54.0% |
| Fiber optic **and** no OnlineSecurity | 1,440 | 49.7% |
| Month-to-month (overall) | 2,500 | 42.7% |
| Two year **and** tenure > 60 months | 636 | **2.8%** |

These are descriptive overlaps, not independent effects: the three high-risk segments
share contract type and tenure, which is exactly the confounding structure described in
§5. They are group churn rates in the snapshot, not time-to-event rates (§7).

---

## 4. Statistical reading of the evidence

| Quantity | Value | Meaning |
| --- | --- | --- |
| Overall training churn rate | 26.54% | baseline for every comparison |
| Majority-class baseline accuracy | 73.46% | a "predict No always" model |
| Smallest analysed category | n = 464 (`PhoneService = No`) | no insight rests on a tiny cell |
| 95% CI width for a rate near 50% at n ≈ 1,300 | ≈ ±2.7 pp | segment gaps under ~3 pp are noise |

Churn-rate differences of a few percentage points in segments of ~1,000 customers are
within sampling noise; the gaps used above (13–40 pp) are far larger than that. No
multiple-comparison correction was applied across the 16 categorical features, so a
single small difference should not be treated as established.

---

## 5. Potential confounders

- **Tenure confounds contract, TotalCharges and add-ons.** New customers are both more
  likely to be on month-to-month contracts and more likely to churn, and they have low
  `TotalCharges` almost by definition. Any of these features can look predictive while
  simply proxying "new customer".
- **Contract confounds payment method and paperless billing.** Long-contract customers
  disproportionately use automatic payments; part of Insight 5 may be contract, not
  payment friction.
- **InternetService confounds every add-on column.** The `No internet service` sentinel
  forces six add-on features to share a 7.5% churn rate (n = 970 each), so the add-on
  "effect" in Insight 4 partly restates "has internet at all".
- **Price confounds fiber.** Fiber customers pay more per month; the 42.2% churn could
  reflect price, service quality, or the customer type that chooses fiber. This dataset
  separates none of them.
- **Self-selection.** Contract choice, payment method and add-on uptake are customer
  decisions, not random assignments. Comparing their groups is observational by
  construction.

---

## 6. `tenure` and `TotalCharges` are strongly collinear

`TotalCharges` is roughly `tenure × MonthlyCharges`: Pearson **0.83**, Spearman **0.90**
with `tenure`. Consequences:

1. **Interpretation.** `TotalCharges` looks protective (churners' median 679.95 vs
   1,672.88), but most of that is "churners are new". The direct correlation with churn
   is only −0.20, weaker than tenure's −0.35.
2. **Linear models.** With both columns, coefficients become unstable and individually
   uninterpretable (variance inflation); Logistic Regression in T3.1 could show a
   counter-intuitive sign for one of them. Options for Phase 2: keep `tenure` and derive
   `TotalCharges / max(tenure, 1)` (implied average price) instead of raw `TotalCharges`;
   or keep both and check VIF; or regularize.
3. **Tree models.** Less affected in prediction, but feature importance will be split
   arbitrarily between the two collinear columns, which weakens T4.3 explanations.
4. **`MonthlyCharges` is not the problem.** At 0.26 with tenure and 0.65 with
   `TotalCharges`, it still carries distinct information.

No columns were dropped: this is a documented decision for T2.2/T2.3, not a Phase 1 change.

---

## 7. Inference-time feature availability (scoring-time assumption)

### 7.1 The assumption the whole project rests on

Every model in Phase 3 assumes that each input column is **known at the moment a prediction
is made**. Concretely, when the model scores a customer, `tenure`, `MonthlyCharges`,
`TotalCharges`, `Contract`, `PaymentMethod` and the add-on flags are all assumed to be
observable *before* anyone knows whether that customer stays or leaves.

### 7.2 Why this dataset cannot verify the assumption

The Telco sample is **cross-sectional**: one row per customer, with no per-column timestamp,
no signup date, no churn date and no snapshot date. Nothing in the file records when
`MonthlyCharges`, `Contract` or an add-on flag was captured relative to the churn event. The
data therefore **cannot** establish that these features were available before churn, and it
cannot distinguish "attribute measured before the decision" from "attribute recorded at or
after the decision".

| Column | Availability risk | Why |
| --- | --- | --- |
| `tenure` | low | by construction counts time up to the snapshot |
| `MonthlyCharges`, `TotalCharges` | medium | normally known, but a post-churn billing snapshot could already reflect cancellation |
| `Contract`, `PaymentMethod` | medium | may be updated at the moment of cancellation |
| `OnlineSecurity`, `TechSupport`, other add-ons | medium–high | add-ons are often dropped *as part of* leaving, so "No" can be a consequence rather than a precursor |
| `Churn` | — | the label, never a feature |

### 7.3 Temporal-leakage risk

If a column is captured at or after the churn event, a model learns a **consequence** of
churn. Validation scores then look better than production behaviour: the same pattern is
invisible in cross-sectional metrics, because the label and the feature were recorded
together. This is the classic temporal-leakage failure, and it cannot be detected from this
file.

Related consequence of the design: the split is a random stratified split, not a time-based
one. Validation and test metrics in Phases 3–4 therefore measure **how well a model separates
churned from retained customers inside this snapshot**, not how well it forecasts future
churn.

### 7.4 Standing classification of this project

> This project is **retrospective classification** on a static snapshot. Its output is a
> ranking of already-observed churn, built from associations. No temporal (prospective)
> validity is claimed anywhere in this repository.

Prospective validity would require features frozen at a defined scoring date and churn
observed in a later window. Until such evidence exists, results must be described as
"discriminative on this sample", never as "predicts future churn". Causal and temporal claims
are both out of scope.

### 7.5 Requirements carried into Phases 2–3

The acceptance criteria of **T2.3** and **T3.1** in `PLAN.md` now require a documented
availability argument per feature: when the value is known relative to the scoring moment, and
why it cannot be a post-churn artefact. A feature without that argument is not admitted.

### 7.6 T2.3 feature availability decisions

T2.3 implemented and tested the eight hypotheses of §9 in `src/features.py`; the code-level
argument for every decision is in that module's docstring and registries. **Four hypotheses were
admitted and four rejected.** Each admitted feature is a row-wise deterministic function of the
19 cleaned feature columns, so a derived feature **cannot be more available than its worst
source column**: it adds no new availability risk, only inherited risk from columns already
admitted in §7.2.

| Admitted feature | Sources | When it is known, relative to the scoring moment | Risk inherited | Why it cannot be a post-churn artefact |
| --- | --- | --- | --- | --- |
| `implied_avg_price` = `TotalCharges / max(tenure, 1)` | `TotalCharges`, `tenure` | both values are already on the customer record when the row is scored | medium (`TotalCharges`) | reads no future state; the inherited risk is that a post-cancellation billing snapshot could already reflect the departure. For `tenure == 0` the value is `0.0` by the disclosed R2 fill, so the 7 affected training rows carry an artefact of that assumption, not an observed average price. **Measured on the training split: Pearson 0.264 with `tenure`, 0.653 with `TotalCharges`, 0.995 with `MonthlyCharges`** — it is a near-duplicate of `MonthlyCharges` and adds no independent price signal; it is an *alternative* to raw `TotalCharges`. The high correlation is a **flag, not a drop rule**: the feature stays admitted, and T2.4 decides which billing columns a model receives using training-only CV or validation evidence (never the test split) |
| `new_customer_flag` = `tenure <= 6` | `tenure` | `tenure` counts elapsed time at the snapshot and is known at scoring by construction | low | the only source is a clock, not a churn outcome; the 6-month cut-off is fixed and never tuned on validation/test |
| `autopay_flag` = automatic payment method | `PaymentMethod` | standing billing preference recorded on the account before scoring | medium | reads no event; the inherited risk is that `PaymentMethod` may be updated at the moment of cancellation |
| `addon_count` = number of `"Yes"` add-ons across the six internet add-on columns | `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | subscriptions observed on the account before scoring | medium–high | **not fully arguable**: add-ons are often dropped *as part of* leaving, so a `0` can be a consequence of churn. Admitted only because the risk is inherited from six already-admitted columns, never because it is proven available |

`"No internet service"` sentinels count as 0 in `addon_count`: the prerequisite service is
absent, so the add-on was neither adopted nor declined. `"No"` also counts as 0.

Redundancy evidence (recorded here, not enforced in code): Pearson(`implied_avg_price`,
`MonthlyCharges`) = 0.995 on the training split, 0.996 excluding the `tenure == 0` rows,
mean absolute deviation ≈ 1.8. This is a property of one snapshot, so it lives in this report
and in `tests/test_features.py`, not as a source constant or an import-time assertion. High
pairwise correlation alone does not remove a feature; the column combination is an empirical
choice for T2.4, made on training-only CV or validation evidence and never on the test set.

Rejected by the same argument and therefore absent from the output frame (recorded in
`REJECTED_FEATURES` in `src/features.py`):

| Rejected feature | Sources | Reason |
| --- | --- | --- |
| `price_drift` = `MonthlyCharges - implied_avg_price` | `MonthlyCharges`, `TotalCharges`, `tenure` | at `tenure == 0` it reduces to `MonthlyCharges`; elsewhere the division by `max(tenure, 1)` amplifies noise, so it measures the R2 fill assumption rather than billing behaviour, and is redundant with `MonthlyCharges` + `implied_avg_price` |
| `contract_risk_ordinal` | `Contract` | imposes an untested linear ordering on a nominal column that is already fully one-hot encoded; a wrong monotone assumption injects bias and removes no information need |
| `support_bundle_flag` | `OnlineSecurity`, `TechSupport` | strict subset of `addon_count`: no independent information, while duplicating the add-on block's availability risk |
| `billing_friction_flag` | `PaperlessBilling`, `PaymentMethod` | a hand-picked interaction between two already-admitted columns; choosing the "right" interaction on validation data is a model-selection leakage path. Deferred to T4.3 evidence |

**Caveat (unchanged):** availability here is *argued, never proven*. The dataset is
cross-sectional and cannot show that any column was recorded before the churn event, so the
risk column is inherited from §7.2 and no feature in this table is verified. The standing
classification of §7.4 still applies: retrospective classification on a static snapshot,
**no prospective/temporal validity claim**.

---

## 8. Limitations and data quality

1. **Observational, cross-sectional.** One snapshot with no time ordering, no treatment,
   no counterfactual. Every statement here is an association; nothing identifies a cause.
   See §7 for what this means for feature availability and forecasting.
2. **Churn is a snapshot label.** No churn date, no voluntary/involuntary distinction, no
   reason code. "Electronic check churn" may be failed payments rather than a decision to
   leave, and the data cannot tell.
3. **Omitted variables.** No price changes, service outages, competitor offers, complaint
   text, or customer satisfaction. Correlation between an observed feature and churn can
   be driven entirely by an unobserved one.
4. **`TotalCharges` type defect.** Stored as text with blank strings. **7 of 4,507 training
   rows (0.16%)** are invalid, all with `tenure == 0` and all retained. They are excluded
   from `TotalCharges` statistics only; the raw column and raw file are untouched. The
   permanent fix is T2.1.
5. **Sentinel categories.** `No internet service` / `No phone service` are structural, not
   "No". Treated as their own categories here; how to encode them is a T2.2 decision.
6. **Class imbalance.** 73.5/26.5 makes accuracy misleading (baseline 73.46%); metric
   choice is handled in T4.1.
7. **Multiple comparisons.** 16 categorical features × several categories were inspected;
   some small differences are expected by chance.
8. **External validity.** IBM's sample is illustrative, not the full customer base of any
   operator; rates should not be read as industry benchmarks.
9. **No temporal validity.** No churn date, no signup date, no snapshot date, so the data
   cannot verify that a feature was recorded before the churn event (§7). Results are
   retrospective classification, not a forecast. From T2 onward all fitting uses training
   rows only; validation and test remain untouched until T4.4.

---

## 9. Feature engineering hypotheses for Phase 2

These are **candidate** features for T2.3, not accepted ones. §7 established that
feature availability cannot be verified from this cross-sectional dataset, so each hypothesis
below is **conditional**: it may be built and tested, but its availability is *argued, never
proven*. Every engineered feature **inherits the temporal limitations of its source columns**
— a derived column cannot be more trustworthy than the raw column it is computed from.

| # | Hypothesis | Formula / rule | Rationale | Risk |
| --- | --- | --- | --- | --- |
| 1 | Implied average price | `TotalCharges / max(tenure, 1)` | separates "pays a lot now" from "has paid a lot over time"; resolves the collinearity in §6 | needs an explicit rule for `tenure == 0` and the 7 blank rows |
| 2 | Price drift | `MonthlyCharges − avg_price` | flags customers whose current bill is above their historical average (price increase / plan change) | sensitive to rounding and to the `tenure == 0` rule |
| 3 | New-customer flag | `tenure ≤ 6` | Insight 1 says the highest observed churn rate sits there; gives the model a sharp, interpretable cut | must not be tuned on validation/test |
| 4 | Add-on count | count of `Yes` across OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies | turns six correlated columns into one engagement score (§1.3) | must treat `No internet service` as not-adopted, not as missing |
| 5 | Autopay flag | `PaymentMethod` ∈ {bank transfer, credit card} → 1 | collapses a 4-level column into the actionable "manual vs automatic" contrast of Insight 5 | may proxy contract type; keep `Contract` in the model |
| 6 | Contract risk ordinal | month-to-month = 2, one year = 1, two year = 0 | encodes the ordering Insight 2 shows without one-hot explosion | ordinal assumption is untested; compare against one-hot |
| 7 | Support/security bundle | 1 if OnlineSecurity or TechSupport is `Yes` | targets the specific add-on block most associated with retention | confounded with internet type; evaluate with and without `InternetService` |
| 8 | Billing friction | `PaperlessBilling == Yes` **and** manual payment | combines the two churn-linked billing signals | risk of overfitting a small interaction |

### 9.1 Availability audit for the 8 proposed features

Risk levels are inherited from the source-column audit in §7.2; a derived feature never scores
lower than its worst source column. **No row in this table is verified** — the dataset contains
no timestamps, so availability is an assumption carried forward to T2.3, where each row must be
re-argued in code before the feature is admitted.

| # | Feature | Source columns | Scoring-time assumption | Temporal leakage risk | Status |
| --- | --- | --- | --- | --- | --- |
| 1 | Implied average price | `TotalCharges`, `tenure` | both values already present on the customer record at scoring; no post-churn billing state used | **Medium** (inherits `TotalCharges`): a billing snapshot taken after cancellation could already reflect the departure | Conditional — unverified |
| 2 | Price drift | `MonthlyCharges`, `TotalCharges`, `tenure` | current and historical billing both known before scoring | **Medium** (inherits `MonthlyCharges` + `TotalCharges`): compounds two unverified billing assumptions | Conditional — unverified |
| 3 | New-customer flag | `tenure` | `tenure` is a counter over elapsed time, known at scoring by construction | **Low** (inherits `tenure`): the lowest-risk source in §7.2, but still unverified | Conditional — unverified |
| 4 | Add-on count | `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` | add-on subscriptions observed on the account before the customer is scored | **Medium–high** (inherits the add-on block): add-ons are often removed *as part of* leaving, so a `No` may be a consequence of churn | Conditional — unverified |
| 5 | Autopay flag | `PaymentMethod` | payment method recorded on the account before scoring | **Medium** (inherits `PaymentMethod`): may be updated at the moment of cancellation | Conditional — unverified |
| 6 | Contract risk ordinal | `Contract` | contract type recorded on the account before scoring | **Medium** (inherits `Contract`): may be changed during the cancellation process | Conditional — unverified |
| 7 | Support/security bundle | `OnlineSecurity`, `TechSupport` | both add-ons observed before scoring | **Medium–high** (inherits the add-on block): same drop-at-churn mechanism as #4 | Conditional — unverified |
| 8 | Billing friction | `PaperlessBilling`, `PaymentMethod` | billing preferences recorded before scoring | **Medium** (inherits both): two independently unverified columns combined | Conditional — unverified |

Summary: **0 of 8 verified**, 1 low-risk (`#3`, `tenure` only), 5 medium (`#1`, `#2`, `#5`,
`#6`, `#8`), 2 medium–high (`#4`, `#7`). T2.3 admitted 4 of these 8 hypotheses and rejected 4,
with the per-feature reason recorded in §7.6. T2.3 must not present any of them as proven
available, and Phase 3 must not describe models using them as forecasting future churn (§7.4).

Deliberately **not** proposed: dropping `gender`, `PhoneService` or `MultipleLines`
(Phase 1 removes no features), target encoding on `Churn` (leakage risk, needs nested CV),
and any feature built from validation/test rows.

---

## 10. Association is not causation

The gaps in this report are conditional differences in an observational sample. For
example, "month-to-month customers churn at 42.7%" is compatible with at least three
stories: the contract *causes* flexibility-driven exit; customers who already intend to
leave *choose* month-to-month; or a third factor (age, price sensitivity, household
type) drives both. This dataset cannot separate them — there is no randomisation, no
time ordering and no counterfactual.

Practical rule for Phases 3–5: a model may use these features to **rank** who is at risk,
and the report may say "associated with", never "causes", "reduces" or "proves". Causal
claims would need an experiment (e.g. randomised annual-contract offer) or a causal
design, neither of which is in scope for this project. The same caution applies to *time*:
§7 shows the data cannot establish that a feature precedes churn, so no result may be
described as predictive of future behaviour.

---

## 11. Reproduction

```bash
.venv/bin/python -m src.split                 # split (already persisted)
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

- Training rows only; split loaded from `data/processed/split_indices.csv`
  (SHA-256 `e9f5e59d…61ac`), never re-created.
- Raw data unchanged (SHA-256 `88be4b93…358a`).
- Figures: `reports/figures/target_distribution.png`,
  `numeric_features_by_churn.png`, `numeric_binned_churn_rates.png`,
  `numeric_correlation.png`, `categorical_churn_demographics.png`,
  `categorical_churn_account.png`, `categorical_churn_services.png`.