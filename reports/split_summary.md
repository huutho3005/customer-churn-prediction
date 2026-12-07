# Split Summary — T1.1

Reproducible, stratified train/validation/test split created **before** any target-related analysis.

## Configuration

| Setting | Value |
| --- | --- |
| Source file | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (read-only) |
| Source SHA-256 | `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a` |
| Total rows | 7,043 |
| Stratification column | `Churn` |
| `random_state` | `42` |
| Test share | 20% of the full dataset (task default, plan specifies no other ratio) |
| Validation share | 20% of the *training portion* |
| Persisted indices | `data/processed/split_indices.csv` |
| Indices SHA-256 | `e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac` |
| Implementation | `src/split.py` (`make_split_indices`, `verify_split_indices`, `get_splits`) |

### Why the validation set is carved out of the training portion

`PLAN.md` asks for an 80/20 split and later phases also need a validation set for
model selection. Splitting the whole dataset 80/20 and then taking validation out
of the 20% test share would shrink the final holdout to 16%. Instead:

```
7,043 rows ──stratified 80/20──> train_full (5,634) + test (1,409)
train_full ──stratified 80/20──> train (4,507) + validation (1,127)
```

The test holdout therefore stays at exactly 20%, and the model-selection set is
kept separate from it.

## Result

| Split | Rows | Share of data | Churn = Yes | Churn rate | Δ vs overall |
| --- | --- | --- | --- | --- | --- |
| train | 4,507 | 63.99% | 1,196 | 26.54% | −0.0000 |
| validation | 1,127 | 16.00% | 299 | 26.53% | −0.0001 |
| test | 1,409 | 20.01% | 374 | 26.54% | +0.0001 |
| **total** | **7,043** | **100.00%** | **1,869** | **26.54%** | — |

Stratification holds: every split reproduces the overall churn rate within
0.01 percentage points.

## Verification performed

All checks pass (`src/split.py::verify_split_indices` and `tests/test_split.py`):

| Check | Result |
| --- | --- |
| Indices unique | 7,043 distinct `row_index` values |
| Indices in range | All within `[0, 7,043)` |
| Coverage | Splits cover every row exactly once (4,507 + 1,127 + 1,409 = 7,043) |
| train ∩ validation | 0 rows |
| train ∩ test | 0 rows |
| validation ∩ test | 0 rows |
| `customerID` ↔ `row_index` consistency | Exact match for all rows |
| Proportions | 64% / 16% / 20% within 1 pp tolerance |
| Target ratio per split | Within 1 pp of the overall 26.54% |
| Determinism | Re-running with `random_state=42` reproduces a byte-identical index file (SHA-256 `e9f5e59d…61ac`) |
| Round-trip | Saved CSV re-loads byte-identical to the generated frame |
| Reuse entry point | `load_or_create_split_indices` returns the saved split and re-verifies it |
| Raw data unchanged | SHA-256 still `88be4b93…358a` |

## Persisted file

`data/processed/split_indices.csv` — one row per dataset row:

| Column | Meaning |
| --- | --- |
| `row_index` | 0-based positional index into the raw CSV as read by `pandas.read_csv` |
| `customerID` | Redundant key for human auditing and join-safety checks |
| `split` | `train`, `validation`, or `test` |

Usage in later phases:

```python
from src.split import load_raw, load_or_create_split_indices, get_splits

frame = load_raw()
indices = load_or_create_split_indices()   # loads the persisted split, verifies it
train, validation, test = get_splits(frame, indices)
```

`row_index` is positional, so it stays valid as long as the raw CSV is not
modified (guaranteed by the hash check) and is read with the same parser
settings. Derived datasets must preserve row order or carry `customerID` forward.

`split_indices.csv` is **git-ignored** (it is derived data), so a fresh clone
regenerates it with `.venv/bin/python -m src.split`. That regeneration is
byte-identical — the SHA-256 above is the check that a regenerated split is the
same split. Later phases must never call `train_test_split` on the full dataset
again.

## Leakage verification (T2.5)

**Retrospective classification only.** This section verifies a structural property
of the code on one static snapshot. It makes no temporal or prospective claim: the
dataset carries no timestamps, so nothing here shows that a feature predates
churn (see `reports/eda.md` §7).

### What was verified

The canonical pipeline `clean → features → preprocessor` (T2.4) is fitted on the
training rows of the T1.1 split and only `transform`ed on validation/test. The
evidence is produced by `src/data.py::verify_fit_on_train_only` (returned dict),
rendered by `describe_leakage_verification` (check table), printed by
`.venv/bin/python -m src.data`, and asserted by `tests/test_leakage.py`
(25 tests).

### Method

1. Fit the pipeline on the 4,507 training rows and take a **fitted-parameter
   fingerprint** (`fitted_parameters_fingerprint`): every one-hot `categories_`
   tuple, every `StandardScaler` `mean_`/`scale_`, the group → column mapping and
   the 47 output feature names.
2. Load validation and test, then **corrupt them**: flip every label, multiply
   `MonthlyCharges`/`TotalCharges` by 7, add 500 to `tenure`, flip
   `SeniorCitizen`. Refit through the canonical training-only entry point. The
   fingerprint is identical, so no validation/test row or label moved a scaler
   mean, a scaler scale or a category vocabulary.
3. Refit the same training features with **every training label flipped**. The
   fingerprint is again identical: a `Pipeline` hands `y` to each step, but
   `CleaningTransformer`, `EngineeredFeatureTransformer` and the
   `ColumnTransformer` learn from `X` only.
4. Transform validation/test with the train-fitted pipeline: the fingerprint is
   unchanged before and after, and `check_transformed` passes for 1,127 and
   1,409 rows at 47 columns.
5. Fit through `load_clean_train_frame()` — a path that never materialises the
   other splits — and confirm the same fingerprint, so loading the whole split
   first influenced nothing.
6. **Sensitivity (negative control).** A literal fit over the concatenation of
   all three corrupted splits must move the parameters. It does: max
   |Δmean| = 180.111637, max |Δscale| = 216.708939, fingerprint `ef3e982e…0a0d`.
   That is what a leaky implementation would do, and it proves the equality
   assertions above can fail.
7. The same measurement on the **uncorrupted** concatenation — the frame a naive
   "append the rows and expect the same scaler" check would refit — also moves
   them, by max |Δmean| = 0.074721 and max |Δscale| = 0.096256.

The equality is asserted on the fitting **path**, not on a literal concatenated
refit: a `StandardScaler` fitted on 7,043 rows necessarily has a different mean
from one fitted on 4,507 training rows (step 7 measures that difference; step 6
measures it with corrupted rows). Asserting equality after such a refit would
assert something false instead of detecting a leak, so the leak detector is the
negative control.

| Fitting frame | Fingerprint (SHA-256) | Equal to the train-only fit? |
| --- | --- | --- |
| training rows, canonical entry point | `60d6a276…650a` | — |
| training rows, validation/test corrupted in memory | `60d6a276…650a` | yes |
| training rows via `load_clean_train_frame()` | `60d6a276…650a` | yes |
| training features, all labels flipped | `60d6a276…650a` | yes |
| train + corrupted validation + test | `ef3e982e…0a0d` | **no** (negative control) |
| train + validation + test, uncorrupted | `8bac68f7…6f03` | **no** (why the check is on the fit path) |

### Split re-confirmation (measured on this run)

| Split | Rows | Share | Churn = Yes | Churn rate |
| --- | --- | --- | --- | --- |
| train | 4,507 | 0.6399 (63.99%) | 1,196 | 26.54% |
| validation | 1,127 | 0.1600 (16.00%) | 299 | 26.53% |
| test | 1,409 | 0.2001 (20.01%) | 374 | 26.54% |
| **total** | **7,043** | **1.0000** | **1,869** | **26.54%** |

`verify_split_indices` passes on the saved indices (unique, in range, complete,
pairwise disjoint, proportions and stratified rates within tolerance), and the
churn rate recomputed from the cleaned `TARGET` labels matches the raw label rate
in every split to within 1e-12. No value above is stored in `src/`; the tests
compare the measured numbers with the PLAN table.

### Model input under the recorded decision

- Scaled block (`SELECTED_BILLING_COLUMNS`): `tenure`, `MonthlyCharges`.
- Dropped by `remainder="drop"`: `TotalCharges`, `implied_avg_price` — verified
  absent from the 47 output feature names, so the verification reflects the
  actual model input.
- Width 47 = 2 scaled + 4 unscaled (`SeniorCitizen`, `new_customer_flag`,
  `autopay_flag`, `addon_count`) + 41 one-hot levels.

### Scope of the test split

The test split was used **only** as a `transform` input, plus as the deliberately
corrupted rows of the single negative-control fit whose parameters are compared
for *difference* and then discarded. That fit yields no metric, no model and no
selection: no feature, hyperparameter or threshold was chosen from it, and
nothing fitted on test rows is retained. Its aggregate churn rate is re-measured
only to re-confirm stratification (already recorded in T1.1) — an aggregate class
balance, never a feature–target relationship. The split remains reserved for the
single evaluation in T4.4.

### Limits

- This proves that the fitted **parameters** are a function of the training rows
  only. It does **not** prove that the split is time-based or that a feature
  predates churn: the dataset is a cross-sectional snapshot and temporal validity
  remains unestablished (`reports/eda.md` §7).
- The fingerprint covers *learned* state. The two stateless steps
  (`CleaningTransformer`, `EngineeredFeatureTransformer`) learn nothing, so their
  freedom from leakage is argued from the row-wise rules (T2.1/T2.3) and guarded
  structurally — the tests also assert by AST that no fitting function calls a
  split loader.
- The negative control shows the comparison is sensitive to a large distribution
  change. The equality assertions themselves compare the learned state exactly,
  so any row that reached a fit would change the fingerprint.

## Rules carried forward

- The **test split is reserved**: it was created here but not examined for any
  feature–target relationship. It is evaluated once, in T4.4.
- All preprocessing is fitted on `train` only and merely applied to
  `validation`/`test` (verified in T2.5 — see "Leakage verification" above).
- Model selection, class-imbalance handling, tuning, and threshold choice use
  `train` (+ `validation` / CV), never `test`.
- `data/raw/` remains immutable; no derived file overwrites it.

## Dataset structure snapshot (no target relationships)

- 7,043 × 21; `customerID` unique (7,043 distinct), to be dropped before modelling.
- Types as read: `SeniorCitizen`, `tenure` int64; `MonthlyCharges` float64;
  `TotalCharges` **string** (defect); remaining 17 columns string.
- No `NaN` values, but **11 blank strings in `TotalCharges`**, all with
  `tenure == 0` (customers not yet billed). Left untouched; fixed in T2.1.
- No duplicate rows, no duplicate IDs, no constant columns.
- Ranges: `tenure` 0–72, `MonthlyCharges` 18.25–118.75,
  `TotalCharges` 18.80–8,684.80; no negative values.
- `SeniorCitizen` is already 0/1 (no encoding needed beyond scaling choice).
- Seven service columns carry structural sentinels (`No internet service`,
  `No phone service`) that duplicate `InternetService` / `PhoneService`; decide
  how to encode them in T2.2.

Detailed inspection: `notebooks/01_eda.ipynb`.
