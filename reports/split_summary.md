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

## Rules carried forward

- The **test split is reserved**: it was created here but not examined for any
  feature–target relationship. It is evaluated once, in T4.4.
- All preprocessing is fitted on `train` only and merely applied to
  `validation`/`test` (T2.5 verifies this).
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
