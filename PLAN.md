# Customer Churn Prediction — Plan

**Objectives:** Learn practical ML, build a professional GitHub portfolio, and understand key implementation decisions.
**Stack:** Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter, Joblib; optional Streamlit.
**Dataset:** Telco Customer Churn (IBM sample data; licensing is ambiguous — see `reports/data_source.md`).
**Progress:** 7/25 tasks complete · `[ ]` pending, `[x]` complete.
**Current phase:** Phase 2 — Preprocessing and Feature Engineering · **Next task:** T2.1.

## Working rules

- Complete tasks in dependency order; check off only when acceptance criteria pass.
- **Split first:** the stratified train/validation/test split is created in T1.1, *before* any target-related EDA, feature selection, or modeling decision. Everything after the split uses the training split only.
- Keep the test set untouched: use train-only fitting and validation/CV for all choices; evaluate test only in T4.4.
- Use `random_state=42` wherever applicable. Prevent leakage in all preprocessing and evaluation.
- **Raw data is immutable:** never edit, overwrite, or regenerate files in `data/raw/`; all derived data goes to `data/processed/`.
- **Task owner** is DeepSeek Pro or Flash. Use **Opus** for architecture and critical reviews, not routine task execution.
- Dependencies are declared in `requirements.txt` and installed in `.venv` (git-ignored). Review this plan at session start and update it after each completed task.

## Data split (defined once in T1.1 — reused by every later task)

The split is fixed and must not be re-created. Source: `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows), stratified on `Churn`, `random_state=42`. Test = 20% of the dataset; validation = 20% of the training portion.

| Split | Rows | Share | Churn = Yes | Churn rate |
| --- | --- | --- | --- | --- |
| train | 4,507 | 64.0% | 1,196 | 26.54% |
| validation | 1,127 | 16.0% | 299 | 26.53% |
| test | 1,409 | 20.0% | 374 | 26.54% |
| total | 7,043 | 100% | 1,869 | 26.54% |

- **Artifact:** `data/processed/split_indices.csv` (`row_index`, `customerID`, `split`), SHA-256 `e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac`. The file is git-ignored (derived data); regenerating it with `.venv/bin/python -m src.split` reproduces byte-identical content, and the hash above verifies that.
- **How later tasks consume it:** `from src.split import load_raw, load_or_create_split_indices, get_splits` → `get_splits(frame, indices)` returns `(train, validation, test)`. `load_or_create_split_indices` loads the persisted split and only regenerates it when the file is absent.
- **Prohibited:** calling `train_test_split` on the full dataset again, re-splitting with other ratios/seeds, or shuffling rows between splits. Derived datasets must preserve row order or carry `customerID` forward, because `row_index` is positional.

## Phase 0: Project Setup

- [x] **T0.1 Initialize repository and directory structure** — Owner: **Flash**. Depends: —. **Accept:** required project directories and baseline docs exist; `requirements.txt` lists the stack and matches the installed environment; no secrets staged; git status verified. **Outputs:** `README.md`, `.gitignore`, `requirements.txt`, `data/{raw,processed}/`, `notebooks/`, `src/`, `tests/`, `reports/`, `models/`.
- [x] **T0.2 Download and verify dataset** — Owner: **DeepSeek Pro**. Depends: T0.1. **Accept:** source and license recorded (no single authoritative license; IBM Apache 2.0 attribution assumed, raw file not redistributed); file readable; rows/columns, target labels, and missingness summarized with Python; no full CSV dump. **Outputs:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, `reports/data_source.md`. **Verified:** 7,043 × 21, `Churn` = No 5,174 / Yes 1,869, no NaN, 11 blank `TotalCharges` deferred to T2.1, no duplicate rows or IDs, raw file git-ignored.
- [x] **T0.3 Finalize project plan** — Owner: **Flash**. Depends: T0.1. **Accept:** phases, tasks, dependencies, criteria, outputs, and status tracking recorded. **Output:** `PLAN.md`. **Verified:** 6 phases / 25 tasks preserved; `requirements.txt` tracked; raw-data hash unchanged and matches `reports/data_source.md`; licensing uncertainty documented; split ordering corrected so T1.1 precedes target-related EDA; preprocessing fit-on-train and test-set reservation stated as rules.

## Phase 1: Exploratory Data Analysis

- [x] **T1.1 Split data and inspect dataset quality and structure** — Owner: **DeepSeek Pro**. Depends: T0.2. **Accept:** stratified train/validation/test split created *first*, with `random_state=42` and persisted indices; proportions and target ratios per split recorded; then shape, schema, types, missing values, duplicates, and suspicious values documented. No target-related analysis before the split exists. **Outputs:** `notebooks/01_eda.ipynb`, `reports/split_summary.md`. **Verified:** 80/20 train/test then 20% validation carved from the training portion → 4,507 / 1,127 / 1,409 rows (64.0% / 16.0% / 20.0%), churn rate 26.5% in every split; indices persisted to `data/processed/split_indices.csv` (SHA-256 `e9f5e59d…61ac`, regeneration byte-identical) and reused via `src/split.py::load_or_create_split_indices`; pairwise overlaps 0, coverage exact, determinism and raw hash confirmed by `tests/test_split.py` (8 passed); 7,043 × 21, no NaN/duplicates/constant columns, 11 blank `TotalCharges` (all `tenure == 0`) documented and deferred to T2.1; test set never inspected for feature–target relationships. Split spec recorded under "Data split".
- [x] **T1.2 Analyze target distribution** — Owner: **Flash**. Depends: T1.1. **Accept:** churn counts, percentages, and class balance plot reported for the **training split only**, loaded from the saved split indices (`src.split.get_splits`). **Output:** `reports/figures/target_distribution.png`. **Verified:** training split only (4,507 rows; validation/test never loaded); `Churn` = No 3,311 (73.46%) / Yes 1,196 (26.54%), imbalance 1 : 2.77; majority-class baseline accuracy **0.7346** recorded, so accuracy is rejected as a headline metric in favour of precision/recall/F1/PR-AUC (T4.1); labeled count + percentage panels saved to `reports/figures/target_distribution.png`; split loaded via `load_or_create_split_indices` (no re-split, index hash unchanged); notebook re-executed with 0 errors, 8 tests pass.
- [x] **T1.3 Analyze features and churn relationships** — Owner: **DeepSeek Pro**. Depends: T1.1, T1.2. **Accept:** analyze every feature with suitable summaries/plots using the **training split only** from the saved split indices; distinguish association from causation. **Outputs:** `notebooks/01_eda.ipynb`, `reports/figures/`. **Verified:** all 19 features covered on 4,507 training rows (validation/test never loaded); numerical summaries with Cohen's d + quantile-bin churn rates; categorical tables with `n`, churn rate and gap per category (43 category rows across 16 features); 6 figures written (`numeric_features_by_churn.png`, `numeric_binned_churn_rates.png`, `numeric_correlation.png`, `categorical_churn_demographics.png`, `categorical_churn_account.png`, `categorical_churn_services.png`); `TotalCharges` converted temporarily in a copy only — 7 invalid training rows (0.16%, all `tenure == 0`, all retained) reported explicitly, raw dtype/file unchanged; strongest association `Contract` (40.1 pp gap: month-to-month 42.7% vs two year 2.6%) while `gender`/`PhoneService` are near-null (0.8/1.7 pp); no causal claims; notebook re-executed with 0 errors and all cells ran, 8 tests pass.
- [x] **T1.4 Document five key insights** — Owner: **Flash**. Depends: T1.2, T1.3. **Accept:** exactly five data-supported insights from the training split, with evidence and implications. **Output:** `reports/eda.md` (path set by the T1.4 request; supersedes the earlier `reports/eda_insights.md` placeholder). **Verified:** completed the missing correlation analysis (numerical Pearson + Spearman, and bias-corrected Cramér's V for all 16 categorical features plus a redundancy table) appended to `notebooks/01_eda.ipynb`; five insights documented with n, statistics and figure references — lifecycle (tenure 0–6 mo 51.8% vs 62–72 mo 6.2%, n=962/866), contract (month-to-month 42.7% vs two year 2.6%, V=0.412), revenue concentration (churners 26.5% of customers but 30.5% of monthly charges; fiber 42.2%), add-ons (no OnlineSecurity 41.9% vs yes 14.3%), payment friction (electronic check 45.1% vs credit card 15.2%); every cited figure re-computed independently on the training split and matched; covers risk segments, confounders, `tenure`/`TotalCharges` collinearity (Pearson 0.83, Spearman 0.90), limitations, 8 Phase 2 feature hypotheses, and an explicit association-vs-causation section; training rows only, no feature dropped, no preprocessing or modelling; notebook re-executed with 0 errors, 8 tests pass, raw and split hashes unchanged.

## Phase 2: Preprocessing and Feature Engineering

- [ ] **T2.1 Clean data and fix data types** — Owner: **DeepSeek Pro**. Depends: T1.1. **Accept:** documented cleaning rules; valid types; no unexplained missing/invalid values; rows selected from the saved split indices, never re-split. **Output:** `src/data.py`.
- [ ] **T2.2 Define categorical and numerical transformations** — Owner: **Flash**. Depends: T2.1. **Accept:** each feature assigned to a documented transformation; unknown categories handled. **Output:** `src/preprocessing.py`.
- [ ] **T2.3 Design new features** — Owner: **DeepSeek Pro**. Depends: T1.4, T2.1. **Accept:** at least two justified features; tested calculations; only prediction-time information used. **Output:** `src/features.py`.
- [ ] **T2.4 Build Pipeline and ColumnTransformer** — Owner: **DeepSeek Pro**. Depends: T2.2, T2.3. **Accept:** preprocessing and feature creation are reproducible within sklearn-compatible pipelines; fit/transform checks pass. **Output:** `src/preprocessing.py`.
- [ ] **T2.5 Verify preprocessing is fitted only on training data** — Owner: **DeepSeek Pro**. Depends: T2.4. **Accept:** pipeline and feature steps are fitted on the training split from T1.1 only and merely `transform`ed on validation/test; leakage assertions pass (no validation/test rows or labels influence fitted parameters); split proportions and target ratios re-confirmed. **Outputs:** `src/data.py`, `reports/split_summary.md`.

## Phase 3: Model Training

- [ ] **T3.1 Dummy Classifier and Logistic Regression** — Owner: **Flash**. Depends: T2.5. **Accept:** both train through the pipeline; validation metrics logged; baseline beats dummy on a selected metric. **Output:** `notebooks/02_modeling.ipynb`.
- [ ] **T3.2 Random Forest and Gradient Boosting** — Owner: **DeepSeek Pro**. Depends: T2.5. **Accept:** both models evaluated on the same validation protocol with comparable metrics. **Output:** `notebooks/02_modeling.ipynb`.
- [ ] **T3.3 Cross-validation and model comparison** — Owner: **DeepSeek Pro**. Depends: T3.1, T3.2. **Accept:** stratified CV on training data only; report mean and variability; compare at least four models. **Output:** `reports/model_comparison.csv`.
- [ ] **T3.4 Handle class imbalance** — Owner: **Flash**. Depends: T3.3. **Accept:** compare unweighted and at least one training-only imbalance strategy; validation results and trade-offs recorded. **Output:** `reports/model_comparison.csv`.
- [ ] **T3.5 Hyperparameter tuning** — Owner: **DeepSeek Pro**. Depends: T3.3, T3.4. **Accept:** reproducible search using training-only CV; chosen parameters and selection metric documented; no test-set use. **Output:** `reports/tuning_results.csv`.

## Phase 4: Model Evaluation

- [ ] **T4.1 Define evaluation metrics and plots** — Owner: **Flash**. Depends: T3.3. **Accept:** justify metrics for class imbalance and churn use case; generate confusion matrix, ROC and precision-recall plots on validation data. **Outputs:** `reports/metrics.md`, `reports/figures/`.
- [ ] **T4.2 Optimize decision threshold on validation data** — Owner: **DeepSeek Pro**. Depends: T3.5, T4.1. **Accept:** threshold selected from validation-set or out-of-fold CV predicted probabilities against a documented objective; report threshold and resulting metrics; no test-set tuning. **Output:** `reports/threshold_analysis.md`.
- [ ] **T4.3 Feature importance or SHAP** — Owner: **DeepSeek Pro**. Depends: T3.5. **Accept:** explain top features with a model-appropriate method and limitations; do not imply causality. **Output:** `reports/feature_importance.md`.
- [ ] **T4.4 Error analysis and final test evaluation** — Owner: **DeepSeek Pro**. Depends: T4.2, T4.3. **Accept:** review validation errors; run final test evaluation once on the selected pipeline/threshold; report metrics and limitations without further tuning. **Reviewer:** Opus (critical review). **Outputs:** `reports/final_evaluation.md`, `reports/figures/`.

## Phase 5: Packaging and Presentation

- [ ] **T5.1 Save model and create predict.py** — Owner: **DeepSeek Pro**. Depends: T4.4. **Accept:** serialize selected fitted pipeline and threshold; prediction script handles a sample input and returns churn probability/class. **Outputs:** `models/churn_pipeline.joblib`, `src/predict.py`.
- [ ] **T5.2 Refactor code and write unit tests** — Owner: **Flash**. Depends: T5.1. **Accept:** tests cover cleaning, feature generation, preprocessing, and prediction; all relevant tests pass. **Outputs:** `tests/`, refactored `src/`.
- [ ] **T5.3 Create professional README** — Owner: **DeepSeek Pro**. Depends: T4.4, T5.1, T5.2. **Accept:** README covers objective, data/source, setup, workflow, results, usage, limitations, and reproducibility; commands verified. **Output:** `README.md`. **Reviewer:** Opus (portfolio/technical review).
- [ ] **T5.4 Optional Streamlit demo** — Owner: **Flash**. Depends: T5.1, T5.2. **Accept:** if pursued, app accepts customer features and displays probability/class with input validation; otherwise mark skipped with reason. **Output:** `app.py` (optional).
