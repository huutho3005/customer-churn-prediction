# Customer Churn Prediction — Plan

**Objectives:** Learn practical ML, build a professional GitHub portfolio, and understand key implementation decisions.
**Stack:** Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Jupyter, Joblib; optional Streamlit.
**Dataset:** Telco Customer Churn (IBM sample data; licensing is ambiguous — see `reports/data_source.md`).
**Progress:** 3/25 tasks complete · `[ ]` pending, `[x]` complete.
**Current phase:** Phase 0 — Project Setup · **Next task:** T1.1.

## Working rules

- Complete tasks in dependency order; check off only when acceptance criteria pass.
- **Split first:** the stratified train/validation/test split is created in T1.1, *before* any target-related EDA, feature selection, or modeling decision. Everything after the split uses the training split only.
- Keep the test set untouched: use train-only fitting and validation/CV for all choices; evaluate test only in T4.4.
- Use `random_state=42` wherever applicable. Prevent leakage in all preprocessing and evaluation.
- **Raw data is immutable:** never edit, overwrite, or regenerate files in `data/raw/`; all derived data goes to `data/processed/`.
- **Task owner** is DeepSeek Pro or Flash. Use **Opus** for architecture and critical reviews, not routine task execution.
- Dependencies are declared in `requirements.txt` and installed in `.venv` (git-ignored). Review this plan at session start and update it after each completed task.

## Phase 0: Project Setup

- [x] **T0.1 Initialize repository and directory structure** — Owner: **Flash**. Depends: —. **Accept:** required project directories and baseline docs exist; `requirements.txt` lists the stack and matches the installed environment; no secrets staged; git status verified. **Outputs:** `README.md`, `.gitignore`, `requirements.txt`, `data/{raw,processed}/`, `notebooks/`, `src/`, `tests/`, `reports/`, `models/`.
- [x] **T0.2 Download and verify dataset** — Owner: **DeepSeek Pro**. Depends: T0.1. **Accept:** source and license recorded (no single authoritative license; IBM Apache 2.0 attribution assumed, raw file not redistributed); file readable; rows/columns, target labels, and missingness summarized with Python; no full CSV dump. **Outputs:** `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`, `reports/data_source.md`. **Verified:** 7,043 × 21, `Churn` = No 5,174 / Yes 1,869, no NaN, 11 blank `TotalCharges` deferred to T2.1, no duplicate rows or IDs, raw file git-ignored.
- [x] **T0.3 Finalize project plan** — Owner: **Flash**. Depends: T0.1. **Accept:** phases, tasks, dependencies, criteria, outputs, and status tracking recorded. **Output:** `PLAN.md`. **Verified:** 6 phases / 25 tasks preserved; `requirements.txt` tracked; raw-data hash unchanged and matches `reports/data_source.md`; licensing uncertainty documented; split ordering corrected so T1.1 precedes target-related EDA; preprocessing fit-on-train and test-set reservation stated as rules.

## Phase 1: Exploratory Data Analysis

- [ ] **T1.1 Split data and inspect dataset quality and structure** — Owner: **DeepSeek Pro**. Depends: T0.2. **Accept:** stratified train/validation/test split created *first*, with `random_state=42` and persisted indices; proportions and target ratios per split recorded; then shape, schema, types, missing values, duplicates, and suspicious values documented. No target-related analysis before the split exists. **Outputs:** `notebooks/01_eda.ipynb`, `reports/split_summary.md`.
- [ ] **T1.2 Analyze target distribution** — Owner: **Flash**. Depends: T1.1. **Accept:** churn counts, percentages, and class balance plot reported for the **training split only**. **Output:** `reports/figures/target_distribution.png`.
- [ ] **T1.3 Analyze features and churn relationships** — Owner: **DeepSeek Pro**. Depends: T1.1, T1.2. **Accept:** analyze every feature with suitable summaries/plots using the **training split only**; distinguish association from causation. **Outputs:** `notebooks/01_eda.ipynb`, `reports/figures/`.
- [ ] **T1.4 Document five key insights** — Owner: **Flash**. Depends: T1.2, T1.3. **Accept:** exactly five data-supported insights from the training split, with evidence and implications. **Output:** `reports/eda_insights.md`.

## Phase 2: Preprocessing and Feature Engineering

- [ ] **T2.1 Clean data and fix data types** — Owner: **DeepSeek Pro**. Depends: T1.1. **Accept:** documented cleaning rules; valid types; no unexplained missing/invalid values. **Output:** `src/data.py`.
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
