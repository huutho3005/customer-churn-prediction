"""Cross-validation and model comparison (T3.3).

Purpose
-------
This module answers one question: *within the training split, how do five
pre-specified estimators compare, and how stable is that comparison across
folds?* It produces the tidy table written to ``reports/model_comparison.csv``
by :func:`main`.

It is a **comparison** module, not a tuning module. No estimator gets a second
specification, no hyperparameter is searched, no feature subset is chosen and no
decision threshold is optimised here. Every model is the same specification that
T3.1/T3.2 already fixed, measured again on more than one fold so that the spread
can be reported instead of a single number.

Protocol
--------
* **Stratified 5-fold CV on training rows only.** ``StratifiedKFold(n_splits=5,
  shuffle=True, random_state=42)`` over the training frame the caller passes in.
  Each fold keeps the churn rate of the training rows, so no fold is dominated
  by one class and the metric is not measuring a luckier split of the labels.
* **The whole canonical pipeline is refit inside every fold.** The estimator
  handed to CV is :func:`src.preprocessing.build_model_pipeline`, i.e.
  ``clean -> features -> preprocessor -> model``. That means the cleaning rules,
  the engineered features, the ``StandardScaler`` means/scales and the
  ``OneHotEncoder`` vocabulary of a fold are all derived from that fold's
  training rows alone. Nothing measured on a held-out fold can move a fitted
  parameter, so the held-out score is genuinely out-of-fold. A pipeline that had
  its preprocessor fitted once on all training rows before CV would leak the
  held-out rows' distribution into the fit; ``tests/test_modeling.py`` builds
  exactly that leaky variant and shows the fingerprints and scores differ, so
  the claim is falsifiable rather than vacuous.
* **Six metrics per fold.** ROC-AUC and PR-AUC (``average_precision_score``) are
  threshold-free; accuracy, precision, recall and F1 are computed at the fixed
  default threshold :data:`DECISION_THRESHOLD` (0.5). The threshold is **not
  tuned here** -- T4.2 owns the threshold decision, on validation
  probabilities against a documented objective. Precision/recall/F1 use
  ``zero_division=0``, so a model that predicts no positive gets 0 rather than a
  warning-driven guess.
* **Mean and variability.** For every (model, metric) pair the table reports the
  mean, the population standard deviation (``ddof=0``, matching
  :func:`src.preprocessing.billing_column_experiment`), the minimum, the maximum
  and the per-fold scores. The spread is the point: with 4,507 training rows a
  difference between two models smaller than the fold-to-fold standard deviation
  is not evidence that one learner is better.
* **A dummy baseline is included** (``DummyClassifier(strategy="prior")``). It
  predicts the training prevalence for every row, so its PR-AUC equals the
  positive rate and its ROC-AUC is exactly 0.5. That makes "beats the dummy" a
  statement about a measured floor instead of a comparison of two accuracy
  numbers under a 73.5/26.5 imbalance.
* **One single-fold validation view.** :func:`validation_metrics` repeats the
  same five models on the validation rows with exactly one fit on the training
  rows, purely so the CV view can be read next to the T3.1/T3.2 notebook numbers.
  It fits on training rows only and only *transforms/scores* the validation
  rows; the fitted-parameter fingerprint is asserted unchanged across the
  scoring call, and no validation row can enter a fit because the two frames are
  required to be customer-disjoint.

Data access
-----------
Every function that computes a score takes an explicit frame. Only
:func:`load_validation_frame` (and the two frame-defaulting wrappers
:func:`build_model_comparison` / :func:`main`) touches the saved split, and it
selects ``split == "validation"`` row indices only. The test split is **never**
selected, materialised or scored anywhere in this module: no function here calls
``get_splits``, ``split_frames_for_verification``, ``clean_splits`` or
``describe_splits``, and the AST test in ``tests/test_modeling.py`` enforces
that on the source.

Standing limitation
-------------------
Everything measured here is **retrospective classification on a cross-sectional
snapshot**. The file has no signup date, no snapshot date and no churn date, so
no column is verified to be recorded before the churn event (0 of 8 availability
hypotheses, ``reports/eda.md`` section 7). CV measures *within-snapshot
discrimination* with more than one fold; it does **not** make the estimate
temporal or prospective, and no result in this module may be described as
forecasting future churn.

No frozen statistics
--------------------
No score, mean, standard deviation or prevalence is stored in this module and
nothing at import time reads or measures data. The module-level assertions below
are structural (partition, order, uniqueness). Measured values live in
``reports/model_comparison.csv`` and are re-derived by ``tests/test_modeling.py``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.data import clean_frame, fitted_parameters_fingerprint
from src.preprocessing import (
    build_model_pipeline,
    fit_model_pipeline,
    load_clean_train_frame,
    training_features_and_target,
)
from src.split import (
    INDICES_PATH,
    PROJECT_ROOT,
    load_or_create_split_indices,
    load_raw,
)

# --------------------------------------------------------------------------- #
# Protocol constants (rules and names, never measured scores)
# --------------------------------------------------------------------------- #

#: Model order. Five estimators, so the "at least four models" criterion holds
#: with one spare: the dummy floor, the T3.1 linear baseline, the two T3.2 tree
#: models, and one extra bagged-tree specification added in this task.
MODEL_ORDER: tuple[str, ...] = (
    "dummy_prior",
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
    "extra_trees",
)

#: Metric order. The two threshold-free AUCs first, then the four metrics that
#: depend on :data:`DECISION_THRESHOLD`.
METRIC_ORDER: tuple[str, ...] = (
    "roc_auc",
    "pr_auc",
    "accuracy",
    "precision",
    "recall",
    "f1",
)

#: Metrics that read a hard 0/1 prediction and therefore depend on the threshold.
THRESHOLDED_METRICS: frozenset[str] = frozenset(
    {"accuracy", "precision", "recall", "f1"}
)

#: Number of stratified folds. A protocol parameter, chosen before any score was
#: seen (5 folds is the convention already used by T2.4); it is not tuned.
CV_FOLDS: int = 5

#: Fixed default decision rule. A pre-specified rule parameter, **not** a tuned
#: value and not a measured score: T4.2 owns the threshold decision. It is
#: applied unchanged to every model and every fold so the four label-based
#: metrics are comparable.
DECISION_THRESHOLD: float = 0.5

#: Imbalance strategy label. Only the unweighted strategy exists in T3.3; T3.4
#: appends its strategies to the same column so the table stays append-only.
DEFAULT_STRATEGY: str = "unweighted"

#: Evaluation kinds. ``cv_train`` is 5-fold CV on training rows,
#: ``validation_single_fold`` is one fit on training rows scored on validation.
EVALUATION_ORDER: tuple[str, ...] = ("cv_train", "validation_single_fold")
CV_EVALUATION: str = EVALUATION_ORDER[0]
VALIDATION_EVALUATION: str = EVALUATION_ORDER[1]

#: Tidy long-table schema, in output order.
COMPARISON_COLUMNS: tuple[str, ...] = (
    "model",
    "strategy",
    "evaluation",
    "n_folds",
    "n_train_rows",
    "n_eval_rows",
    "metric",
    "threshold",
    "mean",
    "std",
    "min",
    "max",
    "fold_scores",
)

#: Where :func:`main` writes the comparison table.
DEFAULT_REPORT_PATH: Path = PROJECT_ROOT / "reports" / "model_comparison.csv"

#: Number of decimals kept in the written table, so a re-run is byte-identical.
REPORT_DECIMALS: int = 6

_DECIMALS = {
    "mean": REPORT_DECIMALS,
    "std": REPORT_DECIMALS,
    "min": REPORT_DECIMALS,
    "max": REPORT_DECIMALS,
    "threshold": REPORT_DECIMALS,
}

assert len(MODEL_ORDER) == len(set(MODEL_ORDER)), "MODEL_ORDER repeats a model"
assert len(MODEL_ORDER) >= 4, "the comparison needs at least four models"
assert MODEL_ORDER[0] == "dummy_prior", "the dummy baseline must be listed first"
assert len(METRIC_ORDER) == len(set(METRIC_ORDER)), "METRIC_ORDER repeats a metric"
assert THRESHOLDED_METRICS < set(METRIC_ORDER), "a thresholded metric is not in METRIC_ORDER"
assert set(METRIC_ORDER) - THRESHOLDED_METRICS == {"roc_auc", "pr_auc"}
assert CV_FOLDS >= 2, "CV_FOLDS must allow at least two folds"
assert set(EVALUATION_ORDER) == {CV_EVALUATION, VALIDATION_EVALUATION}
assert len(EVALUATION_ORDER) == len(set(EVALUATION_ORDER))
assert DEFAULT_REPORT_PATH.suffix == ".csv"


class ModelingError(ValueError):
    """Raised when a comparison request violates the documented protocol."""


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #


def build_estimators() -> dict[str, object]:
    """Return fresh, **unfitted** estimators, one per name in :data:`MODEL_ORDER`.

    Every specification was written before any validation number was seen and is
    repeated here unchanged:

    * ``dummy_prior`` -- ``DummyClassifier(strategy="prior")``. Predicts the
      training class prior for every row; learns no feature. Its PR-AUC is the
      prevalence floor and its ROC-AUC is 0.5, which is what makes "beats the
      dummy" interpretable.
    * ``logistic_regression`` -- ``LogisticRegression(max_iter=1000)``. One
      untuned linear specification (T3.1): the regularisation strength, the
      feature subset and every interaction are left alone by design.
    * ``random_forest`` -- ``RandomForestClassifier(n_estimators=300,
      n_jobs=-1)``. Bagging: de-correlated trees averaged. The 300 trees are a
      fixed averaging budget (variance reduction), not a searched value.
    * ``gradient_boosting`` -- ``GradientBoostingClassifier()`` at library
      defaults with **no early stopping**, so no fold decides when to stop.
      Boosting: sequential bias reduction.
    * ``extra_trees`` -- ``ExtraTreesClassifier(n_estimators=300, n_jobs=-1)``.
      The fifth model, added in T3.3. Bagging like the random forest, but the
      split threshold is drawn at random instead of optimised, so it trades a
      little bias for more variance reduction. It is a *distinct* answer to the
      same question ("do randomised tree ensembles add anything a linear model
      cannot express?") and its accidental absence from T3.1/T3.2 makes it the
      natural, cheap fifth comparison. Like the other trees it keeps library
      defaults and is **not** tuned.

    ``random_state=42`` is fixed on every estimator that accepts it, so two runs
    of the comparison are identical. A fresh object per key means no fitted
    state can be shared between folds or between calls.
    """
    estimators: dict[str, object] = {
        "dummy_prior": DummyClassifier(strategy="prior", random_state=42),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=42),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
    }
    assert set(estimators) == set(MODEL_ORDER), "build_estimators and MODEL_ORDER disagree"
    return estimators


def _resolve_estimators(estimators: dict[str, object] | None) -> dict[str, object]:
    """Return ``estimators`` (a fresh default when ``None``) in :data:`MODEL_ORDER`.

    A caller may pass a subset (T3.4 will pass imbalance strategies); the returned
    order is always the documented order, and an unknown name is rejected instead
    of silently ignored, so a typo cannot quietly shrink the comparison.
    """
    if estimators is None:
        return build_estimators()
    resolved = dict(estimators)
    if not resolved:
        raise ModelingError("estimators must not be empty")
    unknown = sorted(set(resolved) - set(MODEL_ORDER))
    if unknown:
        raise ModelingError(
            f"unknown estimator names {unknown}; expected a subset of {list(MODEL_ORDER)}"
        )
    return {name: resolved[name] for name in MODEL_ORDER if name in resolved}


# --------------------------------------------------------------------------- #
# Folds and scoring
# --------------------------------------------------------------------------- #


def check_fold_count(cv: int) -> int:
    """Validate a fold count and return it as an ``int``."""
    if not isinstance(cv, (int, np.integer)) or isinstance(cv, bool):
        raise ModelingError(f"cv must be an integer, got {type(cv).__name__}")
    if int(cv) < 2:
        raise ModelingError(f"cv must be at least 2, got {cv}")
    return int(cv)


def fold_indices(
    target: pd.Series | np.ndarray,
    *,
    cv: int = CV_FOLDS,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the ``(fit, held_out)`` positional indices of every stratified fold.

    This is the single definition of the split used by :func:`cross_validate_models`
    **and** by the tests, so the stratification can be verified from the indices
    themselves -- without refitting a model -- and the scores cannot be explained
    by a second, silently different fold construction. Folds are deterministic
    for a fixed ``random_state``, keep the class balance, and together partition
    every row exactly once.

    Raises :class:`ModelingError` when there are fewer than two distinct labels,
    because stratification would be undefined.
    """
    folds = check_fold_count(cv)
    labels = np.asarray(target)
    if labels.ndim != 1:
        raise ModelingError(f"target must be one-dimensional, got shape {labels.shape}")
    if len(labels) == 0:
        raise ModelingError("target is empty")
    if len(np.unique(labels)) < 2:
        raise ModelingError("target has a single class; stratified CV is undefined")

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    positions = np.zeros(len(labels), dtype=np.int8)
    # Indices are returned exactly as ``StratifiedKFold`` produces them (the
    # positional order inside a fold is not a parameter of the protocol), so the
    # definition used here and the one a caller would get from scikit-learn agree.
    return [
        (np.asarray(fit, dtype=np.intp), np.asarray(held_out, dtype=np.intp))
        for fit, held_out in splitter.split(positions, labels)
    ]


def score_probabilities(
    target: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float = DECISION_THRESHOLD,
) -> dict[str, float]:
    """Compute the six T3.3 metrics from predicted probabilities.

    ROC-AUC and PR-AUC are threshold-free. Accuracy, precision, recall and F1
    read a hard prediction made by comparing ``probabilities >= threshold`` to
    the labels; ``threshold`` defaults to the pre-specified 0.5 and is **not**
    tuned here. ``zero_division=0`` keeps a no-positive prediction at 0.0
    instead of an undefined value.
    """
    labels = np.asarray(target).astype("int64")
    scores = np.asarray(probabilities, dtype="float64").ravel()
    if scores.shape != labels.shape:
        raise ModelingError(
            f"probabilities shape {scores.shape} does not match labels shape {labels.shape}"
        )
    if not np.isfinite(scores).all():
        raise ModelingError("probabilities contain NaN or infinite values")
    if scores.min() < 0.0 or scores.max() > 1.0:
        raise ModelingError("probabilities must lie in [0, 1]")

    predicted = (scores >= threshold).astype("int64")
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall": float(recall_score(labels, predicted, zero_division=0)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
    }


def _format_fold_scores(scores) -> str:
    """Serialise per-fold scores as a compact, stably rounded string.

    A fixed number of decimals (and a ``;`` separator no float can produce) makes
    the CSV byte-identical on a re-run while keeping the per-fold evidence
    readable in a diff. The in-memory frame keeps the full-precision floats; only
    the written file is rounded.
    """
    return ";".join(f"{float(score):.{REPORT_DECIMALS}f}" for score in scores)


def _summary_row(
    *,
    model: str,
    strategy: str,
    evaluation: str,
    metric: str,
    scores: list[float],
    n_folds: int,
    n_train_rows: int,
    n_eval_rows: int,
) -> dict[str, object]:
    """Build one long-format row from a list of per-fold (or single-fold) scores."""
    values = np.asarray(scores, dtype="float64")
    return {
        "model": model,
        "strategy": strategy,
        "evaluation": evaluation,
        "n_folds": int(n_folds),
        "n_train_rows": int(n_train_rows),
        "n_eval_rows": int(n_eval_rows),
        "metric": metric,
        "threshold": float(DECISION_THRESHOLD),
        "mean": float(values.mean()),
        # Population standard deviation (ddof=0), matching T2.4's CV table: the
        # folds are the whole population of estimates this comparison has.
        "std": float(values.std(ddof=0)),
        "min": float(values.min()),
        "max": float(values.max()),
        # Full-precision per-fold scores in memory; only the written CSV is
        # rounded (see save_model_comparison).
        "fold_scores": tuple(float(value) for value in values),
    }


def _finalise(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Return the tidy frame in the documented column and row order.

    The sort is explicit (evaluation, strategy, model order, metric order) rather
    than inherited from insertion order, and it is stable, so the same inputs
    always produce the same table and therefore the same bytes on disk.
    """
    if not rows:
        raise ModelingError("no comparison rows were produced")
    frame = pd.DataFrame(rows)
    missing = [column for column in COMPARISON_COLUMNS if column not in frame.columns]
    if missing:
        raise ModelingError(f"comparison rows are missing columns: {missing}")

    evaluation_rank = {name: rank for rank, name in enumerate(EVALUATION_ORDER)}
    model_rank = {name: rank for rank, name in enumerate(MODEL_ORDER)}
    metric_rank = {name: rank for rank, name in enumerate(METRIC_ORDER)}
    frame["_evaluation"] = frame["evaluation"].map(evaluation_rank)
    frame["_model"] = frame["model"].map(model_rank)
    frame["_metric"] = frame["metric"].map(metric_rank)
    unknown = {
        "evaluation": frame.loc[frame["_evaluation"].isna(), "evaluation"].unique(),
        "model": frame.loc[frame["_model"].isna(), "model"].unique(),
        "metric": frame.loc[frame["_metric"].isna(), "metric"].unique(),
    }
    for kind, values in unknown.items():
        if len(values):
            raise ModelingError(f"unknown {kind} value(s): {sorted(map(str, values))}")

    ordered = frame.sort_values(
        ["_evaluation", "strategy", "_model", "_metric"], kind="stable"
    )
    return ordered.loc[:, list(COMPARISON_COLUMNS)].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Cross-validation on training rows only
# --------------------------------------------------------------------------- #


def cross_validate_models(
    train_frame: pd.DataFrame,
    *,
    cv: int = CV_FOLDS,
    random_state: int = 42,
    estimators: dict[str, object] | None = None,
) -> pd.DataFrame:
    """Run stratified ``cv``-fold CV of every estimator on **training rows only**.

    ``train_frame`` is an explicit training frame (strict 21-column cleaned
    schema: ``customerID``, the 19 features and ``Churn``). This function never
    loads a split, so it cannot see validation or test rows: the only rows it can
    use are the ones the caller passes.

    Per fold the *whole* canonical pipeline -- cleaning, engineered features,
    scaling, one-hot encoding and the estimator -- is rebuilt from a fresh,
    cloned estimator and fitted on that fold's training rows only. The held-out
    fold is then scored with ``predict_proba``, so every number in the returned
    table comes from real out-of-fold predictions.

    Returns a tidy long frame: one row per (model, metric) with ``strategy``
    (``"unweighted"``), ``evaluation`` (``"cv_train"``), ``n_folds``,
    ``n_train_rows``, ``n_eval_rows`` (total out-of-fold prediction rows),
    ``metric``, the fixed ``threshold``, ``mean``, ``std`` (population, ddof=0),
    ``min``, ``max`` and ``fold_scores`` (a tuple of the ``cv`` per-fold values,
    rendered as a stably rounded ``;``-separated string only when written out).
    Sorted deterministically.
    """
    folds_count = check_fold_count(cv)
    resolved = _resolve_estimators(estimators)
    features, target = training_features_and_target(train_frame)
    folds = fold_indices(target, cv=folds_count, random_state=random_state)

    rows: list[dict[str, object]] = []
    for model_name, estimator in resolved.items():
        per_metric: dict[str, list[float]] = {metric: [] for metric in METRIC_ORDER}
        for fit_positions, held_out_positions in folds:
            # Fresh pipeline + fresh estimator per fold: no fitted state, no
            # fitted scaler, no fitted encoder survives from another fold.
            pipeline = build_model_pipeline(clone(estimator))
            pipeline.fit(
                features.iloc[fit_positions], target.iloc[fit_positions]
            )
            probabilities = pipeline.predict_proba(features.iloc[held_out_positions])[:, 1]
            fold_scores = score_probabilities(
                target.iloc[held_out_positions], probabilities
            )
            for metric in METRIC_ORDER:
                per_metric[metric].append(fold_scores[metric])

        for metric in METRIC_ORDER:
            rows.append(
                _summary_row(
                    model=model_name,
                    strategy=DEFAULT_STRATEGY,
                    evaluation=CV_EVALUATION,
                    metric=metric,
                    scores=per_metric[metric],
                    n_folds=folds_count,
                    n_train_rows=len(features),
                    n_eval_rows=len(features),
                )
            )
    return _finalise(rows)


# --------------------------------------------------------------------------- #
# Single-fold validation view
# --------------------------------------------------------------------------- #


def validation_metrics(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Score every estimator on the validation rows after one training-only fit.

    This is the single-fold view of the same five models, in the same long schema
    with ``evaluation="validation_single_fold"``, ``n_folds=1`` and ``std=0.0``.
    It exists so the T3.3 CV numbers can be read next to the T3.1/T3.2 notebook
    numbers on the same rows; it is **not** a second selection opportunity.

    Leakage discipline:

    * the pipeline is fitted with :func:`src.preprocessing.fit_model_pipeline` on
      ``train_frame`` only;
    * the validation frame is only passed to ``predict_proba`` (a transform path
      that cannot refit), and the fitted-parameter fingerprint
      (:func:`src.data.fitted_parameters_fingerprint`) is asserted identical
      before and after the scoring call;
    * the two frames are required to be customer-disjoint and each is validated
      as a labelled frame, so no validation row can be inside the fitting set;
    * the preprocessor fingerprint of every model is asserted equal to the one of
      a pipeline fitted through the same training-only entry point, so the
      comparison really does isolate the estimator and not the preprocessing.

    Raises :class:`ModelingError` on any violation.
    """
    resolved = _resolve_estimators(None)
    features, target = training_features_and_target(train_frame)
    validation_features, validation_target = training_features_and_target(validation_frame)

    train_ids = set(train_frame["customerID"])
    validation_ids = set(validation_frame["customerID"])
    overlap = train_ids & validation_ids
    if overlap:
        raise ModelingError(
            f"{len(overlap)} customer(s) appear in both the training and validation "
            "frames; the validation score would not be out-of-sample"
        )

    # The preprocessing reference: same training rows, no estimator step.
    reference_pipeline = build_model_pipeline()
    reference_pipeline.fit(features, target)
    reference_fingerprint = fitted_parameters_fingerprint(
        reference_pipeline.named_steps["preprocessor"]
    )

    rows: list[dict[str, object]] = []
    for model_name, estimator in resolved.items():
        pipeline, _, _ = fit_model_pipeline(train_frame, clone(estimator))
        preprocessor = pipeline.named_steps["preprocessor"]
        if fitted_parameters_fingerprint(preprocessor) != reference_fingerprint:
            raise ModelingError(
                f"{model_name}: the preprocessing fitted for scoring differs from the "
                "one fitted on the training features; the comparison would not "
                "isolate the estimator"
            )

        before = fitted_parameters_fingerprint(preprocessor)
        probabilities = pipeline.predict_proba(validation_features)[:, 1]
        after = fitted_parameters_fingerprint(preprocessor)
        if before != after:
            raise ModelingError(
                f"{model_name}: scoring the validation rows changed the fitted "
                "parameters; the validation rows must only be transformed"
            )

        scores = score_probabilities(validation_target, probabilities)
        for metric in METRIC_ORDER:
            rows.append(
                _summary_row(
                    model=model_name,
                    strategy=DEFAULT_STRATEGY,
                    evaluation=VALIDATION_EVALUATION,
                    metric=metric,
                    scores=[scores[metric]],
                    n_folds=1,
                    n_train_rows=len(features),
                    n_eval_rows=len(validation_features),
                )
            )
    return _finalise(rows)


# --------------------------------------------------------------------------- #
# Frames from the saved split (training + validation rows only)
# --------------------------------------------------------------------------- #


def load_validation_frame(indices_path: Path = INDICES_PATH) -> pd.DataFrame:
    """Return the cleaned **validation** frame, selected by saved split labels.

    Only ``split == "validation"`` row indices are selected; the test split is
    never selected, sliced or returned. ``src.split.get_splits`` is deliberately
    **not** used because it materialises the test frame as well, and
    ``src.data.clean_splits`` / ``split_frames_for_verification`` are likewise
    not used. The saved indices are loaded -- never re-created -- so the split is
    the T1.1 split.
    """
    raw = load_raw()
    indices = load_or_create_split_indices(raw, indices_path)
    positions = indices.loc[indices["split"] == "validation", "row_index"].to_numpy()
    if len(positions) == 0:
        raise ModelingError(f"no validation rows in {indices_path}")

    selected = raw.iloc[positions].reset_index(drop=True)
    # Structural re-check on the two columns that make the selection meaningful;
    # these are split labels and identifiers, not model inputs.
    if set(indices.loc[indices["split"] == "validation", "customerID"]) != set(
        selected["customerID"]
    ):
        raise ModelingError("selected validation rows do not match their saved customerIDs")
    return clean_frame(selected)


# --------------------------------------------------------------------------- #
# The full table
# --------------------------------------------------------------------------- #


def build_model_comparison(
    train_frame: pd.DataFrame | None = None,
    validation_frame: pd.DataFrame | None = None,
    *,
    cv: int = CV_FOLDS,
) -> pd.DataFrame:
    """Return the full tidy comparison table: CV on training rows + one validation fold.

    ``train_frame=None`` loads the training rows through
    :func:`src.preprocessing.load_clean_train_frame` (a path that never
    materialises the other splits) and ``validation_frame=None`` loads the
    validation rows through :func:`load_validation_frame`. Passing explicit
    frames lets a caller (or a test) supply rows directly, in which case nothing
    is loaded and no split is touched.

    Rows come back sorted by (evaluation, strategy, model, metric), so the table
    is reproducible and :func:`save_model_comparison` writes identical bytes for
    identical inputs.
    """
    if train_frame is None:
        train_frame = load_clean_train_frame()
    if validation_frame is None:
        validation_frame = load_validation_frame()

    cv_table = cross_validate_models(train_frame, cv=cv)
    validation_table = validation_metrics(train_frame, validation_frame)
    return _finalise(
        pd.concat([cv_table, validation_table], ignore_index=True).to_dict("records")
    )


def save_model_comparison(
    frame: pd.DataFrame,
    path: Path | str = DEFAULT_REPORT_PATH,
) -> Path:
    """Write ``frame`` as CSV with stable rounding; return the written path.

    Score columns are rounded to :data:`REPORT_DECIMALS` decimals and formatted
    with a fixed pattern, and the line terminator is fixed at ``"\\n"``, so the
    same computed table always produces byte-identical output. Nothing is
    appended: the file is the table, one row per (evaluation, strategy, model,
    metric).
    """
    path = Path(path)
    missing = [column for column in COMPARISON_COLUMNS if column not in frame.columns]
    if missing:
        raise ModelingError(f"comparison frame is missing columns: {missing}")
    if frame.empty:
        raise ModelingError("comparison frame is empty")

    to_write = frame.loc[:, list(COMPARISON_COLUMNS)].copy()
    for column, decimals in _DECIMALS.items():
        to_write[column] = to_write[column].astype("float64").round(decimals)
    for column in ("n_folds", "n_train_rows", "n_eval_rows"):
        to_write[column] = to_write[column].astype("int64")
    to_write["model"] = to_write["model"].astype(str)
    to_write["strategy"] = to_write["strategy"].astype(str)
    to_write["evaluation"] = to_write["evaluation"].astype(str)
    to_write["metric"] = to_write["metric"].astype(str)
    to_write["fold_scores"] = to_write["fold_scores"].map(_format_fold_scores)

    path.parent.mkdir(parents=True, exist_ok=True)
    to_write.to_csv(path, index=False, float_format=f"%.{REPORT_DECIMALS}f", lineterminator="\n")
    return path


def main() -> None:
    """Build the comparison from the saved split and write ``reports/model_comparison.csv``."""
    frame = build_model_comparison()
    path = save_model_comparison(frame)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    cv_rows = frame.loc[frame["evaluation"] == CV_EVALUATION]
    print(f"cross-validation: stratified {CV_FOLDS}-fold on training rows only "
          f"(random_state=42), whole pipeline refit per fold")
    print(f"models ({len(MODEL_ORDER)}): {', '.join(MODEL_ORDER)}")
    print(f"metrics ({len(METRIC_ORDER)}): {', '.join(METRIC_ORDER)}; "
          f"threshold {DECISION_THRESHOLD} for "
          f"{', '.join(sorted(THRESHOLDED_METRICS))} (not tuned; T4.2 owns it)")
    print()
    for metric in ("pr_auc", "roc_auc"):
        block = cv_rows.loc[cv_rows["metric"] == metric].set_index("model")
        print(f"CV {metric} (mean ± std over {CV_FOLDS} folds)")
        for model_name in MODEL_ORDER:
            row = block.loc[model_name]
            print(
                f"  {model_name:20s} {row['mean']:.6f} ± {row['std']:.6f}  "
                f"[{row['min']:.6f}, {row['max']:.6f}]  folds: {row['fold_scores']}"
            )
        print()

    print(f"rows written: {len(frame)} "
          f"({len(MODEL_ORDER)} models x {len(METRIC_ORDER)} metrics x "
          f"{len(EVALUATION_ORDER)} evaluations)")
    try:
        shown = path.relative_to(PROJECT_ROOT)
    except ValueError:
        shown = path
    print(f"path: {shown}")
    print(f"sha256: {digest}")


if __name__ == "__main__":
    main()
