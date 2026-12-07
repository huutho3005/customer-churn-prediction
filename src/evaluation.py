"""Evaluation metrics and diagnostic plots for the validation split (T4.1).

Purpose
-------
T3.3/T3.4 compared five pre-specified estimators under three imbalance
strategies; T3.5 searched eight hyperparameter candidates per family on
training-only CV. Those modules *measure*; this one decides **how a churn model
should be measured at all**, and produces the evidence for that decision:

* :func:`metric_definitions` -- one row per metric with its definition, why it
  fits a class-imbalanced retention problem, and how it can mislead. It is the
  machine-readable backing of ``reports/metrics.md``, so the written
  justification and the code cannot drift apart.
* :func:`validation_predictions` / :func:`validation_scores` -- the three T3.5
  **tuned** pipelines, the five T3.3 **unweighted** specifications and the dummy
  floor, each fitted **once on the training rows** and scored on the validation
  rows.
* :func:`roc_curve_data`, :func:`precision_recall_curve_data`,
  :func:`confusion_matrix_data` -- raw curve/count arrays, so a test can
  recompute every reported number instead of trusting a figure.
* :func:`plot_roc_curves`, :func:`plot_precision_recall_curves`,
  :func:`plot_confusion_matrices` -- deterministic matplotlib figures.
* :func:`write_metrics_report` -- ``reports/metrics.md``.

Protocol
--------
* **Fit on 4,507 training rows, score 1,127 validation rows, once.** Every model
  is fitted with :func:`src.preprocessing.fit_model_pipeline` on the supplied
  training frame only; the validation frame is only ever passed to
  ``predict_proba``. The fitted-parameter fingerprint
  (:func:`src.data.fitted_parameters_fingerprint`) is asserted equal to a
  training-only reference fit *and* unchanged across the scoring call, so a
  validation row could not have entered the fit. The two frames must be
  ``customerID``-disjoint.
* **The test split is not used here at all.** This module never calls
  ``load_raw``, ``get_splits``, ``load_or_create_split_indices``,
  ``split_frames_for_verification``, ``clean_splits`` or ``describe_splits``; it
  only reads the saved validation selection through
  :func:`src.modeling.load_validation_frame`, and
  ``tests/test_evaluation.py`` enforces that on the source with an AST guard.
  T4.4 owns the single, final test evaluation.
* **Nothing is selected here.** All eight models are reported side by side; no
  winner is declared, no threshold is moved and no hyperparameter is touched.
  The 0.5 cut is inherited from :data:`src.modeling.DECISION_THRESHOLD` and is a
  *description* of an operating point, not a tuned value -- T4.2 owns the
  threshold decision.

Metric justification (this is T4.1's core deliverable)
------------------------------------------------------
The target is imbalanced: 26.5% of the training rows churned (73.5 / 26.5), so a
constant "no churn" prediction already scores 0.735 accuracy while flagging
nobody. That single fact rules out accuracy as a decision metric, because it
cannot separate a useful model from a constant. The operational question is not
"how many rows are labelled correctly" but "which customers, in a capacity-
limited contact list, are most likely to churn", and the metrics are chosen for
that question:

* **PR-AUC (average precision)** is the headline ranking metric. It only looks at
  the positive (churn) class, and its no-skill floor is the prevalence itself,
  so a value can be read as "how much better than a random contact list". That
  is why the dummy floor is reported next to every model: PR-AUC must always be
  read *relative to* its floor, never as a bare number.
* **ROC-AUC** is kept as a threshold-free continuity metric -- it is comparable
  with T3.3/T3.4 and across imbalance strategies -- but it is **not** the
  decision metric. The large retained majority dominates it: a fixed false-
  positive *rate* is a very different absolute number of wasted contacts at a
  26/74 prevalence, and a model can show a strong AUC while the high-score
  region an action actually uses is poor.
* **Precision** prices a wasted contact and **recall** prices a missed churner.
  Both costs are real, they trade off against each other, and neither can be
  read alone.
* **F1** is a compact summary for an operating point where no campaign capacity
  is known; it assumes the two errors cost the same, which is exactly the
  assumption a retention budget does not justify.
* **Capacity metrics** -- ``lift_at_10pct`` and ``recall_at_10pct`` -- are the
  bridge from a ranking to a workflow: a team can only call a fixed slice, so
  the metric is computed inside the top 10% of validation rows ranked by
  predicted probability. ``k = round(0.10 * n_eval_rows)`` (round half up; 113 of
  1,127 rows), a protocol constant fixed before any score was seen, not an
  optimum. Tied probabilities are broken by row order (a stable sort), which is
  deterministic and immaterial for continuous scores.

``reports/metrics.md`` states all of this, plus the confusion-matrix reading:
a missed churner (FN) loses a customer and their future revenue, a wasted
contact (FP) costs one campaign touch, and those are not symmetric.

Reproducibility
---------------
The report is byte-identical on re-run: no timestamp, no dictionary-order
dependence, every number rounded to six decimals. The figures are deterministic
*in their data* -- the curve arrays, the confusion counts and the plotted line
coordinates are reproducible bit-for-bit and the tests assert that -- but the
**PNG bytes are not guaranteed identical**, because matplotlib/the PNG encoder
may embed version metadata. Only the ``.md`` file is claimed to be byte-stable.

No frozen statistics
--------------------
No score, prevalence, AUC, count or percentage is stored in this module and
nothing at import time reads or measures data. The only module-level float
constants are protocol *rules* (:data:`src.modeling.DECISION_THRESHOLD` and
:data:`CAPACITY_FRACTION`). Measured values live in ``reports/metrics.md`` and
are re-derived by ``tests/test_evaluation.py``. The import-time assertions below
are structural (names, orders, coverage), never measurements.

Standing limitation
-------------------
Everything here is **retrospective classification on a cross-sectional
snapshot**. The file has no signup date, no snapshot date and no churn date, so
no column is verified to be recorded before the churn event (0 of 8 availability
hypotheses, ``reports/eda.md`` section 7). The figures are therefore labelled
"validation ... - retrospective, not a forecast" so they cannot be read as a
production or temporal claim. One 1,127-row fold is a single estimate; the tuned
rows inherit the T3.5 selection optimism (the winner was chosen on the folds it
was scored on); no probability calibration is assessed; and the test split
remains untouched for T4.4.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")  # no display, no plt.show(); safe in tests and CI

import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.data import fitted_parameters_fingerprint
from src.modeling import (
    DECISION_THRESHOLD,
    MODEL_ORDER,
    THRESHOLDED_METRICS,
    build_estimators,
    load_validation_frame,
    score_probabilities,
)
from src.preprocessing import (
    build_model_pipeline,
    fit_model_pipeline,
    load_clean_train_frame,
    training_features_and_target,
)
from src.split import PROJECT_ROOT
from src.tuning import (
    BASELINE_PARAMS,
    FAMILIES,
    build_estimator,
    selected_parameters,
)

# --------------------------------------------------------------------------- #
# Protocol constants (names and rules, never measured scores)
# --------------------------------------------------------------------------- #

#: Row roles. ``floor`` is the prior-only reference, ``baseline`` is the T3.3
#: unweighted specification, ``tuned`` is the T3.5 winner of that family.
KIND_FLOOR: str = "floor"
KIND_BASELINE: str = "baseline"
KIND_TUNED: str = "tuned"
MODEL_KINDS: tuple[str, ...] = (KIND_FLOOR, KIND_BASELINE, KIND_TUNED)

#: Prefix of the T3.5 tuned model keys, so a tuned model can never collide with
#: the T3.3 name it extends.
TUNED_PREFIX: str = "tuned_"

#: The T3.5 tuned families, in ``src.tuning.FAMILIES`` order.
TUNED_MODELS: tuple[str, ...] = tuple(TUNED_PREFIX + family for family in FAMILIES)

#: The compared models, paired baseline/tuned so a legend reads as a comparison:
#: every T3.3 specification is followed by the T3.5 winner of the same family.
#: ``extra_trees`` has no tuned counterpart (T3.5 did not search it) and the
#: dummy floor is listed last because it is a reference, not a candidate.
COMPARED_MODELS: tuple[str, ...] = (
    "logistic_regression",
    "tuned_logistic_regression",
    "random_forest",
    "tuned_random_forest",
    "gradient_boosting",
    "tuned_gradient_boosting",
    "extra_trees",
    "dummy_prior",
)

#: Stable display names for the five T3.3 models and the three T3.5 families.
MODEL_LABELS: dict[str, str] = {
    "dummy_prior": "Dummy (prior)",
    "logistic_regression": "Logistic regression (T3.3)",
    "random_forest": "Random forest (T3.3)",
    "gradient_boosting": "Gradient boosting (T3.3)",
    "extra_trees": "Extra trees (T3.3)",
    "tuned_logistic_regression": "Logistic regression (T3.5 tuned)",
    "tuned_random_forest": "Random forest (T3.5 tuned)",
    "tuned_gradient_boosting": "Gradient boosting (T3.5 tuned)",
}

#: Fixed colours and line widths. Baseline/tuned pairs share a hue (light/dark)
#: so the figure is readable without colour being the only cue, and the dummy is
#: neutral grey. A fixed mapping (not a colormap cycle) keeps two runs identical.
MODEL_COLORS: dict[str, str] = {
    "logistic_regression": "#6C9BD2",
    "tuned_logistic_regression": "#1F3F66",
    "random_forest": "#7CC48F",
    "tuned_random_forest": "#2E6B45",
    "gradient_boosting": "#E8A97C",
    "tuned_gradient_boosting": "#9C4A1E",
    "extra_trees": "#8E7CC3",
    "dummy_prior": "#8C8C8C",
}

MODEL_LINEWIDTHS: dict[str, float] = {
    model: (2.2 if model.startswith(TUNED_PREFIX) else 1.4) for model in COMPARED_MODELS
} | {"dummy_prior": 1.4}

#: The compared metrics, threshold-free first, then the label-based ones that
#: read the inherited :data:`src.modeling.DECISION_THRESHOLD`.
EVALUATION_METRICS: tuple[str, ...] = (
    "roc_auc",
    "pr_auc",
    "lift_at_10pct",
    "recall_at_10pct",
    "accuracy",
    "precision",
    "recall",
    "f1",
)

#: Metrics computed without any threshold, i.e. from the ranking alone.
THRESHOLD_FREE_METRICS: frozenset[str] = frozenset(
    {"roc_auc", "pr_auc", "lift_at_10pct", "recall_at_10pct"}
)

#: Metrics reused verbatim from :func:`src.modeling.score_probabilities`, so the
#: T4.1 table agrees with the committed T3.3/T3.4 numbers instead of re-deriving
#: them with a second implementation.
SHARED_METRICS: tuple[str, ...] = (
    "roc_auc",
    "pr_auc",
    "accuracy",
    "precision",
    "recall",
    "f1",
)

#: Fraction of validation rows a capacity-limited campaign can work. A protocol
#: rule chosen before any score was seen (10% is a conventional first slice),
#: **not** an optimum and not a measurement. The metric names encode it
#: (``*_at_10pct``), so changing it means renaming the metrics.
CAPACITY_FRACTION: float = 0.10

#: Tidy schema of a curve-data row bundle (documentation only; the builders
#: return dicts because the arrays have different lengths).
SCORE_COLUMNS: tuple[str, ...] = (
    "model",
    "label",
    "kind",
    "params",
    "n_train_rows",
    "n_eval_rows",
    "metric",
    "threshold_free",
    "threshold",
    "mean",
)

#: Figure file names, in the order the report lists them.
FIGURE_FILENAMES: dict[str, str] = {
    "roc": "roc_curve_validation.png",
    "precision_recall": "precision_recall_curve_validation.png",
    "confusion_matrix": "confusion_matrix_validation.png",
}

#: Model used to walk through the confusion matrix in prose. Chosen **by name**,
#: never by score, so the report cannot be read as declaring a winner.
ILLUSTRATIVE_MODEL: str = "tuned_logistic_regression"

#: Where :func:`main` writes the report and the figures.
DEFAULT_REPORT_PATH: Path = PROJECT_ROOT / "reports" / "metrics.md"
DEFAULT_FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"

#: The committed T3.5 table the tuned hyperparameters are read from.
DEFAULT_TUNING_PATH: Path = PROJECT_ROOT / "reports" / "tuning_results.csv"

#: Figure rendering settings (a rendering rule, not a measurement).
FIGURE_DPI: int = 150

#: Decimals kept in the written report, so a re-run is byte-identical.
REPORT_DECIMALS: int = 6

#: The banner every figure carries, so no image can be read as a production claim.
FIGURE_BANNER_TEMPLATE: str = "validation ({rows:,} rows) - retrospective, not a forecast"

# --------------------------------------------------------------------------- #
# Structural import-time assertions (names, orders, coverage only)
# --------------------------------------------------------------------------- #

assert len(COMPARED_MODELS) == len(set(COMPARED_MODELS)), "COMPARED_MODELS repeats a model"
assert set(COMPARED_MODELS) == set(MODEL_ORDER) | set(TUNED_MODELS), (
    "the compared models must be exactly the five T3.3 models and the three T3.5 families"
)
assert len(MODEL_LABELS) == len(COMPARED_MODELS), "MODEL_LABELS must cover every compared model"
assert set(MODEL_LABELS) == set(COMPARED_MODELS), "MODEL_LABELS and COMPARED_MODELS disagree"
assert len(MODEL_COLORS) == len(COMPARED_MODELS), "MODEL_COLORS must cover every model"
assert set(MODEL_COLORS) == set(COMPARED_MODELS), "MODEL_COLORS and COMPARED_MODELS disagree"
assert set(MODEL_LINEWIDTHS) == set(COMPARED_MODELS), "MODEL_LINEWIDTHS is incomplete"
assert len(EVALUATION_METRICS) == len(set(EVALUATION_METRICS)), "EVALUATION_METRICS repeats"
assert set(THRESHOLDED_METRICS) <= set(EVALUATION_METRICS), (
    "every T3.3 thresholded metric must be reported here too"
)
assert set(EVALUATION_METRICS) - THRESHOLD_FREE_METRICS == set(THRESHOLDED_METRICS), (
    "the threshold-free set must be exactly the complement of the thresholded metrics"
)
assert set(SHARED_METRICS) <= set(EVALUATION_METRICS), "SHARED_METRICS must be a subset"
assert set(EVALUATION_METRICS) - set(SHARED_METRICS) == {
    "lift_at_10pct",
    "recall_at_10pct",
}, "only the capacity metrics are computed here and not in src.modeling"
assert set(FAMILIES) <= set(MODEL_ORDER), "a tuned family has no T3.3 baseline"
assert set(FAMILIES) == set(BASELINE_PARAMS), "BASELINE_PARAMS and FAMILIES disagree"
assert ILLUSTRATIVE_MODEL in COMPARED_MODELS, "the illustrative model must be compared"
assert len(FIGURE_FILENAMES) == 3, "T4.1 writes three figures"
assert all(name.endswith(".png") for name in FIGURE_FILENAMES.values())
assert DEFAULT_REPORT_PATH.suffix == ".md"
assert DEFAULT_TUNING_PATH.suffix == ".csv"
assert isinstance(FIGURE_DPI, int) and FIGURE_DPI > 0
assert isinstance(REPORT_DECIMALS, int) and REPORT_DECIMALS > 0


class EvaluationError(ValueError):
    """Raised when an evaluation request violates the documented protocol."""


# --------------------------------------------------------------------------- #
# Model specifications
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ModelSpec:
    """One compared model: its name, role, hyperparameter label and estimator."""

    name: str
    kind: str
    params: str
    estimator: object


def _render_params(family: str, params: Mapping[str, object]) -> str:
    """Render parameters as ``key=value|key=value`` in the documented grid order.

    The order is the ``PARAM_GRIDS`` order used by ``reports/tuning_results.csv``,
    so a tuned label here is byte-identical to the committed ``params`` string and
    a baseline label lines up token by token with its tuned counterpart.
    """

    def render(value: object) -> str:
        return "None" if value is None else str(value)

    return "|".join(f"{key}={render(params[key])}" for key in params)


def load_tuned_parameters(
    tuning_path: Path | str = DEFAULT_TUNING_PATH,
) -> dict[str, dict[str, object]]:
    """Read the T3.5 selected hyperparameters from the committed tuning report.

    This is a *read of committed evidence*, not a constant: the values track
    ``reports/tuning_results.csv`` and are validated by
    :func:`src.tuning.selected_parameters` (one selected row per family, ranked
    first, on the documented grid). A missing file or malformed table raises
    instead of falling back to guessed defaults.
    """
    path = Path(tuning_path)
    if not path.exists():
        raise EvaluationError(
            f"{path} does not exist; T3.5 owns it, so run "
            "`.venv/bin/python -m src.tuning` before the evaluation"
        )
    table = pd.read_csv(path)
    try:
        return selected_parameters(table)
    except ValueError as error:  # src.tuning.TuningError
        raise EvaluationError(f"{path} cannot be read as a T3.5 result: {error}") from error


def build_model_specs(
    tuned_parameters: Mapping[str, Mapping[str, object]] | None = None,
    *,
    tuning_path: Path | str = DEFAULT_TUNING_PATH,
) -> dict[str, ModelSpec]:
    """Return fresh, **unfitted** specifications for every compared model.

    * ``tuned_*`` -- :func:`src.tuning.build_estimator` on the T3.5 selected
      parameters (read from ``tuning_path`` unless ``tuned_parameters`` is given).
    * the three T3.3 families -- the same factory on
      :data:`src.tuning.BASELINE_PARAMS`, which is *the* T3.3 unweighted
      specification and is asserted equal to :func:`src.modeling.build_estimators`
      by the tests rather than assumed.
    * ``extra_trees`` / ``dummy_prior`` -- :func:`src.modeling.build_estimators`
      directly (T3.5 did not search extra trees; the dummy has nothing to tune).

    Every estimator is a fresh object, so no fitted state can be shared between
    specs. ``random_state=42`` comes from the factories.
    """
    if tuned_parameters is None:
        tuned_parameters = load_tuned_parameters(tuning_path)
    tuned = dict(tuned_parameters)
    if set(tuned) != set(FAMILIES):
        raise EvaluationError(
            f"tuned parameters describe {sorted(tuned)}, expected {list(FAMILIES)}"
        )

    t33 = build_estimators()
    specs: dict[str, ModelSpec] = {}
    for family in FAMILIES:
        baseline_params = dict(BASELINE_PARAMS[family])
        specs[family] = ModelSpec(
            name=family,
            kind=KIND_BASELINE,
            params=_render_params(family, baseline_params),
            estimator=build_estimator(family, baseline_params),
        )
        tuned_name = TUNED_PREFIX + family
        selected = dict(tuned[family])
        specs[tuned_name] = ModelSpec(
            name=tuned_name,
            kind=KIND_TUNED,
            params=_render_params(family, selected),
            estimator=build_estimator(family, selected),
        )

    specs["extra_trees"] = ModelSpec(
        name="extra_trees",
        kind=KIND_BASELINE,
        params="n_estimators=300",
        estimator=t33["extra_trees"],
    )
    specs["dummy_prior"] = ModelSpec(
        name="dummy_prior",
        kind=KIND_FLOOR,
        params="prior",
        estimator=t33["dummy_prior"],
    )
    missing = [name for name in COMPARED_MODELS if name not in specs]
    if missing:  # pragma: no cover - guards the construction above
        raise EvaluationError(f"no specification was built for {missing}")
    # Documented order, so the table and every figure are deterministic.
    return {name: specs[name] for name in COMPARED_MODELS}


def _resolve_models(models) -> tuple[str, ...]:
    """Validate a model selection and return it in the documented order."""
    if models is None:
        return COMPARED_MODELS
    resolved = tuple(models)
    if not resolved:
        raise EvaluationError("models must not be empty")
    if len(set(resolved)) != len(resolved):
        raise EvaluationError(f"models repeats a model: {list(resolved)}")
    unknown = [name for name in resolved if name not in COMPARED_MODELS]
    if unknown:
        raise EvaluationError(
            f"unknown models {sorted(unknown)}; expected a subset of "
            f"{list(COMPARED_MODELS)}"
        )
    return tuple(name for name in COMPARED_MODELS if name in resolved)


# --------------------------------------------------------------------------- #
# Validation predictions (the only fitting path)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ValidationPredictions:
    """Validation-set probabilities, labels and provenance for every model.

    A value object: the probability vectors of one fit per model, the validation
    labels, and the row counts and prevalence actually measured on those rows.
    Everything downstream (metrics, curves, figures, report) reads this object,
    so a number can never be recomputed from a different fit than the one that
    was fingerprinted.
    """

    models: tuple[str, ...]
    probabilities: dict[str, np.ndarray]
    targets: np.ndarray
    kinds: dict[str, str]
    params: dict[str, str]
    labels: dict[str, str]
    fingerprints: dict[str, dict[str, object]]
    n_train_rows: int
    n_eval_rows: int
    threshold: float
    train_prevalence: float
    validation_prevalence: float

    def __post_init__(self) -> None:
        if not self.models:
            raise EvaluationError("no model was scored")
        if set(self.probabilities) != set(self.models):
            raise EvaluationError("probabilities and models disagree")
        if set(self.kinds) != set(self.models):
            raise EvaluationError("kinds and models disagree")
        if set(self.params) != set(self.models):
            raise EvaluationError("params and models disagree")
        if set(self.labels) != set(self.models):
            raise EvaluationError("labels and models disagree")
        if set(self.fingerprints) != set(self.models):
            raise EvaluationError("fingerprints and models disagree")
        targets = np.asarray(self.targets)
        if targets.ndim != 1 or targets.shape[0] != self.n_eval_rows:
            raise EvaluationError("targets do not match n_eval_rows")
        if set(np.unique(targets).tolist()) != {0, 1}:
            raise EvaluationError("the validation labels must contain both classes")
        if not 0.0 < self.threshold < 1.0:
            raise EvaluationError("threshold must lie strictly inside (0, 1)")
        for name, probabilities in self.probabilities.items():
            values = np.asarray(probabilities)
            if values.shape != targets.shape:
                raise EvaluationError(f"{name}: probabilities do not match the labels")
            if not np.isfinite(values).all():
                raise EvaluationError(f"{name}: probabilities contain NaN or inf")
            if values.min() < 0.0 or values.max() > 1.0:
                raise EvaluationError(f"{name}: probabilities must lie in [0, 1]")


def validation_predictions(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    *,
    tuned_parameters: Mapping[str, Mapping[str, object]] | None = None,
    tuning_path: Path | str = DEFAULT_TUNING_PATH,
    models: tuple[str, ...] | list[str] | None = None,
) -> ValidationPredictions:
    """Fit every model on ``train_frame`` only and score ``validation_frame``.

    One fit per model, on the training rows; the validation rows are only
    transformed. For every model the preprocessing fingerprint is asserted equal
    to a fit through the same training-only entry point and unchanged across the
    scoring call, the two frames must be ``customerID``-disjoint, and the
    validation frame is never fitted. No split is loaded here and the test split
    is unreachable: ``train_frame``/``validation_frame`` are explicit arguments.

    ``models`` restricts the comparison (documented order is preserved); the
    default is :data:`COMPARED_MODELS`. Raises :class:`EvaluationError` on any
    protocol violation.
    """
    names = _resolve_models(models)
    specs = build_model_specs(tuned_parameters, tuning_path=tuning_path)

    features, target = training_features_and_target(train_frame)
    validation_features, validation_target = training_features_and_target(
        validation_frame
    )
    if len(validation_features) == 0:
        raise EvaluationError("the validation frame is empty")

    overlap = set(train_frame["customerID"]) & set(validation_frame["customerID"])
    if overlap:
        raise EvaluationError(
            f"{len(overlap)} customer(s) appear in both the training and validation "
            "frames; the validation score would not be out-of-sample"
        )

    reference_pipeline = build_model_pipeline().fit(features)
    reference_fingerprint = fitted_parameters_fingerprint(
        reference_pipeline.named_steps["preprocessor"]
    )

    probabilities: dict[str, np.ndarray] = {}
    fingerprints: dict[str, dict[str, object]] = {}
    for name in names:
        pipeline, _, _ = fit_model_pipeline(train_frame, clone(specs[name].estimator))
        preprocessor = pipeline.named_steps["preprocessor"]
        fingerprint = fitted_parameters_fingerprint(preprocessor)
        if fingerprint != reference_fingerprint:
            raise EvaluationError(
                f"{name}: the preprocessing fitted for scoring differs from a "
                "training-only reference fit; the comparison would not isolate "
                "the estimator"
            )

        before = fitted_parameters_fingerprint(preprocessor)
        scored = pipeline.predict_proba(validation_features)[:, 1]
        if fitted_parameters_fingerprint(preprocessor) != before:
            raise EvaluationError(
                f"{name}: scoring the validation rows changed the fitted "
                "parameters; the validation rows must only be transformed"
            )
        probabilities[name] = np.asarray(scored, dtype="float64")
        fingerprints[name] = fingerprint

    labels = np.asarray(validation_target, dtype="int64")
    return ValidationPredictions(
        models=names,
        probabilities=probabilities,
        targets=labels,
        kinds={name: specs[name].kind for name in names},
        params={name: specs[name].params for name in names},
        labels={name: MODEL_LABELS[name] for name in names},
        fingerprints=fingerprints,
        n_train_rows=int(len(features)),
        n_eval_rows=int(len(labels)),
        threshold=float(DECISION_THRESHOLD),
        train_prevalence=float(np.asarray(target).mean()),
        validation_prevalence=float(labels.mean()),
    )


# --------------------------------------------------------------------------- #
# Metric definitions (the machine-readable justification)
# --------------------------------------------------------------------------- #

#: One row per metric, in :data:`EVALUATION_METRICS` order.
METRIC_DEFINITIONS: tuple[dict[str, object], ...] = (
    {
        "metric": "roc_auc",
        "threshold_free": True,
        "definition": (
            "Probability that a randomly chosen churner is scored above a "
            "randomly chosen retained customer, over every possible threshold."
        ),
        "why_it_fits_churn": (
            "A threshold-free summary of how well the model orders customers by "
            "risk, comparable with the T3.3/T3.4 results and across imbalance "
            "strategies, so it is the continuity metric of the project."
        ),
        "failure_mode": (
            "The retained majority dominates the score: a model can show a strong "
            "AUC while the high-score region a retention team actually works is "
            "poor, and a fixed false-positive rate is a very different absolute "
            "number of wasted contacts at a 26/74 prevalence."
        ),
    },
    {
        "metric": "pr_auc",
        "threshold_free": True,
        "definition": (
            "Average precision: the step-function integral of precision over "
            "recall (sum of precision_i times the recall step at i), computed "
            "from the ranking with no threshold."
        ),
        "why_it_fits_churn": (
            "It measures only the minority class the campaign acts on, and its "
            "no-skill floor is the prevalence itself, so it reads as how much "
            "better than a random contact list the model ranks; that is why it is "
            "the headline ranking metric of the project."
        ),
        "failure_mode": (
            "It is prevalence-dependent, so a value cannot be compared across "
            "populations or time windows with a different base rate; it ignores "
            "true negatives by design, and with a few hundred positives it is "
            "noisy enough that small differences are not evidence."
        ),
    },
    {
        "metric": "lift_at_10pct",
        "threshold_free": True,
        "definition": (
            "Precision inside the top 10 percent of validation rows ranked by "
            "predicted probability, divided by the prevalence; the slice size is "
            "k = round(0.10 * n_eval_rows) rows."
        ),
        "why_it_fits_churn": (
            "A retention team can only contact a capacity-limited slice, so lift "
            "states how many times richer that slice is than a random selection "
            "of the same size, which is the number a campaign plan can budget."
        ),
        "failure_mode": (
            "The 10 percent is a protocol choice, not an optimum: the metric "
            "ignores everything below the cut, is unstable for small k, and "
            "breaks tied probabilities by row order."
        ),
    },
    {
        "metric": "recall_at_10pct",
        "threshold_free": True,
        "definition": (
            "Share of all validation churners captured inside the top 10 percent "
            "of rows ranked by predicted probability (k = round(0.10 * n))."
        ),
        "why_it_fits_churn": (
            "It translates the ranking into campaign coverage at a fixed effort, "
            "which is exactly the question a capacity-constrained retention plan "
            "asks before it books the calls."
        ),
        "failure_mode": (
            "It inherits the arbitrary slice size, can look high while precision "
            "inside the same slice is modest, and is not comparable across "
            "different prevalence without the base rate."
        ),
    },
    {
        "metric": "accuracy",
        "threshold_free": False,
        "definition": (
            "Share of all validation rows whose hard label "
            "(probability >= threshold) equals the observed label."
        ),
        "why_it_fits_churn": (
            "Only as a descriptive denominator: it states how much of the scored "
            "population is called correctly, which is why it is reported and "
            "explicitly rejected as the metric that ranks models for a retention "
            "campaign."
        ),
        "failure_mode": (
            "Under the 73.5/26.5 imbalance a constant 'no churn' prediction "
            "already scores the majority share while flagging nobody, so accuracy "
            "cannot separate a useful contact list from an empty one."
        ),
    },
    {
        "metric": "precision",
        "threshold_free": False,
        "definition": (
            "Of the customers the model flags for contact at the threshold, the "
            "share that actually churned: TP / (TP + FP)."
        ),
        "why_it_fits_churn": (
            "The retention budget is finite and every contact has a cost, so "
            "precision is the hit rate of the list the team actually works and a "
            "low value means most of the campaign is wasted effort."
        ),
        "failure_mode": (
            "It can be pushed to 1.0 by flagging almost nobody, so it must be "
            "read with recall; at a fixed cut it describes one operating point "
            "rather than the ranking quality."
        ),
    },
    {
        "metric": "recall",
        "threshold_free": False,
        "definition": (
            "Of the customers who actually churned, the share the model flags: "
            "TP / (TP + FN)."
        ),
        "why_it_fits_churn": (
            "A missed churner is a lost customer and lost future revenue, so "
            "recall measures how much of the redeemable churn the contact list "
            "actually reaches."
        ),
        "failure_mode": (
            "It can be pushed to 1.0 by flagging everyone, which destroys "
            "precision and overruns any contact capacity, and it says nothing "
            "about how well retained customers are ranked."
        ),
    },
    {
        "metric": "f1",
        "threshold_free": False,
        "definition": (
            "Harmonic mean of precision and recall at the threshold; high only "
            "when both are high."
        ),
        "why_it_fits_churn": (
            "A single compact summary of the two retention costs when no campaign "
            "capacity is known, useful for a quick comparison of operating points."
        ),
        "failure_mode": (
            "It treats a missed churner and a wasted contact as equally costly, "
            "ignores true negatives and the campaign size, and can rank a model "
            "with a worse contact list above a better-ranking one."
        ),
    },
)

assert tuple(row["metric"] for row in METRIC_DEFINITIONS) == EVALUATION_METRICS, (
    "METRIC_DEFINITIONS and EVALUATION_METRICS disagree"
)
assert all(bool(row["threshold_free"]) == (row["metric"] in THRESHOLD_FREE_METRICS) for row in METRIC_DEFINITIONS), (
    "a threshold_free flag disagrees with THRESHOLD_FREE_METRICS"
)
assert all(
    isinstance(row[column], str) and row[column]
    for row in METRIC_DEFINITIONS
    for column in ("definition", "why_it_fits_churn", "failure_mode")
), "every metric needs a non-empty definition, justification and failure mode"


def metric_definitions() -> pd.DataFrame:
    """Return one row per metric: the machine-readable justification table.

    Columns: ``metric``, ``threshold_free`` (bool), ``definition``,
    ``why_it_fits_churn`` (why the metric fits an imbalanced retention problem)
    and ``failure_mode`` (what it can mislead about). Rows follow
    :data:`EVALUATION_METRICS`; a fresh frame is returned on every call, so a
    caller cannot mutate the definitions for anyone else.
    """
    frame = pd.DataFrame(
        [dict(row) for row in METRIC_DEFINITIONS],
        columns=[
            "metric",
            "threshold_free",
            "definition",
            "why_it_fits_churn",
            "failure_mode",
        ],
    )
    frame["threshold_free"] = frame["threshold_free"].astype(bool)
    return frame


# --------------------------------------------------------------------------- #
# Capacity metrics and curve data
# --------------------------------------------------------------------------- #


def capacity_count(n_rows: int, fraction: float = CAPACITY_FRACTION) -> int:
    """Return ``k = round(fraction * n_rows)`` (half up), at least one row.

    The rounding is spelled out because ``k`` is part of the metric definition:
    ``0.10 * 1127 = 112.7`` becomes 113, not 112 (floor) and not 112 or 113
    depending on the platform. It is a protocol rule, not a measurement.
    """
    if n_rows < 1:
        raise EvaluationError(f"n_rows must be positive, got {n_rows}")
    if not 0.0 < fraction <= 1.0:
        raise EvaluationError(f"fraction must lie in (0, 1], got {fraction}")
    return max(1, int(np.floor(fraction * n_rows + 0.5)))


def _capacity_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    *,
    fraction: float = CAPACITY_FRACTION,
) -> dict[str, float]:
    """Compute ``lift_at_10pct`` and ``recall_at_10pct`` (and the slice size).

    Rows are ranked by descending predicted probability with a **stable** sort,
    so tied scores are broken by row order and the result is deterministic. Lift
    is precision inside the slice divided by the prevalence; recall is the
    positive share of the whole validation set found inside the slice.
    """
    labels = np.asarray(targets, dtype="int64")
    scores = np.asarray(probabilities, dtype="float64")
    n_rows = labels.shape[0]
    k = capacity_count(n_rows, fraction)
    ranked = np.argsort(-scores, kind="stable")[:k]
    positives_in_slice = int(labels[ranked].sum())
    total_positives = int(labels.sum())
    prevalence = float(labels.mean())
    if total_positives == 0:  # pragma: no cover - guarded by ValidationPredictions
        raise EvaluationError("recall is undefined without a positive row")
    precision_at_k = positives_in_slice / k
    return {
        "lift_at_10pct": float(precision_at_k / prevalence),
        "recall_at_10pct": float(positives_in_slice / total_positives),
    }


def _probabilities(predictions: ValidationPredictions, model: str) -> np.ndarray:
    """Return the scored probabilities of ``model`` (rejecting an unknown name)."""
    if model not in predictions.probabilities:
        raise EvaluationError(
            f"unknown model {model!r}; scored models are "
            f"{list(predictions.models)}"
        )
    return np.asarray(predictions.probabilities[model], dtype="float64")


def roc_curve_data(
    predictions: ValidationPredictions,
    model: str,
) -> dict[str, object]:
    """Return the raw ROC arrays of ``model`` plus the AUC recomputed from them.

    ``drop_intermediate=False`` keeps every threshold, so
    ``sklearn.metrics.auc(fpr, tpr)`` on the returned arrays equals
    ``roc_auc_score`` (asserted in the tests). Nothing is plotted or rounded.
    """
    probabilities = _probabilities(predictions, model)
    fpr, tpr, thresholds = roc_curve(
        predictions.targets, probabilities, pos_label=1, drop_intermediate=False
    )
    return {
        "model": model,
        "label": predictions.labels[model],
        "fpr": np.asarray(fpr, dtype="float64"),
        "tpr": np.asarray(tpr, dtype="float64"),
        "thresholds": np.asarray(thresholds, dtype="float64"),
        "roc_auc": float(auc(fpr, tpr)),
    }


def precision_recall_curve_data(
    predictions: ValidationPredictions,
    model: str,
    *,
    fraction: float = CAPACITY_FRACTION,
) -> dict[str, object]:
    """Return the raw precision/recall arrays of ``model`` and the PR-AUC.

    The reported ``pr_auc`` is the **step-function integral** of precision over
    recall (``-sum(diff(recall) * precision[:-1])``), which is exactly
    ``sklearn.metrics.average_precision_score`` and is what
    :func:`src.modeling.score_probabilities` reports. The trapezoidal area
    ``auc(recall, precision)`` is returned separately as ``trapezoid_area`` for
    transparency only: it systematically differs from average precision, so the
    tests assert which one matches.
    """
    probabilities = _probabilities(predictions, model)
    labels = np.asarray(predictions.targets, dtype="int64")
    precision, recall, thresholds = precision_recall_curve(
        labels, probabilities, pos_label=1
    )
    precision = np.asarray(precision, dtype="float64")
    recall = np.asarray(recall, dtype="float64")
    # sklearn's uncontroversial definition: the step function integral. recall
    # runs from 1 to 0, so the increments are negative and the sum is negated.
    average_precision = float(-np.sum(np.diff(recall) * precision[:-1]))
    k = capacity_count(int(labels.shape[0]), fraction)
    return {
        "model": model,
        "label": predictions.labels[model],
        "precision": precision,
        "recall": recall,
        "thresholds": np.asarray(thresholds, dtype="float64"),
        "pr_auc": average_precision,
        "trapezoid_area": float(auc(recall, precision)),
        "prevalence": float(labels.mean()),
        "k": k,
        "fraction": float(fraction),
    }


def confusion_matrix_data(
    predictions: ValidationPredictions,
    model: str,
    *,
    threshold: float | None = None,
) -> dict[str, int | float]:
    """Return TN/FP/FN/TP of ``model`` at the inherited decision threshold.

    The threshold defaults to :data:`src.modeling.DECISION_THRESHOLD` (0.5); it is
    a rule parameter, and T4.2 owns the tuned threshold. The counts come from
    ``sklearn.metrics.confusion_matrix`` on the same probabilities the metrics
    read, so a figure and a table can never disagree.
    """
    if threshold is None:
        threshold = predictions.threshold
    labels = np.asarray(predictions.targets, dtype="int64")
    predicted = (_probabilities(predictions, model) >= float(threshold)).astype("int64")
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "model": model,
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "n": int(labels.shape[0]),
    }


# --------------------------------------------------------------------------- #
# The measured validation table
# --------------------------------------------------------------------------- #


def scores_from_predictions(
    predictions: ValidationPredictions,
) -> pd.DataFrame:
    """Return the tidy ``(model, metric)`` validation table from scored predictions.

    One row per (model, metric) with ``model``, ``label``, ``kind``, ``params``,
    ``n_train_rows``, ``n_eval_rows``, ``metric``, ``threshold_free``,
    ``threshold`` and ``mean`` (the single validation value). The six T3.3
    metrics come from :func:`src.modeling.score_probabilities` unchanged, so the
    baseline and dummy rows must agree with ``reports/model_comparison.csv``; the
    two capacity metrics are computed here. Rows follow :data:`COMPARED_MODELS`
    then :data:`EVALUATION_METRICS`; nothing is rounded in memory.
    """
    labels = np.asarray(predictions.targets, dtype="int64")
    rows: list[dict[str, object]] = []
    for name in predictions.models:
        probabilities = _probabilities(predictions, name)
        shared = score_probabilities(
            labels, probabilities, threshold=predictions.threshold
        )
        capacity = _capacity_metrics(labels, probabilities)
        values = {**shared, **capacity}
        for metric in EVALUATION_METRICS:
            rows.append(
                {
                    "model": name,
                    "label": predictions.labels[name],
                    "kind": predictions.kinds[name],
                    "params": predictions.params[name],
                    "n_train_rows": predictions.n_train_rows,
                    "n_eval_rows": predictions.n_eval_rows,
                    "metric": metric,
                    "threshold_free": metric in THRESHOLD_FREE_METRICS,
                    "threshold": predictions.threshold,
                    "mean": float(values[metric]),
                }
            )
    frame = pd.DataFrame(rows, columns=list(SCORE_COLUMNS))
    frame["threshold_free"] = frame["threshold_free"].astype(bool)
    for column in ("model", "label", "kind", "params", "metric"):
        frame[column] = frame[column].astype(str)
    for column in ("n_train_rows", "n_eval_rows"):
        frame[column] = frame[column].astype("int64")
    for column in ("threshold", "mean"):
        frame[column] = frame[column].astype("float64")
    return frame.reset_index(drop=True)


def validation_scores(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    *,
    tuned_parameters: Mapping[str, Mapping[str, object]] | None = None,
    tuning_path: Path | str = DEFAULT_TUNING_PATH,
    models: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Fit on training rows only, score validation rows, return the tidy table.

    Convenience wrapper: :func:`validation_predictions` followed by
    :func:`scores_from_predictions`. Call the two steps separately when the curve
    data or the figures are also needed, so the models are fitted once.
    """
    predictions = validation_predictions(
        train_frame,
        validation_frame,
        tuned_parameters=tuned_parameters,
        tuning_path=tuning_path,
        models=models,
    )
    return scores_from_predictions(predictions)


def _wide_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Pivot the tidy table to one row per model, one column per metric."""
    wide = scores.pivot(index="model", columns="metric", values="mean")
    wide = wide.reindex(index=list(COMPARED_MODELS), columns=list(EVALUATION_METRICS))
    return wide


# --------------------------------------------------------------------------- #
# Figures (builders return the Figure; writers save, close and return the path)
# --------------------------------------------------------------------------- #


def _banner(n_eval_rows: int) -> str:
    """Return the retrospective banner stamped on every figure."""
    return FIGURE_BANNER_TEMPLATE.format(rows=int(n_eval_rows))


def _apply_common_style(axis) -> None:
    """Grid and spine styling, applied identically to every axes."""
    axis.grid(True, color="#DDDDDD", linewidth=0.6, alpha=0.9)
    axis.set_axisbelow(True)
    for spine in ("top", "right"):
        axis.spines[spine].set_visible(False)


def roc_figure(predictions: ValidationPredictions):
    """Build the overlaid ROC figure (one axes, one line per model + no-skill)."""
    figure, axis = plt.subplots(figsize=(7.4, 5.8))
    for name in predictions.models:
        data = roc_curve_data(predictions, name)
        axis.plot(
            data["fpr"],
            data["tpr"],
            color=MODEL_COLORS[name],
            linewidth=MODEL_LINEWIDTHS[name],
            label=f"{predictions.labels[name]} (AUC {data['roc_auc']:.3f})",
        )
    # The no-skill reference: a coin flip ranks a churner above a retained
    # customer half the time, so AUC 0.5 is the diagonal.
    axis.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        color="#444444",
        linestyle="--",
        linewidth=1.0,
        label="No skill (AUC 0.500)",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel("False-positive rate (share of retained customers flagged)")
    axis.set_ylabel("True-positive rate (share of churners caught)")
    axis.set_title(
        "ROC curves - validation, retrospective classification\n" + _banner(predictions.n_eval_rows),
        fontsize=10,
    )
    axis.legend(loc="lower right", fontsize=7.5, frameon=True)
    _apply_common_style(axis)
    figure.text(
        0.01,
        0.01,
        "Fitted on training rows only; the test split was not used.",
        fontsize=7,
        color="#555555",
    )
    figure.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    return figure


def precision_recall_figure(predictions: ValidationPredictions):
    """Build the overlaid precision-recall figure with the prevalence baseline."""
    figure, axis = plt.subplots(figsize=(7.4, 5.8))
    prevalence = float(predictions.validation_prevalence)
    for name in predictions.models:
        data = precision_recall_curve_data(predictions, name)
        axis.plot(
            data["recall"],
            data["precision"],
            color=MODEL_COLORS[name],
            linewidth=MODEL_LINEWIDTHS[name],
            label=f"{predictions.labels[name]} (AP {data['pr_auc']:.3f})",
        )
    # The no-skill floor for average precision is the prevalence itself: a
    # random contact list has precision equal to the base rate at every recall.
    axis.axhline(
        prevalence,
        color="#444444",
        linestyle="--",
        linewidth=1.0,
        label=f"Prevalence floor (AP {prevalence:.3f})",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel("Recall (share of churners the list reaches)")
    axis.set_ylabel("Precision (share of contacted customers who churn)")
    axis.set_title(
        "Precision-recall curves - validation, retrospective classification\n"
        + _banner(predictions.n_eval_rows),
        fontsize=10,
    )
    axis.legend(loc="upper right", fontsize=7.5, frameon=True)
    _apply_common_style(axis)
    figure.text(
        0.01,
        0.01,
        "Average precision is the step-function integral; the test split was not used.",
        fontsize=7,
        color="#555555",
    )
    figure.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    return figure


def confusion_matrix_figure(predictions: ValidationPredictions):
    """Build the grid of confusion matrices at the inherited threshold."""
    models = predictions.models
    n_columns = 4
    n_rows = int(np.ceil(len(models) / n_columns))
    figure, axes = plt.subplots(
        n_rows, n_columns, figsize=(3.3 * n_columns, 3.1 * n_rows), squeeze=False
    )
    flat = axes.ravel()
    for axis, name in zip(flat, models):
        data = confusion_matrix_data(predictions, name)
        matrix = np.asarray(
            [[data["tn"], data["fp"]], [data["fn"], data["tp"]]], dtype="int64"
        )
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=float(matrix.sum()))
        for row in range(2):
            for column in range(2):
                value = int(matrix[row, column])
                share = value / data["n"]
                axis.text(
                    column,
                    row,
                    f"{value:,}\n({share:.1%})",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if value > matrix.sum() * 0.55 else "#222222",
                )
        predicted_positive = data["tp"] + data["fp"]
        precision = data["tp"] / predicted_positive if predicted_positive else 0.0
        actual_positive = data["tp"] + data["fn"]
        recall = data["tp"] / actual_positive if actual_positive else 0.0
        axis.set_xticks([0, 1], ["No churn", "Churn"], fontsize=7)
        axis.set_yticks([0, 1], ["No", "Yes"], fontsize=7)
        axis.set_xlabel("Predicted", fontsize=8)
        axis.set_ylabel("Observed", fontsize=8)
        axis.set_title(
            f"{predictions.labels[name]}\nP {precision:.2f} / R {recall:.2f} at "
            f"{data['threshold']:.2f}",
            fontsize=8,
        )
    for axis in flat[len(models):]:
        axis.axis("off")
    figure.suptitle(
        "Confusion matrices at the inherited 0.5 threshold\n"
        + _banner(predictions.n_eval_rows),
        fontsize=10,
    )
    figure.text(
        0.01,
        0.005,
        "FN = missed churner (lost customer), FP = wasted contact; the two costs "
        "are not symmetric.",
        fontsize=7,
        color="#555555",
    )
    figure.tight_layout(rect=(0.0, 0.03, 1.0, 0.95))
    return figure


def _save_figure(figure, path: Path | str) -> Path:
    """Write ``figure`` as PNG at :data:`FIGURE_DPI`, close it, return the path."""
    path = Path(path)
    if path.suffix != ".png":
        raise EvaluationError(f"figures are PNG, got {path.suffix!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(figure)
    if not path.exists() or path.stat().st_size == 0:
        raise EvaluationError(f"{path} was not written")
    return path


def plot_roc_curves(predictions: ValidationPredictions, path: Path | str) -> Path:
    """Write the ROC figure for every compared model and return its path."""
    return _save_figure(roc_figure(predictions), path)


def plot_precision_recall_curves(
    predictions: ValidationPredictions, path: Path | str
) -> Path:
    """Write the precision-recall figure and return its path."""
    return _save_figure(precision_recall_figure(predictions), path)


def plot_confusion_matrices(
    predictions: ValidationPredictions, path: Path | str
) -> Path:
    """Write the confusion-matrix grid and return its path."""
    return _save_figure(confusion_matrix_figure(predictions), path)


def figure_paths(directory: Path | str = DEFAULT_FIGURES_DIR) -> dict[str, Path]:
    """Return the three figure paths under ``directory``, in report order."""
    directory = Path(directory)
    return {
        key: directory / filename for key, filename in FIGURE_FILENAMES.items()
    }


def write_figures(
    predictions: ValidationPredictions,
    directory: Path | str = DEFAULT_FIGURES_DIR,
) -> dict[str, Path]:
    """Write all three figures and return their paths."""
    paths = figure_paths(directory)
    return {
        "roc": plot_roc_curves(predictions, paths["roc"]),
        "precision_recall": plot_precision_recall_curves(
            predictions, paths["precision_recall"]
        ),
        "confusion_matrix": plot_confusion_matrices(
            predictions, paths["confusion_matrix"]
        ),
    }


# --------------------------------------------------------------------------- #
# The written report
# --------------------------------------------------------------------------- #


def _fixed(value: object, decimals: int = REPORT_DECIMALS) -> str:
    """Format a number with a fixed number of decimals (byte-stable output)."""
    return f"{float(value):.{decimals}f}"


def _md_cell(text: object) -> str:
    """Escape a table cell: a literal ``|`` would end the markdown cell."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a GitHub markdown table from pre-formatted cells."""
    lines = ["| " + " | ".join(_md_cell(cell) for cell in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def render_metrics_report(
    predictions: ValidationPredictions,
    scores: pd.DataFrame | None = None,
    definitions: pd.DataFrame | None = None,
) -> str:
    """Render ``reports/metrics.md`` as a deterministic string.

    Every number comes from ``predictions`` (or ``scores``); nothing is a
    constant, and no timestamp is written, so two renders of the same evidence
    are byte-identical.
    """
    if scores is None:
        scores = scores_from_predictions(predictions)
    if definitions is None:
        definitions = metric_definitions()
    required = ("dummy_prior", ILLUSTRATIVE_MODEL)
    missing = [name for name in required if name not in predictions.models]
    if missing:
        raise EvaluationError(
            f"the report needs {missing} among the scored models: the dummy is the "
            "measured PR-AUC/ROC-AUC floor and the illustrative model carries the "
            "confusion-matrix reading"
        )
    wide = _wide_scores(scores)
    prevalence = float(predictions.validation_prevalence)
    train_prevalence = float(predictions.train_prevalence)
    n_eval = int(predictions.n_eval_rows)
    n_train = int(predictions.n_train_rows)
    k = capacity_count(n_eval)
    illustrative = confusion_matrix_data(predictions, ILLUSTRATIVE_MODEL)
    illustrative_scores = scores.loc[
        scores["model"] == ILLUSTRATIVE_MODEL
    ].set_index("metric")["mean"]
    floor_pr = float(wide.loc["dummy_prior", "pr_auc"])
    floor_roc = float(wide.loc["dummy_prior", "roc_auc"])

    lines: list[str] = []
    add = lines.append

    add("# Evaluation metrics and diagnostic plots (T4.1)")
    add("")
    add(
        "This report fixes **how** a churn model is measured on the validation "
        "split, before any threshold is tuned (T4.2) or any final evaluation is "
        "run (T4.4). It is the written form of the justification encoded in "
        "`src/evaluation.py`; the metric table below is generated from "
        "`metric_definitions()`, so prose and code cannot drift apart."
    )
    add("")
    add("> **Scope.** Validation rows only. Every model was fitted on the "
        f"{n_train:,} training rows and scored once on the {n_eval:,} validation "
        "rows. The **test split is not used anywhere in this report**; T4.4 owns "
        "the single final test evaluation.")
    add("")
    add("> **Standing classification.** Everything here is retrospective "
        "classification on a cross-sectional snapshot. The dataset has no signup, "
        "snapshot or churn date, so no column is verified to be recorded before "
        "the churn event (0 of 8 availability hypotheses, `reports/eda.md` "
        "section 7). These are discrimination numbers on one sample, **not a "
        "forecast** of future churn.")
    add("")

    add("## 1. Protocol")
    add("")
    add(f"- Training rows used for fitting: **{n_train:,}** (churn prevalence "
        f"{train_prevalence:.4f}).")
    add(f"- Validation rows scored: **{n_eval:,}** (churn prevalence "
        f"**{prevalence:.4f}**).")
    add(f"- Models compared: **{len(predictions.models)}** -- the three T3.5 "
        "tuned pipelines, the five T3.3 unweighted specifications and the dummy "
        "prior floor. Tuned and baseline rows are paired by family so the effect "
        "of tuning is readable.")
    add(f"- Decision threshold for the label-based metrics: "
        f"**{predictions.threshold:.2f}**, inherited from "
        "`src.modeling.DECISION_THRESHOLD`. It is **not tuned** here (T4.2 owns "
        "that decision).")
    add("- No model, hyperparameter, feature or threshold is selected by this "
        "report; it is descriptive evidence for the later decisions.")
    add("")

    add("## 2. Why accuracy is rejected")
    add("")
    add(f"Only {train_prevalence:.2%} of the training rows churned, so a constant "
        "'no churn' prediction scores "
        f"{1.0 - train_prevalence:.4f} accuracy while flagging zero customers. "
        "Accuracy therefore cannot tell a useful contact list from an empty one: "
        "it is dominated by the retained majority and it prices a missed churner "
        "and a wasted contact identically. It is reported below only as a "
        "descriptive denominator.")
    add("")

    add("## 3. Why PR-AUC is the headline and ROC-AUC alone flatters")
    add("")
    add("Both AUCs are threshold-free and are reported for every model. They "
        "answer different questions:")
    add("")
    add(f"- **PR-AUC** ignores true negatives by construction and has a measured "
        f"floor equal to the prevalence. The dummy floor here is "
        f"**{floor_pr:.6f}**, which is the validation prevalence "
        f"({prevalence:.6f}); every PR-AUC must be read **relative to that "
        "floor**, never as a bare number. A real model must beat it.")
    add(f"- **ROC-AUC** is dominated by the large retained class: the dummy floor "
        f"is exactly {floor_roc:.6f} (a prior predictor has no ranking), and a "
        "fixed false-positive *rate* corresponds to a very different absolute "
        "number of wasted contacts at this prevalence. A model can therefore look "
        "strong on ROC-AUC while the high-score region a campaign actually works "
        "is weak, which is why ROC-AUC is the continuity metric (it is "
        "comparable with T3.3/T3.4) and not the decision metric.")
    add("")
    add("**Consequence:** the retention decision is read from PR-AUC plus recall "
        "and precision at a worked operating point, with ROC-AUC as a secondary "
        "sanity check. No single number is treated as sufficient.")
    add("")

    add("## 4. Why recall and precision carry the retention cost")
    add("")
    add("The two error types are not symmetric:")
    add("")
    add("- A **missed churner (FN)** is a lost customer and their future revenue. "
        "Recall measures how much of the redeemable churn the contact list "
        "reaches.")
    add("- A **wasted contact (FP)** costs one campaign touch (a call, a discount, "
        "an email). Precision measures the hit rate of the list that is actually "
        "worked.")
    add("")
    add("Neither can be optimised alone: recall rises to 1.0 by flagging "
        "everyone, precision rises to 1.0 by flagging almost nobody. F1 is "
        "reported as a compact summary, but it assumes the two costs are equal, "
        "which a retention budget does not justify.")
    add("")

    add("## 5. Why a capacity metric matters for a contact-list workflow")
    add("")
    add(f"A retention team cannot call every customer, so the ranking is only "
        f"useful if it is good **inside the slice that is worked**. The capacity "
        f"metrics fix that slice at the top 10% of validation rows ranked by "
        f"predicted probability: `k = round(0.10 * {n_eval:,}) = {k}` rows. This "
        "slice size is a protocol rule fixed in advance, not an optimum.")
    add("")
    add("- `lift_at_10pct` = precision inside the slice divided by the "
        "prevalence: how many times richer the worked slice is than contacting "
        "the same number of customers at random.")
    add("- `recall_at_10pct` = share of all churners captured inside the slice: "
        "the coverage of the campaign at that fixed effort.")
    add("")
    add("Tied predicted probabilities are broken by row order with a stable sort, "
        "so the values are deterministic; with continuous scores ties are rare "
        "and the effect is immaterial.")
    add("")
    add(f"A random ranking has lift about 1.0 by construction, and the dummy prior "
        f"row shows the tie-break caveat in practice: it predicts one constant "
        f"probability, so its 'top' slice is arbitrary and its measured lift "
        f"({_fixed(wide.loc['dummy_prior', 'lift_at_10pct'])}) is noise from the "
        "row order, not signal. The capacity metrics are only meaningful for a "
        "model that actually ranks customers.")
    add("")

    add("## 6. Metric definitions")
    add("")
    add(_md_table(
        ["metric", "threshold-free", "definition", "why it fits churn", "failure mode"],
        [
            [
                str(row.metric),
                "yes" if bool(row.threshold_free) else "no",
                str(row.definition),
                str(row.why_it_fits_churn),
                str(row.failure_mode),
            ]
            for row in definitions.itertuples(index=False)
        ],
    ))
    add("")

    add("## 7. Measured validation metrics")
    add("")
    add(f"One fit per model on the {n_train:,} training rows, scored on the "
        f"{n_eval:,} validation rows. All values rounded to "
        f"{REPORT_DECIMALS} decimals; the label-based columns use the inherited "
        f"{predictions.threshold:.2f} threshold.")
    add("")
    add(_md_table(
        ["model", "role", "params"] + [f"`{metric}`" for metric in EVALUATION_METRICS],
        [
            [
                str(name),
                str(predictions.kinds[name]),
                f"`{predictions.params[name]}`",
            ]
            + [_fixed(wide.loc[name, metric]) for metric in EVALUATION_METRICS]
            for name in predictions.models
        ],
    ))
    add("")
    add(f"The dummy floor is the reference for both threshold-free AUCs: its "
        f"PR-AUC is the prevalence ({floor_pr:.6f}) and its ROC-AUC is "
        f"{floor_roc:.6f}.")
    add("")

    add("## 8. Reading a confusion matrix at the inherited threshold")
    add("")
    add(f"Illustration: `{ILLUSTRATIVE_MODEL}` (chosen by name, not by score, so "
        "this cannot be read as selecting a winner).")
    add("")
    add(_md_table(
        ["cell", "count", "share of rows", "meaning"],
        [
            ["TN", f"{illustrative['tn']:,}", _fixed(illustrative["tn"] / n_eval, 4),
             "retained and not contacted"],
            ["FP", f"{illustrative['fp']:,}", _fixed(illustrative["fp"] / n_eval, 4),
             "contacted but would not have churned: one wasted touch each"],
            ["FN", f"{illustrative['fn']:,}", _fixed(illustrative["fn"] / n_eval, 4),
             "a missed churner: the customer is lost without an attempt"],
            ["TP", f"{illustrative['tp']:,}", _fixed(illustrative["tp"] / n_eval, 4),
             "a churner on the contact list"],
        ],
    ))
    add("")
    add(f"The four cells sum to {n_eval:,}. At this operating point precision is "
        f"{_fixed(illustrative_scores['precision'])} and recall is "
        f"{_fixed(illustrative_scores['recall'])}: "
        f"{illustrative['fp']:,} wasted contacts for {illustrative['tp']:,} "
        f"reached churners, while {illustrative['fn']:,} churners are missed. "
        "Moving that balance is exactly what T4.2's threshold choice trades off; "
        "it is not a property of the metric.")
    add("")
    add("One reading caveat belongs here: the illustrative model is the T3.5 "
        "logistic regression with balanced class weights, whose objective pushes "
        "predicted probabilities up. Its 0.5 cut therefore flags far more "
        "customers than the unweighted specification does (T3.4 recorded the same "
        "operating-point shift). The cells describe that probability scale, not a "
        "better ranking, which is why the threshold-free columns above are the "
        "ones used to compare models.")
    add("")

    add("## 9. Threshold caveat")
    add("")
    add(f"The 0.5 cut is inherited, not chosen. It is applied unchanged to every "
        "model so the label-based columns are comparable, but it is not a business "
        "optimum and no campaign capacity was used to pick it. Precision, recall, "
        "F1 and the confusion counts are therefore a **description of one "
        "operating point**, not a verdict on the ranking. **T4.2** owns the "
        "threshold decision on validation probabilities against a documented "
        "objective, and T4.4 owns the final test evaluation.")
    add("")

    add("## 10. Figures")
    add("")
    for key, filename in FIGURE_FILENAMES.items():
        add(f"- `reports/figures/{filename}` -- {_FIGURE_DESCRIPTIONS[key]}")
    add("")
    add("Each figure overlays every compared model, carries the banner "
        f"\"{_banner(n_eval)}\" and is rendered with `dpi={FIGURE_DPI}`, "
        "`bbox_inches=\"tight\"`, a fixed colour per model and no seaborn "
        "randomness. The plotted arrays are reproducible bit-for-bit; the PNG "
        "bytes are not claimed to be byte-identical (the encoder may embed "
        "version metadata).")
    add("")

    add("## 11. Limitations")
    add("")
    add(f"- **One 1,127-row fold.** The validation set is a single sample "
        f"({n_eval:,} rows, {int(round(prevalence * n_eval))} churners). No "
        "confidence interval is computed here, so a small difference between two "
        "models is not evidence.")
    add("- **Selection optimism carried from T3.5.** The tuned hyperparameters "
        "were selected on the same five training folds they were scored on, so the "
        "tuned rows inherit that optimism. Nested CV was not run; these are "
        "descriptive numbers, not an unbiased estimate of the selection "
        "procedure.")
    add("- **0 of 8 availability hypotheses verified.** Feature availability is "
        "argued, never proven, so an association may reflect information recorded "
        "at or after churn. No result here is causal.")
    add("- **Cross-sectional snapshot.** No signup, snapshot or churn date exists, "
        "so nothing is temporal or prospective: these numbers are not a forecast.")
    add("- **No calibration analysis.** Probabilities are treated as a ranking "
        "only; the 0.5 cut assumes they are usable as probabilities, which is "
        "unverified.")
    add("- **The test split was never touched.** No row of it was loaded, "
        "selected or scored by this task; T4.4 owns its single use.")
    add("")

    add("## 12. Reproducibility")
    add("")
    add("```bash")
    add(".venv/bin/python -m src.evaluation")
    add(".venv/bin/pytest -q tests/test_evaluation.py")
    add("```")
    add("")
    add("The report is byte-identical on re-run (no timestamp, fixed rounding at "
        f"{REPORT_DECIMALS} decimals, deterministic model and metric order). "
        "Figures are written to `reports/figures/` and their data arrays are "
        "reproducible; PNG bytes may differ.")
    add("")
    return "\n".join(lines)


_FIGURE_DESCRIPTIONS: dict[str, str] = {
    "roc": (
        "ROC curves for every compared model with the no-skill diagonal "
        "(AUC 0.5). Read it as ranking quality over all thresholds, not as the "
        "campaign's operating point."
    ),
    "precision_recall": (
        "precision-recall curves with the prevalence floor (average precision of "
        "a random contact list). The distance above that floor is the usable "
        "signal."
    ),
    "confusion_matrix": (
        "confusion matrices at the inherited 0.5 threshold, with counts, row "
        "shares and precision/recall per model."
    ),
}


def write_metrics_report(
    predictions: ValidationPredictions,
    scores: pd.DataFrame | None = None,
    *,
    definitions: pd.DataFrame | None = None,
    path: Path | str = DEFAULT_REPORT_PATH,
) -> Path:
    """Render and write ``reports/metrics.md``; return the written path.

    The text is generated only from the measured evidence, so a re-run on the
    same data produces identical bytes (the file is opened with an explicit
    ``\\n`` newline and UTF-8 encoding).
    """
    text = render_metrics_report(predictions, scores, definitions)
    path = Path(path)
    if path.suffix != ".md":
        raise EvaluationError(f"the report is markdown, got {path.suffix!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> None:
    """Fit on the training rows, score validation, write the report and figures."""
    train_frame = load_clean_train_frame()
    validation_frame = load_validation_frame()
    predictions = validation_predictions(train_frame, validation_frame)
    scores = scores_from_predictions(predictions)
    figures = write_figures(predictions)
    report_path = write_metrics_report(predictions, scores)
    digest = hashlib.sha256(report_path.read_bytes()).hexdigest()

    wide = _wide_scores(scores)
    print(
        f"evaluation: {len(predictions.models)} models fitted on "
        f"{predictions.n_train_rows:,} training rows and scored once on "
        f"{predictions.n_eval_rows:,} validation rows"
    )
    print(
        f"threshold: {predictions.threshold:.2f} (inherited; T4.2 owns the tuned "
        "choice); the test split is never loaded"
    )
    print(
        f"validation prevalence (the PR-AUC floor): "
        f"{predictions.validation_prevalence:.6f}; dummy PR-AUC "
        f"{wide.loc['dummy_prior', 'pr_auc']:.6f}, dummy ROC-AUC "
        f"{wide.loc['dummy_prior', 'roc_auc']:.6f}"
    )
    print(
        f"capacity slice: top 10% = {capacity_count(predictions.n_eval_rows)} rows "
        "(protocol rule, not an optimum)"
    )
    print()
    header = f"{'model':34s}" + "".join(f"{metric:>17s}" for metric in EVALUATION_METRICS)
    print(header)
    for name in predictions.models:
        values = "".join(f"{wide.loc[name, metric]:>17.6f}" for metric in EVALUATION_METRICS)
        print(f"{name:34s}{values}")
    print()
    for key, path in figures.items():
        try:
            shown = path.relative_to(PROJECT_ROOT)
        except ValueError:
            shown = path
        print(f"figure: {shown} ({path.stat().st_size:,} bytes)")
    try:
        shown_report = report_path.relative_to(PROJECT_ROOT)
    except ValueError:
        shown_report = report_path
    print(f"\nreport: {shown_report}")
    print(f"sha256: {digest}")
    print("reminder: retrospective classification on a cross-sectional snapshot; "
          "not a forecast. T4.2 owns the threshold, T4.4 the test split.")


if __name__ == "__main__":
    main()
