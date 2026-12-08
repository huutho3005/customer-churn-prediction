"""Error analysis and the single final test evaluation (T4.4).

Purpose
-------
T4.2 selected a decision threshold on the validation split and designated one
candidate; T4.3 explained which columns that candidate uses. This module answers
the two questions those tasks leave open:

1. **Where does the designated model fail on the validation rows?** A confusion
   count is not an error analysis: :func:`error_analysis` profiles the churners
   the model missed against the churners it reached, the retained customers it
   contacted against the ones it left alone, and it measures calibration by
   predicted-probability decile. It is computed on the **validation split only**
   and reads no test row.
2. **How does the frozen model-and-threshold pair perform on the test split?**
   :func:`evaluate_test` performs the project's **single test-set read**: one fit
   on the training rows, one scoring pass over the test rows, at the
   validation-derived threshold, with no further tuning. It reports the metrics
   pre-registered before that read, bootstrap percentile intervals, the four
   confusion counts, the capacity slice, the dummy floor and the inherited 0.5
   cut, and writes ``reports/final_evaluation.md`` plus two figures. The no-skill
   floor is *derived* from the test prevalence rather than scored, so the test
   rows are passed to ``predict_proba`` exactly once and never re-scored for a
   baseline.

Protocol
--------
* **The threshold is recomputed, never hardcoded.** It comes from
  :func:`src.threshold.select_threshold` applied to the designated candidate's
  *validation* probabilities, exactly as T4.2 did. Nothing in this module stores
  a selected threshold, and :func:`pre_registration_plan` records the provenance
  so the final evaluation cannot silently use a cut tuned on the test rows.
* **One test read, one pass.** :func:`main` is the only function that calls a
  split loader; it materialises the three frames from the saved indices, fits the
  model on the training rows, scores the test rows once and writes the artifacts.
  ``evaluate_test`` issues exactly one ``predict_proba`` call on the test
  features -- the no-skill floor is derived analytically instead of scored, so
  the split is never re-scored for a reference baseline. Every computing function
  takes explicit frames, so a test can call the
  validation half with all loaders monkeypatched to raise, and the AST guard in
  ``tests/test_final_evaluation.py`` enforces that on the source.
* **No leakage.** The model is fitted through
  :func:`src.preprocessing.fit_model_pipeline` on the training rows only; the
  fitted preprocessing fingerprint is asserted equal to a training-only reference
  fit and unchanged across the scoring call; the training and test frames are
  required to be ``customerID``-disjoint.
* **No further tuning.** The hyperparameters are read from the committed
  ``reports/tuning_results.csv`` through :func:`src.evaluation.build_model_specs`;
  no grid, feature, model or threshold is searched here. The bootstrap only
  re-weights the already-scored test rows, with the threshold held fixed.

Bootstrap intervals
-------------------
The four pre-registered metrics (PR-AUC, ROC-AUC, recall, precision) get a
**stratified percentile bootstrap**: each resample draws the observed number of
positives and negatives with replacement from their own class, so both classes
are always present, and every metric is recomputed with the threshold **fixed**
at the validation-derived value. ``n_boot = 2000`` and ``random_state = 42`` make
the interval deterministic; the point estimate comes from the full test sample.
The interval describes the sampling variability of *this* test sample conditional
on the fitted model and the fixed threshold. It is not a confidence interval for
the modelling procedure, and it says nothing about a future period.

Standing limitations
--------------------
Everything here is **retrospective classification on a cross-sectional snapshot**:
the dataset has no signup, snapshot or churn date, so no column is verified to be
recorded before the churn event (0 of 8 availability hypotheses,
``reports/eda.md`` section 7). No result in this module may be described as
forecasting future churn, and no association reported here is causal.

The validation error analysis is **one fold with no confidence interval**: a
segment with a handful of rows is noise, and the profiles are descriptive of the
rows the model was scored on, not of a population. The test estimate is a single
held-out sample; the model family and the threshold were chosen on training CV and
validation data, so the test number is out-of-sample for the *fit* but not for the
*design*, and it carries that selection optimism.

No frozen statistics
--------------------
No score, threshold, prevalence, count or interval bound is stored in this module
and nothing at import time reads or measures data. The module-level constants are
protocol rules (bootstrap budget, seed, interval level, decile count, figure
settings) and names. Measured values live in ``reports/final_evaluation.md`` and
are re-derived by ``tests/test_final_evaluation.py``. The import-time assertions
below are structural (names, orders, vocabulary), never measurements.

Reproducibility
---------------
The report is byte-identical on re-run: no timestamp, fixed six-decimal
formatting, integer counts, deterministic row order and ``\\n`` line endings. The
figures are deterministic in their plotted data, but the PNG bytes are not
claimed to be byte-identical (the encoder may embed version metadata).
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
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from src.data import (  # noqa: E402
    KNOWN_CATEGORIES,
    clean_frame,
    fitted_parameters_fingerprint,
)
from src.evaluation import (  # noqa: E402
    CAPACITY_FRACTION,
    TUNED_MODELS,
    TUNED_PREFIX,
    ValidationPredictions,
    _apply_common_style,
    _capacity_metrics,
    _fixed,
    _md_table,
    _save_figure,
    build_model_specs,
    capacity_count,
    load_tuned_parameters,
    validation_predictions,
)
from src.features import NEW_CUSTOMER_MAX_TENURE  # noqa: E402
from src.modeling import (  # noqa: E402
    DECISION_THRESHOLD,
)
from src.preprocessing import (  # noqa: E402
    build_model_pipeline,
    fit_model_pipeline,
    training_features_and_target,
)
from src.split import (  # noqa: E402
    PROJECT_ROOT,
    TARGET,
    get_splits,
    load_or_create_split_indices,
    load_raw,
)
from src.threshold import (  # noqa: E402
    DESIGNATED_KEY,
    SELECTION_BETA,
    designate_candidate,
    evaluate_at_threshold,
    select_threshold,
)
from src.tuning import build_estimator  # noqa: E402

# --------------------------------------------------------------------------- #
# Protocol constants (rules and names, never measured scores)
# --------------------------------------------------------------------------- #

#: The two figures this task writes, in report order.
FIGURE_FILENAMES: dict[str, str] = {
    "error_analysis": "validation_error_analysis.png",
    "confusion_matrix_test": "confusion_matrix_test.png",
}

#: Deciles used for the calibration table: a protocol choice, not an optimum.
N_CALIBRATION_BINS: int = 10

#: Bootstrap budget and seed. Fixed before the test rows were read.
N_BOOTSTRAP: int = 2000
BOOTSTRAP_RANDOM_STATE: int = 42

#: Two-sided interval level. A rule parameter, not a measurement.
CI_LEVEL: float = 0.95

#: The four metrics that receive a bootstrap interval, in output order. Fixed in
#: advance: adding a metric after seeing the test rows would be post hoc.
BOOTSTRAP_METRICS: tuple[str, ...] = ("pr_auc", "roc_auc", "recall", "precision")

#: Every metric reported at the frozen test operating point, in table order.
REPORTED_TEST_METRICS: tuple[str, ...] = (
    "pr_auc",
    "roc_auc",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "f2",
    "lift_at_10pct",
    "recall_at_10pct",
    "flagged_share",
)

#: Confusion cells, in reading order: reached churners first, then the errors.
CELL_ORDER: tuple[str, ...] = ("TP", "FN", "FP", "TN")

#: Numeric columns summarised per confusion cell (source columns, not encodings).
PROFILE_NUMERIC: tuple[str, ...] = ("tenure", "MonthlyCharges", "TotalCharges")

#: One focus category per categorical column, so "who is missed" is readable.
#: These are documented EDA risk segments used as a fixed display vocabulary, not
#: a measured ranking; every value is validated against
#: :data:`src.data.KNOWN_CATEGORIES` at import time.
PROFILE_FOCUS: dict[str, str] = {
    "Contract": "Month-to-month",
    "InternetService": "Fiber optic",
    "PaymentMethod": "Electronic check",
    "OnlineSecurity": "No",
}

#: Column schemas of the two profile tables and the calibration table.
NUMERIC_PROFILE_COLUMNS: tuple[str, ...] = (
    "cell",
    "n",
    "mean_probability",
    "median_probability",
    "tenure_mean",
    "tenure_median",
    "monthly_charges_mean",
    "total_charges_mean",
)
FOCUS_PROFILE_COLUMNS: tuple[str, ...] = (
    "cell",
    "n",
    "new_customer_share",
) + tuple(f"{column}={value}" for column, value in PROFILE_FOCUS.items())
CALIBRATION_COLUMNS: tuple[str, ...] = (
    "decile",
    "n",
    "mean_predicted",
    "observed_rate",
    "positives",
    "gap",
)
BOOTSTRAP_COLUMNS: tuple[str, ...] = ("metric", "estimate", "low", "high")

#: Where :func:`main` writes the report and the figures.
DEFAULT_REPORT_PATH: Path = PROJECT_ROOT / "reports" / "final_evaluation.md"
DEFAULT_FIGURES_DIR: Path = PROJECT_ROOT / "reports" / "figures"

#: Decimals kept in the written report come from the shared presentation module,
#: so the formatting default and the prose that quotes it cannot drift apart.
from src.reporting import REPORT_DECIMALS  # noqa: E402

#: Figure rendering settings (a rendering rule, not a measurement).
FIGURE_DPI: int = 150

#: Banner templates, so no image can be read as a production claim.
FIGURE_BANNER_TEMPLATE: str = "{split} ({rows:,} rows) - retrospective, not a forecast"

# --------------------------------------------------------------------------- #
# Structural import-time assertions (names, orders, vocabulary only)
# --------------------------------------------------------------------------- #

assert len(FIGURE_FILENAMES) == 2, "T4.4 writes two figures"
assert all(name.endswith(".png") for name in FIGURE_FILENAMES.values())
assert isinstance(N_CALIBRATION_BINS, int) and N_CALIBRATION_BINS >= 2
assert isinstance(N_BOOTSTRAP, int) and N_BOOTSTRAP > 0
assert isinstance(BOOTSTRAP_RANDOM_STATE, int) and BOOTSTRAP_RANDOM_STATE == 42
assert 0 < CI_LEVEL < 1, "the interval level must lie strictly inside (0, 1)"
assert len(BOOTSTRAP_METRICS) == len(set(BOOTSTRAP_METRICS)) == 4
assert set(BOOTSTRAP_METRICS) <= set(REPORTED_TEST_METRICS)
assert len(REPORTED_TEST_METRICS) == len(set(REPORTED_TEST_METRICS))
assert len(CELL_ORDER) == 4 and set(CELL_ORDER) == {"TP", "FN", "FP", "TN"}
assert len(PROFILE_NUMERIC) == len(set(PROFILE_NUMERIC))
assert set(PROFILE_FOCUS) <= set(KNOWN_CATEGORIES), "a focus column is not categorical"
for _column, _value in PROFILE_FOCUS.items():
    assert _value in KNOWN_CATEGORIES[_column], f"{_value!r} is not a known {_column} level"
del _column, _value
assert len(FOCUS_PROFILE_COLUMNS) == 3 + len(PROFILE_FOCUS)
assert len(NUMERIC_PROFILE_COLUMNS) == 8
assert len(CALIBRATION_COLUMNS) == 6
assert DEFAULT_REPORT_PATH.suffix == ".md"
assert isinstance(REPORT_DECIMALS, int) and REPORT_DECIMALS > 0
assert isinstance(FIGURE_DPI, int) and FIGURE_DPI > 0
assert set(TUNED_PREFIX + family for family in ("logistic_regression",)) <= set(TUNED_MODELS)
assert TARGET == "Churn", "the split target column is Churn"


class FinalEvaluationError(ValueError):
    """Raised when a final-evaluation request violates the documented protocol."""


# --------------------------------------------------------------------------- #
# Array and frame validation
# --------------------------------------------------------------------------- #


def _check_arrays(probabilities, target) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return ``(probabilities, labels)`` as flat float/int arrays."""
    scores = np.asarray(probabilities, dtype="float64").ravel()
    labels = np.asarray(target).ravel()
    if scores.shape != labels.shape:
        raise FinalEvaluationError(
            f"probabilities shape {scores.shape} does not match labels shape "
            f"{labels.shape}"
        )
    if scores.size == 0:
        raise FinalEvaluationError("probabilities must not be empty")
    if not np.isfinite(scores).all():
        raise FinalEvaluationError("probabilities contain NaN or infinite values")
    if scores.min() < 0.0 or scores.max() > 1.0:
        raise FinalEvaluationError("probabilities must lie in [0, 1]")
    if not np.isin(labels, (0, 1)).all():
        raise FinalEvaluationError("target must be binary (0/1)")
    encoded = labels.astype("int64")
    if set(np.unique(encoded).tolist()) != {0, 1}:
        raise FinalEvaluationError("target must contain both classes")
    return scores, encoded


def _check_threshold(threshold) -> float:
    """Return ``threshold`` as a float strictly inside ``(0, 1)``."""
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise FinalEvaluationError(
            f"threshold must be a number, got {type(threshold).__name__}"
        )
    value = float(threshold)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise FinalEvaluationError(
            f"threshold must be finite and strictly inside (0, 1), got {value}"
        )
    return value


def _cell_masks(targets, probabilities, threshold) -> dict[str, np.ndarray]:
    """Return the boolean mask of each confusion cell in :data:`CELL_ORDER`."""
    scores, labels = _check_arrays(probabilities, targets)
    predicted = scores >= float(threshold)
    positive = labels == 1
    return {
        "TP": predicted & positive,
        "FN": ~predicted & positive,
        "FP": predicted & ~positive,
        "TN": ~predicted & ~positive,
    }


def capacity_metrics(
    targets,
    probabilities,
    *,
    fraction: float = CAPACITY_FRACTION,
) -> dict[str, float]:
    """Return ``lift_at_10pct`` and ``recall_at_10pct`` via T4.1's helper.

    Reusing :func:`src.evaluation._capacity_metrics` keeps the slice definition
    (``k = round(fraction * n)``, stable descending sort) identical to the one
    ``reports/metrics.md`` documents instead of re-deriving it here.
    """
    scores, labels = _check_arrays(probabilities, targets)
    return dict(_capacity_metrics(labels, scores, fraction=fraction))


# --------------------------------------------------------------------------- #
# Part A: the validation error analysis
# --------------------------------------------------------------------------- #


def _numeric_profile(
    features: pd.DataFrame,
    masks: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """Summarise predicted probability and the numeric columns per cell."""
    rows: list[dict[str, object]] = []
    for cell in CELL_ORDER:
        mask = np.asarray(masks[cell])
        n_rows = int(mask.sum())
        rows.append(
            {
                "cell": cell,
                "n": n_rows,
                "mean_probability": float(
                    features["_probability"].to_numpy(dtype="float64")[mask].mean()
                ),
                "median_probability": float(
                    np.median(
                        features["_probability"].to_numpy(dtype="float64")[mask]
                    )
                ),
                "tenure_mean": float(features.loc[mask, "tenure"].mean()),
                "tenure_median": float(features.loc[mask, "tenure"].median()),
                "monthly_charges_mean": float(
                    features.loc[mask, "MonthlyCharges"].mean()
                ),
                "total_charges_mean": float(features.loc[mask, "TotalCharges"].mean()),
            }
        )
    frame = pd.DataFrame(rows, columns=list(NUMERIC_PROFILE_COLUMNS))
    frame["n"] = frame["n"].astype("int64")
    return frame


def _focus_profile(
    features: pd.DataFrame,
    masks: Mapping[str, np.ndarray],
) -> pd.DataFrame:
    """Share of each cell inside the documented focus segments."""
    new_customer = features["tenure"].to_numpy(dtype="float64") <= NEW_CUSTOMER_MAX_TENURE
    rows: list[dict[str, object]] = []
    for cell in CELL_ORDER:
        mask = np.asarray(masks[cell])
        n_rows = int(mask.sum())
        if n_rows == 0:
            raise FinalEvaluationError(f"cell {cell} is empty; nothing to profile")
        row: dict[str, object] = {
            "cell": cell,
            "n": n_rows,
            "new_customer_share": float((mask & new_customer).sum() / n_rows),
        }
        for column, value in PROFILE_FOCUS.items():
            in_segment = features[column].to_numpy() == value
            row[f"{column}={value}"] = float((mask & in_segment).sum() / n_rows)
        rows.append(row)
    frame = pd.DataFrame(rows, columns=list(FOCUS_PROFILE_COLUMNS))
    frame["n"] = frame["n"].astype("int64")
    return frame


def calibration_table(
    targets,
    probabilities,
    *,
    n_bins: int = N_CALIBRATION_BINS,
) -> pd.DataFrame:
    """Bin the scored rows into equal-count deciles of predicted probability.

    Rows are ranked by ascending predicted probability with a stable sort and
    split into ``n_bins`` contiguous groups (sizes differ by at most one), so the
    table is deterministic and the ``n`` column sums to the scored row count. For
    each decile it reports the mean predicted probability, the observed churn
    rate, the number of churners and the gap between observation and prediction.
    """
    scores, labels = _check_arrays(probabilities, targets)
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)):
        raise FinalEvaluationError(f"n_bins must be an integer, got {type(n_bins).__name__}")
    bins = int(n_bins)
    if bins < 2 or bins > labels.shape[0]:
        raise FinalEvaluationError(
            f"n_bins must lie between 2 and the row count, got {bins}"
        )
    order = np.argsort(scores, kind="stable")
    rows: list[dict[str, object]] = []
    for position, group in enumerate(np.array_split(order, bins), start=1):
        group_scores = scores[group]
        group_labels = labels[group]
        mean_predicted = float(group_scores.mean())
        observed = float(group_labels.mean())
        rows.append(
            {
                "decile": int(position),
                "n": int(group.size),
                "mean_predicted": mean_predicted,
                "observed_rate": observed,
                "positives": int(group_labels.sum()),
                "gap": float(observed - mean_predicted),
            }
        )
    frame = pd.DataFrame(rows, columns=list(CALIBRATION_COLUMNS))
    frame["decile"] = frame["decile"].astype("int64")
    frame["n"] = frame["n"].astype("int64")
    frame["positives"] = frame["positives"].astype("int64")
    return frame


@dataclass(frozen=True)
class ErrorAnalysis:
    """The validation-only error analysis of one frozen model and threshold."""

    model: str
    label: str
    threshold: float
    beta: float
    n_rows: int
    n_positives: int
    prevalence: float
    n_train_rows: int
    counts: dict[str, int]
    flagged: int
    overall: dict[str, float]
    numeric_profile: pd.DataFrame
    focus_profile: pd.DataFrame
    calibration: pd.DataFrame
    probabilities: np.ndarray
    targets: np.ndarray
    selection: dict[str, object]

    def __post_init__(self) -> None:
        if not self.model:
            raise FinalEvaluationError("the analysed model must be named")
        if not 0.0 < self.threshold < 1.0:
            raise FinalEvaluationError("the threshold must lie strictly inside (0, 1)")
        if self.n_rows < 1 or self.n_train_rows < 1:
            raise FinalEvaluationError("row counts must be positive")
        if sum(int(self.counts[cell.lower()]) for cell in CELL_ORDER) != self.n_rows:
            raise FinalEvaluationError("the confusion cells do not sum to the row count")
        if int(self.counts["tp"]) + int(self.counts["fp"]) != self.flagged:
            raise FinalEvaluationError("the flagged count disagrees with TP + FP")
        if int(self.calibration["n"].sum()) != self.n_rows:
            raise FinalEvaluationError("the calibration bins do not cover every row")
        if tuple(self.numeric_profile.columns) != NUMERIC_PROFILE_COLUMNS:
            raise FinalEvaluationError("unexpected numeric profile columns")
        if tuple(self.focus_profile.columns) != FOCUS_PROFILE_COLUMNS:
            raise FinalEvaluationError("unexpected focus profile columns")
        if tuple(self.calibration.columns) != CALIBRATION_COLUMNS:
            raise FinalEvaluationError("unexpected calibration columns")
        if not 0.0 < self.prevalence < 1.0:
            raise FinalEvaluationError("the prevalence must lie strictly inside (0, 1)")
        if np.asarray(self.probabilities).shape != (self.n_rows,):
            raise FinalEvaluationError("the probabilities do not match the row count")
        if np.asarray(self.targets).shape != (self.n_rows,):
            raise FinalEvaluationError("the targets do not match the row count")


def error_analysis(
    validation_frame: pd.DataFrame,
    predictions: ValidationPredictions,
    *,
    model: str,
    threshold: float,
    selection: Mapping[str, object] | None = None,
) -> ErrorAnalysis:
    """Profile the validation errors of ``model`` at ``threshold``.

    ``validation_frame`` is the cleaned validation frame the predictions were
    scored on; it is used for the segment profiles only. ``predictions`` already
    holds one training-only fit per model, so nothing is fitted here and no split
    is loaded. Raises :class:`FinalEvaluationError` if the frame and the
    predictions describe different rows, if the model was not scored, or if the
    threshold is outside ``(0, 1)``.
    """
    if model not in predictions.models:
        raise FinalEvaluationError(
            f"unknown model {model!r}; scored models are {list(predictions.models)}"
        )
    cut = _check_threshold(threshold)
    features, target = training_features_and_target(validation_frame)
    labels = np.asarray(target, dtype="int64")
    if labels.shape[0] != int(predictions.n_eval_rows):
        raise FinalEvaluationError(
            f"the frame has {labels.shape[0]} rows but the predictions cover "
            f"{predictions.n_eval_rows}"
        )
    if not np.array_equal(labels, np.asarray(predictions.targets, dtype="int64")):
        raise FinalEvaluationError(
            "the frame's labels differ from the labels the predictions were scored "
            "against; the profiles would describe different rows"
        )

    probabilities = np.asarray(predictions.probabilities[model], dtype="float64")
    overall = evaluate_at_threshold(
        probabilities, labels, cut, beta=float(SELECTION_BETA)
    )
    capacity = capacity_metrics(labels, probabilities)
    overall.update(capacity)

    masks = _cell_masks(labels, probabilities, cut)
    profile_frame = features.copy()
    profile_frame["_probability"] = probabilities
    numeric = _numeric_profile(profile_frame, masks)
    focus = _focus_profile(profile_frame, masks)
    calibration = calibration_table(labels, probabilities)
    counts = {
        "tn": int(overall["tn"]),
        "fp": int(overall["fp"]),
        "fn": int(overall["fn"]),
        "tp": int(overall["tp"]),
    }
    return ErrorAnalysis(
        model=model,
        label=predictions.labels[model],
        threshold=cut,
        beta=float(SELECTION_BETA),
        n_rows=int(labels.shape[0]),
        n_positives=int(labels.sum()),
        prevalence=float(labels.mean()),
        n_train_rows=int(predictions.n_train_rows),
        counts=counts,
        flagged=int(overall["flagged"]),
        overall={key: float(value) for key, value in overall.items()},
        numeric_profile=numeric,
        focus_profile=focus,
        calibration=calibration,
        probabilities=probabilities,
        targets=labels,
        selection=dict(selection) if selection is not None else {},
    )


def validation_analysis(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    *,
    models: tuple[str, ...] | list[str] = TUNED_MODELS,
) -> tuple[ValidationPredictions, ErrorAnalysis]:
    """Score the T3.5 tuned pipelines on validation and analyse the designated one.

    The designation rule and the threshold are recomputed from the validation
    evidence (:func:`src.threshold.designate_candidate` /
    :func:`src.threshold.select_threshold`); neither is a constant and no test row
    is touched. Returns the scored predictions and the error analysis so a caller
    can reuse the same fits for the report.
    """
    predictions = validation_predictions(
        train_frame, validation_frame, models=models
    )
    decision = designate_candidate(predictions)
    designated = str(decision[DESIGNATED_KEY])
    selection = select_threshold(
        predictions.probabilities[designated], predictions.targets
    )
    analysis = error_analysis(
        validation_frame,
        predictions,
        model=designated,
        threshold=float(selection["threshold"]),
        selection=selection,
    )
    return predictions, analysis


# --------------------------------------------------------------------------- #
# Pre-registration (fixed before the test rows are read)
# --------------------------------------------------------------------------- #


def pre_registration_plan(analysis: ErrorAnalysis) -> dict[str, object]:
    """Return the evaluation plan that was fixed on validation evidence.

    The plan is a pure function of the validation artifacts: the model, the
    threshold and its provenance, the metrics to report, the bootstrap
    specification and the two comparison baselines. It has no test-frame argument
    and records that no test row was read when it was fixed, so the later test
    evaluation can be checked against a plan it could not have influenced.
    """
    if not analysis.selection:
        raise FinalEvaluationError(
            "the plan needs the validation threshold selection recorded in the "
            "analysis; build it with validation_analysis/error_analysis(selection=...)"
        )
    return {
        "model": analysis.model,
        "threshold": float(analysis.threshold),
        "threshold_source": "validation split only",
        "objective": str(analysis.selection.get("objective", "fbeta")),
        "beta": float(analysis.beta),
        "objective_value": float(analysis.selection["objective_value"]),
        "validation_rows": int(analysis.n_rows),
        "validation_prevalence": float(analysis.prevalence),
        "metrics": tuple(REPORTED_TEST_METRICS),
        "bootstrap_metrics": tuple(BOOTSTRAP_METRICS),
        "n_boot": int(N_BOOTSTRAP),
        "random_state": int(BOOTSTRAP_RANDOM_STATE),
        "interval": "percentile",
        "ci_level": float(CI_LEVEL),
        "stratified": True,
        "threshold_fixed": True,
        "baselines": (
            ("dummy_prior", "prior floor (PR-AUC = prevalence, ROC-AUC = 0.5)"),
            (f"threshold_{DECISION_THRESHOLD}", "inherited 0.5 cut"),
        ),
        "test_rows_read": 0,
        "further_tuning": "none",
    }


# --------------------------------------------------------------------------- #
# Part B: the single final test evaluation
# --------------------------------------------------------------------------- #


def _resample_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float,
    metrics: tuple[str, ...],
) -> dict[str, float]:
    """Recompute the requested metrics at a fixed threshold from one sample."""
    predicted = scores >= threshold
    positive = labels == 1
    tp = int(np.count_nonzero(predicted & positive))
    fp = int(np.count_nonzero(predicted & ~positive))
    fn = int(np.count_nonzero(~predicted & positive))
    values: dict[str, float] = {}
    for metric in metrics:
        if metric == "pr_auc":
            values[metric] = float(average_precision_score(labels, scores))
        elif metric == "roc_auc":
            values[metric] = float(roc_auc_score(labels, scores))
        elif metric == "recall":
            values[metric] = float(tp / (tp + fn)) if tp + fn else 0.0
        elif metric == "precision":
            values[metric] = float(tp / (tp + fp)) if tp + fp else 0.0
        else:  # pragma: no cover - guarded by BOOTSTRAP_METRICS
            raise FinalEvaluationError(f"no bootstrap definition for {metric!r}")
    return values


def bootstrap_intervals(
    targets,
    probabilities,
    *,
    threshold: float,
    metrics: tuple[str, ...] = BOOTSTRAP_METRICS,
    n_boot: int = N_BOOTSTRAP,
    random_state: int = BOOTSTRAP_RANDOM_STATE,
) -> pd.DataFrame:
    """Return stratified percentile bootstrap intervals at a fixed threshold.

    Each resample draws ``n_positives`` positives and ``n_negatives`` negatives
    with replacement from their own class, so both classes are present and the
    class balance is preserved. The threshold is **not** re-selected inside a
    resample: it stays at the validation-derived value, so the interval describes
    the sampling variability of the operating point, not of the tuning. The point
    estimate is computed on the full sample with the same code path. Deterministic
    for a fixed ``random_state``.
    """
    scores, labels = _check_arrays(probabilities, targets)
    cut = _check_threshold(threshold)
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)):
        raise FinalEvaluationError(f"n_boot must be an integer, got {type(n_boot).__name__}")
    draws = int(n_boot)
    if draws < 1:
        raise FinalEvaluationError(f"n_boot must be positive, got {draws}")
    if isinstance(random_state, bool) or not isinstance(random_state, (int, np.integer)):
        raise FinalEvaluationError("random_state must be an integer")
    selected = tuple(metrics)
    if not selected or len(set(selected)) != len(selected):
        raise FinalEvaluationError("metrics must be a non-empty unique sequence")
    unknown = [metric for metric in selected if metric not in BOOTSTRAP_METRICS]
    if unknown:
        raise FinalEvaluationError(
            f"no bootstrap definition for {unknown}; expected a subset of "
            f"{list(BOOTSTRAP_METRICS)}"
        )

    positive_positions = np.flatnonzero(labels == 1)
    negative_positions = np.flatnonzero(labels == 0)
    if positive_positions.size == 0 or negative_positions.size == 0:
        raise FinalEvaluationError("both classes must be present to resample")

    generator = np.random.default_rng(int(random_state))
    collected = {metric: np.empty(draws, dtype="float64") for metric in selected}
    for draw in range(draws):
        sample = np.concatenate(
            [
                generator.choice(positive_positions, size=positive_positions.size, replace=True),
                generator.choice(negative_positions, size=negative_positions.size, replace=True),
            ]
        )
        values = _resample_metrics(
            labels[sample], scores[sample], threshold=cut, metrics=selected
        )
        for metric in selected:
            collected[metric][draw] = values[metric]

    estimate = _resample_metrics(labels, scores, threshold=cut, metrics=selected)
    low_quantile = (1.0 - CI_LEVEL) / 2.0 * 100.0
    high_quantile = (1.0 + CI_LEVEL) / 2.0 * 100.0
    rows = [
        {
            "metric": metric,
            "estimate": float(estimate[metric]),
            "low": float(np.percentile(collected[metric], low_quantile)),
            "high": float(np.percentile(collected[metric], high_quantile)),
        }
        for metric in selected
    ]
    return pd.DataFrame(rows, columns=list(BOOTSTRAP_COLUMNS))


@dataclass(frozen=True)
class TestEvaluation:
    """The single test-set evaluation of the frozen model and threshold."""

    model: str
    family: str
    params: dict[str, object]
    params_label: str
    threshold: float
    n_rows: int
    n_positives: int
    prevalence: float
    n_train_rows: int
    counts: dict[str, int]
    flagged: int
    flagged_share: float
    metrics: dict[str, float]
    bootstrap: pd.DataFrame
    at_half: dict[str, object]
    dummy: dict[str, float]
    probabilities: np.ndarray
    targets: np.ndarray
    fingerprint: dict[str, object]

    def __post_init__(self) -> None:
        if not 0.0 < self.threshold < 1.0:
            raise FinalEvaluationError("the threshold must lie strictly inside (0, 1)")
        if sum(int(self.counts[cell.lower()]) for cell in CELL_ORDER) != self.n_rows:
            raise FinalEvaluationError("the confusion cells do not sum to the row count")
        if int(self.counts["tp"]) + int(self.counts["fp"]) != self.flagged:
            raise FinalEvaluationError("the flagged count disagrees with TP + FP")
        if set(BOOTSTRAP_METRICS) - set(self.bootstrap["metric"]):
            raise FinalEvaluationError("a bootstrap metric is missing from the intervals")
        if tuple(self.bootstrap.columns) != BOOTSTRAP_COLUMNS:
            raise FinalEvaluationError("unexpected bootstrap columns")
        if set(REPORTED_TEST_METRICS) - set(self.metrics):
            raise FinalEvaluationError("a reported metric is missing")
        if not 0.0 < self.prevalence < 1.0:
            raise FinalEvaluationError("the prevalence must lie strictly inside (0, 1)")


def evaluate_test(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    *,
    threshold: float,
    model: str,
) -> TestEvaluation:
    """Evaluate the frozen model once on the test rows at ``threshold``.

    The pipeline is fitted on ``train_frame`` only, with the hyperparameters read
    from the committed tuning table; ``test_frame`` is only passed to
    ``predict_proba``. The fitted preprocessing fingerprint is asserted equal to a
    training-only reference fit and unchanged across the scoring call, and the two
    frames must be ``customerID``-disjoint. The dummy floor and the inherited 0.5
    cut are computed from the same scored probabilities, so the comparison cannot
    drift from the headline numbers.
    """
    cut = _check_threshold(threshold)
    if not model.startswith(TUNED_PREFIX):
        raise FinalEvaluationError(
            f"{model!r} is not a T3.5 tuned pipeline; T4.2 designates a tuned model"
        )
    family = model[len(TUNED_PREFIX):]
    tuned = load_tuned_parameters()
    if family not in tuned:
        raise FinalEvaluationError(f"no selected parameters for family {family!r}")
    params = dict(tuned[family])
    specs = build_model_specs(tuned)
    if model not in specs:
        raise FinalEvaluationError(f"no specification was built for {model!r}")

    features, _ = training_features_and_target(train_frame)
    test_features, test_target = training_features_and_target(test_frame)
    if len(test_features) == 0:
        raise FinalEvaluationError("the test frame is empty")
    overlap = set(train_frame["customerID"]) & set(test_frame["customerID"])
    if overlap:
        raise FinalEvaluationError(
            f"{len(overlap)} customer(s) appear in both the training and test frames; "
            "the test score would not be out-of-sample"
        )

    pipeline, _, _ = fit_model_pipeline(
        train_frame, clone(build_estimator(family, params))
    )
    preprocessor = pipeline.named_steps["preprocessor"]
    reference = build_model_pipeline().fit(features)
    reference_fingerprint = fitted_parameters_fingerprint(
        reference.named_steps["preprocessor"]
    )
    if fitted_parameters_fingerprint(preprocessor) != reference_fingerprint:
        raise FinalEvaluationError(
            f"{model}: the preprocessing fitted for the test score differs from a "
            "training-only reference fit; the score would not be out-of-sample"
        )
    before = fitted_parameters_fingerprint(preprocessor)
    probabilities = np.asarray(
        pipeline.predict_proba(test_features)[:, 1], dtype="float64"
    )
    after = fitted_parameters_fingerprint(preprocessor)
    if after != before:
        raise FinalEvaluationError(
            f"{model}: scoring the test rows changed the fitted parameters; the "
            "test rows must only be transformed"
        )

    labels = np.asarray(test_target, dtype="int64")
    operating = evaluate_at_threshold(
        probabilities, labels, cut, beta=float(SELECTION_BETA)
    )
    capacity = capacity_metrics(labels, probabilities)
    metrics = {
        metric: float(operating[metric])
        for metric in ("pr_auc", "roc_auc", "accuracy", "precision", "recall", "f1", "f2")
    }
    metrics.update(capacity)
    metrics["flagged_share"] = float(operating["flagged_share"])

    at_half = evaluate_at_threshold(
        probabilities, labels, float(DECISION_THRESHOLD), beta=float(SELECTION_BETA)
    )

    # The no-skill floor is *derived*, not scored. A prior-only predictor emits one
    # constant probability for every row; for a constant score the average
    # precision equals the positive rate and the ROC-AUC is exactly 0.5. That
    # identity is measured on the validation split in ``reports/metrics.md``, so
    # deriving it here keeps the test split to a **single** ``predict_proba`` call
    # instead of spending a second one on a baseline that cannot influence any
    # choice. A test asserts this function calls ``predict_proba`` exactly once.
    prevalence = float(labels.mean())
    dummy = {"pr_auc": prevalence, "roc_auc": 0.5}

    counts = {
        "tn": int(operating["tn"]),
        "fp": int(operating["fp"]),
        "fn": int(operating["fn"]),
        "tp": int(operating["tp"]),
    }
    return TestEvaluation(
        model=model,
        family=family,
        params=params,
        params_label=str(specs[model].params),
        threshold=cut,
        n_rows=int(labels.shape[0]),
        n_positives=int(labels.sum()),
        prevalence=float(labels.mean()),
        n_train_rows=int(len(features)),
        counts=counts,
        flagged=int(operating["flagged"]),
        flagged_share=float(operating["flagged_share"]),
        metrics=metrics,
        bootstrap=bootstrap_intervals(labels, probabilities, threshold=cut),
        at_half={key: operating_value for key, operating_value in at_half.items()},
        dummy=dummy,
        probabilities=probabilities,
        targets=labels,
        fingerprint=after,
    )


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def _banner(split: str, n_rows: int) -> str:
    """Return the retrospective banner stamped on a figure."""
    return FIGURE_BANNER_TEMPLATE.format(split=split, rows=int(n_rows))


def error_analysis_figure(analysis: ErrorAnalysis):
    """Build the validation error-analysis figure (calibration + missed churners)."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(12.6, 5.2))
    calibration = analysis.calibration
    left.plot(
        [0.0, 1.0],
        [0.0, 1.0],
        color="#444444",
        linestyle="--",
        linewidth=1.0,
        label="Perfect calibration",
    )
    left.plot(
        calibration["mean_predicted"],
        calibration["observed_rate"],
        color="#1F3F66",
        marker="o",
        markersize=5,
        linewidth=1.6,
        label=f"{analysis.label} (10 deciles)",
    )
    left.set_xlim(0.0, 1.0)
    left.set_ylim(0.0, 1.0)
    left.set_xlabel("Mean predicted probability in the decile")
    left.set_ylabel("Observed churn rate in the decile")
    left.set_title("Calibration on validation (equal-count deciles)", fontsize=10)
    left.legend(loc="upper left", fontsize=7.5, frameon=True)
    _apply_common_style(left)

    scores = np.asarray(analysis.probabilities, dtype="float64")
    labels = np.asarray(analysis.targets, dtype="int64")
    predicted = scores >= analysis.threshold
    positive = labels == 1
    cells = {
        "TP": predicted & positive,
        "FN": ~predicted & positive,
    }
    colors = {"TP": "#1F3F66", "FN": "#C0392B"}
    for cell in ("TP", "FN"):
        right.hist(
            scores[cells[cell]],
            bins=20,
            range=(0.0, 1.0),
            color=colors[cell],
            alpha=0.65,
            edgecolor="white",
            linewidth=0.4,
            label=f"{cell} (n={int(cells[cell].sum()):,})",
        )
    right.set_xlabel("Predicted probability")
    right.set_ylabel("Customers")
    right.set_title("Churners reached (TP) vs missed (FN)", fontsize=10)
    right.legend(loc="upper right", fontsize=7.5, frameon=True)
    _apply_common_style(right)

    figure.suptitle(
        "Validation error analysis - "
        + _banner("validation", analysis.n_rows),
        fontsize=10,
    )
    figure.text(
        0.01,
        0.01,
        "Validation rows only; the test split is not used in this figure. "
        "One fold, no confidence interval.",
        fontsize=7,
        color="#555555",
    )
    figure.tight_layout(rect=(0.0, 0.03, 1.0, 0.95))
    return figure


def test_confusion_figure(evaluation: TestEvaluation):
    """Build the test confusion matrix with the floor comparison."""
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(12.0, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )
    matrix = np.asarray(
        [
            [evaluation.counts["tn"], evaluation.counts["fp"]],
            [evaluation.counts["fn"], evaluation.counts["tp"]],
        ],
        dtype="int64",
    )
    left.imshow(matrix, cmap="Blues", vmin=0, vmax=float(matrix.sum()))
    for row in range(2):
        for column in range(2):
            value = int(matrix[row, column])
            share = value / evaluation.n_rows
            left.text(
                column,
                row,
                f"{value:,}\n({share:.1%})",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if value > matrix.sum() * 0.55 else "#222222",
            )
    left.set_xticks([0, 1], ["No churn", "Churn"], fontsize=8)
    left.set_yticks([0, 1], ["No", "Yes"], fontsize=8)
    left.set_xlabel("Predicted", fontsize=9)
    left.set_ylabel("Observed", fontsize=9)
    left.set_title(
        f"Confusion matrix at threshold {evaluation.threshold:.6f}", fontsize=10
    )

    labels = ["PR-AUC", "ROC-AUC"]
    model_values = [evaluation.metrics["pr_auc"], evaluation.metrics["roc_auc"]]
    reference_values = [evaluation.dummy["pr_auc"], evaluation.dummy["roc_auc"]]
    positions = np.arange(len(labels), dtype="float64")
    width = 0.36
    right.bar(
        positions - width / 2,
        model_values,
        width,
        color="#1F3F66",
        label=evaluation.model,
    )
    right.bar(
        positions + width / 2,
        reference_values,
        width,
        color="#8C8C8C",
        label="Dummy prior floor / no skill",
    )
    for position, value in zip(positions - width / 2, model_values):
        right.text(position, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    for position, value in zip(positions + width / 2, reference_values):
        right.text(position, value + 0.01, f"{value:.3f}", ha="center", fontsize=8)
    right.set_xticks(positions, labels)
    right.set_ylim(0.0, 1.0)
    right.set_ylabel("Score")
    right.set_title("Ranking quality against the no-skill references", fontsize=10)
    right.legend(loc="upper left", fontsize=7.5, frameon=True)
    _apply_common_style(right)

    figure.suptitle(
        "Final test evaluation - " + _banner("test", evaluation.n_rows),
        fontsize=10,
    )
    figure.text(
        0.01,
        0.01,
        "Single test-set read at the validation-derived threshold; no further "
        "tuning. Not a forecast.",
        fontsize=7,
        color="#555555",
    )
    figure.tight_layout(rect=(0.0, 0.03, 1.0, 0.95))
    return figure


def write_figures(
    analysis: ErrorAnalysis,
    evaluation: TestEvaluation,
    directory: Path | str = DEFAULT_FIGURES_DIR,
) -> dict[str, Path]:
    """Write the two figures under ``directory`` and return their paths."""
    directory = Path(directory)
    return {
        "error_analysis": _save_figure(
            error_analysis_figure(analysis),
            directory / FIGURE_FILENAMES["error_analysis"],
        ),
        "confusion_matrix_test": _save_figure(
            test_confusion_figure(evaluation),
            directory / FIGURE_FILENAMES["confusion_matrix_test"],
        ),
    }


# --------------------------------------------------------------------------- #
# The written report
# --------------------------------------------------------------------------- #


def _cell_share(value: int, n_rows: int) -> str:
    """Render a cell share at four decimals (a share, not a score)."""
    return _fixed(value / n_rows, 4)


def render_report(
    analysis: ErrorAnalysis,
    evaluation: TestEvaluation,
    plan: Mapping[str, object],
) -> str:
    """Render ``reports/final_evaluation.md`` as a deterministic string.

    Every number comes from ``analysis``, ``evaluation`` or ``plan``; nothing is a
    constant and no timestamp is written, so two renders of the same evidence are
    byte-identical.
    """
    if evaluation.model != analysis.model:
        raise FinalEvaluationError(
            "the report's validation analysis and test evaluation describe different "
            "models"
        )
    if float(evaluation.threshold) != float(analysis.threshold):
        raise FinalEvaluationError(
            "the test evaluation did not use the validation-derived threshold"
        )

    n_val = int(analysis.n_rows)
    n_test = int(evaluation.n_rows)
    n_train = int(evaluation.n_train_rows)
    val_counts = analysis.counts
    test_counts = evaluation.counts
    validation_flagged = int(analysis.flagged)
    test_flagged = int(evaluation.flagged)
    val_prevalence = float(analysis.prevalence)
    test_prevalence = float(evaluation.prevalence)
    validation_capacity = capacity_count(n_val)
    test_capacity = capacity_count(n_test)
    intervals = evaluation.bootstrap.set_index("metric")
    numeric = analysis.numeric_profile.set_index("cell")
    focus = analysis.focus_profile.set_index("cell")

    lines: list[str] = []
    add = lines.append

    add("# Error analysis and final test evaluation (T4.4)")
    add("")
    add(
        "This report closes Phase 4. It reviews the designated candidate's errors "
        "on the **validation split** and then performs the project's **single "
        "test-set read**: the model and the threshold were frozen on training and "
        "validation evidence before that read, so the test numbers below are the "
        "one honest held-out estimate the project has."
    )
    add("")
    add(
        f"> **Scope.** Validation error analysis on **{n_val:,}** rows "
        f"({int(analysis.n_positives):,} churners, prevalence "
        f"{val_prevalence:.6f}); final test evaluation on **{n_test:,}** rows "
        f"({int(evaluation.n_positives):,} churners, prevalence "
        f"{test_prevalence:.6f}). The model is fitted on the **{n_train:,}** "
        "training rows only. The test split is read **once**, scored **once** and "
        "is never used for tuning, feature selection or threshold choice."
    )
    add("")
    add(
        "> **Standing classification.** Retrospective classification on a "
        "cross-sectional snapshot: the dataset has no signup, snapshot or churn "
        "date, so no column is verified to be recorded before the churn event "
        "(0 of 8 availability hypotheses, `reports/eda.md` section 7). Every number "
        "here describes one sample and is **not a forecast** of future churn."
    )
    add("")

    add("## 1. Pre-registration (fixed before the test rows were read)")
    add("")
    add(
        "`pre_registration_plan()` is a pure function of the validation artifacts: "
        "it takes no test frame and records that no test row had been read when it "
        "was fixed. The test evaluation is then checked against this plan, so the "
        "report cannot present a metric, an interval method or a baseline chosen "
        "after the fact."
    )
    add("")
    add(
        _md_table(
            ["item", "value"],
            [
                ["model", f"`{plan['model']}`"],
                ["decision threshold", _fixed(plan["threshold"])],
                [
                    "threshold provenance",
                    f"{plan['threshold_source']}; objective {plan['objective']} "
                    f"(beta = {_fixed(plan['beta'], 1)}), objective value "
                    f"{_fixed(plan['objective_value'])}",
                ],
                [
                    "validation evidence",
                    f"{int(plan['validation_rows']):,} rows, prevalence "
                    f"{_fixed(plan['validation_prevalence'])}",
                ],
                [
                    "test metrics to report",
                    ", ".join(f"`{metric}`" for metric in plan["metrics"]),
                ],
                [
                    "bootstrap",
                    f"{int(plan['n_boot']):,} "
                    f"{'stratified' if plan['stratified'] else 'unstratified'} "
                    f"resamples, `random_state={plan['random_state']}`, threshold "
                    f"{'fixed' if plan['threshold_fixed'] else 're-estimated'}, "
                    f"{plan['interval']} interval at level "
                    f"{_fixed(plan['ci_level'], 2)}",
                ],
                [
                    "bootstrap metrics",
                    ", ".join(f"`{metric}`" for metric in plan["bootstrap_metrics"]),
                ],
                [
                    "comparison baselines",
                    "; ".join(f"`{name}` -- {note}" for name, note in plan["baselines"]),
                ],
                ["test rows read when the plan was fixed", "0"],
                ["further tuning after the plan", "none"],
            ],
        )
    )
    add("")

    add("## 2. Validation error analysis (validation rows only)")
    add("")
    add(
        f"`{analysis.label}` at the validation-derived threshold "
        f"**{analysis.threshold:.6f}**: a customer is flagged when "
        "`probability >= threshold`. The four cells are read as in "
        "`reports/metrics.md`: a missed churner (FN) is a lost customer, a wasted "
        "contact (FP) costs one campaign touch."
    )
    add("")
    add(
        _md_table(
            ["cell", "count", "share of rows", "meaning"],
            [
                ["TP", f"{val_counts['tp']:,}", _cell_share(val_counts["tp"], n_val),
                 "a churner on the contact list"],
                ["FN", f"{val_counts['fn']:,}", _cell_share(val_counts["fn"], n_val),
                 "a missed churner: the customer is lost without an attempt"],
                ["FP", f"{val_counts['fp']:,}", _cell_share(val_counts["fp"], n_val),
                 "contacted but would not have churned: one wasted touch each"],
                ["TN", f"{val_counts['tn']:,}", _cell_share(val_counts["tn"], n_val),
                 "retained and not contacted"],
            ],
        )
    )
    add("")
    add(
        f"At this operating point the model flags **{validation_flagged:,}** of "
        f"{n_val:,} validation rows ({_fixed(analysis.overall['flagged_share'], 4)}), "
        f"reaching {val_counts['tp']:,} churners and missing {val_counts['fn']:,}; "
        f"precision is {_fixed(analysis.overall['precision'])} and recall is "
        f"{_fixed(analysis.overall['recall'])}."
    )
    add("")

    add("### 2.1 Who is reached and who is missed (FN vs TP)")
    add("")
    add(
        _md_table(
            [
                "cell",
                "n",
                "mean predicted probability",
                "median predicted probability",
                "tenure mean (months)",
                "tenure median",
                "MonthlyCharges mean",
                "TotalCharges mean",
            ],
            [
                [
                    cell,
                    f"{int(numeric.loc[cell, 'n']):,}",
                    _fixed(numeric.loc[cell, "mean_probability"]),
                    _fixed(numeric.loc[cell, "median_probability"]),
                    _fixed(numeric.loc[cell, "tenure_mean"], 2),
                    _fixed(numeric.loc[cell, "tenure_median"], 2),
                    _fixed(numeric.loc[cell, "monthly_charges_mean"], 2),
                    _fixed(numeric.loc[cell, "total_charges_mean"], 2),
                ]
                for cell in CELL_ORDER
            ],
        )
    )
    add("")
    fn_mean = float(numeric.loc["FN", "mean_probability"])
    tp_mean = float(numeric.loc["TP", "mean_probability"])
    if fn_mean < tp_mean:
        ranking_sentence = (
            "so on this fold the misses sit lower in the ranking than the churners "
            "the model reached"
        )
    else:
        ranking_sentence = (
            "so on this fold the misses are not lower in the ranking than the "
            "churners the model reached"
        )
    add(
        "**Who is systematically missed.** The missed churners (FN) have a mean "
        f"predicted probability of {_fixed(fn_mean)} against {_fixed(tp_mean)} for "
        f"the churners the model reached, {ranking_sentence}. Their mean tenure is "
        f"{_fixed(numeric.loc['FN', 'tenure_mean'], 2)} months against "
        f"{_fixed(numeric.loc['TP', 'tenure_mean'], 2)} for reached churners, and "
        f"their new-customer share (tenure <= {NEW_CUSTOMER_MAX_TENURE} months) is "
        f"{_fixed(focus.loc['FN', 'new_customer_share'], 4)} against "
        f"{_fixed(focus.loc['TP', 'new_customer_share'], 4)} for the reached "
        "churners. That is a description of this fold, not a property of the "
        "model, and it is the segment-level caveat in section 5."
    )
    add("")

    add("### 2.2 Who is contacted unnecessarily (FP vs TN)")
    add("")
    add(
        _md_table(
            ["cell", "n", "new-customer share"]
            + [f"{column}={value}" for column, value in PROFILE_FOCUS.items()],
            [
                [
                    cell,
                    f"{int(focus.loc[cell, 'n']):,}",
                    _fixed(focus.loc[cell, "new_customer_share"], 4),
                ]
                + [
                    _fixed(focus.loc[cell, f"{column}={value}"], 4)
                    for column, value in PROFILE_FOCUS.items()
                ]
                for cell in CELL_ORDER
            ],
        )
    )
    add("")
    between = all(
        min(float(focus.loc["TN", column]), float(focus.loc["TP", column]))
        <= float(focus.loc["FP", column])
        <= max(float(focus.loc["TN", column]), float(focus.loc["TP", column]))
        for column in FOCUS_PROFILE_COLUMNS[2:]
    )
    composition_sentence = (
        "every FP share in the table lies between the TN and TP shares of the same "
        "segment"
        if between
        else "the FP shares are not uniformly between the TN and TP shares"
    )
    add(
        f"The {val_counts['fp']:,} wasted contacts are not a random slice of the "
        f"retained customers: {composition_sentence}, which is what a probability "
        "ranking produces when the risk segments are shared. Read the shares as "
        "descriptive composition of one fold, not as segment risk estimates."
    )
    add("")

    add("### 2.3 Calibration by predicted-probability decile")
    add("")
    add(
        f"All {n_val:,} validation rows ranked by ascending predicted probability "
        f"and split into {N_CALIBRATION_BINS} equal-count deciles (sizes differ by "
        "at most one row). `gap` is the observed churn rate minus the mean "
        "predicted probability, so a positive gap means the model under-predicts "
        "that decile."
    )
    add("")
    add(
        _md_table(
            ["decile", "rows", "mean predicted", "observed churn rate", "churners", "gap"],
            [
                [
                    str(int(row.decile)),
                    f"{int(row.n):,}",
                    _fixed(row.mean_predicted),
                    _fixed(row.observed_rate),
                    f"{int(row.positives):,}",
                    _fixed(row.gap),
                ]
                for row in analysis.calibration.itertuples(index=False)
            ],
        )
    )
    add("")
    add(
        "The deciles sum to "
        f"{int(analysis.calibration['n'].sum()):,} rows. The table is a "
        "descriptive calibration check on one sample: it does not certify that the "
        "probabilities are calibrated for a campaign budget, and the top decile is "
        "still small enough that its observed rate is noisy."
    )
    add("")

    add("## 3. Final test evaluation (single read)")
    add("")
    add(
        f"One fit on the {n_train:,} training rows, one scoring pass over the "
        f"{n_test:,} test rows, at the **validation-derived** threshold "
        f"{evaluation.threshold:.6f}. The hyperparameters are the committed T3.5 "
        f"selection `{evaluation.params_label}`; nothing was re-tuned, re-selected "
        "or re-thresholded after the test rows were scored."
    )
    add("")
    add("### 3.1 Headline metrics with bootstrap intervals")
    add("")
    add(
        _md_table(
            ["metric", "estimate", "95% interval low", "95% interval high"],
            [
                [
                    f"`{metric}`",
                    _fixed(intervals.loc[metric, "estimate"]),
                    _fixed(intervals.loc[metric, "low"]),
                    _fixed(intervals.loc[metric, "high"]),
                ]
                for metric in BOOTSTRAP_METRICS
            ],
        )
    )
    add("")
    add(
        f"The intervals are a {int(N_BOOTSTRAP):,}-draw stratified percentile "
        "bootstrap of the test rows with the threshold held fixed "
        f"(`random_state={BOOTSTRAP_RANDOM_STATE}`). They describe the sampling "
        "variability of this test sample given the frozen model and threshold; "
        "they are not a confidence interval for the modelling procedure and say "
        "nothing about another period."
    )
    add("")
    add(
        _md_table(
            ["metric", "estimate"],
            [
                [f"`{metric}`", _fixed(evaluation.metrics[metric])]
                for metric in REPORTED_TEST_METRICS
                if metric not in BOOTSTRAP_METRICS
            ],
        )
    )
    add("")
    add(
        "Only the four pre-registered metrics get an interval. Adding an interval "
        "to a metric after seeing the test rows would be post hoc, so the rest are "
        "reported as point estimates."
    )
    add("")

    add("### 3.2 Confusion counts at the frozen threshold")
    add("")
    add(
        _md_table(
            ["cell", "count", "share of rows", "meaning"],
            [
                ["TP", f"{test_counts['tp']:,}", _cell_share(test_counts["tp"], n_test),
                 "a churner on the contact list"],
                ["FN", f"{test_counts['fn']:,}", _cell_share(test_counts["fn"], n_test),
                 "a missed churner"],
                ["FP", f"{test_counts['fp']:,}", _cell_share(test_counts["fp"], n_test),
                 "a wasted contact"],
                ["TN", f"{test_counts['tn']:,}", _cell_share(test_counts["tn"], n_test),
                 "retained and not contacted"],
            ],
        )
    )
    add("")
    add(
        f"The four cells sum to {n_test:,}. The model flags {test_flagged:,} rows "
        f"({_fixed(evaluation.flagged_share, 4)} of the test split), so the "
        "operating point is a broad contact list rather than a short one."
    )
    add("")

    add("### 3.3 Capacity at the fixed 10% slice")
    add("")
    add(
        f"A retention team that can work only the top 10% of rows ranked by "
        f"predicted probability can contact `k = round(0.10 * {n_test:,}) = "
        f"{test_capacity}` test customers. Inside that slice recall is "
        f"{_fixed(evaluation.metrics['recall_at_10pct'])} and lift over a random "
        f"list of the same size is {_fixed(evaluation.metrics['lift_at_10pct'])}. "
        f"On validation the same slice holds {validation_capacity} rows, with "
        f"recall {_fixed(analysis.overall['recall_at_10pct'])} and lift "
        f"{_fixed(analysis.overall['lift_at_10pct'])}. The slice size is a "
        "protocol rule fixed in advance, not an optimum."
    )
    add("")

    add("### 3.4 Dummy floor and the inherited 0.5 cut")
    add("")
    add(
        _md_table(
            ["reference", "PR-AUC", "ROC-AUC"],
            [
                [
                    f"`{evaluation.model}` at {evaluation.threshold:.6f}",
                    _fixed(evaluation.metrics["pr_auc"]),
                    _fixed(evaluation.metrics["roc_auc"]),
                ],
                [
                    "dummy prior (no-skill floor)",
                    _fixed(evaluation.dummy["pr_auc"]),
                    _fixed(evaluation.dummy["roc_auc"]),
                ],
            ],
        )
    )
    add("")
    add(
        f"The dummy floor is the derived no-skill reference: a prior-only "
        f"predictor emits one constant probability, so its PR-AUC is the test "
        f"prevalence ({_fixed(test_prevalence)}) and its ROC-AUC is "
        f"{_fixed(evaluation.dummy['roc_auc'])} by definition -- the identity is "
        f"measured on the validation split in `reports/metrics.md` and derived "
        f"here so the test rows are scored once, not twice. The model's PR-AUC is "
        f"{_fixed(evaluation.metrics['pr_auc'] - evaluation.dummy['pr_auc'])} above "
        "that floor, which is the only way a PR-AUC should be read."
    )
    add("")
    add(
        _md_table(
            ["operating point", "flagged", "precision", "recall", "F1", "F2"],
            [
                [
                    f"validation-derived {evaluation.threshold:.6f}",
                    f"{test_flagged:,}",
                    _fixed(evaluation.metrics["precision"]),
                    _fixed(evaluation.metrics["recall"]),
                    _fixed(evaluation.metrics["f1"]),
                    _fixed(evaluation.metrics["f2"]),
                ],
                [
                    f"inherited {float(DECISION_THRESHOLD):.2f}",
                    f"{int(evaluation.at_half['flagged']):,}",
                    _fixed(evaluation.at_half["precision"]),
                    _fixed(evaluation.at_half["recall"]),
                    _fixed(evaluation.at_half["f1"]),
                    _fixed(evaluation.at_half["f2"]),
                ],
            ],
        )
    )
    add("")
    add(
        "The 0.5 row is the inherited, untuned cut T4.1 reported; it is shown for "
        "continuity and is not a candidate. The difference between the two rows is "
        "a cost trade-off, not an improvement."
    )
    add("")

    add("### 3.5 Validation and test side by side")
    add("")
    add(
        _md_table(
            ["metric", "validation", "test"],
            [
                ["rows", f"{n_val:,}", f"{n_test:,}"],
                ["churners", f"{int(analysis.n_positives):,}", f"{int(evaluation.n_positives):,}"],
                ["prevalence", _fixed(val_prevalence), _fixed(test_prevalence)],
                [
                    "`pr_auc`",
                    _fixed(analysis.overall["pr_auc"]),
                    _fixed(evaluation.metrics["pr_auc"]),
                ],
                [
                    "`roc_auc`",
                    _fixed(analysis.overall["roc_auc"]),
                    _fixed(evaluation.metrics["roc_auc"]),
                ],
                [
                    "`precision`",
                    _fixed(analysis.overall["precision"]),
                    _fixed(evaluation.metrics["precision"]),
                ],
                [
                    "`recall`",
                    _fixed(analysis.overall["recall"]),
                    _fixed(evaluation.metrics["recall"]),
                ],
                [
                    "`f1`",
                    _fixed(analysis.overall["f1"]),
                    _fixed(evaluation.metrics["f1"]),
                ],
                [
                    "`f2`",
                    _fixed(analysis.overall["f2"]),
                    _fixed(evaluation.metrics["f2"]),
                ],
                [
                    "flagged share",
                    _fixed(analysis.overall["flagged_share"], 4),
                    _fixed(evaluation.flagged_share, 4),
                ],
            ],
        )
    )
    add("")
    add(
        "The two splits differ in size and prevalence, so the rate columns are "
        "comparable but a difference of a few thousandths is not evidence. The "
        "validation column is the row set the threshold was chosen on and therefore "
        "carries that selection optimism; the test column is the only estimate "
        "produced without any choice being made on it."
    )
    add("")

    add("## 4. Figures")
    add("")
    add(
        f"- `reports/figures/{FIGURE_FILENAMES['error_analysis']}` -- calibration "
        "by predicted-probability decile and the predicted-probability "
        "distribution of reached (TP) versus missed (FN) churners, on validation."
    )
    add(
        f"- `reports/figures/{FIGURE_FILENAMES['confusion_matrix_test']}` -- the "
        "test confusion matrix at the validation-derived threshold, with the "
        "PR-AUC/ROC-AUC comparison against the no-skill references."
    )
    add("")
    add(
        "Each figure carries the banner "
        f"\"{_banner('validation', n_val)}\" or \"{_banner('test', n_test)}\" and is "
        f"rendered with `dpi={FIGURE_DPI}`, `bbox_inches=\"tight\"` and a fixed "
        "colour per series. The plotted data are deterministic; the PNG bytes are "
        "not claimed to be byte-identical. `reports/figures/*` is git-ignored by a "
        "pre-existing rule, so the figures are reproducible artifacts rather than "
        "versioned files."
    )
    add("")

    add("## 5. Limitations")
    add("")
    add(
        f"- **Single test-set read.** The test split was read once, scored once and "
        "never used to choose anything, so there is no repeated-holdout variance "
        "estimate. The bootstrap intervals describe this sample only."
    )
    add(
        "- **Selection optimism is carried, not removed.** The hyperparameters were "
        "chosen on training CV (T3.5) and the model and threshold on validation "
        "(T4.2), so the test number is out-of-sample for the *fit* but not for the "
        "*design*. Nested CV was not run."
    )
    add(
        "- **Segment-level caveat.** The FN/TP and FP/TN profiles describe one "
        f"{n_val:,}-row validation fold with no confidence interval: a segment "
        "holding a handful of rows is noise, and none of those shares is a "
        "population estimate or a statement about a customer group's risk."
    )
    add(
        "- **Retrospective, not a forecast.** 0 of 8 availability hypotheses are "
        "verified and the dataset is a cross-sectional snapshot, so no number here "
        "is temporal or prospective."
    )
    add(
        "- **No calibration guarantee.** The decile table is descriptive; the "
        "probabilities are used as a ranking and as a fixed cut, not as certified "
        "churn probabilities."
    )
    add(
        "- **No further tuning.** The threshold is frozen, and no model, feature or "
        "hyperparameter is revisited. T5.1/T5.2 own serialising the fitted pipeline "
        "and refactoring, and T5.3 owns the README that quotes these numbers."
    )
    add("")

    add("## 6. Reproducibility")
    add("")
    add("```bash")
    add(".venv/bin/python -m src.final_evaluation")
    add(".venv/bin/pytest -q tests/test_final_evaluation.py")
    add("```")
    add("")
    add(
        "The report is byte-identical on re-run (no timestamp, fixed rounding at "
        f"{REPORT_DECIMALS} decimals, integer counts, deterministic row order). The "
        "threshold is recomputed from the validation rows on every run and is never "
        "stored as a constant."
    )
    add("")
    return "\n".join(lines)


def write_report(
    text: str,
    path: Path | str = DEFAULT_REPORT_PATH,
) -> Path:
    """Write ``text`` as ``reports/final_evaluation.md`` and return the path."""
    path = Path(path)
    if path.suffix != ".md":
        raise FinalEvaluationError(f"the report is markdown, got {path.suffix!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


# --------------------------------------------------------------------------- #
# Entry point: the one place that reads the saved split
# --------------------------------------------------------------------------- #


def main() -> None:
    """Run the error analysis and the single final test evaluation.

    This is the only function in the module that reads the saved split: it
    materialises the three frames once, fits on the training rows, scores the test
    rows once and writes ``reports/final_evaluation.md`` plus the two figures.
    """
    raw = load_raw()
    indices = load_or_create_split_indices(raw)
    train_raw, validation_raw, test_raw = get_splits(raw, indices)
    train_frame = clean_frame(train_raw)
    validation_frame = clean_frame(validation_raw)
    test_frame = clean_frame(test_raw)

    predictions, analysis = validation_analysis(train_frame, validation_frame)
    plan = pre_registration_plan(analysis)
    evaluation = evaluate_test(
        train_frame,
        test_frame,
        threshold=float(plan["threshold"]),
        model=str(plan["model"]),
    )
    text = render_report(analysis, evaluation, plan)
    path = write_report(text)
    figures = write_figures(analysis, evaluation)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    print("validation error analysis")
    print(
        f"  model: {analysis.model} at threshold {analysis.threshold:.6f} "
        f"(validation F2 objective)"
    )
    print(
        f"  rows: {analysis.n_rows:,} ({analysis.n_positives:,} churners); "
        f"TP {analysis.counts['tp']:,} / FN {analysis.counts['fn']:,} / "
        f"FP {analysis.counts['fp']:,} / TN {analysis.counts['tn']:,}"
    )
    print(
        f"  precision {analysis.overall['precision']:.6f}  "
        f"recall {analysis.overall['recall']:.6f}  "
        f"F1 {analysis.overall['f1']:.6f}  F2 {analysis.overall['f2']:.6f}"
    )
    print()
    print("single final test evaluation")
    print(
        f"  rows: {evaluation.n_rows:,} ({evaluation.n_positives:,} churners, "
        f"prevalence {evaluation.prevalence:.6f})"
    )
    print(
        f"  threshold: {evaluation.threshold:.6f} (validation-derived); "
        f"flagged {evaluation.flagged:,} ({evaluation.flagged_share:.4f})"
    )
    print(
        f"  PR-AUC {evaluation.metrics['pr_auc']:.6f}  "
        f"ROC-AUC {evaluation.metrics['roc_auc']:.6f}"
    )
    print(
        f"  precision {evaluation.metrics['precision']:.6f}  "
        f"recall {evaluation.metrics['recall']:.6f}  "
        f"F2 {evaluation.metrics['f2']:.6f}"
    )
    print("  bootstrap intervals (95%, 2000 draws, threshold fixed):")
    for row in evaluation.bootstrap.itertuples(index=False):
        print(
            f"    {row.metric:10s} {row.estimate:.6f} "
            f"[{row.low:.6f}, {row.high:.6f}]"
        )
    print(
        f"  dummy floor: PR-AUC {evaluation.dummy['pr_auc']:.6f}  "
        f"ROC-AUC {evaluation.dummy['roc_auc']:.6f}"
    )
    print()
    print("no further tuning: the model and threshold were frozen on validation")
    try:
        shown = path.relative_to(PROJECT_ROOT)
    except ValueError:  # pragma: no cover - a caller-supplied absolute path
        shown = path
    print(f"report: {shown}")
    for name, figure_path in figures.items():
        print(f"figure: {figure_path.relative_to(PROJECT_ROOT)} ({name})")
    print(f"sha256: {digest}")


if __name__ == "__main__":
    main()
