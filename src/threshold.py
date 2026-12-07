"""Decision-threshold selection on validation data (T4.2).

Purpose
-------
T4.1 fixed *how* a churn model is measured and left the decision threshold at the
inherited 0.5, explicitly declaring it "a description of one operating point, not
a tuned value". This module answers the question that left open: **at which cut
should the contact list be drawn?** It selects one threshold per model from the
predicted probabilities on the **1,127 validation rows**, against a pre-specified
objective, and writes ``reports/threshold_analysis.md`` plus the evidence curve
``reports/threshold_curve.csv``.

The documented objective
------------------------
The threshold is the one that maximises **F-beta with beta = 2**
(:data:`SELECTION_BETA`, i.e. ``sklearn.metrics.fbeta_score(beta=2)``) on the
churn class:

    F_beta = (1 + beta^2) * TP / ((1 + beta^2) * TP + beta^2 * FN + FP)

so with ``beta = 2`` a **false negative is weighted four times as heavily as a
false positive** in the squared cost term and recall is weighted twice as heavily
as precision. The justification is the one ``reports/metrics.md`` section 4
already records and this task only applies:

* a **missed churner (FN)** is a lost customer plus their future revenue;
* a **wasted contact (FP)** costs one campaign touch (a call, a discount, an
  email).

A missed customer is worth more than a wasted touch, so the two errors are not
symmetric and F1's implicit 1:1 pricing is the wrong default for a retention
budget. ``beta = 2`` is the smallest conventional value that expresses
"recall matters roughly twice as much", and it is **fixed in advance**: it was
chosen from that cost argument before the validation curve was computed, no other
beta was tried, and beta is not tuned on any data. The value is a **rule
parameter of the campaign**, not a measured statistic -- exactly like the 0.5 it
replaces, only better argued.

Precision, recall, F1, F2, the four confusion counts and the flagged-row count are
computed and reported at **every** candidate threshold (``threshold_curve``), so
the reader can see the whole trade-off the objective collapses into one number,
including the campaign capacity of the chosen operating point as a share of the
1,127 validation rows.

Search method
-------------
:func:`threshold_grid` is the candidate set: **every distinct observed predicted
probability union every point of a 0.001 lattice on [0, 1]**, deduplicated and
sorted. The search is therefore *exhaustive over a documented finite set*: no
optimiser, no start point, no step size that could stop early or depend on
initialisation, and no possibility of missing a cut that a different starting
guess would have found. A 0.001 lattice cannot resolve a threshold more finely
than the data warrants, and it is deterministic.

Tie-breaking
------------
On an **exact** F2 tie the **larger** threshold wins. Two thresholds that produce
the identical confusion matrix have the identical objective value, so the choice
is not about the metric: the larger cut contacts fewer customers for the same
measured benefit, which is cheaper for the campaign and less intrusive for the
customers. The rule is applied mechanically (``max`` over the tied thresholds),
never by inspecting which model "looks better".

Which model gets the headline threshold
---------------------------------------
Every compared model gets its own selected threshold and is reported, but exactly
one is the **``designated_candidate``** for T4.4. The rule is pre-specified and
uses validation data only (never the test split) and re-tunes nothing:

1. the candidate pool is the **three T3.5 tuned pipelines** (``tuned_*``), i.e.
   the configurations T3.5 already committed; the five T3.3 specifications and
   the dummy floor are reported for context, not as candidates;
2. rank the pool by **validation PR-AUC** (threshold-free, so the ranking does not
   depend on the threshold this module is choosing);
3. the yardstick for "a real difference" is **one fold standard deviation** of the
   best family's selected PR-AUC, read from the committed
   ``reports/tuning_results.csv`` (a training-CV spread, deliberately generous
   when applied to a validation difference);
4. among the pool models whose validation PR-AUC is **within that band** of the
   best, take the **structurally simplest** family -- the documented parsimony
   order :data:`PARSIMONY_ORDER` is logistic regression (one linear function of
   the 45 preprocessed columns) < gradient boosting (100 shallow depth-2 trees)
   < random forest (300 depth-8 bagged trees).

The result is called the ``designated_candidate``, never the "final model":
T4.4 owns the final evaluation, and calling it final here would smuggle a
decision past the acceptance criteria.

Why validation is the right place for this choice
-------------------------------------------------
The threshold is a *decision rule*, not a fitted parameter: it consumes
out-of-sample scores and a cost ratio, so it must be chosen on data the model was
not fitted on. The validation split is exactly that -- every model here is fitted
once on the 4,507 training rows and only *scored* on the 1,127 validation rows
(through :func:`src.evaluation.validation_predictions`, whose fitted-parameter
fingerprint is asserted equal to a training-only reference fit and unchanged
across the scoring call). Choosing on training-fit scores would pick the cut that
best memorises the training rows, which is not an operating point; the test split
would be worse still, because a threshold tuned there would make the later test
report a self-fulfilling number.

No test-set use
---------------
This module never calls ``load_raw``, ``get_splits``,
``load_or_create_split_indices``, ``split_frames_for_verification``,
``clean_splits`` or ``describe_splits``; it reads validation rows only through
:func:`src.modeling.load_validation_frame`, exactly like ``src/evaluation.py``,
and ``tests/test_threshold.py`` enforces that on the source with an AST guard.
No test row is loaded, selected or scored by this task.

Standing limitations
--------------------
* **One 1,127-row validation fold.** The selected threshold is a single noisy
  estimate: no confidence interval is computed, and a difference of one or two
  contacts between neighbouring candidates is not evidence.
* **The validation split is now spent** for threshold selection. T4.1 already
  used it to report metrics and this task now *chooses* on it, so any further
  change judged on these rows (a new model, a new feature, another beta, a
  different tie-break) re-uses the same evidence and inherits its optimism.
  T4.4 must therefore evaluate the designated candidate plus this threshold
  **once** on the test split, with no further tuning on validation or test.
* **The test split stays untouched here**; T4.4 owns its single, final use.
* **Retrospective classification, not a forecast.** The dataset is a
  cross-sectional snapshot with no signup, snapshot or churn date, so no column
  is verified to be recorded before the churn event (0 of 8 availability
  hypotheses verified, ``reports/eda.md`` section 7). A threshold chosen on this
  sample is a within-sample operating point and cannot be described as
  forecasting future churn.
* **No calibration analysis.** The threshold is a cut on each model's own
  probability scale, and the scales differ (balanced class weights push
  probabilities up, T3.4), which is why every model gets its own threshold and
  the thresholds are **not** comparable across models.
* **F2 encodes an assumed cost ratio**, not a measured one. A different campaign
  budget implies a different threshold: a threshold is a property of the
  campaign's cost ratio, not of the model.

No frozen statistics
--------------------
No measured score and no measured threshold is stored in this module: the chosen
threshold is *computed* every run, and the persisted artifacts are the report and
the curve CSV. The only module-level float constants are documented **rule
parameters** -- :data:`src.modeling.DECISION_THRESHOLD` (the inherited default
this task compares against), :data:`SELECTION_BETA` and :data:`GRID_STEP` -- and
nothing at import time reads or measures data. Measured values live in
``reports/threshold_analysis.md`` / ``reports/threshold_curve.csv`` and are
pinned by ``tests/test_threshold.py``. The import-time assertions below are
structural (names, orders, membership), never measurements.

Reproducibility
---------------
The report and the curve CSV are byte-identical on re-run: no timestamp, no
dictionary-order dependence, six decimals for scores, integer counts, ``\\n`` line
endings.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.evaluation import (
    CAPACITY_FRACTION,
    COMPARED_MODELS,
    MODEL_LABELS,
    TUNED_MODELS,
    TUNED_PREFIX,
    ValidationPredictions,
    capacity_count,
    validation_predictions,
)
from src.modeling import DECISION_THRESHOLD, load_validation_frame, score_probabilities
from src.preprocessing import load_clean_train_frame
from src.split import PROJECT_ROOT
from src.tuning import FAMILIES, selected_parameters

# --------------------------------------------------------------------------- #
# Protocol constants (rules and names, never measured scores)
# --------------------------------------------------------------------------- #

#: The documented objective: F-beta on the churn class. A name, not a value.
OBJECTIVE: str = "fbeta"

#: beta = 2 -- recall is weighted twice as heavily as precision because a missed
#: churner (lost customer + future revenue) costs more than one wasted campaign
#: touch. A **rule parameter of the campaign**, fixed before any curve was
#: computed and never tuned. See the module docstring.
SELECTION_BETA: float = 2.0

#: Candidate-grid resolution. An exhaustive 0.001 lattice on [0, 1] is
#: deterministic, cannot get stuck and cannot miss a cut; it is a rule, not a
#: measurement.
GRID_STEP: float = 0.001

#: Decimals the lattice is rounded to, so ``k * step`` is an exact lattice value
#: (``0.043`` rather than ``0.043000000000000003``).
GRID_DECIMALS: int = 6

#: Tie-break rule name, recorded in the selection result and the report.
TIE_BREAK_RULE: str = "larger_threshold"

#: How many fold standard deviations define "within noise" for the designation
#: rule. One, i.e. a difference smaller than the best family's own fold-to-fold
#: PR-AUC variation is not treated as evidence. An integer rule, not a score.
DESIGNATION_BAND_FOLD_STDS: int = 1

#: Structural complexity order used by the designation rule (simplest first):
#: one linear function < a shallow boosted ensemble < a large bagged ensemble.
PARSIMONY_ORDER: tuple[str, ...] = (
    "logistic_regression",
    "gradient_boosting",
    "random_forest",
)

#: The designation candidate pool: the T3.5 tuned pipelines, in T3.5 family order.
#: The T3.3 specifications and the dummy floor are reported but never candidates.
DESIGNATED_POOL: tuple[str, ...] = TUNED_MODELS

#: Key the report uses for the one model T4.4 must evaluate.
DESIGNATED_KEY: str = "designated_candidate"

#: One row per model at its own selected threshold, in output order.
MODEL_THRESHOLD_COLUMNS: tuple[str, ...] = (
    "model",
    "label",
    "kind",
    "designated",
    "n_eval_rows",
    "threshold",
    "beta",
    "objective",
    "objective_value",
    "flagged",
    "flagged_share",
    "tn",
    "fp",
    "fn",
    "tp",
    "precision",
    "recall",
    "f1",
    "f2",
    "pr_auc",
    "roc_auc",
)

#: One row per candidate threshold in :func:`threshold_curve`.
CURVE_COLUMNS: tuple[str, ...] = (
    "threshold",
    "flagged",
    "flagged_share",
    "tn",
    "fp",
    "fn",
    "tp",
    "precision",
    "recall",
    "f1",
    "f2",
)

#: Score columns of the curve CSV (rounded to :data:`REPORT_DECIMALS`).
CURVE_FLOAT_COLUMNS: tuple[str, ...] = (
    "threshold",
    "flagged_share",
    "precision",
    "recall",
    "f1",
    "f2",
)
CURVE_COUNT_COLUMNS: tuple[str, ...] = ("flagged", "tn", "fp", "fn", "tp")

#: Where :func:`main` writes the report and the evidence curve.
DEFAULT_REPORT_PATH: Path = PROJECT_ROOT / "reports" / "threshold_analysis.md"
DEFAULT_CURVE_PATH: Path = PROJECT_ROOT / "reports" / "threshold_curve.csv"

#: The committed T3.5 table the designation band is read from (evidence, not a
#: constant: :func:`selected_parameters` validates it on every call).
DEFAULT_TUNING_PATH: Path = PROJECT_ROOT / "reports" / "tuning_results.csv"

#: Decimals kept in the written report and CSV, so a re-run is byte-identical.
REPORT_DECIMALS: int = 6

# --------------------------------------------------------------------------- #
# Structural import-time assertions (names, orders, membership only)
# --------------------------------------------------------------------------- #

assert OBJECTIVE == "fbeta", "the documented objective is F-beta"
assert TIE_BREAK_RULE == "larger_threshold"
assert isinstance(SELECTION_BETA, float) and SELECTION_BETA > 1, (
    "beta must be a float above 1 so recall outweighs precision"
)
assert isinstance(GRID_STEP, float) and int(round(1 / GRID_STEP)) == 1000, (
    "the candidate lattice must be a documented 0.001 grid on [0, 1]"
)
assert GRID_DECIMALS == REPORT_DECIMALS, "the lattice and the report share the decimals"
assert isinstance(DESIGNATION_BAND_FOLD_STDS, int) and DESIGNATION_BAND_FOLD_STDS >= 1
assert len(PARSIMONY_ORDER) == len(set(PARSIMONY_ORDER)), "PARSIMONY_ORDER repeats"
assert set(PARSIMONY_ORDER) == set(FAMILIES), (
    "the parsimony order must rank exactly the T3.5 families"
)
assert DESIGNATED_POOL == TUNED_MODELS, "the pool is the three T3.5 tuned pipelines"
assert set(DESIGNATED_POOL) <= set(COMPARED_MODELS), "a pool model is not compared"
assert set(DESIGNATED_POOL) <= set(MODEL_LABELS), "a pool model has no display label"
assert len(MODEL_THRESHOLD_COLUMNS) == len(set(MODEL_THRESHOLD_COLUMNS))
assert len(CURVE_COLUMNS) == len(set(CURVE_COLUMNS))
assert set(CURVE_FLOAT_COLUMNS) <= set(CURVE_COLUMNS)
assert set(CURVE_COUNT_COLUMNS) <= set(CURVE_COLUMNS)
assert set(CURVE_FLOAT_COLUMNS) | set(CURVE_COUNT_COLUMNS) == set(CURVE_COLUMNS), (
    "every curve column is either a score or a count"
)
assert DEFAULT_REPORT_PATH.suffix == ".md"
assert DEFAULT_CURVE_PATH.suffix == ".csv"
assert DEFAULT_TUNING_PATH.suffix == ".csv"
assert isinstance(REPORT_DECIMALS, int) and REPORT_DECIMALS > 0
assert CAPACITY_FRACTION > 0


class ThresholdError(ValueError):
    """Raised when a threshold request violates the documented protocol."""


# --------------------------------------------------------------------------- #
# Input validation and the confusion-count arithmetic
# --------------------------------------------------------------------------- #


def _as_arrays(probabilities, target) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return ``(probabilities, labels)`` as flat float/int arrays.

    Both classes must be present: a threshold is a trade-off between reaching
    churners and wasting touches, which is undefined on a single-class sample.
    """
    scores = np.asarray(probabilities, dtype="float64").ravel()
    labels = np.asarray(target).ravel()
    if scores.shape != labels.shape:
        raise ThresholdError(
            f"probabilities shape {scores.shape} does not match labels shape "
            f"{labels.shape}"
        )
    if scores.size == 0:
        raise ThresholdError("probabilities must not be empty")
    if not np.isfinite(scores).all():
        raise ThresholdError("probabilities contain NaN or infinite values")
    if scores.min() < 0.0 or scores.max() > 1.0:
        raise ThresholdError("probabilities must lie in [0, 1]")
    if not np.isin(labels, (0, 1)).all():
        raise ThresholdError("target must be binary (0/1)")
    encoded = labels.astype("int64")
    if set(np.unique(encoded).tolist()) != {0, 1}:
        raise ThresholdError(
            "target must contain both classes; a threshold cannot be selected "
            "or evaluated on a single-class sample"
        )
    return scores, encoded


def _check_beta(beta) -> float:
    """Return ``beta`` as a float above zero, rejecting anything else."""
    if isinstance(beta, bool) or not isinstance(beta, (int, float, np.integer, np.floating)):
        raise ThresholdError(f"beta must be a number, got {type(beta).__name__}")
    value = float(beta)
    if not np.isfinite(value) or value <= 0.0:
        raise ThresholdError(f"beta must be finite and positive, got {value}")
    return value


def _check_step(step) -> float:
    """Return ``step`` as a float that divides [0, 1] into whole intervals."""
    if isinstance(step, bool) or not isinstance(step, (int, float, np.integer, np.floating)):
        raise ThresholdError(f"step must be a number, got {type(step).__name__}")
    value = float(step)
    if not np.isfinite(value) or not 0.0 < value <= 1.0:
        raise ThresholdError(f"step must lie in (0, 1], got {value}")
    intervals = 1.0 / value
    if abs(round(intervals) - intervals) > 1e-9:
        raise ThresholdError(
            f"step={value} does not divide [0, 1] into whole intervals; the "
            "lattice would not reach 1.0"
        )
    return value


def _confusion_counts(
    probabilities: np.ndarray, labels: np.ndarray, threshold: float
) -> tuple[int, int, int, int]:
    """Return ``(tp, fp, fn, tn)`` for the rule ``probability >= threshold``."""
    predicted = probabilities >= float(threshold)
    positive = labels == 1
    tp = int(np.count_nonzero(predicted & positive))
    fp = int(np.count_nonzero(predicted & ~positive))
    fn = int(np.count_nonzero(~predicted & positive))
    tn = int(np.count_nonzero(~predicted & ~positive))
    return tp, fp, fn, tn


def _fbeta_from_counts(tp, fp, fn, beta: float):
    """Return F-beta from confusion counts (closed form, 0.0 when undefined).

    ``F_beta = (1 + beta^2) * TP / ((1 + beta^2) * TP + beta^2 * FN + FP)``.
    Identical to ``sklearn.metrics.fbeta_score(..., beta=beta,
    zero_division=0)``; the tests assert that equality rather than assuming it.
    """
    beta_squared = float(beta) ** 2
    numerator = (1.0 + beta_squared) * np.asarray(tp, dtype="float64")
    denominator = (
        (1.0 + beta_squared) * np.asarray(tp, dtype="float64")
        + beta_squared * np.asarray(fn, dtype="float64")
        + np.asarray(fp, dtype="float64")
    )
    result = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype="float64"),
        where=denominator != 0.0,
    )
    return result if result.ndim else float(result)


# --------------------------------------------------------------------------- #
# The candidate set
# --------------------------------------------------------------------------- #


def threshold_grid(
    probabilities,
    *,
    step: float = GRID_STEP,
) -> np.ndarray:
    """Return the candidate thresholds: observed probabilities + a 0.001 lattice.

    The set is the union of

    * every **distinct observed predicted probability** (the only cuts that can
      change a prediction on this sample), and
    * every point of the ``step`` lattice on [0, 1] (0.000, 0.001, ..., 1.000),

    deduplicated and sorted ascending, so the search is exhaustive over a
    documented finite set instead of an optimiser with an unexplained start. The
    lattice guarantees that 0 and 1 are present and that the resolution is
    uniform and independent of the model's probability scale.
    """
    scores = np.asarray(probabilities, dtype="float64").ravel()
    if scores.size == 0:
        raise ThresholdError("probabilities must not be empty")
    if not np.isfinite(scores).all():
        raise ThresholdError("probabilities contain NaN or infinite values")
    if scores.min() < 0.0 or scores.max() > 1.0:
        raise ThresholdError("probabilities must lie in [0, 1]")
    step = _check_step(step)
    intervals = int(round(1.0 / step))
    lattice = np.round(np.arange(intervals + 1, dtype="float64") * step, GRID_DECIMALS)
    grid = np.unique(np.concatenate([lattice, scores]))
    return np.asarray(grid, dtype="float64")


# --------------------------------------------------------------------------- #
# The curve and the metrics at one threshold
# --------------------------------------------------------------------------- #


def threshold_curve(
    probabilities,
    target,
    *,
    beta: float = SELECTION_BETA,
    step: float = GRID_STEP,
) -> pd.DataFrame:
    """Return one row per candidate threshold with its full trade-off.

    Columns (:data:`CURVE_COLUMNS`): ``threshold``, ``flagged`` (rows the rule
    would contact), ``flagged_share`` (that count over the evaluated rows),
    ``tn``/``fp``/``fn``/``tp`` and ``precision``, ``recall``, ``f1``, ``f2``.
    Counts are integers, scores are full-precision floats; only the written CSV is
    rounded. Rows follow the ascending candidate grid.
    """
    scores, labels = _as_arrays(probabilities, target)
    beta_value = _check_beta(beta)
    thresholds = threshold_grid(scores, step=step)

    positive = labels == 1
    predicted = scores[None, :] >= thresholds[:, None]
    tp = np.count_nonzero(predicted & positive[None, :], axis=1).astype("int64")
    fp = np.count_nonzero(predicted & ~positive[None, :], axis=1).astype("int64")
    fn = np.count_nonzero(~predicted & positive[None, :], axis=1).astype("int64")
    tn = np.count_nonzero(~predicted & ~positive[None, :], axis=1).astype("int64")
    flagged = tp + fp
    n_rows = int(labels.shape[0])

    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _fbeta_from_counts(tp, fp, fn, 1.0)
    f2 = _fbeta_from_counts(tp, fp, fn, beta_value)

    frame = pd.DataFrame(
        {
            "threshold": thresholds,
            "flagged": flagged,
            "flagged_share": flagged.astype("float64") / float(n_rows),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "f2": f2,
        },
        columns=list(CURVE_COLUMNS),
    )
    for column in CURVE_COUNT_COLUMNS:
        frame[column] = frame[column].astype("int64")
    for column in CURVE_FLOAT_COLUMNS:
        frame[column] = frame[column].astype("float64")
    return frame


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Element-wise division that returns 0.0 where the denominator is zero."""
    top = np.asarray(numerator, dtype="float64")
    bottom = np.asarray(denominator, dtype="float64")
    return np.divide(
        top, bottom, out=np.zeros_like(top, dtype="float64"), where=bottom != 0.0
    )


def evaluate_at_threshold(
    probabilities,
    target,
    threshold: float,
    *,
    beta: float = SELECTION_BETA,
) -> dict[str, object]:
    """Return every reported metric of one operating point.

    The threshold-free AUCs and the accuracy/precision/recall/F1 values come from
    :func:`src.modeling.score_probabilities`, so they are the project's definitions
    and not a second implementation; F-beta, the four confusion counts, the
    flagged count and its share are computed here from the same counts. T4.4 can
    reuse this function with the chosen value instead of re-deriving anything.
    """
    scores, labels = _as_arrays(probabilities, target)
    beta_value = _check_beta(beta)
    cut = float(threshold)
    if not 0.0 <= cut <= 1.0:
        raise ThresholdError(f"threshold must lie in [0, 1], got {cut}")

    tp, fp, fn, tn = _confusion_counts(scores, labels, cut)
    shared = score_probabilities(labels, scores, threshold=cut)
    n_rows = int(labels.shape[0])
    return {
        "threshold": cut,
        "beta": beta_value,
        "n_eval_rows": n_rows,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "flagged": int(tp + fp),
        "flagged_share": float((tp + fp) / n_rows),
        "accuracy": float(shared["accuracy"]),
        "precision": float(shared["precision"]),
        "recall": float(shared["recall"]),
        "f1": float(shared["f1"]),
        "f2": float(_fbeta_from_counts(tp, fp, fn, beta_value)),
        "roc_auc": float(shared["roc_auc"]),
        "pr_auc": float(shared["pr_auc"]),
    }


def select_threshold(
    probabilities,
    target,
    *,
    beta: float = SELECTION_BETA,
    step: float = GRID_STEP,
) -> dict[str, object]:
    """Select the F-beta-optimal threshold and return it with its metrics.

    The objective is :data:`OBJECTIVE` (``fbeta``) at ``beta`` (2.0 by default):
    the candidate with the highest F2 wins, and on an **exact** F2 tie the
    **larger** threshold wins, because the same objective value bought with fewer
    contacts is the cheaper campaign. The returned dict carries ``threshold``,
    ``objective``, ``beta``, ``objective_value``, the achieved
    precision/recall/f1/f2, the four confusion counts, ``flagged``,
    ``flagged_share``, ``n_eval_rows`` and the search bookkeeping
    (``n_candidates``, ``n_tied_best``, ``tie_break``).
    """
    curve = threshold_curve(probabilities, target, beta=beta, step=step)
    best = float(curve["f2"].max())
    tied = curve.loc[curve["f2"] == best]
    chosen = float(tied["threshold"].max())
    result = evaluate_at_threshold(probabilities, target, chosen, beta=beta)
    result.update(
        {
            "objective": OBJECTIVE,
            "objective_value": float(result["f2"]),
            "n_candidates": int(len(curve)),
            "n_tied_best": int(len(tied)),
            "tie_break": TIE_BREAK_RULE,
        }
    )
    return result


# --------------------------------------------------------------------------- #
# The designated candidate
# --------------------------------------------------------------------------- #


def _selected_fold_stds(
    tuning_path: Path | str = DEFAULT_TUNING_PATH,
) -> dict[str, float]:
    """Read the selected PR-AUC fold standard deviation per family.

    This is a *read of committed evidence*, not a constant: the values track
    ``reports/tuning_results.csv``, and :func:`src.tuning.selected_parameters`
    validates the table (one selected row per family, rank 1) before the spread is
    used. A missing or malformed file raises instead of falling back to a guess.
    """
    path = Path(tuning_path)
    if not path.exists():
        raise ThresholdError(
            f"{path} does not exist; T3.5 owns it, so run "
            "`.venv/bin/python -m src.tuning` before the threshold analysis"
        )
    table = pd.read_csv(path)
    try:
        selected_parameters(table)
    except ValueError as error:  # src.tuning.TuningError
        raise ThresholdError(f"{path} cannot be read as a T3.5 result: {error}") from error
    selected = table.loc[table["selected"].astype(bool)].set_index("family")
    missing = [family for family in FAMILIES if family not in selected.index]
    if missing:  # pragma: no cover - guarded by selected_parameters
        raise ThresholdError(f"{path} has no selected row for {missing}")
    return {family: float(selected.loc[family, "pr_auc_std"]) for family in FAMILIES}


def _parsimony_rank(model: str) -> int:
    """Return the documented structural complexity rank of a model (0 = simplest)."""
    family = model[len(TUNED_PREFIX):] if model.startswith(TUNED_PREFIX) else model
    if family not in PARSIMONY_ORDER:
        raise ThresholdError(
            f"{model!r} has no documented parsimony rank; expected one of "
            f"{[TUNED_PREFIX + name for name in PARSIMONY_ORDER]}"
        )
    return PARSIMONY_ORDER.index(family)


def designate_candidate(
    predictions: ValidationPredictions,
    *,
    tuning_path: Path | str = DEFAULT_TUNING_PATH,
) -> dict[str, object]:
    """Return the pre-specified designation decision for T4.4.

    The rule (see the module docstring): rank the three T3.5 tuned pipelines by
    **validation PR-AUC**; take the best; read that family's selected PR-AUC fold
    standard deviation from the committed T3.5 table as the "within noise" band;
    and among the pool models inside ``best - band`` choose the **structurally
    simplest** family. Validation data only, no test row, no re-tuning.

    The returned dict records the whole arithmetic -- pool, per-model validation
    PR-AUC, best model and value, the fold spread, the band, the resulting floor,
    the models inside the band and the chosen ``designated_candidate`` -- so the
    report can show the rule instead of asserting its output.
    """
    pool = DESIGNATED_POOL
    missing = [name for name in pool if name not in predictions.probabilities]
    if missing:
        raise ThresholdError(
            f"the designation pool needs {missing} among the scored models; the "
            "pool is the three T3.5 tuned pipelines"
        )
    labels = np.asarray(predictions.targets, dtype="int64")
    pr_auc = {
        name: float(
            average_precision_score(
                labels, np.asarray(predictions.probabilities[name], dtype="float64")
            )
        )
        for name in pool
    }
    # Best validation PR-AUC; an exact tie goes to the simpler family, so the rule
    # is total and deterministic without looking at the test split.
    best_model = max(pool, key=lambda name: (pr_auc[name], -_parsimony_rank(name)))
    best = pr_auc[best_model]
    family = (
        best_model[len(TUNED_PREFIX):]
        if best_model.startswith(TUNED_PREFIX)
        else best_model
    )
    fold_std = _selected_fold_stds(tuning_path)[family]
    band = fold_std * DESIGNATION_BAND_FOLD_STDS
    floor = best - band
    within = tuple(name for name in pool if pr_auc[name] >= floor)
    designated = min(within, key=_parsimony_rank)
    return {
        "designated_candidate": designated,
        "pool": tuple(pool),
        "pr_auc": pr_auc,
        "best_model": best_model,
        "best_pr_auc": float(best),
        "band_family": family,
        "band_fold_stds": int(DESIGNATION_BAND_FOLD_STDS),
        "band_fold_std": float(fold_std),
        "band": float(band),
        "floor": float(floor),
        "within_band": within,
        "parsimony_rank": {name: _parsimony_rank(name) for name in pool},
    }


# --------------------------------------------------------------------------- #
# The analysis bundle
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ThresholdAnalysis:
    """Every artifact of one threshold analysis, computed once.

    ``table`` holds one row per compared model at its **own** selected threshold
    (:data:`MODEL_THRESHOLD_COLUMNS`); ``curve`` is the designated candidate's full
    candidate curve (:data:`CURVE_COLUMNS`); ``inherited`` is the same model's
    metrics at the inherited :data:`src.modeling.DECISION_THRESHOLD`, so the report
    can price the move in absolute counts; ``decision`` is the designation
    arithmetic from :func:`designate_candidate`.
    """

    models: tuple[str, ...]
    table: pd.DataFrame
    curve: pd.DataFrame
    inherited: dict[str, object]
    decision: dict[str, object]
    n_train_rows: int
    n_eval_rows: int
    validation_prevalence: float
    inherited_threshold: float
    beta: float
    step: float

    def __post_init__(self) -> None:
        if not self.models:
            raise ThresholdError("no model was analysed")
        if tuple(self.table["model"]) != tuple(self.models):
            raise ThresholdError("the table does not cover the analysed models")
        if tuple(self.table.columns) != MODEL_THRESHOLD_COLUMNS:
            raise ThresholdError("the table columns differ from MODEL_THRESHOLD_COLUMNS")
        if tuple(self.curve.columns) != CURVE_COLUMNS:
            raise ThresholdError("the curve columns differ from CURVE_COLUMNS")
        designated = str(self.decision[DESIGNATED_KEY])
        if designated not in self.models:
            raise ThresholdError(f"the designated candidate {designated!r} is not scored")
        if int(self.table.loc[self.table["model"] == designated, "designated"].sum()) != 1:
            raise ThresholdError("exactly one model must be marked designated")
        if self.curve.empty:
            raise ThresholdError("the curve is empty")
        if self.n_train_rows < 1 or self.n_eval_rows < 1:
            raise ThresholdError("row counts must be positive")
        if not 0.0 < self.validation_prevalence < 1.0:
            raise ThresholdError("the validation prevalence must lie strictly inside (0, 1)")


def threshold_analysis(
    predictions: ValidationPredictions,
    *,
    tuning_path: Path | str = DEFAULT_TUNING_PATH,
    beta: float = SELECTION_BETA,
    step: float = GRID_STEP,
) -> ThresholdAnalysis:
    """Select a threshold for every model and bundle the evidence.

    Every model in ``predictions`` gets its own F2-optimal threshold (probability
    scales differ between models, so a shared cut would compare scales rather than
    rankings), the designated candidate's full curve is kept, and the designated
    model's metrics at the inherited 0.5 are recorded for the comparison. Nothing
    is fitted here: ``predictions`` already holds one training-only fit per model
    scored on the validation rows.
    """
    decision = designate_candidate(predictions, tuning_path=tuning_path)
    designated = str(decision[DESIGNATED_KEY])
    beta_value = _check_beta(beta)
    step_value = _check_step(step)
    labels = np.asarray(predictions.targets, dtype="int64")
    # The comparison baseline must really be the inherited 0.5 operating point
    # T4.1 reported, otherwise the report would label a different cut as such.
    if float(predictions.threshold) != float(DECISION_THRESHOLD):
        raise ThresholdError(
            f"the predictions were scored at {float(predictions.threshold)}, but the "
            f"comparison baseline is the inherited {float(DECISION_THRESHOLD)}"
        )

    rows: list[dict[str, object]] = []
    curve = pd.DataFrame(columns=list(CURVE_COLUMNS))
    inherited: dict[str, object] = {}
    for name in predictions.models:
        scores = np.asarray(predictions.probabilities[name], dtype="float64")
        result = select_threshold(scores, labels, beta=beta_value, step=step_value)
        rows.append(
            {
                "model": name,
                "label": predictions.labels[name],
                "kind": predictions.kinds[name],
                "designated": name == designated,
                "n_eval_rows": int(result["n_eval_rows"]),
                "threshold": float(result["threshold"]),
                "beta": float(result["beta"]),
                "objective": str(result["objective"]),
                "objective_value": float(result["objective_value"]),
                "flagged": int(result["flagged"]),
                "flagged_share": float(result["flagged_share"]),
                "tn": int(result["tn"]),
                "fp": int(result["fp"]),
                "fn": int(result["fn"]),
                "tp": int(result["tp"]),
                "precision": float(result["precision"]),
                "recall": float(result["recall"]),
                "f1": float(result["f1"]),
                "f2": float(result["f2"]),
                "pr_auc": float(result["pr_auc"]),
                "roc_auc": float(result["roc_auc"]),
            }
        )
        if name == designated:
            curve = threshold_curve(scores, labels, beta=beta_value, step=step_value)
            inherited = evaluate_at_threshold(
                scores, labels, float(DECISION_THRESHOLD), beta=beta_value
            )

    table = pd.DataFrame(rows, columns=list(MODEL_THRESHOLD_COLUMNS))
    table["designated"] = table["designated"].astype(bool)
    table["n_eval_rows"] = table["n_eval_rows"].astype("int64")
    for column in CURVE_COUNT_COLUMNS:
        table[column] = table[column].astype("int64")
    for column in (
        "threshold",
        "beta",
        "objective_value",
        "flagged_share",
        "precision",
        "recall",
        "f1",
        "f2",
        "pr_auc",
        "roc_auc",
    ):
        table[column] = table[column].astype("float64")
    for column in ("model", "label", "kind", "objective"):
        table[column] = table[column].astype(str)

    return ThresholdAnalysis(
        models=tuple(predictions.models),
        table=table,
        curve=curve,
        inherited=inherited,
        decision=decision,
        n_train_rows=int(predictions.n_train_rows),
        n_eval_rows=int(predictions.n_eval_rows),
        validation_prevalence=float(predictions.validation_prevalence),
        inherited_threshold=float(predictions.threshold),
        beta=beta_value,
        step=step_value,
    )


# --------------------------------------------------------------------------- #
# Writing the evidence
# --------------------------------------------------------------------------- #


def save_threshold_curve(
    curve: pd.DataFrame,
    path: Path | str = DEFAULT_CURVE_PATH,
) -> Path:
    """Write the designated candidate's curve as CSV; return the written path.

    Scores are rounded to :data:`REPORT_DECIMALS`, counts stay integers, the line
    terminator is ``"\\n"`` and the row order is the ascending candidate grid, so
    the same computed curve always produces byte-identical bytes. The file is the
    versioned evidence behind the chosen point: it is small (one row per
    candidate), deterministic and inspectable without re-running the analysis.
    """
    path = Path(path)
    if path.suffix != ".csv":
        raise ThresholdError(f"the curve is a CSV, got {path.suffix!r}")
    missing = [column for column in CURVE_COLUMNS if column not in curve.columns]
    if missing:
        raise ThresholdError(f"the curve frame is missing columns: {missing}")
    if curve.empty:
        raise ThresholdError("the curve frame is empty")

    to_write = curve.loc[:, list(CURVE_COLUMNS)].copy()
    for column in CURVE_FLOAT_COLUMNS:
        to_write[column] = (
            to_write[column].astype("float64").round(REPORT_DECIMALS) + 0.0
        )
    for column in CURVE_COUNT_COLUMNS:
        to_write[column] = to_write[column].astype("int64")

    path.parent.mkdir(parents=True, exist_ok=True)
    to_write.to_csv(
        path,
        index=False,
        float_format=f"%.{REPORT_DECIMALS}f",
        lineterminator="\n",
    )
    return path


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


def _curve_rows_at(curve: pd.DataFrame, thresholds: list[float]) -> list[pd.Series]:
    """Return the curve row closest to each requested threshold, deduplicated.

    The candidate grid contains every 0.001 lattice point, so the requested values
    are usually present exactly; rounding both sides to
    :data:`REPORT_DECIMALS` makes the lookup independent of float noise. Order
    follows the curve (ascending threshold), never the request order, so the table
    is deterministic.
    """
    lookup = {
        round(float(value), REPORT_DECIMALS): position
        for position, value in enumerate(curve["threshold"].tolist())
    }
    positions = sorted(
        {
            lookup[round(float(value), REPORT_DECIMALS)]
            for value in thresholds
            if round(float(value), REPORT_DECIMALS) in lookup
        }
    )
    return [curve.iloc[position] for position in positions]


def _curve_table(
    curve: pd.DataFrame,
    thresholds: list[float],
    chosen: float,
    *,
    decimals: int = 3,
) -> str:
    """Render a readable slice of the curve, bolding the chosen threshold row."""
    headers = [
        "threshold",
        "flagged",
        "flagged share",
        "TP",
        "FP",
        "FN",
        "precision",
        "recall",
        "F1",
        "F2",
    ]
    rows: list[list[str]] = []
    for row in _curve_rows_at(curve, thresholds):
        value = float(row["threshold"])
        label = _fixed(value, decimals)
        if round(value, REPORT_DECIMALS) == round(float(chosen), REPORT_DECIMALS):
            label = f"**{label}**"
        rows.append(
            [
                label,
                f"{int(row['flagged']):,}",
                _fixed(row["flagged_share"], 4),
                f"{int(row['tp']):,}",
                f"{int(row['fp']):,}",
                f"{int(row['fn']):,}",
                _fixed(row["precision"]),
                _fixed(row["recall"]),
                _fixed(row["f1"]),
                _fixed(row["f2"]),
            ]
        )
    return _md_table(headers, rows)


def render_threshold_report(analysis: ThresholdAnalysis) -> str:
    """Render ``reports/threshold_analysis.md`` as a deterministic string.

    Every number comes from ``analysis``; nothing is a constant and no timestamp
    is written, so two renders of the same evidence are byte-identical.
    """
    decision = analysis.decision
    designated = str(decision[DESIGNATED_KEY])
    table = analysis.table.set_index("model")
    chosen_row = table.loc[designated]
    inherited = analysis.inherited
    chosen = float(chosen_row["threshold"])
    n_eval = int(analysis.n_eval_rows)
    n_train = int(analysis.n_train_rows)
    prevalence = float(analysis.validation_prevalence)
    positives = int(round(prevalence * n_eval))
    capacity = capacity_count(n_eval)
    chosen_flagged = int(chosen_row["flagged"])
    inherited_flagged = int(inherited["flagged"])
    beta = float(analysis.beta)

    lines: list[str] = []
    add = lines.append

    add("# Decision threshold on validation data (T4.2)")
    add("")
    add(
        "This report selects one decision threshold per model from predicted "
        "probabilities on the **validation split**, against an objective fixed in "
        "`src/threshold.py` before the curve was computed. It is the decision "
        "T4.1 left open when it recorded the inherited 0.5 cut as *a description "
        "of one operating point, not a tuned value*."
    )
    add("")
    add(
        f"> **Scope.** Validation rows only: **{n_eval:,}** rows "
        f"({positives:,} churners, prevalence {prevalence:.6f}). Every model was "
        f"fitted once on the **{n_train:,}** training rows and only scored on "
        "validation. **No test row was loaded, selected or scored by this task**; "
        "T4.4 owns the single, final test evaluation."
    )
    add("")
    add(
        "> **Standing classification.** Retrospective classification on a "
        "cross-sectional snapshot: the dataset has no signup, snapshot or churn "
        "date, so no column is verified to be recorded before the churn event "
        "(0 of 8 availability hypotheses, `reports/eda.md` section 7). A threshold "
        "chosen on this sample is a within-sample operating point, **not a "
        "forecast** of future churn."
    )
    add("")

    add("## 1. The documented objective: F-beta with beta = 2")
    add("")
    add(
        "The threshold is the candidate that maximises **F-beta with beta = 2** "
        "(`fbeta`, i.e. `sklearn.metrics.fbeta_score(beta=2)`) on the churn class:"
    )
    add("")
    add("```")
    add("F_beta = (1 + beta^2) * TP / ((1 + beta^2) * TP + beta^2 * FN + FP)")
    add("```")
    add("")
    add(
        f"With `beta = 2` (`SELECTION_BETA = {beta:.1f}`) a **false negative is "
        "weighted four times as heavily as a false positive** in the squared cost "
        "term, so recall is weighted twice as heavily as precision. The reasoning "
        "is the cost asymmetry `reports/metrics.md` section 4 already records:"
    )
    add("")
    add(
        "- a **missed churner (FN)** is a lost customer plus their future revenue;"
    )
    add("- a **wasted contact (FP)** costs one campaign touch.")
    add("")
    add(
        "A missed customer is worth more than a wasted touch, so the two errors are "
        "not symmetric and F1's implicit 1:1 pricing is the wrong default for a "
        "retention budget. `beta = 2` is the smallest conventional value that "
        "expresses *recall matters roughly twice as much*. It was **fixed before "
        "the validation curve was computed**, no other beta was tried and beta is "
        "not tuned on any data: it is a **rule parameter of the campaign**, not a "
        "measured statistic. Precision, recall, F1, F2, the four confusion counts "
        "and the flagged count are reported for every candidate, but the objective "
        "maximises F2 alone -- accuracy is rejected as a decision metric for the "
        "reasons `reports/metrics.md` section 2 records."
    )
    add("")
    add(
        "This is the reason the threshold is chosen on **validation** scores and "
        "not on training-fit scores or on the test split: the threshold is a "
        "*decision rule* consuming out-of-sample scores and a cost ratio. Training "
        "scores would pick the cut that best memorises the fitted rows; the test "
        "split would turn the final evaluation into a self-fulfilling number."
    )
    add("")

    add("## 2. Search method and tie-breaking")
    add("")
    add(
        "The candidate set is every **distinct observed predicted probability** "
        f"unioned with every point of a **{analysis.step:g} lattice** on [0, 1] "
        "(0.000, 0.001, ..., 1.000), deduplicated and sorted: "
        f"**{len(analysis.curve):,} candidates** for the designated candidate. "
        "The search is therefore "
        "exhaustive over a documented finite set -- no optimiser, no start point, "
        "no step size that could stop early, and no cut that a different "
        "initialisation would have missed. A 0.001 lattice is deterministic and "
        "finer than the data can justify."
    )
    add("")
    add(
        "**Tie-breaking.** On an exact F2 tie the **larger** threshold wins. Two "
        "cuts that produce the identical confusion matrix have the identical "
        "objective value, so the choice is not about the metric: the larger cut "
        "contacts fewer customers for the same measured benefit, which is cheaper "
        "for the campaign and less intrusive for the customer. The rule is applied "
        "mechanically (the maximum threshold among the tied candidates)."
    )
    add("")
    add(
        f"Decision rule at a threshold: a customer is contacted when "
        "`probability >= threshold`. Counts and shares below are over the "
        f"{n_eval:,} validation rows."
    )
    add("")

    add("## 3. The designated candidate (and why it is not called the final model)")
    add("")
    add(
        "Every compared model gets its own selected threshold (section 7), but "
        "exactly one is the **`designated_candidate`** that T4.4 must evaluate. The "
        "rule is pre-specified, uses validation data only and re-tunes nothing:"
    )
    add("")
    add(
        "1. the candidate pool is the **three T3.5 tuned pipelines** -- the "
        "configurations T3.5 already committed; the five T3.3 specifications and "
        "the dummy floor are reported for context, not as candidates;"
    )
    add(
        "2. the pool is ranked by **validation PR-AUC**, which is threshold-free, "
        "so the ranking does not depend on the threshold being chosen here;"
    )
    add(
        "3. the \"within noise\" band is **one fold standard deviation** of the best "
        "family's selected PR-AUC, read from the committed "
        "`reports/tuning_results.csv` (a training-CV spread, deliberately generous "
        "when applied to a validation difference);"
    )
    add(
        "4. among the pool models inside that band, the **structurally simplest** "
        "family wins -- logistic regression (one linear function of the 45 "
        "preprocessed columns) < gradient boosting (100 shallow depth-2 trees) < "
        "random forest (300 depth-8 bagged trees)."
    )
    add("")
    add(
        _md_table(
            [
                "pool model",
                "validation PR-AUC",
                "fold std (T3.5 selected row)",
                "within band",
                "parsimony rank",
            ],
            [
                [
                    name,
                    _fixed(decision["pr_auc"][name]),
                    (
                        _fixed(decision["band_fold_std"])
                        if name == TUNED_PREFIX + decision["band_family"]
                        else ""
                    ),
                    "yes" if name in decision["within_band"] else "no",
                    str(rank),
                ]
                for name, rank in sorted(
                    decision["parsimony_rank"].items(), key=lambda item: item[1]
                )
            ],
        )
    )
    add("")
    add(
        f"Best validation PR-AUC: `{decision['best_model']}` "
        f"**{_fixed(decision['best_pr_auc'])}**; band = "
        f"{int(decision['band_fold_stds'])} x {_fixed(decision['band_fold_std'])} "
        f"= {_fixed(decision['band'])}, so the floor is "
        f"**{_fixed(decision['floor'])}**. Inside the band: "
        + ", ".join(f"`{name}`" for name in decision["within_band"])
        + f". Designated candidate: **`{designated}`**."
    )
    add("")
    add(
        "It is called the *designated candidate*, not the *final model*: T4.4 owns "
        "the final evaluation and the final claim. Choosing it here would otherwise "
        "smuggle a model decision past the threshold task."
    )
    add("")

    add(f"## 4. Threshold curve for `{designated}`")
    add("")
    add(
        "The full candidate curve -- "
        f"{len(analysis.curve):,} rows, one per candidate threshold, with "
        "precision, recall, F1, F2, the four confusion counts and the flagged "
        "count -- is committed as **`reports/threshold_curve.csv`** (6 decimals, "
        "byte-identical on re-run), so the evidence behind the chosen point is "
        "versioned and inspectable instead of being summarised away. A coarse "
        "slice is reproduced here; the chosen row is **bold** where the slice "
        "reaches it."
    )
    add("")
    add(_curve_table(analysis.curve, [0.05 * step for step in range(1, 20)], chosen))
    add("")
    add(
        "A finer window around the chosen threshold (every 0.001 lattice point, "
        "plus the chosen value itself):"
    )
    add("")
    add(
        _curve_table(
            analysis.curve,
            [
                round(round(chosen, 3) + 0.001 * offset, 3)
                for offset in range(-4, 5)
            ]
            + [chosen],
            chosen,
            decimals=6,
        )
    )
    add("")
    tied_count = int((analysis.curve["f2"] == analysis.curve["f2"].max()).sum())
    add(
        "Read the curve as a trade-off, not as a score: as the threshold falls, the "
        "flagged list grows, recall rises and precision falls. F2 peaks where the "
        "recall gained by one more contact stops paying for the precision it costs. "
        f"On this curve {tied_count:,} candidate"
        f"{'' if tied_count == 1 else 's'} reach the maximal F2; when several do, "
        "the larger-threshold rule keeps the cheapest of them."
    )
    add("")

    add("## 5. The chosen threshold and its resulting metrics")
    add("")
    add(
        f"For **`{designated}`** the selected threshold is "
        f"**{_fixed(chosen)}** (objective `fbeta`, beta = {beta:.1f}, F2 = "
        f"{_fixed(chosen_row['objective_value'])})."
    )
    add("")
    add(
        _md_table(
            [
                "metric",
                "value",
                "reading",
            ],
            [
                ["threshold", _fixed(chosen), "contact when probability >= threshold"],
                ["objective", "fbeta", f"maximised at beta = {beta:.1f}"],
                ["F2", _fixed(chosen_row["f2"]), "recall-weighted F-measure"],
                ["F1", _fixed(chosen_row["f1"]), "equal-cost summary (not maximised)"],
                ["precision", _fixed(chosen_row["precision"]), "hit rate of the contact list"],
                ["recall", _fixed(chosen_row["recall"]), "share of churners reached"],
                ["TP", f"{int(chosen_row['tp']):,}", "churners on the contact list"],
                ["FP", f"{int(chosen_row['fp']):,}", "wasted touches"],
                ["FN", f"{int(chosen_row['fn']):,}", "missed churners"],
                ["TN", f"{int(chosen_row['tn']):,}", "retained, not contacted"],
                ["flagged", f"{chosen_flagged:,}", "rows the rule contacts"],
                [
                    "flagged share",
                    _fixed(chosen_row["flagged_share"], 4),
                    f"of the {n_eval:,} validation rows",
                ],
            ],
        )
    )
    add("")
    add(
        "The four confusion cells sum to "
        f"{int(chosen_row['tp']) + int(chosen_row['fp']) + int(chosen_row['fn']) + int(chosen_row['tn']):,}."
    )
    add("")
    add(
        "**Capacity view.** A retention team works a finite list. The fixed capacity "
        f"slice used by T4.1 is the top {CAPACITY_FRACTION:.0%} of validation rows = "
        f"`round({CAPACITY_FRACTION:.2f} x {n_eval:,})` = **{capacity}** contacts. "
        f"The F2-optimal operating point flags **{chosen_flagged:,}** rows "
        f"({_fixed(chosen_row['flagged_share'], 4)} of the sample), i.e. "
        f"{chosen_flagged / capacity:.2f}x that slice. The objective prices a wasted "
        "touch so cheaply that it is willing to overrun a 10% budget; if campaign "
        "capacity is a hard constraint rather than a cost, the operating point to "
        "use is the top-k ranking reported in `reports/metrics.md` section 5, and "
        "the threshold view here is the cost-based alternative."
    )
    add("")

    add(f"## 6. What moving from 0.5 to {_fixed(chosen)} buys and sells")
    add("")
    add(
        f"Same model, same scores, two cuts. The inherited default "
        f"({_fixed(analysis.inherited_threshold, 2)}) is what T4.1 reported; the "
        "selected threshold is what the documented objective prefers."
    )
    add("")
    add(
        _md_table(
            [
                "operating point",
                "threshold",
                "flagged",
                "TP",
                "FP",
                "FN",
                "TN",
                "precision",
                "recall",
                "F1",
                "F2",
            ],
            [
                [
                    "inherited default",
                    _fixed(analysis.inherited_threshold, 2),
                    f"{inherited_flagged:,}",
                    f"{int(inherited['tp']):,}",
                    f"{int(inherited['fp']):,}",
                    f"{int(inherited['fn']):,}",
                    f"{int(inherited['tn']):,}",
                    _fixed(inherited["precision"]),
                    _fixed(inherited["recall"]),
                    _fixed(inherited["f1"]),
                    _fixed(inherited["f2"]),
                ],
                [
                    "**selected (F2)**",
                    f"**{_fixed(chosen)}**",
                    f"**{chosen_flagged:,}**",
                    f"**{int(chosen_row['tp']):,}**",
                    f"**{int(chosen_row['fp']):,}**",
                    f"**{int(chosen_row['fn']):,}**",
                    f"**{int(chosen_row['tn']):,}**",
                    f"**{_fixed(chosen_row['precision'])}**",
                    f"**{_fixed(chosen_row['recall'])}**",
                    f"**{_fixed(chosen_row['f1'])}**",
                    f"**{_fixed(chosen_row['f2'])}**",
                ],
            ],
        )
    )
    add("")
    tp_delta = int(chosen_row["tp"]) - int(inherited["tp"])
    fp_delta = int(chosen_row["fp"]) - int(inherited["fp"])
    fn_delta = int(chosen_row["fn"]) - int(inherited["fn"])
    contact_delta = chosen_flagged - inherited_flagged
    add("In absolute counts the move")
    add("")
    add(
        f"- **buys** {tp_delta:,} more churners reached and {abs(fn_delta):,} fewer "
        f"missed churners (FN {int(inherited['fn']):,} -> "
        f"{int(chosen_row['fn']):,});"
    )
    add(
        f"- **sells** {fp_delta:,} additional wasted contacts (FP "
        f"{int(inherited['fp']):,} -> {int(chosen_row['fp']):,}), i.e. "
        f"{contact_delta:+,} contacts in total "
        f"({inherited_flagged:,} -> {chosen_flagged:,});"
    )
    add(
        f"- precision moves {float(inherited['precision']):.6f} -> "
        f"{_fixed(chosen_row['precision'])}, recall "
        f"{float(inherited['recall']):.6f} -> {_fixed(chosen_row['recall'])}, "
        f"F1 {float(inherited['f1']):.6f} -> {_fixed(chosen_row['f1'])}, "
        f"F2 {float(inherited['f2']):.6f} -> {_fixed(chosen_row['f2'])}."
    )
    add("")
    add(
        "That is the whole trade: the objective is not a better model, it is a "
        "different price for the two errors. The threshold is a property of the "
        "campaign's cost ratio, not of the model."
    )
    add("")

    add("## 7. Every model at its own selected threshold")
    add("")
    add(
        "Each model has its own probability scale (class weighting and different "
        "learners move it), so each gets its own F2-optimal cut. The thresholds are "
        "therefore **not comparable across models**; the PR-AUC column is the "
        "threshold-free quantity that is. Hyperparameters are in "
        "`reports/metrics.md` section 7."
    )
    add("")
    add(
        _md_table(
            [
                "model",
                "role",
                "threshold",
                "flagged",
                "flagged share",
                "precision",
                "recall",
                "F1",
                "F2",
                "PR-AUC",
                "designated",
            ],
            [
                [
                    f"`{name}`",
                    str(table.loc[name, "kind"]),
                    _fixed(table.loc[name, "threshold"]),
                    f"{int(table.loc[name, 'flagged']):,}",
                    _fixed(table.loc[name, "flagged_share"], 4),
                    _fixed(table.loc[name, "precision"]),
                    _fixed(table.loc[name, "recall"]),
                    _fixed(table.loc[name, "f1"]),
                    _fixed(table.loc[name, "f2"]),
                    _fixed(table.loc[name, "pr_auc"]),
                    "**yes**" if bool(table.loc[name, "designated"]) else "no",
                ]
                for name in analysis.models
            ],
        )
    )
    add("")
    add(
        "The dummy floor has no ranking, so its \"optimal\" threshold is meaningless "
        "and is reported only to keep the table complete; its PR-AUC is the "
        "prevalence itself. The designated row is the one T4.4 evaluates."
    )
    add("")

    add("## 8. Limitations and what happens next")
    add("")
    add(
        f"- **One {n_eval:,}-row validation fold.** The selected threshold is a "
        "single noisy estimate with no confidence interval; a difference of a few "
        "contacts between neighbouring candidates is not evidence."
    )
    add(
        "- **The validation split is now spent.** T4.1 used it to report metrics and "
        "this task now *chooses* on it, so the operating point inherits the "
        "optimism of a selection made on the rows it is scored on. Any further "
        "change judged on these rows (another model, another feature, another beta, "
        "a different tie-break) re-uses the same evidence and compounds that "
        "optimism."
    )
    add(
        "- **T4.4 must evaluate the designated candidate plus this threshold once on "
        "the test split, with no further tuning** on validation or test. No test "
        "row has been touched here, so that evaluation remains a single, honest "
        "use of the held-out data."
    )
    add(
        "- **F2 encodes an assumed cost ratio**, not a measured one. The campaign's "
        "true cost of a missed customer versus a wasted touch is not in this "
        "dataset, so `beta = 2` is a documented assumption: a different budget "
        "implies a different threshold."
    )
    add(
        "- **No calibration analysis.** The cut is taken on each model's own "
        "probability scale; whether those numbers are calibrated probabilities is "
        "unverified, which is another reason the thresholds are not comparable "
        "across models."
    )
    add(
        "- **0 of 8 availability hypotheses verified** and a cross-sectional "
        "snapshot: this is retrospective classification, not a forecast, and no "
        "temporal or prospective validity is claimed."
    )
    add("")

    add("## 9. Reproducibility")
    add("")
    add("```bash")
    add(".venv/bin/python -m src.threshold")
    add(".venv/bin/pytest -q tests/test_threshold.py")
    add("```")
    add("")
    add(
        "The report and `reports/threshold_curve.csv` are byte-identical on re-run: "
        "no timestamp, fixed rounding at "
        f"{REPORT_DECIMALS} decimals, integer counts, deterministic model and "
        "candidate order. No measured score and no measured threshold is stored as "
        "a constant in `src/` -- the value is recomputed every run and pinned by "
        "the test suite instead."
    )
    add("")
    return "\n".join(lines)


def write_threshold_report(
    analysis: ThresholdAnalysis,
    *,
    path: Path | str = DEFAULT_REPORT_PATH,
) -> Path:
    """Render and write ``reports/threshold_analysis.md``; return the path.

    The text is generated only from the measured evidence, so a re-run on the same
    data produces identical bytes (the file is opened with an explicit ``\\n``
    newline and UTF-8 encoding).
    """
    text = render_threshold_report(analysis)
    path = Path(path)
    if path.suffix != ".md":
        raise ThresholdError(f"the report is markdown, got {path.suffix!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> None:
    """Select thresholds on validation rows and write the report and curve."""
    train_frame = load_clean_train_frame()
    validation_frame = load_validation_frame()
    predictions = validation_predictions(train_frame, validation_frame)
    analysis = threshold_analysis(predictions)
    report_path = write_threshold_report(analysis)
    curve_path = save_threshold_curve(analysis.curve)
    report_digest = hashlib.sha256(report_path.read_bytes()).hexdigest()
    curve_digest = hashlib.sha256(curve_path.read_bytes()).hexdigest()

    decision = analysis.decision
    designated = str(decision[DESIGNATED_KEY])
    table = analysis.table.set_index("model")
    chosen = table.loc[designated]
    inherited = analysis.inherited

    print(
        f"threshold selection: {len(analysis.models)} models fitted on "
        f"{analysis.n_train_rows:,} training rows and scored on "
        f"{analysis.n_eval_rows:,} validation rows"
    )
    print(
        f"objective: {OBJECTIVE} with beta = {analysis.beta:.1f} (recall weighted "
        f"twice as heavily as precision); grid: observed probabilities + a "
        f"{analysis.step:g} lattice"
    )
    print(
        f"tie-break: {TIE_BREAK_RULE} (same F2, fewer contacts); the test split is "
        "never loaded"
    )
    print()
    print(
        f"designated candidate: {designated} (pool = the three T3.5 tuned "
        f"pipelines; best validation PR-AUC {float(decision['best_pr_auc']):.6f}, "
        f"band = 1 x {float(decision['band_fold_std']):.6f} fold std, floor "
        f"{float(decision['floor']):.6f})"
    )
    print(
        f"chosen threshold: {float(chosen['threshold']):.6f} "
        f"(F2 {float(chosen['f2']):.6f}, precision "
        f"{float(chosen['precision']):.6f}, recall {float(chosen['recall']):.6f})"
    )
    print(
        f"  flagged {int(chosen['flagged']):,} of {analysis.n_eval_rows:,} rows "
        f"({float(chosen['flagged_share']):.4f}); TP {int(chosen['tp']):,}, "
        f"FP {int(chosen['fp']):,}, FN {int(chosen['fn']):,}, "
        f"TN {int(chosen['tn']):,}"
    )
    print(
        f"  inherited 0.50 cut: flagged {int(inherited['flagged']):,}, "
        f"TP {int(inherited['tp']):,}, FP {int(inherited['fp']):,}, "
        f"FN {int(inherited['fn']):,} -> the move buys "
        f"{int(chosen['tp']) - int(inherited['tp']):+,} churners reached and sells "
        f"{int(chosen['fp']) - int(inherited['fp']):+,} wasted contacts"
    )
    print()
    print(f"{'model':32s}{'threshold':>12s}{'flagged':>9s}{'recall':>10s}{'F2':>10s}")
    for name in analysis.models:
        row = table.loc[name]
        print(
            f"{name:32s}{float(row['threshold']):>12.6f}"
            f"{int(row['flagged']):>9,}{float(row['recall']):>10.6f}"
            f"{float(row['f2']):>10.6f}"
        )
    print()
    for path, digest in ((report_path, report_digest), (curve_path, curve_digest)):
        try:
            shown = path.relative_to(PROJECT_ROOT)
        except ValueError:
            shown = path
        print(f"written: {shown} ({path.stat().st_size:,} bytes)")
        print(f"sha256:  {digest}")
    print(
        "reminder: the validation split is now spent for threshold selection; no "
        "test row was used. T4.4 evaluates the designated candidate plus this "
        "threshold once on the test split, with no further tuning."
    )


if __name__ == "__main__":
    main()
