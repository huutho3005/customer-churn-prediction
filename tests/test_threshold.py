"""Tests for T4.2 decision-threshold selection (``src/threshold.py``).

What is checked
---------------
1. **The candidate set.** The grid is deterministic, sorted, unique, contains 0,
   1 and every observed probability, and its size is exactly the documented
   "0.001 lattice union observed probabilities" bound.
2. **The objective is really F2.** On synthetic data where the F1-optimal, the
   accuracy-optimal and the F2-optimal thresholds are all different, the module
   returns the F2 one, and the value it reports equals an independent
   ``sklearn.metrics.fbeta_score(beta=2)`` scan over the same candidate set.
3. **Tie-breaking.** On an exact F2 tie the larger threshold wins, which is
   shown on a perfectly separable sample where every cut in (0.2, 0.8] is
   perfect.
4. **Curve consistency.** Every stored precision/recall/F1/F2 value is recomputed
   from the stored confusion counts with scikit-learn and must match to 1e-12;
   the counts sum to the row count at every candidate threshold.
5. **The real selection.** The designated candidate's curve on real validation
   probabilities reproduces the reported threshold, metrics and counts exactly,
   and those numbers are **pinned here** (never in ``src/``) so a silent change
   fails loudly.
6. **Selection on validation, not on training-fit scores.** Selecting on
   in-sample training probabilities yields a different threshold, so the claim is
   measurable rather than vacuous.
7. **Report and curve CSV.** Both regenerate byte-identically and the committed
   files match a regeneration; the report states the objective, the chosen
   threshold, the resulting metrics, the 0.5 comparison and the required caveats.
8. **No test-set use.** An AST guard shows the module calls no split loader, and
   a labels-only check confirms 4,507 / 1,127 with train and validation disjoint
   from the 1,409 test labels.
9. **No frozen statistics.** No uppercase module-level float exists except the
   three documented rule parameters, no import-time assertion compares a float
   literal, and ``python -O -c "import src.threshold"`` succeeds.

Runtime
-------
Fitting the eight compared pipelines costs about 8 s, so the predictions and the
whole analysis are computed once in module-scoped fixtures.
"""

from __future__ import annotations

import ast
import hashlib
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)

import src.modeling as modeling_module
import src.split as split_module
import src.threshold as threshold_module
from src.evaluation import build_model_specs, validation_predictions
from src.modeling import DECISION_THRESHOLD, load_validation_frame
from src.preprocessing import (
    fit_model_pipeline,
    load_clean_train_frame,
    training_features_and_target,
)
from src.split import ID_COLUMN, INDICES_PATH, RAW_PATH, TARGET
from src.threshold import (
    CURVE_COLUMNS,
    DEFAULT_CURVE_PATH,
    DEFAULT_REPORT_PATH,
    DESIGNATED_POOL,
    GRID_STEP,
    MODEL_THRESHOLD_COLUMNS,
    OBJECTIVE,
    PARSIMONY_ORDER,
    SELECTION_BETA,
    ThresholdError,
    designate_candidate,
    evaluate_at_threshold,
    render_threshold_report,
    save_threshold_curve,
    select_threshold,
    threshold_analysis,
    threshold_curve,
    threshold_grid,
    write_threshold_report,
)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"

#: PLAN.md's T1.1 split sizes, re-measured here, never imported by ``src``.
TRAIN_ROWS = 4507
VALIDATION_ROWS = 1127
TEST_ROWS = 1409
TOTAL_ROWS = 7043

#: Loaders that would let this module reach validation/test rows directly.
FORBIDDEN_SPLIT_LOADERS = {
    "get_splits",
    "load_or_create_split_indices",
    "split_frames_for_verification",
    "clean_splits",
    "describe_splits",
    "load_raw",
}

#: The measured T4.2 result, copied from ``reports/threshold_analysis.md`` as
#: evidence. It lives in the test suite (never in ``src``) so a silent change to
#: the selected threshold, its metrics or the designation fails loudly.
PINNED_DESIGNATED = "tuned_logistic_regression"
PINNED_THRESHOLD = 0.368587
PINNED_F2 = 0.744264
PINNED_F1 = 0.597753
PINNED_PRECISION = 0.450085
PINNED_RECALL = 0.889632
PINNED_FLAGGED = 591
PINNED_TN = 503
PINNED_FP = 325
PINNED_FN = 33
PINNED_TP = 266
PINNED_CURVE_ROWS = 2128

#: The same model at the inherited 0.5 cut (what T4.1 reported).
PINNED_INHERITED_FLAGGED = 437
PINNED_INHERITED_TP = 235
PINNED_INHERITED_FP = 202
PINNED_INHERITED_FN = 64
PINNED_INHERITED_F2 = 0.719535


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def train_frame() -> pd.DataFrame:
    """Cleaned training rows only."""
    return load_clean_train_frame()


@pytest.fixture(scope="module")
def validation_frame() -> pd.DataFrame:
    """Cleaned validation rows only (1,127 rows)."""
    return load_validation_frame()


@pytest.fixture(scope="module")
def predictions(train_frame, validation_frame):
    """One training-only fit per compared model, scored on validation."""
    return validation_predictions(train_frame, validation_frame)


@pytest.fixture(scope="module")
def analysis(predictions):
    """The whole threshold analysis, computed once for every test below."""
    return threshold_analysis(predictions)


@pytest.fixture(scope="module")
def designated_row(analysis) -> pd.Series:
    """The designated candidate's row at its own selected threshold."""
    table = analysis.table.set_index("model")
    return table.loc[str(analysis.decision["designated_candidate"])]


def _called_function_names(node) -> set[str]:
    """Names of every function/method call inside an AST node (not raw text)."""
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            target = child.func
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Attribute):
                names.add(target.attr)
    return names


def _module_tree() -> ast.Module:
    source = (PROJECT_ROOT / "src" / "threshold.py").read_text(encoding="utf-8")
    return ast.parse(source)


def _fixed6(value: object) -> str:
    """Format a value exactly as the report does (six decimals)."""
    return f"{float(value):.6f}"


def _larger_threshold_argmax(grid: np.ndarray, values: np.ndarray) -> float:
    """Return the largest candidate attaining the maximum (the documented rule)."""
    best = float(np.max(values))
    return float(grid[values == best].max())


def _independent_scores(probabilities, target) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Score every candidate threshold with scikit-learn, independently of src.

    Returns the candidate grid and one array per metric, computed with
    ``sklearn.metrics`` from the hard predictions only, so nothing in the module's
    own arithmetic is reused.
    """
    scores = np.asarray(probabilities, dtype="float64")
    labels = np.asarray(target, dtype="int64")
    grid = threshold_grid(scores)
    metrics = {"accuracy": [], "f1": [], "f2": []}
    for threshold in grid:
        predicted = (scores >= threshold).astype("int64")
        metrics["accuracy"].append(accuracy_score(labels, predicted))
        metrics["f1"].append(f1_score(labels, predicted, zero_division=0))
        metrics["f2"].append(fbeta_score(labels, predicted, beta=2, zero_division=0))
    return grid, {name: np.asarray(values) for name, values in metrics.items()}


# --------------------------------------------------------------------------- #
# 1. The candidate set
# --------------------------------------------------------------------------- #


def test_grid_is_sorted_unique_and_contains_the_endpoints():
    probabilities = np.array([0.9, 0.8, 0.2, 0.1])
    grid = threshold_grid(probabilities)
    assert grid.ndim == 1
    assert np.all(np.diff(grid) > 0.0), "the grid must be strictly ascending"
    assert len(np.unique(grid)) == len(grid), "the grid must be deduplicated"
    assert grid.min() == 0.0 and grid.max() == 1.0
    assert np.all((grid >= 0.0) & (grid <= 1.0))


def test_grid_contains_every_observed_probability():
    probabilities = np.array([0.9137, 0.4004, 0.0042, 0.7771])
    grid = threshold_grid(probabilities)
    observed = np.unique(probabilities)
    assert set(observed.tolist()) <= set(grid.tolist())
    # A value off the lattice is kept exactly, not snapped to 0.001.
    assert 0.9137 in set(grid.tolist())


def test_grid_size_is_bounded_by_the_lattice_plus_the_observed_values():
    rng = np.random.default_rng(42)
    probabilities = np.round(rng.uniform(0.0, 1.0, size=200), 4)
    grid = threshold_grid(probabilities)
    lattice = np.round(np.arange(int(round(1 / GRID_STEP)) + 1) * GRID_STEP, 6)
    expected = np.unique(np.concatenate([lattice, np.unique(probabilities)]))
    assert len(grid) == len(expected)
    assert len(grid) <= len(lattice) + len(np.unique(probabilities))
    assert len(grid) >= len(lattice)
    np.testing.assert_array_equal(grid, expected)


def test_grid_is_deterministic():
    probabilities = np.array([0.42, 0.7, 0.13])
    first = threshold_grid(probabilities)
    second = threshold_grid(probabilities.copy())
    np.testing.assert_array_equal(first, second)
    # And independent of the input order: the grid is a set, sorted.
    np.testing.assert_array_equal(first, threshold_grid(probabilities[::-1]))


def test_grid_rejects_invalid_probabilities_and_steps():
    with pytest.raises(ThresholdError, match="must not be empty"):
        threshold_grid(np.array([]))
    with pytest.raises(ThresholdError, match="NaN or infinite"):
        threshold_grid(np.array([0.1, np.nan]))
    with pytest.raises(ThresholdError, match=r"must lie in \[0, 1\]"):
        threshold_grid(np.array([0.1, 1.5]))
    with pytest.raises(ThresholdError, match=r"must lie in \(0, 1\]"):
        threshold_grid(np.array([0.5]), step=0.0)
    with pytest.raises(ThresholdError, match="whole intervals"):
        threshold_grid(np.array([0.5]), step=0.3)


# --------------------------------------------------------------------------- #
# 2. The objective is F2 (not F1, not accuracy)
# --------------------------------------------------------------------------- #

#: A seven-row sample where the three objectives disagree:
#: accuracy prefers 0.89, F1 prefers 0.63 and F2 prefers 0.39.
_OBJECTIVE_PROBABILITIES = np.array([0.89, 0.55, 0.21, 0.85, 0.63, 0.56, 0.39])
_OBJECTIVE_TARGET = np.array([1, 0, 0, 0, 1, 0, 1])


def test_selection_matches_an_independent_f2_scan():
    """The chosen point is the F2 argmax of an independent scikit-learn scan."""
    grid, metrics = _independent_scores(_OBJECTIVE_PROBABILITIES, _OBJECTIVE_TARGET)
    expected_threshold = _larger_threshold_argmax(grid, metrics["f2"])
    expected_value = float(np.max(metrics["f2"]))

    result = select_threshold(_OBJECTIVE_PROBABILITIES, _OBJECTIVE_TARGET)
    assert result["objective"] == OBJECTIVE == "fbeta"
    assert result["beta"] == SELECTION_BETA
    assert float(result["threshold"]) == pytest.approx(expected_threshold, abs=1e-12)
    assert float(result["objective_value"]) == pytest.approx(expected_value, abs=1e-12)
    assert float(result["f2"]) == pytest.approx(expected_value, abs=1e-12)


def test_selection_is_f2_and_not_f1_or_accuracy():
    """The three objectives pick different cuts here, and F2 is the one used."""
    grid, metrics = _independent_scores(_OBJECTIVE_PROBABILITIES, _OBJECTIVE_TARGET)
    accuracy_threshold = _larger_threshold_argmax(grid, metrics["accuracy"])
    f1_threshold = _larger_threshold_argmax(grid, metrics["f1"])
    f2_threshold = _larger_threshold_argmax(grid, metrics["f2"])
    assert len({accuracy_threshold, f1_threshold, f2_threshold}) == 3, (
        "the fixture must separate the three objectives"
    )

    chosen = float(select_threshold(_OBJECTIVE_PROBABILITIES, _OBJECTIVE_TARGET)["threshold"])
    assert chosen == pytest.approx(f2_threshold, abs=1e-12)
    assert chosen != pytest.approx(f1_threshold, abs=1e-12)
    assert chosen != pytest.approx(accuracy_threshold, abs=1e-12)
    # The F2 value at the chosen point is the maximum of the independent scan.
    assert float(np.max(metrics["f2"])) == pytest.approx(
        float(select_threshold(_OBJECTIVE_PROBABILITIES, _OBJECTIVE_TARGET)["f2"]),
        abs=1e-12,
    )


def test_tie_break_chooses_the_larger_threshold_on_an_exact_tie():
    """Every cut in (0.2, 0.8] is perfect; the rule keeps the fewest contacts."""
    probabilities = np.array([0.9, 0.8, 0.2, 0.1])
    target = np.array([1, 1, 0, 0])
    curve = threshold_curve(probabilities, target)
    best = curve["f2"].max()
    assert best == pytest.approx(1.0, abs=0.0)
    tied = curve.loc[curve["f2"] == best, "threshold"]
    assert len(tied) > 1, "the fixture must contain an exact tie"
    assert float(tied.max()) == pytest.approx(0.8, abs=1e-12)

    result = select_threshold(probabilities, target)
    assert float(result["threshold"]) == pytest.approx(0.8, abs=1e-12)
    assert int(result["n_tied_best"]) == len(tied)
    assert result["tie_break"] == "larger_threshold"
    # The tie is exact, not approximate: identical counts, identical objective.
    assert curve.loc[curve["f2"] == best, "tp"].eq(2).all()
    assert curve.loc[curve["f2"] == best, "fp"].eq(0).all()


def test_selection_returns_the_documented_fields():
    result = select_threshold(_OBJECTIVE_PROBABILITIES, _OBJECTIVE_TARGET)
    required = {
        "threshold",
        "objective",
        "beta",
        "objective_value",
        "precision",
        "recall",
        "f1",
        "f2",
        "tn",
        "fp",
        "fn",
        "tp",
        "flagged",
        "flagged_share",
        "n_eval_rows",
        "n_candidates",
        "n_tied_best",
        "tie_break",
        "accuracy",
        "roc_auc",
        "pr_auc",
    }
    assert required <= set(result)
    assert int(result["n_eval_rows"]) == len(_OBJECTIVE_TARGET)
    assert int(result["flagged"]) == int(result["tp"]) + int(result["fp"])
    assert float(result["flagged_share"]) == pytest.approx(
        int(result["flagged"]) / len(_OBJECTIVE_TARGET), abs=1e-12
    )
    assert int(result["tp"]) + int(result["fp"]) + int(result["fn"]) + int(
        result["tn"]
    ) == len(_OBJECTIVE_TARGET)


def test_selection_rejects_degenerate_inputs():
    with pytest.raises(ThresholdError, match="both classes"):
        select_threshold(np.array([0.1, 0.2]), np.array([0, 0]))
    with pytest.raises(ThresholdError, match="does not match"):
        select_threshold(np.array([0.1, 0.2]), np.array([0, 1, 1]))
    with pytest.raises(ThresholdError, match="binary"):
        select_threshold(np.array([0.1, 0.2]), np.array([0, 2]))
    with pytest.raises(ThresholdError, match="beta"):
        select_threshold(_OBJECTIVE_PROBABILITIES, _OBJECTIVE_TARGET, beta=0.0)


# --------------------------------------------------------------------------- #
# 3. Curve consistency
# --------------------------------------------------------------------------- #


def test_curve_metrics_match_sklearn_from_the_stored_counts():
    probabilities = _OBJECTIVE_PROBABILITIES
    target = _OBJECTIVE_TARGET
    curve = threshold_curve(probabilities, target)
    assert tuple(curve.columns) == CURVE_COLUMNS
    labels = np.asarray(target, dtype="int64")
    for row in curve.itertuples(index=False):
        predicted = (probabilities >= row.threshold).astype("int64")
        assert row.precision == pytest.approx(
            precision_score(labels, predicted, zero_division=0), abs=1e-12
        )
        assert row.recall == pytest.approx(
            recall_score(labels, predicted, zero_division=0), abs=1e-12
        )
        assert row.f1 == pytest.approx(
            f1_score(labels, predicted, zero_division=0), abs=1e-12
        )
        assert row.f2 == pytest.approx(
            fbeta_score(labels, predicted, beta=2, zero_division=0), abs=1e-12
        )
        assert int(row.flagged) == int(predicted.sum())
        assert int(row.tp) == int(((predicted == 1) & (labels == 1)).sum())
        assert int(row.fp) == int(((predicted == 1) & (labels == 0)).sum())
        assert int(row.fn) == int(((predicted == 0) & (labels == 1)).sum())
        assert int(row.tn) == int(((predicted == 0) & (labels == 0)).sum())
        assert float(row.flagged_share) == pytest.approx(
            int(predicted.sum()) / len(labels), abs=1e-12
        )


def test_curve_counts_sum_to_the_row_count_at_every_threshold(analysis):
    curve = analysis.curve
    assert (curve["tp"] + curve["fp"] + curve["fn"] + curve["tn"]).eq(
        analysis.n_eval_rows
    ).all()
    assert (curve["flagged"] == curve["tp"] + curve["fp"]).all()
    assert curve["flagged"].between(0, analysis.n_eval_rows).all()
    # Flagging more rows cannot happen as the threshold rises.
    assert curve["flagged"].is_monotonic_decreasing
    assert curve["threshold"].is_monotonic_increasing
    assert not curve["threshold"].duplicated().any()


def test_evaluate_at_threshold_matches_the_curve_row(analysis, predictions):
    """T4.4 reuses this function, so it must agree with the curve exactly."""
    designated = str(analysis.decision["designated_candidate"])
    scores = np.asarray(predictions.probabilities[designated], dtype="float64")
    labels = np.asarray(predictions.targets, dtype="int64")
    for row in analysis.curve.iloc[[0, len(analysis.curve) // 2, -1]].itertuples(index=False):
        result = evaluate_at_threshold(scores, labels, float(row.threshold))
        assert result["threshold"] == pytest.approx(float(row.threshold), abs=0.0)
        for metric in ("precision", "recall", "f1", "f2", "flagged_share"):
            assert float(result[metric]) == pytest.approx(float(getattr(row, metric)), abs=1e-12)
        for cell in ("tn", "fp", "fn", "tp"):
            assert int(result[cell]) == int(getattr(row, cell))


# --------------------------------------------------------------------------- #
# 4. The real selection (pinned)
# --------------------------------------------------------------------------- #


def test_real_selection_reproduces_the_pinned_numbers(analysis, designated_row):
    decision = analysis.decision
    assert decision["designated_candidate"] == PINNED_DESIGNATED
    assert analysis.n_eval_rows == VALIDATION_ROWS
    assert int(designated_row["n_eval_rows"]) == VALIDATION_ROWS
    assert round(float(designated_row["threshold"]), 6) == PINNED_THRESHOLD
    assert round(float(designated_row["f2"]), 6) == PINNED_F2
    assert round(float(designated_row["f1"]), 6) == PINNED_F1
    assert round(float(designated_row["precision"]), 6) == PINNED_PRECISION
    assert round(float(designated_row["recall"]), 6) == PINNED_RECALL
    assert int(designated_row["flagged"]) == PINNED_FLAGGED
    assert int(designated_row["tn"]) == PINNED_TN
    assert int(designated_row["fp"]) == PINNED_FP
    assert int(designated_row["fn"]) == PINNED_FN
    assert int(designated_row["tp"]) == PINNED_TP
    assert len(analysis.curve) == PINNED_CURVE_ROWS
    # The chosen threshold is a *candidate*, i.e. it is on the documented grid.
    assert PINNED_THRESHOLD in set(
        np.round(analysis.curve["threshold"].to_numpy(), 6).tolist()
    )
    # The objective value is the F2 the report prints.
    assert round(float(designated_row["objective_value"]), 6) == PINNED_F2


def test_real_curve_peak_is_the_selected_threshold(analysis, designated_row):
    curve = analysis.curve
    assert float(curve["f2"].max()) == pytest.approx(float(designated_row["f2"]), abs=1e-12)
    peak = float(curve.loc[curve["f2"] == curve["f2"].max(), "threshold"].max())
    assert peak == pytest.approx(float(designated_row["threshold"]), abs=1e-12)


def test_inherited_threshold_row_matches_the_t4_1_evidence(analysis, predictions):
    """The 0.5 comparison is the T4.1 operating point, not a re-fit."""
    inherited = analysis.inherited
    assert inherited["threshold"] == pytest.approx(DECISION_THRESHOLD, abs=0.0)
    assert int(inherited["flagged"]) == PINNED_INHERITED_FLAGGED
    assert int(inherited["tp"]) == PINNED_INHERITED_TP
    assert int(inherited["fp"]) == PINNED_INHERITED_FP
    assert int(inherited["fn"]) == PINNED_INHERITED_FN
    assert round(float(inherited["f2"]), 6) == PINNED_INHERITED_F2
    # It agrees with ``src.modeling.score_probabilities`` at the same threshold.
    designated = str(analysis.decision["designated_candidate"])
    scores = np.asarray(predictions.probabilities[designated], dtype="float64")
    labels = np.asarray(predictions.targets, dtype="int64")
    shared = modeling_module.score_probabilities(labels, scores, threshold=DECISION_THRESHOLD)
    for metric in ("precision", "recall", "f1"):
        assert float(inherited[metric]) == pytest.approx(shared[metric], abs=1e-12)


def test_every_model_gets_its_own_threshold_and_exactly_one_is_designated(
    analysis, predictions
):
    table = analysis.table
    assert tuple(table["model"]) == analysis.models
    assert tuple(table.columns) == MODEL_THRESHOLD_COLUMNS
    assert table["designated"].dtype == bool
    assert int(table["designated"].sum()) == 1
    assert table["n_eval_rows"].eq(VALIDATION_ROWS).all()
    assert table["beta"].eq(SELECTION_BETA).all()
    assert table["objective"].eq(OBJECTIVE).all()
    indexed = table.set_index("model")
    # Every selected point is a candidate of that model's own grid.
    for name in analysis.models:
        grid = threshold_grid(
            np.asarray(predictions.probabilities[name], dtype="float64")
        )
        assert round(float(indexed.loc[name, "threshold"]), 6) in set(
            np.round(grid, 6).tolist()
        ), name
    # Thresholds are model-specific, so they must not all be identical.
    assert table["threshold"].nunique() > 1


# --------------------------------------------------------------------------- #
# 5. The designation rule
# --------------------------------------------------------------------------- #


def test_designation_pool_is_the_three_tuned_pipelines(analysis):
    decision = analysis.decision
    assert tuple(decision["pool"]) == DESIGNATED_POOL
    assert all(name.startswith("tuned_") for name in decision["pool"])
    assert set(PARSIMONY_ORDER) == {
        name[len("tuned_"):] for name in decision["pool"]
    }


def test_designation_prefers_the_simplest_model_within_one_fold_std(analysis):
    decision = analysis.decision
    pr_auc = decision["pr_auc"]
    # The best validation PR-AUC is the maximum of the pool.
    assert decision["best_pr_auc"] == pytest.approx(max(pr_auc.values()), abs=1e-12)
    assert pr_auc[decision["best_model"]] == pytest.approx(
        decision["best_pr_auc"], abs=1e-12
    )
    # The band is one fold standard deviation read from the committed T3.5 table.
    assert decision["band_fold_stds"] == 1
    assert decision["band"] == pytest.approx(decision["band_fold_std"], abs=1e-12)
    assert decision["floor"] == pytest.approx(
        decision["best_pr_auc"] - decision["band"], abs=1e-12
    )
    expected_within = tuple(
        name for name in decision["pool"] if pr_auc[name] >= decision["floor"]
    )
    assert decision["within_band"] == expected_within
    # The designated model is the lowest parsimony rank inside the band.
    ranks = {name: decision["parsimony_rank"][name] for name in decision["within_band"]}
    assert decision["designated_candidate"] == min(ranks, key=ranks.get)
    assert decision["parsimony_rank"][decision["designated_candidate"]] == min(
        decision["parsimony_rank"].values()
    )


def test_designation_does_not_depend_on_the_threshold_objective(analysis, predictions):
    """The candidate is chosen on PR-AUC, so the objective cannot move it."""
    for beta in (1.0, 2.0, 3.0):
        again = threshold_analysis(predictions, beta=beta)
        assert (
            again.decision["designated_candidate"]
            == analysis.decision["designated_candidate"]
        ), beta


def test_designation_reads_the_committed_tuning_table(predictions, tmp_path):
    with pytest.raises(ThresholdError, match="does not exist"):
        designate_candidate(predictions, tuning_path=tmp_path / "absent.csv")


def test_designation_rejects_a_missing_pool_member(train_frame, validation_frame):
    partial = validation_predictions(
        train_frame,
        validation_frame,
        models=("dummy_prior", "logistic_regression"),
    )
    with pytest.raises(ThresholdError, match="designation pool needs"):
        designate_candidate(partial)


# --------------------------------------------------------------------------- #
# 6. Selection happens on validation scores, not on training-fit scores
# --------------------------------------------------------------------------- #


def test_in_sample_selection_differs_from_the_validation_selection(
    train_frame, validation_frame, predictions, designated_row
):
    """Falsifiability: the claim "chosen on validation" is measurable.

    The same designated pipeline is fitted on the training rows and scored on
    those same rows (in-sample). Selecting a threshold there gives a different
    cut and a higher F2, which is exactly the optimism that choosing on
    validation avoids.
    """
    designated = str(
        designate_candidate(predictions)["designated_candidate"]
    )
    specs = build_model_specs()
    pipeline, _, _ = fit_model_pipeline(
        train_frame, clone(specs[designated].estimator)
    )
    features, target = training_features_and_target(train_frame)
    in_sample = np.asarray(pipeline.predict_proba(features)[:, 1], dtype="float64")

    in_sample_result = select_threshold(in_sample, np.asarray(target, dtype="int64"))
    validation_result = select_threshold(
        np.asarray(predictions.probabilities[designated], dtype="float64"),
        np.asarray(predictions.targets, dtype="int64"),
    )
    assert float(in_sample_result["threshold"]) != pytest.approx(
        float(validation_result["threshold"]), abs=1e-12
    ), "in-sample and validation selection must not coincide"
    assert float(in_sample_result["threshold"]) == pytest.approx(
        float(in_sample_result["threshold"]), abs=0.0
    )
    # In-sample selection is optimistic, which is why it is not used.
    assert float(in_sample_result["f2"]) > float(validation_result["f2"])
    # The validation result is the one the report and the table carry.
    assert float(validation_result["threshold"]) == pytest.approx(
        float(designated_row["threshold"]), abs=1e-12
    )
    assert int(validation_result["n_eval_rows"]) == VALIDATION_ROWS


# --------------------------------------------------------------------------- #
# 7. The report and the curve CSV
# --------------------------------------------------------------------------- #


def test_report_states_the_objective_and_the_chosen_point(analysis, designated_row):
    text = render_threshold_report(analysis)
    lowered = text.lower()
    assert "fbeta" in lowered
    assert "F2" in text
    assert "beta = 2" in text
    assert f"{SELECTION_BETA:.1f}" in text
    assert _fixed6(designated_row["threshold"]) in text
    assert _fixed6(designated_row["f2"]) in text
    assert _fixed6(designated_row["precision"]) in text
    assert _fixed6(designated_row["recall"]) in text
    assert f"{int(designated_row['flagged']):,}" in text
    assert "0.50" in text, "the inherited default must be shown next to the choice"
    assert "reports/threshold_curve.csv" in text
    assert str(analysis.decision["designated_candidate"]) in text
    assert "designated_candidate" in text
    assert "not the *final model*" in text


def test_report_contains_the_required_caveats(analysis):
    text = render_threshold_report(analysis)
    lowered = text.lower()
    assert "validation split is now spent" in lowered
    assert "T4.4" in text
    assert "not a forecast" in lowered
    assert "no test row" in lowered
    assert "no further tuning" in lowered
    assert "0 of 8 availability hypotheses" in text
    assert "1,127" in text
    assert "4,507" in text
    assert "capacity" in lowered
    # The trade-off is priced in absolute counts, not only in ratios.
    assert "buys" in lowered and "sells" in lowered


def test_report_regenerates_byte_identically(analysis, tmp_path):
    first = write_threshold_report(analysis, path=tmp_path / "first.md")
    second = write_threshold_report(analysis, path=tmp_path / "second.md")
    assert first.read_bytes() == second.read_bytes()
    payload = first.read_bytes()
    assert payload.endswith(b"\n") and b"\r\n" not in payload
    assert hashlib.sha256(payload).hexdigest() == hashlib.sha256(
        second.read_bytes()
    ).hexdigest()


def test_committed_report_matches_a_regeneration(analysis):
    committed = DEFAULT_REPORT_PATH
    assert committed.exists(), (
        "reports/threshold_analysis.md must be committed; run "
        "`.venv/bin/python -m src.threshold`"
    )
    assert committed.read_bytes() == render_threshold_report(analysis).encode("utf-8"), (
        "the committed report differs from a regeneration; re-run "
        "`.venv/bin/python -m src.threshold`"
    )


def test_curve_csv_regenerates_byte_identically_and_is_committed(analysis, tmp_path):
    first = save_threshold_curve(analysis.curve, tmp_path / "first.csv")
    second = save_threshold_curve(analysis.curve, tmp_path / "second.csv")
    assert first.read_bytes() == second.read_bytes()
    payload = first.read_bytes()
    assert payload.endswith(b"\n") and b"\r\n" not in payload
    assert DEFAULT_CURVE_PATH.exists(), (
        "reports/threshold_curve.csv must be committed; run "
        "`.venv/bin/python -m src.threshold`"
    )
    assert DEFAULT_CURVE_PATH.read_bytes() == payload, (
        "the committed curve differs from a regeneration; re-run "
        "`.venv/bin/python -m src.threshold`"
    )
    written = pd.read_csv(first)
    assert tuple(written.columns) == CURVE_COLUMNS
    assert len(written) == len(analysis.curve)
    assert written["threshold"].is_monotonic_increasing


def test_report_and_curve_reject_a_wrong_suffix(analysis, tmp_path):
    with pytest.raises(ThresholdError, match="markdown"):
        write_threshold_report(analysis, path=tmp_path / "report.csv")
    with pytest.raises(ThresholdError, match="CSV"):
        save_threshold_curve(analysis.curve, tmp_path / "curve.md")


# --------------------------------------------------------------------------- #
# 8. No test-set use
# --------------------------------------------------------------------------- #


def test_module_never_calls_a_split_loader():
    """AST guard: the module cannot reach a split by name."""
    called = _called_function_names(_module_tree())
    assert not called & FORBIDDEN_SPLIT_LOADERS, (
        f"src/threshold.py must never load a split, "
        f"calls {sorted(called & FORBIDDEN_SPLIT_LOADERS)}"
    )
    # The permitted row source is the validation-only selector from T3.3, and the
    # fitting path is reused from T4.1 rather than re-implemented here.
    assert "load_validation_frame" in called
    assert "validation_predictions" in called
    assert "fit_model_pipeline" not in called, (
        "the module must reuse src.evaluation's fitting path, not refit models"
    )


def test_split_labels_keep_train_and_validation_disjoint_from_test():
    """Only split labels are read here; no test row value is selected."""
    indices = split_module.load_or_create_split_indices(split_module.load_raw())
    by_split = {
        name: set(indices.loc[indices["split"] == name, "row_index"].tolist())
        for name in ("train", "validation", "test")
    }
    assert {name: len(rows) for name, rows in by_split.items()} == {
        "train": TRAIN_ROWS,
        "validation": VALIDATION_ROWS,
        "test": TEST_ROWS,
    }
    assert not (by_split["train"] | by_split["validation"]) & by_split["test"]
    assert by_split["train"] | by_split["validation"] | by_split["test"] == set(
        range(TOTAL_ROWS)
    )
    assert not by_split["train"] & by_split["validation"]


def test_loaded_frames_have_the_documented_sizes(train_frame, validation_frame):
    assert len(train_frame) == TRAIN_ROWS
    assert len(validation_frame) == VALIDATION_ROWS
    assert not set(train_frame[ID_COLUMN]) & set(validation_frame[ID_COLUMN])
    assert set(validation_frame[TARGET].unique()) == {0, 1}


# --------------------------------------------------------------------------- #
# 9. No frozen statistics in src/
# --------------------------------------------------------------------------- #


def test_module_holds_only_protocol_floats():
    """A measured score or threshold is evidence, not an invariant."""
    float_constants = {
        name: value
        for name, value in vars(threshold_module).items()
        if name.isupper() and isinstance(value, float)
    }
    assert set(float_constants) == {
        "CAPACITY_FRACTION",
        "DECISION_THRESHOLD",
        "SELECTION_BETA",
        "GRID_STEP",
    }, f"measured floats must not be frozen in src: {sorted(float_constants)}"
    # All four are documented rule parameters: the inherited default this task
    # compares against, the objective's beta, the candidate lattice, and the
    # capacity slice reported next to the chosen point.
    assert float_constants["DECISION_THRESHOLD"] is modeling_module.DECISION_THRESHOLD
    assert float_constants["SELECTION_BETA"] == 2.0
    assert float_constants["GRID_STEP"] == 0.001
    assert float_constants["CAPACITY_FRACTION"] == 0.10

    source = (PROJECT_ROOT / "src" / "threshold.py").read_text(encoding="utf-8")
    for forbidden in (
        "MEASURED_THRESHOLD",
        "SELECTED_THRESHOLD",
        "EXPECTED_F2",
        "VALIDATION_F2",
        "FROZEN_SCORES",
    ):
        assert forbidden not in source, f"{forbidden} must not be frozen in src"
    # The chosen threshold and its metrics are computed, never stored.
    for measured in ("0.368587", "0.744264", "0.450085", "0.889632", "0.674360"):
        assert measured not in source, f"{measured} is a measurement, not a constant"

    for name, value in vars(threshold_module).items():
        if not name.isupper():
            continue
        if isinstance(value, (list, tuple)) and value and all(
            isinstance(item, float) for item in value
        ):
            raise AssertionError(f"{name} looks like a frozen list of measured values")


def test_import_time_assertions_are_structural_only():
    tree = _module_tree()
    module_asserts = [node for node in tree.body if isinstance(node, ast.Assert)]
    assert module_asserts, "expected the structural import-time assertions"
    for node in module_asserts:
        assert not any(
            isinstance(child, ast.Constant) and isinstance(child.value, float)
            for child in ast.walk(node.test)
        ), "an import-time assertion compares against a float literal"


def test_module_imports_under_python_optimised_mode():
    result = subprocess.run(
        [sys.executable, "-O", "-c", "import src.threshold"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256
