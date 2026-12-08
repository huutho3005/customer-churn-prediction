"""Tests for T4.4 error analysis and the final test evaluation.

What is checked
---------------
1. **Part A is validation-only.** The error analysis runs on explicit frames, so
   a monkeypatch that makes every split loader raise leaves it working, and an AST
   guard shows that ``main`` is the only function in ``src/final_evaluation.py``
   that calls a split loader.
2. **Part A is internally consistent and deterministic.** The four confusion
   cells match ``src.evaluation.confusion_matrix_data`` at the same threshold and
   sum to the validation row count; the calibration deciles cover every row and
   sum to the validation churners; two calls return identical tables.
3. **Part B reads the test split once, at the frozen threshold.** The row count,
   prevalence and confusion cells are re-derived with scikit-learn from the stored
   probabilities; PR-AUC, ROC-AUC, precision, recall, F1, F2 and accuracy match an
   independent computation to 1e-12; the dummy floor is the prevalence (PR-AUC) and
   0.5 (ROC-AUC), derived from the labels rather than scored so that the test
   features reach ``predict_proba`` exactly once.
4. **Threshold provenance.** The reported threshold equals the F2-optimal cut on
   the *validation* probabilities and differs from the cut a search on the test
   rows would return, so the final evaluation is not test-tuned.
5. **Bootstrap.** The intervals are deterministic for ``random_state=42``,
   bracketed correctly, and an independent replication of the stratified resample
   reproduces the recall interval to 1e-12 with the threshold held fixed.
6. **No refit drift.** A fresh pipeline built from the committed tuning row
   reproduces the stored test probabilities to 1e-12 and its preprocessing
   fingerprint equals a training-only reference fit.
7. **The report.** It is byte-identical on re-run, contains the required caveats
   and no causal verb, and its numbers are the artifacts' numbers.
8. **No frozen statistics.** The only uppercase float constants are documented
   rule parameters, no measured value appears in the source, the import-time
   assertions are structural, and ``python -O -c "import ..."`` succeeds.

The test split is read once, in the module-scoped ``frames`` fixture, which is
the authorized final evaluation; no earlier task inspected it.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

import src.final_evaluation as final_module
from src.data import clean_frame, fitted_parameters_fingerprint
from src.evaluation import (
    CAPACITY_FRACTION,
    confusion_matrix_data,
)
from src.final_evaluation import (
    BOOTSTRAP_METRICS,
    CALIBRATION_COLUMNS,
    CELL_ORDER,
    DEFAULT_REPORT_PATH,
    FOCUS_PROFILE_COLUMNS,
    NUMERIC_PROFILE_COLUMNS,
    REPORTED_TEST_METRICS,
    FinalEvaluationError,
    bootstrap_intervals,
    error_analysis,
    evaluate_test,
    pre_registration_plan,
    render_report,
    validation_analysis,
    write_figures,
    write_report,
)
from src.modeling import DECISION_THRESHOLD
from src.preprocessing import (
    build_model_pipeline,
    fit_model_pipeline,
    training_features_and_target,
)
from src.split import (
    INDICES_PATH,
    PROJECT_ROOT,
    RAW_PATH,
    get_splits,
    load_or_create_split_indices,
    load_raw,
)
from src.threshold import SELECTION_BETA, select_threshold
from src.tuning import build_estimator, selected_parameters

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"

TRAIN_ROWS = 4507
VALIDATION_ROWS = 1127
VALIDATION_POSITIVES = 299
TEST_ROWS = 1409
TEST_POSITIVES = 374

TUNING_PATH = PROJECT_ROOT / "reports" / "tuning_results.csv"

FORBIDDEN_SPLIT_LOADERS = {
    "get_splits",
    "load_or_create_split_indices",
    "split_frames_for_verification",
    "clean_splits",
    "describe_splits",
    "load_raw",
}

CAUSAL_VERBS = ("drives", "causes", "leads to", "reduces churn", "lowers churn")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


# --------------------------------------------------------------------------- #
# Fixtures: the one authorized read of the saved split
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cleaned (train, validation, test) frames from the saved split indices."""
    raw = load_raw()
    indices = load_or_create_split_indices(raw)
    train, validation, test = get_splits(raw, indices)
    return clean_frame(train), clean_frame(validation), clean_frame(test)


@pytest.fixture(scope="module")
def artifacts(frames):
    """Everything T4.4 produces, computed once for the whole module."""
    train, validation, test = frames
    predictions, analysis = validation_analysis(train, validation)
    plan = pre_registration_plan(analysis)
    evaluation = evaluate_test(
        train,
        test,
        threshold=float(plan["threshold"]),
        model=str(plan["model"]),
    )
    report = render_report(analysis, evaluation, plan)
    return SimpleNamespace(
        train=train,
        validation=validation,
        test=test,
        predictions=predictions,
        analysis=analysis,
        plan=plan,
        evaluation=evaluation,
        report=report,
    )


# --------------------------------------------------------------------------- #
# AST helpers
# --------------------------------------------------------------------------- #


def _called_names(node) -> set[str]:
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
    source = (PROJECT_ROOT / "src" / "final_evaluation.py").read_text(encoding="utf-8")
    return ast.parse(source)


# --------------------------------------------------------------------------- #
# 1. Part A: validation-only, consistent, deterministic
# --------------------------------------------------------------------------- #


def test_validation_analysis_stays_on_the_validation_rows(artifacts):
    analysis = artifacts.analysis
    assert analysis.n_rows == VALIDATION_ROWS
    assert analysis.n_positives == VALIDATION_POSITIVES
    assert analysis.n_train_rows == TRAIN_ROWS
    assert analysis.model == artifacts.plan["model"]
    assert analysis.model in artifacts.predictions.models
    assert 0.0 < analysis.threshold < 1.0
    assert analysis.beta == SELECTION_BETA


def test_error_analysis_tables_have_the_documented_schema(artifacts):
    analysis = artifacts.analysis
    assert tuple(analysis.numeric_profile.columns) == NUMERIC_PROFILE_COLUMNS
    assert tuple(analysis.focus_profile.columns) == FOCUS_PROFILE_COLUMNS
    assert tuple(analysis.calibration.columns) == CALIBRATION_COLUMNS
    assert tuple(analysis.numeric_profile["cell"]) == CELL_ORDER
    assert tuple(analysis.focus_profile["cell"]) == CELL_ORDER
    assert tuple(analysis.calibration["decile"]) == tuple(range(1, 11))


def test_confusion_cells_match_the_shared_confusion_matrix(artifacts):
    analysis = artifacts.analysis
    expected = confusion_matrix_data(
        artifacts.predictions, analysis.model, threshold=analysis.threshold
    )
    for cell in CELL_ORDER:
        assert analysis.counts[cell.lower()] == expected[cell.lower()]
    assert sum(analysis.counts.values()) == VALIDATION_ROWS
    assert analysis.flagged == analysis.counts["tp"] + analysis.counts["fp"]
    assert analysis.flagged == expected["tp"] + expected["fp"]
    assert expected["n"] == VALIDATION_ROWS
    assert expected["threshold"] == analysis.threshold


def test_calibration_deciles_cover_every_validation_row(artifacts):
    calibration = artifacts.analysis.calibration
    assert int(calibration["n"].sum()) == VALIDATION_ROWS
    assert int(calibration["positives"].sum()) == VALIDATION_POSITIVES
    weighted = float(
        (calibration["observed_rate"] * calibration["n"]).sum() / VALIDATION_ROWS
    )
    assert weighted == pytest.approx(artifacts.analysis.prevalence, abs=1e-12)
    assert calibration["mean_predicted"].is_monotonic_increasing
    assert calibration["n"].max() - calibration["n"].min() <= 1


def test_error_analysis_is_deterministic(artifacts):
    analysis = artifacts.analysis
    first = error_analysis(
        artifacts.validation,
        artifacts.predictions,
        model=analysis.model,
        threshold=analysis.threshold,
        selection=analysis.selection,
    )
    second = error_analysis(
        artifacts.validation,
        artifacts.predictions,
        model=analysis.model,
        threshold=analysis.threshold,
        selection=analysis.selection,
    )
    pd.testing.assert_frame_equal(
        first.numeric_profile, second.numeric_profile, check_exact=True
    )
    pd.testing.assert_frame_equal(
        first.focus_profile, second.focus_profile, check_exact=True
    )
    pd.testing.assert_frame_equal(
        first.calibration, second.calibration, check_exact=True
    )
    assert first.counts == second.counts
    assert first.overall == second.overall


def test_part_a_runs_with_every_split_loader_disabled(artifacts, monkeypatch):
    def _raise(*args, **kwargs):  # pragma: no cover - must never run
        raise AssertionError("the error analysis must not load a split")

    for name in ("load_raw", "load_or_create_split_indices", "get_splits"):
        monkeypatch.setattr(final_module, name, _raise)
    analysis = artifacts.analysis
    rebuilt = error_analysis(
        artifacts.validation,
        artifacts.predictions,
        model=analysis.model,
        threshold=analysis.threshold,
        selection=analysis.selection,
    )
    assert rebuilt.counts == analysis.counts
    assert rebuilt.n_rows == VALIDATION_ROWS


def test_only_main_calls_a_split_loader():
    """AST guard: the one test read happens inside ``main`` and nowhere else."""
    tree = _module_tree()
    called = {
        node.name: _called_names(node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    loaders = {
        name: sorted(names & FORBIDDEN_SPLIT_LOADERS)
        for name, names in called.items()
        if names & FORBIDDEN_SPLIT_LOADERS
    }
    assert loaders == {
        "main": ["get_splits", "load_or_create_split_indices", "load_raw"]
    }, f"only main may read the saved split, got {loaders}"
    assert "evaluate_test" in called["main"]
    assert "validation_analysis" in called["main"]
    module_level = _called_names(
        ast.Module(
            body=[
                node
                for node in tree.body
                if not isinstance(node, (ast.FunctionDef, ast.ClassDef))
            ],
            type_ignores=[],
        )
    )
    assert not module_level & FORBIDDEN_SPLIT_LOADERS


# --------------------------------------------------------------------------- #
# 2. Pre-registration and threshold provenance
# --------------------------------------------------------------------------- #


def test_plan_is_a_function_of_the_validation_artifacts_only(artifacts):
    plan = artifacts.plan
    assert list(inspect.signature(pre_registration_plan).parameters) == ["analysis"]
    assert plan["model"] == artifacts.analysis.model
    assert plan["threshold"] == artifacts.analysis.threshold
    assert plan["threshold_source"] == "validation split only"
    assert plan["validation_rows"] == VALIDATION_ROWS
    assert plan["test_rows_read"] == 0
    assert plan["further_tuning"] == "none"
    assert tuple(plan["metrics"]) == REPORTED_TEST_METRICS
    assert tuple(plan["bootstrap_metrics"]) == BOOTSTRAP_METRICS
    assert plan["n_boot"] == 2000
    assert plan["random_state"] == 42
    assert plan["stratified"] is True
    assert plan["threshold_fixed"] is True


def test_reported_threshold_is_the_validation_f2_optimum(artifacts):
    analysis = artifacts.analysis
    selection = select_threshold(
        artifacts.predictions.probabilities[analysis.model],
        artifacts.predictions.targets,
    )
    assert selection["threshold"] == analysis.threshold
    assert selection["objective"] == "fbeta"
    assert float(selection["objective_value"]) == pytest.approx(
        analysis.overall["f2"], abs=1e-12
    )
    assert float(artifacts.plan["objective_value"]) == pytest.approx(
        float(selection["objective_value"]), abs=1e-12
    )


def test_reported_threshold_is_not_the_test_optimal_cut(artifacts):
    evaluation = artifacts.evaluation
    test_selection = select_threshold(
        evaluation.probabilities, evaluation.targets
    )
    assert test_selection["threshold"] != evaluation.threshold
    assert evaluation.threshold == artifacts.analysis.threshold
    assert evaluation.threshold == artifacts.plan["threshold"]


# --------------------------------------------------------------------------- #
# 3. Part B: the single test evaluation
# --------------------------------------------------------------------------- #


def test_test_evaluation_covers_the_documented_rows(artifacts):
    evaluation = artifacts.evaluation
    assert evaluation.n_rows == TEST_ROWS
    assert evaluation.n_positives == TEST_POSITIVES
    assert evaluation.prevalence == pytest.approx(
        TEST_POSITIVES / TEST_ROWS, abs=1e-12
    )
    assert evaluation.n_train_rows == TRAIN_ROWS
    assert evaluation.model == artifacts.analysis.model
    assert evaluation.threshold == artifacts.analysis.threshold


def test_test_confusion_counts_match_an_independent_computation(artifacts):
    evaluation = artifacts.evaluation
    predicted = (evaluation.probabilities >= evaluation.threshold).astype("int64")
    matrix = confusion_matrix(evaluation.targets, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    assert evaluation.counts == {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    assert sum(evaluation.counts.values()) == TEST_ROWS
    assert evaluation.flagged == tp + fp
    assert evaluation.flagged_share == pytest.approx((tp + fp) / TEST_ROWS, abs=1e-12)


def test_test_metrics_match_an_independent_sklearn_computation(artifacts):
    evaluation = artifacts.evaluation
    labels = evaluation.targets
    scores = evaluation.probabilities
    predicted = (scores >= evaluation.threshold).astype("int64")
    expected = {
        "pr_auc": average_precision_score(labels, scores),
        "roc_auc": roc_auc_score(labels, scores),
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "f2": fbeta_score(labels, predicted, beta=2.0, zero_division=0),
    }
    for metric, value in expected.items():
        assert evaluation.metrics[metric] == pytest.approx(value, abs=1e-12), metric
    assert set(REPORTED_TEST_METRICS) <= set(evaluation.metrics)
    assert set(BOOTSTRAP_METRICS) <= set(evaluation.metrics)


def test_dummy_floor_is_the_prevalence_and_no_skill(artifacts):
    evaluation = artifacts.evaluation
    assert evaluation.dummy["pr_auc"] == pytest.approx(
        evaluation.prevalence, abs=1e-12
    )
    assert evaluation.dummy["roc_auc"] == pytest.approx(0.5, abs=1e-12)

def test_evaluate_test_scores_the_test_rows_exactly_once():
    """The single-read guarantee is structural, not a wording choice.

    A constant-score baseline has a known PR-AUC (the prevalence) and ROC-AUC
    (0.5), so the no-skill floor is derived and the test features reach
    ``predict_proba`` exactly once. Counting the calls in the source makes a
    second scoring pass -- which would contradict the one-read claim -- fail
    loudly instead of passing review unnoticed.
    """
    source = inspect.getsource(final_module.evaluate_test)
    calls = [
        node
        for node in ast.walk(ast.parse(textwrap.dedent(source)))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "predict_proba"
    ]
    assert len(calls) == 1, (
        f"evaluate_test makes {len(calls)} predict_proba calls; the test rows must "
        "be scored exactly once"
    )


def test_inherited_half_threshold_row_is_the_shared_definition(artifacts):
    evaluation = artifacts.evaluation
    predicted = (evaluation.probabilities >= DECISION_THRESHOLD).astype("int64")
    assert evaluation.at_half["flagged"] == int(predicted.sum())
    assert evaluation.at_half["precision"] == pytest.approx(
        precision_score(evaluation.targets, predicted, zero_division=0), abs=1e-12
    )
    assert evaluation.at_half["recall"] == pytest.approx(
        recall_score(evaluation.targets, predicted, zero_division=0), abs=1e-12
    )


# --------------------------------------------------------------------------- #
# 4. Bootstrap intervals
# --------------------------------------------------------------------------- #


def test_bootstrap_is_deterministic_and_bracketed(artifacts):
    evaluation = artifacts.evaluation
    first = bootstrap_intervals(
        evaluation.targets, evaluation.probabilities, threshold=evaluation.threshold
    )
    second = bootstrap_intervals(
        evaluation.targets, evaluation.probabilities, threshold=evaluation.threshold
    )
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert tuple(first["metric"]) == BOOTSTRAP_METRICS
    assert (first["low"] <= first["high"]).all()
    for row in first.itertuples(index=False):
        assert row.estimate == pytest.approx(
            evaluation.metrics[row.metric], abs=1e-12
        )


def test_bootstrap_resamples_stratified_with_a_fixed_threshold(artifacts):
    """Independent replication of the recall interval from the same seed."""
    evaluation = artifacts.evaluation
    labels = np.asarray(evaluation.targets, dtype="int64")
    scores = np.asarray(evaluation.probabilities, dtype="float64")
    positives = np.flatnonzero(labels == 1)
    negatives = np.flatnonzero(labels == 0)
    generator = np.random.default_rng(42)
    values = np.empty(2000, dtype="float64")
    for draw in range(2000):
        sample = np.concatenate(
            [
                generator.choice(positives, size=positives.size, replace=True),
                generator.choice(negatives, size=negatives.size, replace=True),
            ]
        )
        predicted = (scores[sample] >= evaluation.threshold).astype("int64")
        values[draw] = recall_score(
            labels[sample], predicted, zero_division=0
        )
    low, high = np.percentile(values, [2.5, 97.5])
    row = evaluation.bootstrap.set_index("metric").loc["recall"]
    assert float(row["low"]) == pytest.approx(float(low), abs=1e-12)
    assert float(row["high"]) == pytest.approx(float(high), abs=1e-12)
    # The interval is not vacuous: the point estimate lies inside it.
    assert float(row["low"]) <= float(row["estimate"]) <= float(row["high"])


def test_bootstrap_rejects_an_unregistered_metric(artifacts):
    evaluation = artifacts.evaluation
    with pytest.raises(FinalEvaluationError, match="no bootstrap definition"):
        bootstrap_intervals(
            evaluation.targets,
            evaluation.probabilities,
            threshold=evaluation.threshold,
            metrics=("accuracy",),
        )


# --------------------------------------------------------------------------- #
# 5. Hyperparameters and refit stability
# --------------------------------------------------------------------------- #


def test_hyperparameters_are_the_committed_selected_row(artifacts):
    evaluation = artifacts.evaluation
    table = pd.read_csv(TUNING_PATH)
    selected = selected_parameters(table)
    assert selected[evaluation.family] == evaluation.params
    row = table.loc[
        table["selected"].astype(bool) & (table["family"] == evaluation.family)
    ]
    assert len(row) == 1
    assert str(row.iloc[0]["params"]) == evaluation.params_label


def test_a_fresh_fit_reproduces_the_stored_probabilities(artifacts):
    evaluation = artifacts.evaluation
    pipeline, _, _ = fit_model_pipeline(
        artifacts.train, build_estimator(evaluation.family, evaluation.params)
    )
    train_features, _ = training_features_and_target(artifacts.train)
    reference = build_model_pipeline().fit(train_features)
    reference_fingerprint = fitted_parameters_fingerprint(
        reference.named_steps["preprocessor"]
    )
    fingerprint = fitted_parameters_fingerprint(pipeline.named_steps["preprocessor"])
    assert fingerprint == reference_fingerprint
    assert fingerprint == evaluation.fingerprint
    test_features, _ = training_features_and_target(artifacts.test)
    probabilities = pipeline.predict_proba(test_features)[:, 1]
    np.testing.assert_allclose(
        probabilities, evaluation.probabilities, rtol=0.0, atol=1e-12
    )


def test_evaluate_test_rejects_a_non_tuned_model_and_a_bad_threshold(artifacts):
    with pytest.raises(FinalEvaluationError, match="not a T3.5 tuned pipeline"):
        evaluate_test(
            artifacts.train,
            artifacts.test,
            threshold=artifacts.evaluation.threshold,
            model="logistic_regression",
        )
    with pytest.raises(FinalEvaluationError, match="strictly inside"):
        evaluate_test(
            artifacts.train,
            artifacts.test,
            threshold=1.0,
            model=artifacts.evaluation.model,
        )


# --------------------------------------------------------------------------- #
# 6. The report
# --------------------------------------------------------------------------- #


def test_report_states_the_required_scope_and_caveats(artifacts):
    report = artifacts.report
    lowered = report.lower()
    for phrase in (
        "single test-set read",
        "not a forecast",
        "retrospective",
        "no further tuning",
        "bootstrap",
        "segment-level caveat",
    ):
        assert phrase in lowered, phrase
    assert "T5" in report, "the follow-up tasks must be named with their case"
    assert "0 of 8 availability hypotheses" in report
    assert "selection optimism" in lowered
    assert "nested cv" in lowered
    assert "validation-derived" in lowered
    for cell in ("TP", "FN", "FP", "TN"):
        assert f"| {cell} |" in report


def test_report_has_no_causal_verb(artifacts):
    lowered = artifacts.report.lower()
    for verb in CAUSAL_VERBS:
        assert verb not in lowered, verb


def test_report_numbers_are_the_artifact_numbers(artifacts):
    report = artifacts.report
    evaluation = artifacts.evaluation
    analysis = artifacts.analysis
    assert f"{evaluation.n_rows:,}" in report
    assert f"{analysis.n_rows:,}" in report
    assert f"{evaluation.threshold:.6f}" in report
    for metric in REPORTED_TEST_METRICS:
        assert f"{evaluation.metrics[metric]:.6f}" in report, metric
    for row in evaluation.bootstrap.itertuples(index=False):
        assert f"{row.low:.6f}" in report
        assert f"{row.high:.6f}" in report
    assert f"{evaluation.dummy['pr_auc']:.6f}" in report
    assert f"{evaluation.at_half['precision']:.6f}" in report


def test_report_regenerates_byte_identically(artifacts, tmp_path):
    first = write_report(artifacts.report, tmp_path / "first.md")
    second = write_report(artifacts.report, tmp_path / "second.md")
    assert first.read_bytes() == second.read_bytes()
    payload = first.read_bytes()
    assert payload.endswith(b"\n") and b"\r\n" not in payload
    assert hashlib.sha256(payload).hexdigest() == hashlib.sha256(
        second.read_bytes()
    ).hexdigest()


def test_committed_report_matches_a_regeneration(artifacts):
    assert DEFAULT_REPORT_PATH.exists(), (
        "reports/final_evaluation.md must be written; run "
        "`.venv/bin/python -m src.final_evaluation`"
    )
    assert DEFAULT_REPORT_PATH.read_bytes() == artifacts.report.encode("utf-8"), (
        "the report on disk differs from a regeneration; re-run "
        "`.venv/bin/python -m src.final_evaluation`"
    )


def test_figures_are_written_with_the_retrospective_banner(artifacts, tmp_path):
    paths = write_figures(artifacts.analysis, artifacts.evaluation, tmp_path)
    assert set(paths) == {"error_analysis", "confusion_matrix_test"}
    for path in paths.values():
        payload = path.read_bytes()
        assert payload.startswith(PNG_SIGNATURE)
        assert len(payload) > 1000
    banner = final_module.FIGURE_BANNER_TEMPLATE.format(split="test", rows=TEST_ROWS)
    assert "retrospective, not a forecast" in banner
    assert "test" in banner


# --------------------------------------------------------------------------- #
# 7. No frozen statistics in src/
# --------------------------------------------------------------------------- #


def test_module_holds_only_protocol_floats():
    float_constants = {
        name: value
        for name, value in vars(final_module).items()
        if name.isupper() and isinstance(value, float)
    }
    assert set(float_constants) == {
        "CAPACITY_FRACTION",
        "CI_LEVEL",
        "DECISION_THRESHOLD",
        "SELECTION_BETA",
    }, f"measured floats must not be frozen in src: {sorted(float_constants)}"
    assert float_constants["CI_LEVEL"] == 0.95
    assert float_constants["SELECTION_BETA"] == 2.0
    assert float_constants["DECISION_THRESHOLD"] is DECISION_THRESHOLD
    assert float_constants["CAPACITY_FRACTION"] == CAPACITY_FRACTION

    for name, value in vars(final_module).items():
        if not name.isupper():
            continue
        if isinstance(value, (list, tuple)) and value and all(
            isinstance(item, float) for item in value
        ):
            raise AssertionError(f"{name} looks like a frozen list of measured values")


def test_no_measured_value_is_frozen_in_the_source():
    source = (PROJECT_ROOT / "src" / "final_evaluation.py").read_text(encoding="utf-8")
    for forbidden in (
        "MEASURED_THRESHOLD",
        "FINAL_TEST_SCORES",
        "EXPECTED_PR_AUC",
        "FROZEN_INTERVALS",
    ):
        assert forbidden not in source, f"{forbidden} must not be frozen in src"
    for measured in (
        "0.368587",
        "0.744264",
        "0.646417",
        "0.843460",
        "0.265436",
        "1409",
        "1127",
    ):
        assert measured not in source, f"{measured} is a measurement, not a constant"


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
        [sys.executable, "-O", "-c", "import src.final_evaluation"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256
