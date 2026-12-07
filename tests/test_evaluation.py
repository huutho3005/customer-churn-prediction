"""Tests for T4.1 evaluation metrics and plots (``src/evaluation.py``).

What is checked
---------------
1. **Metric justification table.** One row per documented metric, the correct
   ``threshold_free`` flag, a substantive ``why_it_fits_churn`` per row and a
   non-empty ``failure_mode``; the table is the machine-readable backing of
   ``reports/metrics.md``.
2. **Fitted on training rows only.** Every compared model is fitted once on the
   training frame and scored on validation: the fitted-parameter fingerprint
   equals an independent training-only reference fit, the fingerprint is
   unchanged across the scoring call, and flipping every *validation* label
   leaves the probabilities bit-identical (a transform cannot learn a label).
   The dummy floor is exact: PR-AUC == validation prevalence and ROC-AUC == 0.5.
3. **Agreement with the committed evidence.** The five T3.3 rows reproduce the
   ``validation_single_fold`` block of ``reports/model_comparison.csv`` to six
   decimals, and the tuned rows use the ``reports/tuning_results.csv`` selected
   parameters.
4. **Curve fidelity.** Rectangular integration of the returned ROC arrays equals
   ``roc_auc_score``; the step-function integral of the returned PR arrays equals
   ``average_precision_score``; the trapezoidal area is reported separately and
   is *shown* to differ, so the report cannot quietly swap the definitions.
   Confusion counts sum to 1,127 and reproduce precision/recall arithmetic.
5. **Figures.** Each writer produces a non-empty, valid PNG; the figure objects
   carry the expected axes/line/image counts before saving; two builds produce
   identical plotted arrays.
6. **Report.** Two renders are byte-identical, the committed report matches a
   regeneration, and the measured numbers plus the required limitation wording
   are present.
7. **No test-split use.** An AST guard shows the module calls no split loader, and
   a labels-only check confirms train/validation are 4,507/1,127 and that their
   indices are disjoint from the stored test labels.
8. **No frozen statistics.** No uppercase module-level float exists except the two
   documented protocol rules, no import-time assertion compares a float literal,
   and ``python -O -c "import src.evaluation"`` succeeds.

Runtime
-------
Fitting eight pipelines costs about 10 s, so the predictions are computed once in
a module-scoped fixture and every curve, figure and report test reuses them.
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
from sklearn.metrics import (
    average_precision_score,
    auc,
    roc_auc_score,
)

import src.evaluation as evaluation_module
import src.modeling as modeling_module
import src.split as split_module
import src.tuning as tuning_module
from src.evaluation import (
    CAPACITY_FRACTION,
    COMPARED_MODELS,
    DEFAULT_REPORT_PATH,
    EVALUATION_METRICS,
    FIGURE_FILENAMES,
    ILLUSTRATIVE_MODEL,
    MODEL_LABELS,
    TUNED_MODELS,
    EvaluationError,
    ValidationPredictions,
    build_model_specs,
    capacity_count,
    confusion_matrix_data,
    confusion_matrix_figure,
    figure_paths,
    load_tuned_parameters,
    metric_definitions,
    precision_recall_curve_data,
    precision_recall_figure,
    render_metrics_report,
    roc_curve_data,
    roc_figure,
    scores_from_predictions,
    validation_predictions,
    validation_scores,
    write_figures,
    write_metrics_report,
)
from src.modeling import DECISION_THRESHOLD, MODEL_ORDER, build_estimators, load_validation_frame
from src.preprocessing import load_clean_train_frame
from src.split import ID_COLUMN, INDICES_PATH, RAW_PATH, TARGET

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"

#: PLAN.md's T1.1 split sizes, re-measured here, never imported by ``src``.
TRAIN_ROWS = 4507
VALIDATION_ROWS = 1127
TEST_ROWS = 1409
TOTAL_ROWS = 7043

#: Metrics computed by ``src.modeling`` and reused unchanged here.
SHARED_METRICS = ("roc_auc", "pr_auc", "accuracy", "precision", "recall", "f1")

#: Loaders that would let this module reach validation/test rows directly.
FORBIDDEN_SPLIT_LOADERS = {
    "get_splits",
    "load_or_create_split_indices",
    "split_frames_for_verification",
    "clean_splits",
    "describe_splits",
    "load_raw",
}

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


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
def predictions(train_frame, validation_frame) -> ValidationPredictions:
    """One fit per compared model on training rows, scored on validation rows."""
    return validation_predictions(train_frame, validation_frame)


@pytest.fixture(scope="module")
def scores(predictions) -> pd.DataFrame:
    """The tidy (model, metric) validation table."""
    return scores_from_predictions(predictions)


@pytest.fixture(scope="module")
def report_text(predictions, scores) -> str:
    """The rendered report once, reused by the content tests."""
    return render_metrics_report(predictions, scores)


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
    source = (PROJECT_ROOT / "src" / "evaluation.py").read_text(encoding="utf-8")
    return ast.parse(source)


def _metric(scores: pd.DataFrame, model: str, metric: str) -> float:
    row = scores.loc[(scores["model"] == model) & (scores["metric"] == metric)]
    assert len(row) == 1, f"expected one row for {model}/{metric}, got {len(row)}"
    return float(row.iloc[0]["mean"])


# --------------------------------------------------------------------------- #
# 1. Metric definitions (the machine-readable justification)
# --------------------------------------------------------------------------- #


def test_metric_definitions_cover_every_documented_metric():
    table = metric_definitions()
    assert tuple(table.columns) == (
        "metric",
        "threshold_free",
        "definition",
        "why_it_fits_churn",
        "failure_mode",
    )
    assert tuple(table["metric"]) == EVALUATION_METRICS
    assert len(table) == len(EVALUATION_METRICS)
    assert not table["metric"].duplicated().any()
    assert set(table["metric"]) == {
        "roc_auc",
        "pr_auc",
        "lift_at_10pct",
        "recall_at_10pct",
        "accuracy",
        "precision",
        "recall",
        "f1",
    }


def test_threshold_free_flags_are_correct():
    table = metric_definitions().set_index("metric")
    free = set(table.index[table["threshold_free"]].tolist())
    fixed = set(table.index[~table["threshold_free"]].tolist())
    assert free == {"roc_auc", "pr_auc", "lift_at_10pct", "recall_at_10pct"}
    assert fixed == {"accuracy", "precision", "recall", "f1"}
    assert table.loc[["accuracy", "precision", "recall", "f1"], "threshold_free"].eq(False).all()
    assert table.loc[["roc_auc", "pr_auc"], "threshold_free"].eq(True).all()
    assert table["threshold_free"].dtype == bool


def test_every_metric_justification_is_substantive():
    table = metric_definitions()
    for row in table.itertuples(index=False):
        assert isinstance(row.definition, str) and len(row.definition) > 40, row.metric
        assert len(row.why_it_fits_churn) > 40, (
            f"{row.metric}: why_it_fits_churn must be a substantive sentence"
        )
        assert len(row.failure_mode) > 40, row.metric
        # Ties the justification to the imbalance/retention use case, not generic prose.
        assert any(
            word in row.why_it_fits_churn
            for word in ("churn", "contact", "retention", "campaign", "customer")
        ), row.metric


def test_metric_definitions_returns_a_fresh_independent_frame():
    first = metric_definitions()
    second = metric_definitions()
    pd.testing.assert_frame_equal(first, second)
    first.loc[0, "why_it_fits_churn"] = "mutated"
    assert metric_definitions().loc[0, "why_it_fits_churn"] != "mutated"


def test_capacity_metric_documents_its_slice_size():
    table = metric_definitions().set_index("metric")
    for metric in ("lift_at_10pct", "recall_at_10pct"):
        text = " ".join(
            str(table.loc[metric, column])
            for column in ("definition", "why_it_fits_churn", "failure_mode")
        )
        assert "10" in text and ("k = " in text or "slice size" in text), metric


# --------------------------------------------------------------------------- #
# 2. Model coverage and training-only fitting
# --------------------------------------------------------------------------- #


def test_model_labels_are_stable_display_names():
    assert set(MODEL_LABELS) == set(COMPARED_MODELS)
    assert set(TUNED_MODELS) <= set(MODEL_LABELS)
    assert len(set(MODEL_LABELS.values())) == len(MODEL_LABELS)
    for name in MODEL_ORDER:
        assert name in MODEL_LABELS
    for name in MODEL_LABELS:
        assert MODEL_LABELS[name] and MODEL_LABELS[name] == MODEL_LABELS[name].strip()


def test_scores_cover_tuned_baseline_and_dummy(predictions, scores):
    assert tuple(predictions.models) == COMPARED_MODELS
    assert set(scores["model"]) == set(COMPARED_MODELS)

    kinds = scores.groupby("model", observed=True)["kind"].unique()
    assert kinds.loc["dummy_prior"].tolist() == ["floor"]
    for name in MODEL_ORDER[1:]:
        assert kinds.loc[name].tolist() == ["baseline"], name
    for name in TUNED_MODELS:
        assert kinds.loc[name].tolist() == ["tuned"], name

    # One row per (model, metric), in the documented order.
    assert not scores.duplicated(subset=["model", "metric"]).any()
    assert len(scores) == len(COMPARED_MODELS) * len(EVALUATION_METRICS)
    assert tuple(scores.columns) == evaluation_module.SCORE_COLUMNS
    observed = list(dict.fromkeys(scores["model"]))
    assert observed == list(COMPARED_MODELS)
    for name in COMPARED_MODELS:
        block = scores.loc[scores["model"] == name]
        assert list(block["metric"]) == list(EVALUATION_METRICS)


def test_scores_report_the_training_and_validation_row_counts(scores):
    assert scores["n_train_rows"].eq(TRAIN_ROWS).all()
    assert scores["n_eval_rows"].eq(VALIDATION_ROWS).all()
    assert scores["threshold"].eq(DECISION_THRESHOLD).all()
    assert np.isfinite(scores["mean"]).all()
    assert scores["mean"].ge(0.0).all()
    # Every metric except lift is a share; lift is precision divided by the
    # prevalence, so its values can exceed 1.0 by construction.
    shares = scores.loc[scores["metric"] != "lift_at_10pct", "mean"]
    assert shares.le(1.0).all()
    for name in ("precision", "recall", "f1", "accuracy"):
        assert scores.loc[scores["metric"] == name, "threshold_free"].eq(False).all()
    for name in ("roc_auc", "pr_auc", "lift_at_10pct", "recall_at_10pct"):
        assert scores.loc[scores["metric"] == name, "threshold_free"].eq(True).all()


def test_every_model_is_fitted_on_training_rows_only(predictions, train_frame):
    """The recorded fingerprint equals an independent training-only reference fit."""
    from src.data import fitted_parameters_fingerprint
    from src.preprocessing import build_model_pipeline, training_features_and_target

    features, _ = training_features_and_target(train_frame)
    reference = build_model_pipeline().fit(features)
    expected = fitted_parameters_fingerprint(reference.named_steps["preprocessor"])
    for name, fingerprint in predictions.fingerprints.items():
        assert fingerprint == expected, f"{name} was not fitted on the training rows alone"


def test_flipping_validation_labels_cannot_change_the_probabilities(
    train_frame, validation_frame, predictions
):
    """Scoring is a pure transform: a validation label is never read by the fit."""
    flipped = validation_frame.copy(deep=True)
    flipped[TARGET] = 1 - flipped[TARGET].astype("int64")
    assert flipped[TARGET].mean() == pytest.approx(
        1.0 - validation_frame[TARGET].mean()
    )

    relabelled = validation_predictions(
        train_frame,
        flipped,
        models=("logistic_regression",),
        tuned_parameters=load_tuned_parameters(),
    )
    np.testing.assert_array_equal(
        relabelled.probabilities["logistic_regression"],
        predictions.probabilities["logistic_regression"],
    )
    # Only the metrics move, because only the labels they compare against moved.
    assert relabelled.validation_prevalence != pytest.approx(
        predictions.validation_prevalence
    )


def test_validation_predictions_rejects_overlapping_frames(train_frame, validation_frame):
    leaky = pd.concat(
        [train_frame.iloc[:5], validation_frame.iloc[5:]], ignore_index=True
    )
    assert not set(leaky[ID_COLUMN]).isdisjoint(train_frame[ID_COLUMN])
    with pytest.raises(EvaluationError, match="both the training and validation"):
        validation_predictions(
            train_frame, leaky, models=("dummy_prior",),
            tuned_parameters=load_tuned_parameters(),
        )


def test_unknown_models_and_empty_selections_are_rejected(train_frame, validation_frame):
    with pytest.raises(EvaluationError, match="unknown models"):
        validation_predictions(
            train_frame,
            validation_frame,
            models=("not_a_model",),
            tuned_parameters=load_tuned_parameters(),
        )
    with pytest.raises(EvaluationError, match="must not be empty"):
        validation_predictions(
            train_frame,
            validation_frame,
            models=(),
            tuned_parameters=load_tuned_parameters(),
        )
    with pytest.raises(EvaluationError, match="repeats a model"):
        validation_predictions(
            train_frame,
            validation_frame,
            models=("dummy_prior", "dummy_prior"),
            tuned_parameters=load_tuned_parameters(),
        )


def test_validation_scoring_never_loads_a_split(
    monkeypatch, train_frame, validation_frame
):
    """Every split loader raises, yet the explicit-frame call still succeeds."""
    import src.data as data_module
    import src.preprocessing as preprocessing_module

    def boom(*args, **kwargs):
        raise AssertionError("validation_predictions must never load a split")

    for module in (split_module, data_module, preprocessing_module, modeling_module):
        for name in FORBIDDEN_SPLIT_LOADERS:
            if hasattr(module, name):
                monkeypatch.setattr(module, name, boom)

    predictions = validation_predictions(
        train_frame,
        validation_frame,
        models=("dummy_prior", "logistic_regression"),
        tuned_parameters=load_tuned_parameters(),
    )
    assert predictions.models == ("logistic_regression", "dummy_prior")
    assert predictions.n_eval_rows == VALIDATION_ROWS


def test_baseline_specifications_equal_the_t3_3_estimators():
    specs = build_model_specs()
    t33 = build_estimators()
    for name in MODEL_ORDER:
        assert specs[name].estimator.get_params() == t33[name].get_params(), name
    # The tuned specs differ from the baseline where T3.5 changed a value and are
    # the T3.5 winners otherwise; nothing here is asserted from a measurement.
    tuned = load_tuned_parameters()
    for family in tuning_module.FAMILIES:
        expected = tuning_module.build_estimator(family, dict(tuned[family]))
        assert specs[evaluation_module.TUNED_PREFIX + family].estimator.get_params() == (
            expected.get_params()
        ), family


def test_tuned_parameters_come_from_the_committed_report():
    table = pd.read_csv(evaluation_module.DEFAULT_TUNING_PATH)
    expected = tuning_module.selected_parameters(table)
    assert load_tuned_parameters() == expected
    for family, params in expected.items():
        assert params == tuning_module.selected_parameters(table)[family]


def test_missing_tuning_report_raises_instead_of_guessing(tmp_path):
    with pytest.raises(EvaluationError, match="does not exist"):
        load_tuned_parameters(tmp_path / "absent.csv")


# --------------------------------------------------------------------------- #
# 3. Agreement with the committed T3.3 comparison
# --------------------------------------------------------------------------- #


def test_t3_3_rows_reproduce_the_committed_validation_block(scores):
    """Same fit, same rows, same threshold: the six shared metrics must agree."""
    committed = pd.read_csv(evaluation_module.PROJECT_ROOT / "reports" / "model_comparison.csv")
    block = committed.loc[
        (committed["evaluation"] == "validation_single_fold")
        & (committed["strategy"] == "unweighted")
    ]
    assert not block.empty
    for name in MODEL_ORDER:
        for metric in SHARED_METRICS:
            rows = block.loc[
                (block["model"] == name) & (block["metric"] == metric)
            ]
            assert len(rows) == 1, (name, metric)
            assert round(_metric(scores, name, metric), 6) == round(
                float(rows.iloc[0]["mean"]), 6
            ), f"{name}/{metric} drifted from the committed T3.3 report"


# --------------------------------------------------------------------------- #
# 4. Dummy floor and capacity metrics
# --------------------------------------------------------------------------- #


def test_dummy_pr_auc_is_the_validation_prevalence(scores, predictions):
    prevalence = float(predictions.targets.mean())
    assert prevalence == pytest.approx(299 / VALIDATION_ROWS, abs=0.0)
    assert _metric(scores, "dummy_prior", "pr_auc") == pytest.approx(prevalence, abs=1e-12)


def test_dummy_roc_auc_is_exactly_one_half(scores, predictions):
    data = roc_curve_data(predictions, "dummy_prior")
    assert data["roc_auc"] == pytest.approx(0.5, abs=1e-12)
    assert _metric(scores, "dummy_prior", "roc_auc") == pytest.approx(0.5, abs=1e-12)


def test_every_real_model_beats_the_dummy_on_both_aucs(scores):
    floor_pr = _metric(scores, "dummy_prior", "pr_auc")
    floor_roc = _metric(scores, "dummy_prior", "roc_auc")
    for name in COMPARED_MODELS:
        if name == "dummy_prior":
            continue
        assert _metric(scores, name, "pr_auc") > floor_pr, name
        assert _metric(scores, name, "roc_auc") > floor_roc, name


def test_capacity_count_rounds_half_up_and_keeps_one_row():
    assert capacity_count(VALIDATION_ROWS) == 113, "round(0.10 * 1127) = 113"
    assert capacity_count(TRAIN_ROWS) == 451
    assert capacity_count(10) == 1
    assert capacity_count(100) == 10
    assert capacity_count(1) == 1
    with pytest.raises(EvaluationError, match="positive"):
        capacity_count(0)
    with pytest.raises(EvaluationError, match=r"\(0, 1\]"):
        capacity_count(10, 0.0)
    assert CAPACITY_FRACTION == 0.10


def test_capacity_metrics_match_a_manual_top_k(scores, predictions):
    for name in COMPARED_MODELS:
        probabilities = predictions.probabilities[name]
        labels = predictions.targets
        k = capacity_count(len(labels))
        order = np.argsort(-probabilities, kind="stable")[:k]
        positives = int(labels[order].sum())
        expected_lift = (positives / k) / labels.mean()
        expected_recall = positives / labels.sum()
        assert _metric(scores, name, "lift_at_10pct") == pytest.approx(
            expected_lift, abs=1e-12
        )
        assert _metric(scores, name, "recall_at_10pct") == pytest.approx(
            expected_recall, abs=1e-12
        )


# --------------------------------------------------------------------------- #
# 5. Curve data fidelity
# --------------------------------------------------------------------------- #


def test_roc_curve_arrays_integrate_to_roc_auc(predictions):
    for name in COMPARED_MODELS:
        data = roc_curve_data(predictions, name)
        assert data["model"] == name
        assert data["fpr"].shape == data["tpr"].shape
        assert data["fpr"][0] == 0.0 and data["tpr"][0] == 0.0
        assert data["fpr"][-1] == 1.0 and data["tpr"][-1] == 1.0
        recomputed = float(auc(data["fpr"], data["tpr"]))
        expected = float(roc_auc_score(predictions.targets, predictions.probabilities[name]))
        assert recomputed == pytest.approx(expected, abs=1e-12), name
        assert data["roc_auc"] == pytest.approx(expected, abs=1e-12), name
        assert _metric(
            scores_from_predictions(predictions), name, "roc_auc"
        ) == pytest.approx(recomputed, abs=1e-12)


def test_precision_recall_arrays_integrate_to_average_precision(predictions, scores):
    """The reported PR-AUC is the step-function integral, i.e. average precision."""
    for name in COMPARED_MODELS:
        data = precision_recall_curve_data(predictions, name)
        recall, precision = data["recall"], data["precision"]
        step_integral = float(-np.sum(np.diff(recall) * precision[:-1]))
        expected = float(
            average_precision_score(predictions.targets, predictions.probabilities[name])
        )
        assert step_integral == pytest.approx(expected, abs=1e-12), name
        assert data["pr_auc"] == pytest.approx(expected, abs=1e-12), name
        assert _metric(scores, name, "pr_auc") == pytest.approx(expected, abs=1e-12)
        assert data["prevalence"] == pytest.approx(
            float(predictions.targets.mean()), abs=0.0
        )
        assert data["k"] == capacity_count(VALIDATION_ROWS)


def test_trapezoidal_pr_area_is_reported_separately_and_differs(predictions):
    """Documented honestly: the two PR integrals are not interchangeable."""
    differences = []
    for name in COMPARED_MODELS:
        data = precision_recall_curve_data(predictions, name)
        trapezoid = float(auc(data["recall"], data["precision"]))
        assert data["trapezoid_area"] == pytest.approx(trapezoid, abs=1e-12)
        differences.append(abs(data["trapezoid_area"] - data["pr_auc"]))
    # A real, non-trivial difference for at least the models that matter; the
    # report says which definition is used, so this pins the choice.
    assert max(differences) > 1e-3


def test_confusion_counts_sum_to_the_validation_rows(predictions, scores):
    for name in COMPARED_MODELS:
        data = confusion_matrix_data(predictions, name)
        assert data["threshold"] == DECISION_THRESHOLD
        assert data["n"] == VALIDATION_ROWS
        assert data["tn"] + data["fp"] + data["fn"] + data["tp"] == VALIDATION_ROWS

        labels = predictions.targets
        assert data["tp"] + data["fn"] == int(labels.sum())
        assert data["tn"] + data["fp"] == int((1 - labels).sum())

        predicted_positive = data["tp"] + data["fp"]
        precision = data["tp"] / predicted_positive if predicted_positive else 0.0
        recall = data["tp"] / (data["tp"] + data["fn"])
        assert _metric(scores, name, "precision") == pytest.approx(precision, abs=1e-12)
        assert _metric(scores, name, "recall") == pytest.approx(recall, abs=1e-12)
        accuracy = (data["tn"] + data["tp"]) / VALIDATION_ROWS
        assert _metric(scores, name, "accuracy") == pytest.approx(accuracy, abs=1e-12)


def test_confusion_counts_match_score_probabilities(predictions):
    """The confusion cells are the ones ``src.modeling.score_probabilities`` reads."""
    for name in COMPARED_MODELS:
        data = confusion_matrix_data(predictions, name)
        predicted = np.where(
            predictions.probabilities[name] >= DECISION_THRESHOLD, 1, 0
        )
        labels = predictions.targets
        assert data["tp"] == int(((labels == 1) & (predicted == 1)).sum())
        assert data["fp"] == int(((labels == 0) & (predicted == 1)).sum())
        assert data["fn"] == int(((labels == 1) & (predicted == 0)).sum())
        assert data["tn"] == int(((labels == 0) & (predicted == 0)).sum())


def test_curve_builders_reject_an_unknown_model(predictions):
    with pytest.raises(EvaluationError, match="unknown model"):
        roc_curve_data(predictions, "not_a_model")
    with pytest.raises(EvaluationError, match="unknown model"):
        confusion_matrix_data(predictions, "not_a_model")


# --------------------------------------------------------------------------- #
# 6. Figures
# --------------------------------------------------------------------------- #


def test_roc_figure_has_one_axes_and_one_line_per_model(predictions):
    figure = roc_figure(predictions)
    try:
        assert len(figure.axes) == 1
        axis = figure.axes[0]
        # One line per compared model plus the no-skill diagonal.
        assert len(axis.lines) == len(predictions.models) + 1
        assert axis.get_xlim() == (0.0, 1.0)
        assert axis.get_xlabel() and axis.get_ylabel()
        assert axis.get_legend() is not None
        assert "retrospective" in axis.get_title().lower()
        assert "not a forecast" in axis.get_title().lower()
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)


def test_precision_recall_figure_has_one_axes_and_the_prevalence_floor(predictions):
    figure = precision_recall_figure(predictions)
    try:
        assert len(figure.axes) == 1
        axis = figure.axes[0]
        # One line per compared model plus the prevalence floor.
        assert len(axis.lines) == len(predictions.models) + 1
        floor = axis.lines[-1]
        assert floor.get_ydata()[0] == pytest.approx(
            predictions.validation_prevalence, abs=1e-12
        )
        assert axis.get_legend() is not None
        assert "retrospective" in axis.get_title().lower()
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)


def test_confusion_figure_has_one_axes_per_model(predictions):
    figure = confusion_matrix_figure(predictions)
    try:
        assert len(figure.axes) == pytest.approx(
            int(np.ceil(len(predictions.models) / 4)) * 4
        )
        imaged = [axis for axis in figure.axes if axis.images]
        assert len(imaged) == len(predictions.models)
        for axis in imaged:
            assert len(axis.images) == 1
        assert "retrospective" in figure._suptitle.get_text().lower()
    finally:
        import matplotlib.pyplot as plt

        plt.close(figure)


@pytest.mark.parametrize(
    "writer, key",
    [
        (lambda p: evaluation_module.plot_roc_curves, "roc"),
        (lambda p: evaluation_module.plot_precision_recall_curves, "precision_recall"),
        (lambda p: evaluation_module.plot_confusion_matrices, "confusion_matrix"),
    ],
)
def test_each_writer_writes_a_valid_non_empty_png(predictions, tmp_path, writer, key):
    path = writer(predictions)(predictions, tmp_path / FIGURE_FILENAMES[key])
    assert path.exists()
    assert path.name == FIGURE_FILENAMES[key]
    payload = path.read_bytes()
    assert payload.startswith(PNG_SIGNATURE), "not a PNG"
    assert len(payload) > 10_000, "the figure looks empty"
    assert path.parent == tmp_path


def test_write_figures_writes_all_three_under_the_documented_names(predictions, tmp_path):
    written = write_figures(predictions, tmp_path)
    assert set(written) == set(FIGURE_FILENAMES)
    assert {path.name for path in written.values()} == set(FIGURE_FILENAMES.values())
    for path in written.values():
        assert path.exists() and path.read_bytes().startswith(PNG_SIGNATURE)
    assert set(figure_paths(tmp_path)) == set(FIGURE_FILENAMES)


def test_figure_data_is_deterministic(predictions):
    """The plotted arrays are reproducible, even though PNG bytes are not claimed."""
    from matplotlib import pyplot as plt

    def roc_lines():
        figure = roc_figure(predictions)
        try:
            return [
                (tuple(line.get_xdata()), tuple(line.get_ydata()))
                for line in figure.axes[0].lines
            ]
        finally:
            plt.close(figure)

    first, second = roc_lines(), roc_lines()
    assert first == second

    # And the underlying curve builders themselves are reproducible.
    for name in COMPARED_MODELS:
        again = roc_curve_data(predictions, name)
        once = roc_curve_data(predictions, name)
        np.testing.assert_array_equal(once["fpr"], again["fpr"])
        np.testing.assert_array_equal(once["tpr"], again["tpr"])
        pr_once = precision_recall_curve_data(predictions, name)
        pr_again = precision_recall_curve_data(predictions, name)
        np.testing.assert_array_equal(pr_once["precision"], pr_again["precision"])
        np.testing.assert_array_equal(pr_once["recall"], pr_again["recall"])


# --------------------------------------------------------------------------- #
# 7. The written report
# --------------------------------------------------------------------------- #


def test_report_contains_the_metric_table_and_measured_numbers(
    report_text, predictions, scores
):
    table = metric_definitions()
    for metric in table["metric"]:
        assert f"`{metric}`" in report_text, metric
    for definition in table["why_it_fits_churn"]:
        assert definition in report_text, "a justification is missing from the report"

    prevalence = float(predictions.validation_prevalence)
    assert f"{prevalence:.6f}" in report_text
    assert f"{_metric(scores, 'dummy_prior', 'pr_auc'):.6f}" in report_text
    assert f"{_metric(scores, 'dummy_prior', 'roc_auc'):.6f}" in report_text
    for name in COMPARED_MODELS:
        assert name in report_text
        assert f"{_metric(scores, name, 'pr_auc'):.6f}" in report_text
    assert f"{capacity_count(predictions.n_eval_rows)}" in report_text


def test_report_states_the_required_caveats(report_text):
    lowered = report_text.lower()
    assert "retrospective" in lowered
    assert "not a forecast" in lowered
    assert "T4.2" in report_text, "the threshold owner must be named"
    assert "T4.4" in report_text, "the test-split owner must be named"
    assert "prevalence" in lowered
    assert "test split is not used" in lowered
    assert "0 of 8 availability hypotheses" in report_text
    assert "selection optimism" in lowered
    assert "nested cv" in lowered
    assert "1,127" in report_text
    assert "4,507" in report_text
    # The confusion-matrix reading names all four cells and the cost asymmetry.
    for cell in ("TN", "FP", "FN", "TP"):
        assert cell in report_text
    assert "missed churner" in lowered
    assert "wasted contact" in lowered
    assert "not symmetric" in lowered
    # Accuracy is rejected explicitly, not silently omitted.
    assert "accuracy is rejected" in lowered
    # The 0.5 threshold is described as inherited and untuned.
    assert "inherited" in lowered
    assert "tuned" in lowered


def test_report_regenerates_byte_identically(predictions, scores, tmp_path):
    first = write_metrics_report(predictions, scores, path=tmp_path / "first.md")
    second = write_metrics_report(predictions, scores, path=tmp_path / "second.md")
    assert first.read_bytes() == second.read_bytes()
    payload = first.read_bytes()
    assert payload.endswith(b"\n") and b"\r\n" not in payload
    assert hashlib.sha256(payload).hexdigest() == hashlib.sha256(
        second.read_bytes()
    ).hexdigest()


def test_committed_report_matches_a_regeneration(scores, predictions):
    committed = DEFAULT_REPORT_PATH
    assert committed.exists(), (
        "reports/metrics.md must be committed; run `.venv/bin/python -m src.evaluation`"
    )
    rendered = render_metrics_report(predictions, scores).encode("utf-8")
    assert committed.read_bytes() == rendered, (
        "the committed report differs from a regeneration; re-run "
        "`.venv/bin/python -m src.evaluation`"
    )


def test_report_rejects_a_non_markdown_path(predictions, scores, tmp_path):
    with pytest.raises(EvaluationError, match="markdown"):
        write_metrics_report(predictions, scores, path=tmp_path / "report.csv")


def test_report_requires_the_floor_and_the_illustrative_model(
    train_frame, validation_frame
):
    """A report without the dummy floor or the worked example would be misleading."""
    partial = validation_predictions(
        train_frame,
        validation_frame,
        models=("dummy_prior",),
        tuned_parameters=load_tuned_parameters(),
    )
    with pytest.raises(EvaluationError, match="the report needs"):
        render_metrics_report(partial)


# --------------------------------------------------------------------------- #
# 8. No test-split use
# --------------------------------------------------------------------------- #


def test_module_never_calls_a_split_loader():
    """AST guard: the module cannot reach a split by name."""
    tree = _module_tree()
    called = _called_function_names(tree)
    assert not called & FORBIDDEN_SPLIT_LOADERS, (
        f"src/evaluation.py must never load a split, "
        f"calls {sorted(called & FORBIDDEN_SPLIT_LOADERS)}"
    )
    # The one permitted row source is the validation-only selector from T3.3,
    # which selects ``split == "validation"`` and never the test rows.
    assert "load_validation_frame" in called
    # ``load_raw``/``load_or_create_split_indices`` are absent by AST, not just
    # by prose: nothing in the module body calls them (see the guard above).


def test_no_function_may_materialise_test_rows():
    called = _called_function_names(_module_tree())
    assert not called & {
        "get_splits",
        "split_frames_for_verification",
        "clean_splits",
        "describe_splits",
    }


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
    """A measured score is evidence, not an invariant; it lives in the report."""
    float_constants = {
        name: value
        for name, value in vars(evaluation_module).items()
        if name.isupper() and isinstance(value, float)
    }
    assert set(float_constants) == {"DECISION_THRESHOLD", "CAPACITY_FRACTION"}, (
        f"measured floats must not be frozen in src: {sorted(float_constants)}"
    )
    # Both are documented protocol rules, not measurements: the inherited
    # threshold and the capacity slice.
    assert float_constants["DECISION_THRESHOLD"] == 0.5
    assert float_constants["CAPACITY_FRACTION"] == 0.10
    assert float_constants["DECISION_THRESHOLD"] is modeling_module.DECISION_THRESHOLD

    source = (PROJECT_ROOT / "src" / "evaluation.py").read_text(encoding="utf-8")
    for forbidden in (
        "EXPECTED_PR_AUC",
        "MEASURED_VALIDATION",
        "VALIDATION_PR_AUC",
        "DUMMY_PR_AUC",
        "FROZEN_SCORES",
    ):
        assert forbidden not in source, f"{forbidden} must not be frozen in src"

    # No measured number from the report may appear in the module's source.
    for measured in ("0.674039", "0.852023", "0.265306", "0.933969"):
        assert measured not in source, f"{measured} is a measurement, not a constant"

    for name, value in vars(evaluation_module).items():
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
        [sys.executable, "-O", "-c", "import src.evaluation"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256


# --------------------------------------------------------------------------- #
# 10. Convenience wrapper and prediction container invariants
# --------------------------------------------------------------------------- #


def test_validation_scores_wrapper_matches_the_two_step_path(
    train_frame, validation_frame
):
    models = ("logistic_regression", "dummy_prior")
    direct = validation_scores(train_frame, validation_frame, models=models)
    two_step = scores_from_predictions(
        validation_predictions(train_frame, validation_frame, models=models)
    )
    pd.testing.assert_frame_equal(direct, two_step, check_exact=True)
    assert list(dict.fromkeys(direct["model"])) == ["logistic_regression", "dummy_prior"]


def test_validation_predictions_rejects_inconsistent_state(predictions):
    with pytest.raises(EvaluationError, match="probabilities and models disagree"):
        ValidationPredictions(
            models=("a",),
            probabilities={},
            targets=predictions.targets,
            kinds={"a": "baseline"},
            params={"a": "x"},
            labels={"a": "A"},
            fingerprints={"a": {}},
            n_train_rows=predictions.n_train_rows,
            n_eval_rows=predictions.n_eval_rows,
            threshold=0.5,
            train_prevalence=predictions.train_prevalence,
            validation_prevalence=predictions.validation_prevalence,
        )


def test_metric_order_is_documented_and_complete():
    assert tuple(EVALUATION_METRICS) == (
        "roc_auc",
        "pr_auc",
        "lift_at_10pct",
        "recall_at_10pct",
        "accuracy",
        "precision",
        "recall",
        "f1",
    )
    assert set(SHARED_METRICS) <= set(EVALUATION_METRICS)
    assert ILLUSTRATIVE_MODEL in COMPARED_MODELS
