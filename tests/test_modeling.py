"""Tests for T3.3/T3.4 cross-validation and model comparison (``src/modeling.py``).

What is checked
---------------
1. **Tidy schema.** One row per (evaluation, strategy, model, metric), the
   documented column set, the documented strategy vocabulary (with the dummy
   floor emitted only once, under ``unweighted``), at least four models, and a
   deterministic sort.
2. **Training-only, genuinely out-of-fold CV.** An AST guard shows no scoring
   function in ``src/modeling.py`` calls a split loader, and a monkeypatch test
   makes every loader raise while ``cross_validate_models`` still runs on an
   explicitly passed training frame. The fold protocol is verified from the
   indices ``StratifiedKFold`` produces (never by refitting).
3. **Falsifiability.** A deliberately leaky fold (preprocessor fitted once on all
   training rows, or fitted with corrupted held-out rows) is built *inside this
   test* and shown to change the fingerprints and the scores, so the equality
   asserted in ``src/modeling.py`` is not vacuous.
4. **No test-split use.** ``load_validation_frame`` returns exactly the 1,127
   validation rows, disjoint by ``customerID`` from training, and the union of
   train+validation row indices is disjoint from the stored test labels. Only
   split labels are read; no test row value is ever selected.
5. **Determinism.** Two calls with the same inputs give identical frames, and
   ``reports/model_comparison.csv`` regenerates byte-identically.
6. **Dummy sanity.** The dummy's per-fold PR-AUC equals that fold's prevalence
   and its ROC-AUC is exactly 0.5.
7. **Imbalance strategies (T3.4).** ``unweighted`` rows match the committed T3.3
   numbers to six decimals; class weighting changes the estimator but not the
   preprocessor fingerprint; random oversampling is fold-local and training-only
   (instrumented resampler), never touches validation rows, and reproduces a
   manual fold fit; and no strategy improves discrimination beyond the fold
   spread while the fixed 0.5-threshold metrics move.

Runtime
-------
The CV comparison is expensive (three strategies, five folds, whole pipeline
refit per fold), so it is computed once in a module-scoped fixture.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import pathlib

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

import src.data as data_module
import src.modeling as modeling_module
import src.preprocessing as preprocessing_module
import src.split as split_module
from src.data import fitted_parameters_fingerprint
from src.modeling import (
    CLASS_WEIGHT_STRATEGY,
    COMPARISON_COLUMNS,
    CV_EVALUATION,
    CV_FOLDS,
    DECISION_THRESHOLD,
    DEFAULT_REPORT_PATH,
    DEFAULT_STRATEGY,
    DUMMY_MODEL,
    EVALUATION_ORDER,
    METRIC_ORDER,
    MODEL_ORDER,
    OVERSAMPLE_STRATEGY,
    STRATEGIES,
    THRESHOLDED_METRICS,
    UNWEIGHTED_STRATEGY,
    VALIDATION_EVALUATION,
    BalancedSampleWeightClassifier,
    MinorityOversampler,
    ModelingError,
    ResampledClassifier,
    build_estimators,
    build_model_comparison,
    build_strategy_estimators,
    cross_validate_models,
    fold_indices,
    load_validation_frame,
    save_model_comparison,
    score_probabilities,
    validation_metrics,
)
from src.preprocessing import (
    build_model_pipeline,
    load_clean_train_frame,
    training_features_and_target,
    transform_pipeline_features,
)
from src.split import ID_COLUMN, INDICES_PATH, RAW_PATH, TARGET

#: Decimals kept in the written report (mirrors the module constant; a test-local
#: copy keeps the assertion independent of the thing it checks).
REPORT_DECIMALS = modeling_module.REPORT_DECIMALS

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

#: PLAN.md's T1.1 split sizes, re-measured here, never imported by ``src``.
TRAIN_ROWS = 4507
VALIDATION_ROWS = 1127
TEST_ROWS = 1409
TOTAL_ROWS = 7043

#: Loaders that would let a scoring function reach validation/test rows.
FORBIDDEN_SPLIT_LOADERS = {
    "get_splits",
    "load_or_create_split_indices",
    "split_frames_for_verification",
    "clean_splits",
    "describe_splits",
    "load_raw",
}

#: Loaders that specifically materialise *test* rows.
TEST_MATERIALISING_LOADERS = {
    "get_splits",
    "split_frames_for_verification",
    "clean_splits",
    "describe_splits",
}


# --------------------------------------------------------------------------- #
# Fixtures (the expensive comparison is measured once)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def train_frame() -> pd.DataFrame:
    """Cleaned training rows only."""
    return load_clean_train_frame()


@pytest.fixture(scope="module")
def validation_frame() -> pd.DataFrame:
    """Cleaned validation rows only (1,127 rows, no test rows)."""
    return load_validation_frame()


@pytest.fixture(scope="module")
def comparison(train_frame, validation_frame) -> pd.DataFrame:
    """The full T3.3 table, computed once for this module."""
    return build_model_comparison(train_frame, validation_frame)


@pytest.fixture(scope="module")
def cv_rows(comparison: pd.DataFrame) -> pd.DataFrame:
    """The ``cv_train`` half of the comparison table."""
    return comparison.loc[comparison["evaluation"] == CV_EVALUATION].reset_index(drop=True)


def _row(
    frame: pd.DataFrame,
    model: str,
    metric: str,
    strategy: str = DEFAULT_STRATEGY,
) -> pd.Series:
    """Return the single (strategy, model, metric) row of an evaluation table."""
    match = frame.loc[
        (frame["model"] == model)
        & (frame["metric"] == metric)
        & (frame["strategy"] == strategy)
    ]
    assert len(match) == 1, (
        f"expected one row for {strategy}/{model}/{metric}, got {len(match)}"
    )
    return match.iloc[0]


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


def _module_source_tree() -> ast.Module:
    source = (PROJECT_ROOT / "src" / "modeling.py").read_text(encoding="utf-8")
    return ast.parse(source)


# --------------------------------------------------------------------------- #
# 1. Tidy schema
# --------------------------------------------------------------------------- #


def test_module_level_protocol_constants():
    assert isinstance(MODEL_ORDER, tuple)
    assert len(MODEL_ORDER) >= 4, "the acceptance criterion needs at least four models"
    assert MODEL_ORDER == (
        "dummy_prior",
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
        "extra_trees",
    )
    assert len(set(MODEL_ORDER)) == len(MODEL_ORDER)

    assert CV_FOLDS == 5
    assert set(METRIC_ORDER) == {
        "roc_auc",
        "pr_auc",
        "accuracy",
        "precision",
        "recall",
        "f1",
    }
    assert THRESHOLDED_METRICS == {"accuracy", "precision", "recall", "f1"}
    assert DECISION_THRESHOLD == 0.5
    assert DEFAULT_STRATEGY == "unweighted"
    assert UNWEIGHTED_STRATEGY == "unweighted"
    assert CLASS_WEIGHT_STRATEGY == "class_weight_balanced"
    assert OVERSAMPLE_STRATEGY == "random_oversample"
    assert STRATEGIES == (
        "unweighted",
        "class_weight_balanced",
        "random_oversample",
    )
    assert STRATEGIES[0] == DEFAULT_STRATEGY, "unweighted must stay first"
    assert DUMMY_MODEL == MODEL_ORDER[0]
    assert CV_EVALUATION == "cv_train"
    assert VALIDATION_EVALUATION == "validation_single_fold"


def _expected_comparison_rows() -> int:
    """Rows = (model, strategy) pairs x metrics x evaluations, dummy once."""
    model_strategy_pairs = len(MODEL_ORDER) + (len(MODEL_ORDER) - 1) * (
        len(STRATEGIES) - 1
    )
    return model_strategy_pairs * len(METRIC_ORDER) * len(EVALUATION_ORDER)


def test_comparison_has_the_documented_columns(comparison):
    assert tuple(comparison.columns) == COMPARISON_COLUMNS
    assert comparison["model"].isin(MODEL_ORDER).all()
    assert comparison["metric"].isin(METRIC_ORDER).all()
    assert set(comparison["evaluation"]) == {CV_EVALUATION, VALIDATION_EVALUATION}
    assert set(comparison["strategy"]) == set(STRATEGIES)
    assert comparison["threshold"].eq(DECISION_THRESHOLD).all()
    for column in ("mean", "std", "min", "max"):
        assert np.isfinite(comparison[column]).all(), column
    assert comparison["mean"].between(0.0, 1.0).all()
    assert (comparison["std"] >= 0.0).all()
    assert (comparison["min"] <= comparison["mean"]).all()
    assert (comparison["mean"] <= comparison["max"]).all()


def test_one_row_per_evaluation_model_metric(comparison):
    keys = ["evaluation", "strategy", "model", "metric"]
    assert not comparison.duplicated(subset=keys).any(), "a (eval, model, metric) is repeated"

    assert len(comparison) == _expected_comparison_rows()

    # Every real model runs under every strategy; the dummy floor runs once.
    for strategy in STRATEGIES:
        block = comparison.loc[comparison["strategy"] == strategy]
        expected_models = (
            set(MODEL_ORDER)
            if strategy == UNWEIGHTED_STRATEGY
            else set(MODEL_ORDER) - {DUMMY_MODEL}
        )
        assert set(block["model"]) == expected_models, strategy

    counts = comparison.groupby("evaluation", observed=True)["model"].nunique()
    assert counts.to_dict() == {
        CV_EVALUATION: len(MODEL_ORDER),
        VALIDATION_EVALUATION: len(MODEL_ORDER),
    }
    per_model = comparison.groupby(["evaluation", "model"], observed=True)["metric"].nunique()
    assert set(per_model.unique()) == {len(METRIC_ORDER)}


def test_sort_is_deterministic_and_independent_of_row_order(comparison):
    key = ["evaluation", "strategy", "model", "metric"]
    ranks = {
        "evaluation": {
            name: rank
            for rank, name in enumerate((CV_EVALUATION, VALIDATION_EVALUATION))
        },
        "strategy": {name: rank for rank, name in enumerate(STRATEGIES)},
        "model": {name: rank for rank, name in enumerate(MODEL_ORDER)},
        "metric": {name: rank for rank, name in enumerate(METRIC_ORDER)},
    }
    sortable = pd.DataFrame(
        {
            column: comparison[column].map(ranks[column]).astype("int64")
            for column in key
        }
    )
    expected_positions = sortable.sort_values(key, kind="stable").index
    expected = comparison.loc[expected_positions].reset_index(drop=True)
    pd.testing.assert_frame_equal(comparison, expected)

    # Within one evaluation the strategy order is the documented STRATEGIES order,
    # so the unweighted T3.3 rows stay first and the report is append-only.
    for evaluation in (CV_EVALUATION, VALIDATION_EVALUATION):
        block = comparison.loc[comparison["evaluation"] == evaluation, "strategy"]
        assert list(dict.fromkeys(block)) == list(STRATEGIES)
    # Within one evaluation the model order is the documented MODEL_ORDER.
    for evaluation in (CV_EVALUATION, VALIDATION_EVALUATION):
        block = comparison.loc[comparison["evaluation"] == evaluation, "model"]
        assert list(dict.fromkeys(block)) == list(MODEL_ORDER)


def test_every_model_has_both_evaluations(comparison):
    assert set(comparison.loc[comparison["evaluation"] == CV_EVALUATION, "model"]) == set(
        MODEL_ORDER
    )
    assert set(
        comparison.loc[comparison["evaluation"] == VALIDATION_EVALUATION, "model"]
    ) == set(MODEL_ORDER)


def test_cv_rows_report_five_folds_and_validation_reports_one(
    train_frame, cv_rows, comparison
):
    assert cv_rows["n_folds"].eq(CV_FOLDS).all()
    # ``n_train_rows`` keeps its T3.3 meaning for every strategy: the original
    # training row count, never the resampled fit size.
    assert cv_rows["n_train_rows"].eq(TRAIN_ROWS).all()
    assert cv_rows["n_eval_rows"].eq(TRAIN_ROWS).all(), "out-of-fold rows must cover train"

    _, target = training_features_and_target(train_frame)
    majority = int(np.bincount(target.to_numpy().astype("int64")).max())
    assert 2 * majority not in set(cv_rows["n_train_rows"]), (
        "an oversampled fit size leaked into n_train_rows"
    )

    validation = comparison.loc[comparison["evaluation"] == VALIDATION_EVALUATION]
    assert validation["n_folds"].eq(1).all()
    assert validation["n_train_rows"].eq(TRAIN_ROWS).all()
    assert validation["n_eval_rows"].eq(VALIDATION_ROWS).all()
    assert validation["std"].eq(0.0).all(), "a single fold has no spread"
    assert validation["min"].equals(validation["max"])
    assert validation["min"].equals(validation["mean"])


def test_build_estimators_returns_fresh_unfitted_models():
    first = build_estimators()
    second = build_estimators()
    assert list(first) == list(MODEL_ORDER)
    assert set(first) == set(MODEL_ORDER)
    for name in MODEL_ORDER:
        assert first[name] is not second[name], f"{name} is shared between calls"
        assert not hasattr(first[name], "classes_"), f"{name} came back fitted"
        assert first[name].get_params().get("random_state") == 42
        assert type(first[name]).__name__ == {
            "dummy_prior": "DummyClassifier",
            "logistic_regression": "LogisticRegression",
            "random_forest": "RandomForestClassifier",
            "gradient_boosting": "GradientBoostingClassifier",
            "extra_trees": "ExtraTreesClassifier",
        }[name]

    assert first["dummy_prior"].strategy == "prior"
    assert first["logistic_regression"].max_iter == 1000
    assert first["random_forest"].n_estimators == 300
    assert first["extra_trees"].n_estimators == 300


def test_unknown_estimator_names_are_rejected(train_frame):
    with pytest.raises(ModelingError, match="unknown estimator names"):
        cross_validate_models(train_frame, estimators={"not_a_model": LogisticRegression()})
    with pytest.raises(ModelingError, match="must not be empty"):
        cross_validate_models(train_frame, estimators={})
    with pytest.raises(ModelingError, match="at least 2"):
        cross_validate_models(train_frame, cv=1)
    with pytest.raises(ModelingError, match="must be an integer"):
        cross_validate_models(train_frame, cv=2.5)
    # Strategy selection is validated too, before any data is touched.
    with pytest.raises(ModelingError, match="unknown strategies"):
        cross_validate_models(train_frame, strategies=("smote",))
    with pytest.raises(ModelingError, match="must not be empty"):
        cross_validate_models(train_frame, strategies=())
    with pytest.raises(ModelingError, match="repeats a strategy"):
        cross_validate_models(
            train_frame, strategies=(DEFAULT_STRATEGY, DEFAULT_STRATEGY)
        )
    with pytest.raises(ModelingError, match="unknown strategy"):
        build_strategy_estimators("smote")


# --------------------------------------------------------------------------- #
# 2. Training rows only, genuinely out-of-fold
# --------------------------------------------------------------------------- #


def test_no_scoring_function_loads_a_split():
    """AST guard: the scoring helpers take frames, they never load a split."""
    source = (PROJECT_ROOT / "src" / "modeling.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    scoring_functions = {
        "build_estimators",
        "_resolve_estimators",
        "fold_indices",
        "score_probabilities",
        "cross_validate_models",
        "validation_metrics",
        "build_model_comparison",
        "_summary_row",
        "_finalise",
        "save_model_comparison",
        "main",
    }
    seen: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in scoring_functions:
            seen.add(node.name)
            called = _called_function_names(node)
            assert not called & FORBIDDEN_SPLIT_LOADERS, (
                f"{node.name} must not load a split, "
                f"calls {sorted(called & FORBIDDEN_SPLIT_LOADERS)}"
            )
    assert seen == scoring_functions, f"unchecked functions: {sorted(scoring_functions - seen)}"


def test_no_function_can_materialise_test_rows():
    """No function in the module may call a loader that also returns test rows."""
    tree = _module_source_tree()
    called = _called_function_names(tree)
    assert not called & TEST_MATERIALISING_LOADERS, (
        f"src/modeling.py must never materialise test rows, "
        f"calls {sorted(called & TEST_MATERIALISING_LOADERS)}"
    )

    # ``load_raw``/``load_or_create_split_indices`` are allowed only inside the
    # dedicated validation-row selector, which selects ``split == "validation"``.
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names = _called_function_names(node)
            if names & {"load_raw", "load_or_create_split_indices"}:
                assert node.name == "load_validation_frame", (
                    f"{node.name} loads the saved split; only load_validation_frame may"
                )


def test_scoring_functions_accept_frames_and_never_load_them():
    assert list(inspect.signature(cross_validate_models).parameters)[0] == "train_frame"
    validation_parameters = list(inspect.signature(validation_metrics).parameters)
    assert validation_parameters[:2] == ["train_frame", "validation_frame"]

    import src.modeling as module

    assert not hasattr(module, "RAW_PATH"), "importing the module must not expose raw data"
    assert not hasattr(module, "SPLITS") and not hasattr(module, "TEST_FRAME")


@pytest.fixture(scope="module")
def frozen_loader_test_frame(train_frame) -> pd.DataFrame:
    """Small deterministic slice of the training rows, cheap for a 2-fold CV."""
    sample = (
        train_frame.groupby(TARGET, group_keys=False)
        .sample(n=120, random_state=42)
        .sort_index()
        .reset_index(drop=True)
    )
    assert set(sample[TARGET].unique()) == {0, 1}
    return sample


@pytest.fixture(scope="module")
def imbalanced_test_frame(train_frame) -> pd.DataFrame:
    """Small, deliberately imbalanced training slice (150 negatives / 60 positives).

    ``frozen_loader_test_frame`` samples the same count per class, so every
    stratified fold of it is already balanced and oversampling would be a no-op.
    This fixture exists so the resampler actually has to duplicate minority rows.
    """
    negatives = train_frame.loc[train_frame[TARGET] == 0].sample(n=150, random_state=42)
    positives = train_frame.loc[train_frame[TARGET] == 1].sample(n=60, random_state=42)
    sample = (
        pd.concat([negatives, positives]).sort_index().reset_index(drop=True)
    )
    assert set(sample[TARGET].unique()) == {0, 1}
    assert sample[TARGET].sum() == 60
    return sample


def test_cv_runs_when_every_split_loader_raises(monkeypatch, frozen_loader_test_frame):
    """If a split loader were reachable, this call would fail. It must not."""
    def boom(*args, **kwargs):
        raise AssertionError("cross_validate_models must never load a split")

    for module in (split_module, data_module, preprocessing_module, modeling_module):
        for name in FORBIDDEN_SPLIT_LOADERS:
            if hasattr(module, name):
                monkeypatch.setattr(module, name, boom)

    estimators = {
        "dummy_prior": build_estimators()["dummy_prior"],
        "logistic_regression": build_estimators()["logistic_regression"],
    }
    frame = cross_validate_models(
        frozen_loader_test_frame, cv=2, estimators=estimators,
        strategies=(DEFAULT_STRATEGY,),
    )
    assert len(frame) == len(estimators) * len(METRIC_ORDER)
    assert frame["n_train_rows"].eq(len(frozen_loader_test_frame)).all()
    assert set(frame["evaluation"]) == {CV_EVALUATION}


def test_cross_validate_models_does_not_mutate_the_training_frame(
    frozen_loader_test_frame,
):
    before = frozen_loader_test_frame.copy(deep=True)
    cross_validate_models(
        frozen_loader_test_frame,
        cv=2,
        estimators={"dummy_prior": build_estimators()["dummy_prior"]},
        strategies=(DEFAULT_STRATEGY,),
    )
    pd.testing.assert_frame_equal(frozen_loader_test_frame, before)


def test_cv_rows_match_an_independent_refit(train_frame, cv_rows):
    """The reported CV scores are reproducible outside the module.

    One fold of one model is recomputed by hand with a freshly cloned estimator
    through the same canonical pipeline; the score must match the module's
    ``fold_scores`` exactly. This pins the metric code, not just its shape.
    """
    features, target = training_features_and_target(train_frame)
    folds = fold_indices(target, cv=CV_FOLDS)
    fit_positions, held_out_positions = folds[0]

    pipeline = build_model_pipeline(
        clone(build_estimators()["logistic_regression"])
    )
    pipeline.fit(features.iloc[fit_positions], target.iloc[fit_positions])
    probabilities = pipeline.predict_proba(features.iloc[held_out_positions])[:, 1]
    manual = score_probabilities(target.iloc[held_out_positions], probabilities)

    for metric in METRIC_ORDER:
        reported = _row(cv_rows, "logistic_regression", metric)["fold_scores"][0]
        assert reported == pytest.approx(manual[metric], abs=0.0)


def test_validation_rows_are_only_transformed_not_fitted(train_frame, validation_frame):
    """The fitted fingerprint is identical before and after the validation score."""
    pipeline = build_model_pipeline(build_estimators()["logistic_regression"])
    pipeline.fit(*training_features_and_target(train_frame))
    preprocessor = pipeline.named_steps["preprocessor"]
    before = fitted_parameters_fingerprint(preprocessor)

    probabilities = pipeline.predict_proba(
        training_features_and_target(validation_frame)[0]
    )[:, 1]

    after = fitted_parameters_fingerprint(preprocessor)
    assert before == after, "scoring the validation rows changed a fitted parameter"
    assert probabilities.shape == (VALIDATION_ROWS,)

    # The module's validation scores come from exactly this fit.
    table = validation_metrics(train_frame, validation_frame)
    manual = score_probabilities(
        training_features_and_target(validation_frame)[1], probabilities
    )
    for metric in METRIC_ORDER:
        assert _row(table, "logistic_regression", metric)["mean"] == pytest.approx(
            manual[metric], abs=1e-12
        )


# --------------------------------------------------------------------------- #
# 3. Fold protocol
# --------------------------------------------------------------------------- #


def test_fold_scores_have_one_entry_per_fold(cv_rows):
    for scores in cv_rows["fold_scores"]:
        assert len(scores) == CV_FOLDS
        assert np.isfinite(np.asarray(scores, dtype="float64")).all()
        assert all(0.0 <= float(score) <= 1.0 for score in scores)


def test_mean_and_std_are_the_summary_of_the_fold_scores(cv_rows):
    for row in cv_rows.itertuples(index=False):
        values = np.asarray(row.fold_scores, dtype="float64")
        np.testing.assert_allclose(row.mean, values.mean(), atol=1e-12, rtol=0)
        np.testing.assert_allclose(row.std, values.std(ddof=0), atol=1e-12, rtol=0)
        np.testing.assert_allclose(row.min, values.min(), atol=1e-12, rtol=0)
        np.testing.assert_allclose(row.max, values.max(), atol=1e-12, rtol=0)


def test_folds_partition_the_training_rows_and_are_stratified(train_frame):
    features, target = training_features_and_target(train_frame)
    labels = target.to_numpy()
    folds = fold_indices(target, cv=CV_FOLDS)
    assert len(folds) == CV_FOLDS

    held_out_all = np.concatenate([held for _, held in folds])
    assert len(held_out_all) == len(labels)
    assert sorted(held_out_all.tolist()) == list(range(len(labels))), (
        "the held-out folds must cover every training row exactly once"
    )
    for fit_positions, held_out_positions in folds:
        assert not set(fit_positions.tolist()) & set(held_out_positions.tolist())
        assert len(fit_positions) + len(held_out_positions) == len(labels)

    # Stratification, verified from the indices themselves (no refitting).
    #
    # A per-fold churn *rate* is a count divided by the fold size, so it can only
    # take the values k / n_fold. ``StratifiedKFold`` distributes the positives as
    # evenly as possible: each fold holds floor or ceil of n_positives / cv, which
    # bounds the rate deviation by one row (1 / n_fold). An exact 1e-12 agreement
    # is arithmetically impossible here (1,196 positives cannot be split into five
    # equal integer parts), so the checks below are the tightest true ones.
    total_positives = int(labels.sum())
    low, high = divmod(total_positives, CV_FOLDS)
    assert high > 0, "the test would be vacuous if the positives divided evenly"
    for _, held_out_positions in folds:
        fold_labels = labels[held_out_positions]
        positives = int(fold_labels.sum())
        assert positives in {low, low + 1}, (
            f"fold has {positives} positives, expected {low} or {low + 1}"
        )
        deviation = abs(fold_labels.mean() - labels.mean())
        assert deviation <= 1.0 / len(held_out_positions) + 1e-12, (
            f"fold churn rate deviates by {deviation:.6g}, more than one row"
        )


def test_fold_indices_match_stratified_kfold_with_random_state_42(train_frame):
    _, target = training_features_and_target(train_frame)
    folds = fold_indices(target, cv=CV_FOLDS)

    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)
    expected = list(splitter.split(np.zeros(len(target)), target.to_numpy()))
    assert len(expected) == len(folds)
    for (fit_position, held_out_position), (expected_fit, expected_held) in zip(
        folds, expected
    ):
        np.testing.assert_array_equal(fit_position, expected_fit)
        np.testing.assert_array_equal(held_out_position, expected_held)

    # A different seed must produce different folds: the seed is not decorative.
    other = fold_indices(target, cv=CV_FOLDS, random_state=7)
    assert not np.array_equal(folds[0][1], other[0][1])


def test_fold_indices_reject_an_unstratifiable_target():
    with pytest.raises(ModelingError, match="single class"):
        fold_indices(np.zeros(50, dtype="int8"))
    with pytest.raises(ModelingError, match="empty"):
        fold_indices(np.asarray([], dtype="int8"))


def test_score_probabilities_handles_a_no_positive_prediction():
    labels = np.asarray([0, 0, 1, 1])
    scores = score_probabilities(labels, np.full(4, 0.2))
    assert scores["precision"] == 0.0
    assert scores["recall"] == 0.0
    assert scores["f1"] == 0.0
    assert scores["accuracy"] == 0.5
    assert scores["roc_auc"] == 0.5
    assert scores["pr_auc"] == pytest.approx(0.5)


def test_score_probabilities_rejects_invalid_probabilities():
    labels = np.asarray([0, 1])
    with pytest.raises(ModelingError, match="does not match"):
        score_probabilities(labels, np.asarray([0.1, 0.2, 0.3]))
    with pytest.raises(ModelingError, match="NaN or infinite"):
        score_probabilities(labels, np.asarray([np.nan, 0.2]))
    with pytest.raises(ModelingError, match=r"\[0, 1\]"):
        score_probabilities(labels, np.asarray([-0.1, 1.2]))


# --------------------------------------------------------------------------- #
# 4. Leakage falsification control (built here, never added to src/)
# --------------------------------------------------------------------------- #


def _leaky_fold_scores(
    train_frame: pd.DataFrame,
    *,
    estimator_name: str = "logistic_regression",
    corrupt_held_out_copies: int = 0,
) -> tuple[list[float], list[dict[str, object]], dict[str, object]]:
    """Score folds with a preprocessor fitted **once on all training rows**.

    This is deliberately wrong and exists only as this test module's negative
    control (it is never added to ``src/``). A real leak of this shape fits the
    scaler and the encoder vocabulary on the pooled training rows -- which
    include every fold's held-out rows -- before any fold is scored, so the
    held-out distribution reaches the fit.

    ``corrupt_held_out_copies`` appends that many shifted copies of the
    held-out rows to the pooled fitting frame (``tenure + 500``,
    ``MonthlyCharges * 7``), which is the loud version of the same mechanism.

    Returns the per-fold ROC-AUC, the five per-fold honest-fit fingerprints and
    the pooled-fit fingerprint.
    """
    features, target = training_features_and_target(train_frame)
    labels = target.to_numpy()
    folds = fold_indices(target, cv=CV_FOLDS)
    estimator = build_estimators()[estimator_name]

    held_out_all = np.concatenate([held for _, held in folds])
    pooled_features = features
    pooled_labels = labels
    if corrupt_held_out_copies:
        poisoned = features.iloc[held_out_all].copy(deep=True)
        poisoned["tenure"] = poisoned["tenure"] + 500
        poisoned["MonthlyCharges"] = poisoned["MonthlyCharges"] * 7.0
        pooled_features = pd.concat(
            [features] + [poisoned] * corrupt_held_out_copies, ignore_index=True
        )
        pooled_labels = np.concatenate([labels] + [labels[held_out_all]] * corrupt_held_out_copies)

    # One fit on the pooled rows: exactly the leak the module forbids.
    pooled_pipeline = build_model_pipeline(clone(estimator))
    pooled_pipeline.fit(pooled_features, pooled_labels)
    pooled_fingerprint = fitted_parameters_fingerprint(
        pooled_pipeline.named_steps["preprocessor"]
    )

    def transformed(rows: pd.DataFrame) -> np.ndarray:
        """Push rows through the pooled pipeline's non-model steps only."""
        frame = rows
        for _, step in pooled_pipeline.steps[:-1]:
            frame = step.transform(frame)
        return np.asarray(frame, dtype="float64")

    scores: list[float] = []
    honest_fingerprints: list[dict[str, object]] = []
    for fit_positions, held_out_positions in folds:
        # The honest per-fold fit, only to collect the parameters it learns.
        local_pipeline = build_model_pipeline(clone(estimator))
        local_pipeline.fit(features.iloc[fit_positions], target.iloc[fit_positions])
        honest_fingerprints.append(
            fitted_parameters_fingerprint(local_pipeline.named_steps["preprocessor"])
        )

        # The leaky path: the pooled preprocessor transforms the fold and only
        # the estimator is fitted on the fold's training rows.
        fold_estimator = clone(estimator).fit(
            transformed(features.iloc[fit_positions]), labels[fit_positions]
        )
        scores.append(
            float(
                roc_auc_score(
                    labels[held_out_positions],
                    fold_estimator.predict_proba(
                        transformed(features.iloc[held_out_positions])
                    )[:, 1],
                )
            )
        )

    return scores, honest_fingerprints, pooled_fingerprint


def test_leakage_control_changes_the_fitted_fingerprints(train_frame):
    """The leaky pooled fit must be visibly different from every honest fold fit."""
    _, honest_fingerprints, pooled_fingerprint = _leaky_fold_scores(train_frame)
    assert len({repr(fingerprint) for fingerprint in honest_fingerprints}) == CV_FOLDS, (
        "the folds must learn different preprocessing parameters, otherwise the "
        "fingerprint comparison would be trivially equal"
    )
    assert pooled_fingerprint not in honest_fingerprints, (
        "fitting the preprocessor once on all training rows produced the same "
        "parameters as an honest per-fold fit; the comparison is vacuous"
    )
    honest_means = [fingerprint["continuous"]["mean"] for fingerprint in honest_fingerprints]
    pooled_mean = pooled_fingerprint["continuous"]["mean"]
    assert all(honest_mean != pooled_mean for honest_mean in honest_means)


def test_leakage_control_changes_the_scores(train_frame, cv_rows):
    """A leaky preprocessor moves the out-of-fold scores of a scale-sensitive model."""
    leaky_scores, _, _ = _leaky_fold_scores(train_frame)
    honest_scores = np.asarray(
        _row(cv_rows, "logistic_regression", "roc_auc")["fold_scores"], dtype="float64"
    )
    assert len(leaky_scores) == len(honest_scores) == CV_FOLDS
    assert not np.allclose(leaky_scores, honest_scores, atol=0.0, rtol=0.0), (
        "a preprocessor fitted once on all training rows reproduced the honest "
        "out-of-fold scores exactly, so the leakage assertion is vacuous"
    )
    for honest, leaky in zip(honest_scores, leaky_scores):
        assert abs(float(honest) - float(leaky)) > 1e-9, (
            "one fold's score is unchanged by the leak; the metric is insensitive"
        )


def test_score_level_detection_is_model_dependent_but_the_fingerprint_is_not(
    train_frame, cv_rows
):
    """A tree ignores a scaling leak; the fingerprint check does not.

    This is a real finding, not a convenience. ``ExtraTreesClassifier`` (like any
    tree) splits on order statistics, so a monotone affine rescaling of
    ``tenure``/``MonthlyCharges`` cannot change a single split: a leak that only
    moved the scaler statistics would leave its scores *identical*. A score-only
    leakage check would therefore be blind for trees, which is why
    ``src/modeling.py`` also -- and primarily -- asserts the fitted-parameter
    fingerprint, which detects the leak for every estimator.
    """
    leaky_tree, honest_tree_fingerprints, pooled_fingerprint = _leaky_fold_scores(
        train_frame, estimator_name="extra_trees"
    )
    honest_tree = np.asarray(
        _row(cv_rows, "extra_trees", "roc_auc")["fold_scores"], dtype="float64"
    )
    assert len(leaky_tree) == len(honest_tree) == CV_FOLDS
    for honest, leaky in zip(honest_tree, leaky_tree):
        assert abs(float(honest) - float(leaky)) <= 1e-12, (
            "this control assumed tree scores are invariant to a scaling leak; "
            "if that changed, the argument above must be re-derived"
        )
    assert pooled_fingerprint not in honest_tree_fingerprints, (
        "the fingerprint check must still detect the leak a tree's score cannot"
    )


def test_leakage_control_scales_with_the_size_of_the_leak(train_frame, cv_rows):
    """The loud variant: many corrupted copies of held-out rows move the score clearly."""
    honest_scores = np.asarray(
        _row(cv_rows, "logistic_regression", "roc_auc")["fold_scores"], dtype="float64"
    )
    quiet, _, quiet_fingerprint = _leaky_fold_scores(train_frame)
    loud, _, loud_fingerprint = _leaky_fold_scores(
        train_frame, corrupt_held_out_copies=10
    )

    assert loud_fingerprint["continuous"]["mean"] != quiet_fingerprint["continuous"]["mean"]
    quiet_delta = np.abs(np.asarray(quiet) - honest_scores)
    loud_delta = np.abs(np.asarray(loud) - honest_scores)
    # Fold-level magnitudes differ (a fold whose held-out rows are less extreme
    # moves less), so the comparison is made on the aggregate shift and on the
    # largest fold, not on every fold separately.
    assert loud_delta.max() > 1e-4, (
        f"the loud variant barely moved any score (max delta {loud_delta.max():.3g}); "
        "the control would not be convincing evidence"
    )
    assert loud_delta.mean() > 3.0 * quiet_delta.mean(), (
        "a ten-fold larger leak must produce a clearly larger score shift, "
        f"got {loud_delta.mean():.3g} vs {quiet_delta.mean():.3g}"
    )


# --------------------------------------------------------------------------- #
# 5. No test-split use
# --------------------------------------------------------------------------- #


def test_validation_loader_returns_the_saved_validation_rows(validation_frame, train_frame):
    assert len(validation_frame) == VALIDATION_ROWS
    assert tuple(validation_frame.columns)[:2] == (ID_COLUMN, "gender")
    assert TARGET in validation_frame.columns
    assert validation_frame["TotalCharges"].notna().all()
    assert set(validation_frame[TARGET].unique()) == {0, 1}
    assert len(set(validation_frame[ID_COLUMN])) == VALIDATION_ROWS

    overlap = set(validation_frame[ID_COLUMN]) & set(train_frame[ID_COLUMN])
    assert not overlap, f"validation shares {len(overlap)} customerIDs with training"
    assert len(train_frame) == TRAIN_ROWS


def test_train_and_validation_row_labels_are_disjoint_from_the_test_labels():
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


def test_validation_loader_matches_the_selected_indices(validation_frame):
    """The loader's rows are exactly the ``split == "validation"`` selection."""
    raw = split_module.load_raw()
    indices = split_module.load_or_create_split_indices(raw)
    positions = indices.loc[indices["split"] == "validation", "row_index"].to_numpy()
    expected_ids = raw.iloc[positions][ID_COLUMN].reset_index(drop=True)
    pd.testing.assert_series_equal(
        validation_frame[ID_COLUMN].reset_index(drop=True), expected_ids, check_names=False
    )


# --------------------------------------------------------------------------- #
# 6. Determinism and the report file
# --------------------------------------------------------------------------- #


def test_two_calls_give_identical_frames(frozen_loader_test_frame):
    predictors = {
        "dummy_prior": build_estimators()["dummy_prior"],
        "logistic_regression": build_estimators()["logistic_regression"],
    }
    first = cross_validate_models(frozen_loader_test_frame, cv=2, estimators=predictors)
    second = cross_validate_models(frozen_loader_test_frame, cv=2, estimators=predictors)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert set(first["strategy"]) == set(STRATEGIES)
    # The dummy floor is emitted once, under unweighted, even when every
    # strategy is requested.
    dummy_strategies = set(
        first.loc[first["model"] == DUMMY_MODEL, "strategy"]
    )
    assert dummy_strategies == {UNWEIGHTED_STRATEGY}


def test_comparison_is_reproducible_from_the_same_frames(
    train_frame, validation_frame, cv_rows
):
    """The same frames and the same ``cv`` reproduce the same numbers exactly.

    Only the logistic model is re-run (twice) to keep the runtime down; the
    resulting per-fold scores must match the cached 5-fold table bit-for-bit,
    so the full table is reproducible rather than merely self-consistent.
    """
    logistic = {"logistic_regression": build_estimators()["logistic_regression"]}
    first = cross_validate_models(train_frame, cv=CV_FOLDS, estimators=logistic)
    second = cross_validate_models(train_frame, cv=CV_FOLDS, estimators=logistic)
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    rows = first.loc[
        (first["metric"] == "roc_auc") & (first["strategy"] == UNWEIGHTED_STRATEGY)
    ].iloc[0]
    expected = _row(cv_rows, "logistic_regression", "roc_auc")
    np.testing.assert_allclose(
        np.asarray(rows["fold_scores"], dtype="float64"),
        np.asarray(expected["fold_scores"], dtype="float64"),
        atol=0.0,
        rtol=0.0,
    )


def test_report_regenerates_byte_identically(comparison, tmp_path):
    first = save_model_comparison(comparison, tmp_path / "first.csv")
    second = save_model_comparison(comparison, tmp_path / "second.csv")
    first_bytes = first.read_bytes()
    assert first_bytes == second.read_bytes()

    committed = DEFAULT_REPORT_PATH
    assert committed.exists(), "reports/model_comparison.csv must be committed"
    assert first_bytes == committed.read_bytes(), (
        "the committed report differs from a regeneration; re-run "
        "`.venv/bin/python -m src.modeling`"
    )

    # Scores are written with the documented rounding and no index column.
    written = pd.read_csv(first)
    assert tuple(written.columns) == COMPARISON_COLUMNS
    assert len(written) == len(comparison)
    assert written["mean"].round(REPORT_DECIMALS).equals(
        written["mean"].astype("float64")
    )
    assert first_bytes.endswith(b"\n") and b"\r\n" not in first_bytes


def test_main_writes_the_committed_bytes(comparison, tmp_path, monkeypatch):
    """``main()`` reproduces the committed file from the same computed table."""
    target = tmp_path / "model_comparison.csv"
    real_save = modeling_module.save_model_comparison

    def save_to_tmp(frame, path=target):
        return real_save(frame, path)

    monkeypatch.setattr(modeling_module, "build_model_comparison", lambda: comparison)
    monkeypatch.setattr(modeling_module, "save_model_comparison", save_to_tmp)

    modeling_module.main()
    assert target.exists()
    assert target.read_bytes() == DEFAULT_REPORT_PATH.read_bytes()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == hashlib.sha256(
        DEFAULT_REPORT_PATH.read_bytes()
    ).hexdigest()


# --------------------------------------------------------------------------- #
# 7. Dummy baseline sanity
# --------------------------------------------------------------------------- #


def test_dummy_pr_auc_equals_the_training_prevalence_per_fold(train_frame, cv_rows):
    features, target = training_features_and_target(train_frame)
    labels = target.to_numpy()
    folds = fold_indices(target, cv=CV_FOLDS)
    reported = np.asarray(
        _row(cv_rows, "dummy_prior", "pr_auc")["fold_scores"], dtype="float64"
    )
    assert len(reported) == CV_FOLDS

    for scores, (_, held_out_positions) in zip(reported, folds):
        fold_prevalence = float(labels[held_out_positions].mean())
        assert scores == pytest.approx(fold_prevalence, abs=1e-12), (
            "a prior predictor's PR-AUC must equal the held-out fold prevalence"
        )


def test_dummy_roc_auc_is_exactly_one_half(cv_rows):
    reported = _row(cv_rows, "dummy_prior", "roc_auc")
    np.testing.assert_allclose(
        np.asarray(reported["fold_scores"], dtype="float64"), 0.5, atol=0.0, rtol=0.0
    )
    assert reported["mean"] == 0.5
    assert reported["std"] == 0.0
    assert reported["min"] == reported["max"] == 0.5


def test_dummy_floor_is_emitted_once_not_per_strategy(comparison):
    """The dummy is a reference floor, not a model to re-weight or re-sample."""
    dummy = comparison.loc[comparison["model"] == DUMMY_MODEL]
    assert set(dummy["strategy"]) == {UNWEIGHTED_STRATEGY}
    assert len(dummy) == len(METRIC_ORDER) * len(EVALUATION_ORDER)
    for evaluation in (CV_EVALUATION, VALIDATION_EVALUATION):
        block = dummy.loc[dummy["evaluation"] == evaluation]
        assert len(block) == len(METRIC_ORDER)
        assert set(block["metric"]) == set(METRIC_ORDER)


def test_every_real_model_beats_the_dummy_on_pr_auc(cv_rows):
    floor = _row(cv_rows, DUMMY_MODEL, "pr_auc")["mean"]
    for strategy in STRATEGIES:
        for model in MODEL_ORDER[1:]:
            mean = _row(cv_rows, model, "pr_auc", strategy)["mean"]
            assert mean > floor, (
                f"{model} ({strategy}) does not beat the dummy PR-AUC floor {floor:.6f}"
            )
        for model in MODEL_ORDER[1:]:
            assert _row(cv_rows, model, "roc_auc", strategy)["mean"] > 0.5


# --------------------------------------------------------------------------- #
# 8. No frozen statistics, no import-time data access
# --------------------------------------------------------------------------- #


def test_module_holds_no_frozen_measurement():
    """A measured score is evidence, not an invariant; it lives in the report."""
    float_constants = {
        name: value
        for name, value in vars(modeling_module).items()
        if name.isupper() and isinstance(value, float)
    }
    assert set(float_constants) == {"DECISION_THRESHOLD"}, (
        f"measured floats must not be frozen in src: {sorted(float_constants)}"
    )
    assert float_constants["DECISION_THRESHOLD"] == 0.5

    source = (PROJECT_ROOT / "src" / "modeling.py").read_text(encoding="utf-8")
    for forbidden in (
        "EXPECTED_CV_MEAN",
        "MEASURED_CV",
        "CV_PR_AUC_MEAN",
        "FOLD_SCORES",
        "EXPECTED_ROWS",
    ):
        assert forbidden not in source, f"{forbidden} must not be frozen in src"

    # No uppercase module-level name may hold a measured sequence of scores.
    for name, value in vars(modeling_module).items():
        if not name.isupper():
            continue
        if isinstance(value, (list, tuple)) and value and all(
            isinstance(item, float) for item in value
        ):
            raise AssertionError(f"{name} looks like a frozen list of measured values")


def test_import_time_assertions_are_structural_only():
    """Every module-level assertion compares names/orders, never measured data."""
    tree = _module_source_tree()
    module_asserts = [node for node in tree.body if isinstance(node, ast.Assert)]
    assert module_asserts, "expected the structural import-time assertions"
    for node in module_asserts:
        # A structural assertion compares sets/lengths/names; a measured one would
        # compare a metric to a literal float.
        assert not any(
            isinstance(child, ast.Constant) and isinstance(child.value, float)
            for child in ast.walk(node.test)
        ), "an import-time assertion compares against a float literal"


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256


# --------------------------------------------------------------------------- #
# 9. Imbalance strategies (T3.4)
# --------------------------------------------------------------------------- #

#: The committed T3.3 means, copied from ``reports/model_comparison.csv`` as
#: evidence. They live in the test suite (never in ``src``) so a silent change to
#: an unweighted row fails loudly.
T33_UNWEIGHTED_MEANS = {
    (CV_EVALUATION, "logistic_regression", "roc_auc"): 0.847330,
    (CV_EVALUATION, "logistic_regression", "pr_auc"): 0.661088,
    (CV_EVALUATION, "gradient_boosting", "roc_auc"): 0.842236,
    (CV_EVALUATION, "gradient_boosting", "pr_auc"): 0.662451,
    (VALIDATION_EVALUATION, "logistic_regression", "roc_auc"): 0.851865,
    (VALIDATION_EVALUATION, "logistic_regression", "pr_auc"): 0.674039,
    (VALIDATION_EVALUATION, "gradient_boosting", "roc_auc"): 0.849975,
    (VALIDATION_EVALUATION, "gradient_boosting", "pr_auc"): 0.665445,
}


def test_unweighted_rows_are_unchanged_from_t33(comparison):
    """The T3.4 report extends T3.3: the unweighted rows must not move."""
    unweighted = comparison.loc[comparison["strategy"] == UNWEIGHTED_STRATEGY]
    assert len(unweighted) == (
        len(MODEL_ORDER) * len(METRIC_ORDER) * len(EVALUATION_ORDER)
    )
    for (evaluation, model, metric), expected in T33_UNWEIGHTED_MEANS.items():
        block = unweighted.loc[unweighted["evaluation"] == evaluation]
        row = _row(block, model, metric, UNWEIGHTED_STRATEGY)
        assert round(float(row["mean"]), 6) == expected, (
            f"T3.3 {model}/{metric} changed: {row['mean']!r} != {expected}"
        )


def test_build_strategy_estimators_cover_the_documented_models():
    unweighted = build_strategy_estimators(UNWEIGHTED_STRATEGY)
    assert list(unweighted) == list(MODEL_ORDER)
    for name, estimator in build_estimators().items():
        assert unweighted[name].get_params() == estimator.get_params()

    real_models = [name for name in MODEL_ORDER if name != DUMMY_MODEL]
    balanced = build_strategy_estimators(CLASS_WEIGHT_STRATEGY)
    assert list(balanced) == real_models
    for name in ("logistic_regression", "random_forest", "extra_trees"):
        assert balanced[name].get_params()["class_weight"] == "balanced"
    # scikit-learn 1.9's GradientBoostingClassifier has no class_weight, so the
    # identical balanced arithmetic goes through sample_weight.
    assert isinstance(balanced["gradient_boosting"], BalancedSampleWeightClassifier)
    assert "class_weight" not in balanced["gradient_boosting"].estimator.get_params()

    oversampled = build_strategy_estimators(OVERSAMPLE_STRATEGY)
    assert list(oversampled) == real_models
    for estimator in oversampled.values():
        assert isinstance(estimator, ResampledClassifier)
        assert isinstance(estimator.resampler, MinorityOversampler)
        assert estimator.resampler.random_state == 42
        assert not hasattr(estimator, "classes_"), "a strategy estimator came back fitted"

    # Fresh objects on every call: no fitted state can be shared.
    again = build_strategy_estimators(OVERSAMPLE_STRATEGY)
    for name in real_models:
        assert oversampled[name] is not again[name]


def test_class_weighting_changes_the_estimator_not_the_transformation(train_frame):
    features, target = training_features_and_target(train_frame)
    unweighted_estimator = build_estimators()["logistic_regression"]
    weighted_estimator = build_strategy_estimators(CLASS_WEIGHT_STRATEGY)[
        "logistic_regression"
    ]
    assert weighted_estimator.class_weight == "balanced"

    unweighted = build_model_pipeline(unweighted_estimator).fit(features, target)
    weighted = build_model_pipeline(weighted_estimator).fit(features, target)

    assert fitted_parameters_fingerprint(
        weighted.named_steps["preprocessor"]
    ) == fitted_parameters_fingerprint(unweighted.named_steps["preprocessor"]), (
        "class weights must not move the fitted transformation"
    )
    np.testing.assert_array_equal(
        transform_pipeline_features(weighted, features),
        transform_pipeline_features(unweighted, features),
    )
    # The weights reached the estimator itself: the coefficients moved.
    assert not np.allclose(
        weighted.named_steps["model"].coef_,
        unweighted.named_steps["model"].coef_,
    )


def test_gradient_boosting_gets_the_balanced_sample_weight(train_frame):
    features, target = training_features_and_target(train_frame)
    wrapper = build_strategy_estimators(CLASS_WEIGHT_STRATEGY)["gradient_boosting"]
    pipeline = build_model_pipeline(wrapper).fit(features, target)
    fitted = pipeline.named_steps["model"]

    counts = np.bincount(target.to_numpy().astype("int64"))
    expected = len(target) / (len(counts) * counts.astype("float64"))
    assert set(fitted.class_weight_) == set(range(len(counts)))
    for label, weight in fitted.class_weight_.items():
        assert weight == pytest.approx(float(expected[label]), rel=0.0, abs=1e-12)
    assert fitted.classes_.tolist() == [0, 1]


def test_minority_oversampler_is_one_to_one_and_deterministic():
    X = np.arange(10, dtype="float64").reshape(-1, 1)
    y = np.asarray([0] * 7 + [1] * 3)
    resampler = MinorityOversampler(random_state=42)
    X_resampled, y_resampled = resampler.fit_resample(X, y)

    assert resampler.n_fit_rows_ == 10
    assert resampler.n_resampled_rows_ == 14, "the target ratio is 1:1"
    labels = np.asarray(y_resampled, dtype="int64")
    assert np.bincount(labels).tolist() == [7, 7]
    # Original rows are kept in order; only minority rows are duplicated.
    np.testing.assert_array_equal(X_resampled[:10], X)
    np.testing.assert_array_equal(labels[:10], y)
    assert np.all(labels[10:] == 1)

    again_X, again_y = MinorityOversampler(random_state=42).fit_resample(X, y)
    np.testing.assert_array_equal(X_resampled, again_X)
    np.testing.assert_array_equal(np.asarray(again_y), labels)


def test_minority_oversampler_is_a_noop_on_a_balanced_frame():
    X = np.arange(6, dtype="float64").reshape(-1, 1)
    y = np.asarray([0, 1, 0, 1, 0, 1])
    X_out, y_out = MinorityOversampler(random_state=42).fit_resample(X, y)
    assert X_out is X and y_out is y, "a balanced frame must not be resampled"


def test_minority_oversampler_rejects_a_single_class():
    with pytest.raises(ModelingError, match="exactly two classes"):
        MinorityOversampler(random_state=42).fit(
            np.zeros((5, 1)), np.zeros(5, dtype="int64")
        )


class _RecordingOversampler(MinorityOversampler):
    """Test double that records ``(rows in, rows out)`` of every resample call."""

    instances: list["_RecordingOversampler"] = []

    def __init__(self, random_state: int = 42) -> None:
        super().__init__(random_state=random_state)
        self.calls: list[tuple[int, int]] = []
        type(self).instances.append(self)

    @classmethod
    def all_calls(cls) -> list[tuple[int, int]]:
        return [call for instance in cls.instances for call in instance.calls]

    def fit_resample(self, X, y):
        rows_in = int(np.asarray(y).ravel().shape[0])
        X_resampled, y_resampled = super().fit_resample(X, y)
        rows_out = int(np.asarray(y_resampled).ravel().shape[0])
        self.calls.append((rows_in, rows_out))
        return X_resampled, y_resampled


def test_oversampling_is_fold_local_and_training_only(
    monkeypatch, imbalanced_test_frame
):
    """Each fold's resampler sees exactly that fold's training rows."""
    _RecordingOversampler.instances = []
    monkeypatch.setattr(modeling_module, "MinorityOversampler", _RecordingOversampler)

    frame = cross_validate_models(
        imbalanced_test_frame,
        cv=2,
        estimators={
            "logistic_regression": build_estimators()["logistic_regression"]
        },
        strategies=(OVERSAMPLE_STRATEGY,),
    )

    features, target = training_features_and_target(imbalanced_test_frame)
    folds = fold_indices(target, cv=2)
    calls = _RecordingOversampler.all_calls()
    expected_fit_rows = sorted(len(fit) for fit, _ in folds)
    assert len(calls) == len(folds), "one resample per fold, no pooled resample"
    assert sorted(rows_in for rows_in, _ in calls) == expected_fit_rows
    assert all(rows_in < len(features) for rows_in, _ in calls), (
        "the resampler saw the pooled training frame; resampling is not fold-local"
    )
    for rows_in, rows_out in calls:
        assert rows_out > rows_in, "the imbalanced fixture must force a real oversample"
    assert set(frame["strategy"]) == {OVERSAMPLE_STRATEGY}
    assert set(frame["model"]) == {"logistic_regression"}


def test_validation_scoring_never_resamples(train_frame, validation_frame, comparison):
    """A fitted resampled pipeline only transforms validation rows."""
    assert not set(train_frame["customerID"]) & set(validation_frame["customerID"]), (
        "train and validation rows must stay customer-disjoint"
    )
    resampler = _RecordingOversampler(random_state=42)
    pipeline = build_model_pipeline(
        ResampledClassifier(
            estimator=LogisticRegression(max_iter=1000, random_state=42),
            resampler=resampler,
        )
    )
    features, target = training_features_and_target(train_frame)
    pipeline.fit(features, target)

    counts = np.bincount(target.to_numpy().astype("int64"))
    assert resampler.calls == [(TRAIN_ROWS, 2 * int(counts.max()))]

    before = list(resampler.calls)
    validation_features, validation_target = training_features_and_target(
        validation_frame
    )
    probabilities = pipeline.predict_proba(validation_features)[:, 1]
    assert resampler.calls == before, "scoring the validation rows resampled them"
    assert probabilities.shape == (VALIDATION_ROWS,)
    np.testing.assert_array_equal(
        probabilities, pipeline.predict_proba(validation_features)[:, 1]
    )

    # This manual fit is exactly the reported random_oversample validation row.
    manual = score_probabilities(validation_target, probabilities)
    validation = comparison.loc[comparison["evaluation"] == VALIDATION_EVALUATION]
    for metric in METRIC_ORDER:
        assert _row(
            validation, "logistic_regression", metric, OVERSAMPLE_STRATEGY
        )["mean"] == pytest.approx(manual[metric], abs=1e-12)


def test_oversample_cv_scores_reproduce_a_manual_fold_fit(train_frame, cv_rows):
    features, target = training_features_and_target(train_frame)
    folds = fold_indices(target, cv=CV_FOLDS)
    fit_positions, held_out_positions = folds[0]

    pipeline = build_model_pipeline(
        ResampledClassifier(
            estimator=build_estimators()["logistic_regression"],
            resampler=MinorityOversampler(random_state=42),
        )
    )
    pipeline.fit(features.iloc[fit_positions], target.iloc[fit_positions])
    probabilities = pipeline.predict_proba(features.iloc[held_out_positions])[:, 1]
    manual = score_probabilities(target.iloc[held_out_positions], probabilities)

    for metric in METRIC_ORDER:
        reported = _row(
            cv_rows, "logistic_regression", metric, OVERSAMPLE_STRATEGY
        )["fold_scores"][0]
        assert reported == pytest.approx(manual[metric], abs=0.0)


def test_strategy_selection_keeps_the_documented_order(frozen_loader_test_frame):
    frame = cross_validate_models(
        frozen_loader_test_frame,
        cv=2,
        estimators={
            "logistic_regression": build_estimators()["logistic_regression"]
        },
        strategies=(OVERSAMPLE_STRATEGY, DEFAULT_STRATEGY),
    )
    block = frame.loc[frame["evaluation"] == CV_EVALUATION, "strategy"]
    assert list(dict.fromkeys(block)) == [UNWEIGHTED_STRATEGY, OVERSAMPLE_STRATEGY]


def test_resampling_is_only_constructed_inside_the_strategy_factory():
    """AST guard: no resampler at import time, none in the CV loop."""
    tree = _module_source_tree()
    constructors = {"MinorityOversampler", "ResampledClassifier"}
    allowed = {"build_strategy_estimators", "_apply_strategy"}

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            calls = _called_function_names(node)
            if calls & constructors:
                assert node.name in allowed, (
                    f"{node.name} constructs a resampler outside the strategy factory"
                )
        elif isinstance(node, ast.ClassDef):
            # A wrapper's own ``fit`` may build its default resampler; the guard
            # is about import time and the CV loop, not the class body.
            continue
        else:
            assert not (_called_function_names(node) & constructors), (
                "no resampler may be constructed at import time"
            )

    cv_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "cross_validate_models"
    )
    forbidden = {"resample", "fit_resample", "MinorityOversampler", "ResampledClassifier"}
    assert not (_called_function_names(cv_node) & forbidden), (
        "cross_validate_models must not resample the pooled frame itself; the "
        "resampler belongs to the pipeline that is refit inside each fold"
    )


def test_imbalance_handling_moves_the_operating_point_not_the_ranking(comparison):
    """Weighting/resampling raise recall at 0.5; discrimination stays put."""
    cv = comparison.loc[comparison["evaluation"] == CV_EVALUATION]
    validation = comparison.loc[comparison["evaluation"] == VALIDATION_EVALUATION]

    for model in ("logistic_regression", "gradient_boosting"):
        base_validation = {
            metric: float(_row(validation, model, metric)["mean"])
            for metric in METRIC_ORDER
        }
        base_cv = {
            metric: float(_row(cv, model, metric)["mean"]) for metric in METRIC_ORDER
        }
        for strategy in (CLASS_WEIGHT_STRATEGY, OVERSAMPLE_STRATEGY):
            tuned_validation = {
                metric: float(_row(validation, model, metric, strategy)["mean"])
                for metric in METRIC_ORDER
            }
            tuned_cv = {
                metric: float(_row(cv, model, metric, strategy)["mean"])
                for metric in METRIC_ORDER
            }
            # The fixed 0.5 cut moves: more positives are predicted, so recall
            # rises and precision falls -- on validation and in 5-fold CV.
            assert tuned_validation["recall"] > base_validation["recall"], (
                model,
                strategy,
                "validation recall",
            )
            assert tuned_validation["precision"] < base_validation["precision"], (
                model,
                strategy,
                "validation precision",
            )
            assert tuned_cv["recall"] > base_cv["recall"], (model, strategy, "cv recall")
            assert tuned_cv["precision"] < base_cv["precision"], (
                model,
                strategy,
                "cv precision",
            )

            # The threshold-free AUCs stay within two fold standard deviations:
            # the imbalance handling did not measurably improve discrimination.
            for metric in ("roc_auc", "pr_auc"):
                spread = float(_row(cv, model, metric)["std"])
                delta = abs(tuned_validation[metric] - base_validation[metric])
                assert delta <= 2.0 * spread + 1e-12, (
                    f"{model}/{strategy}/{metric} moved {delta:.6f}, more than two "
                    f"fold standard deviations ({2.0 * spread:.6f})"
                )
