"""Tests for T3.5 hyperparameter tuning (``src/tuning.py``).

What is checked
---------------
1. **The documented search.** Three families, eight candidates each, the
   T3.3/T3.4 ``unweighted`` specification present in every grid, and a
   ``GridSearchCV`` object that is given
   ``StratifiedKFold(5, shuffle=True, random_state=42)``, both scorers,
   ``refit="pr_auc"``, ``n_jobs=1`` and ``return_train_score=False``. Asserted on
   the constructed object, never by refitting.
2. **Tidy, deterministic table.** Schema, one ``selected`` row per family, rank
   permutation, delta arithmetic, deterministic sort, two calls giving identical
   frames, and ``main()`` regenerating the committed CSV byte-identically.
3. **Training rows only.** An AST guard shows no function in ``src/tuning.py``
   calls a split loader and that only ``main`` reads a frame at all; a
   monkeypatch test makes every loader raise while ``tuning_table`` still runs on
   an explicitly passed frame.
4. **Falsifiability of the honest-vs-leaky distinction.** A deliberately leaky
   search (preprocessor fitted once on all training rows, only the estimator
   tuned per fold) is built *inside this test* and shown to move the PR-AUC
   means, so "the whole pipeline is refit per fold" is measurable rather than
   asserted.
5. **Chosen estimators.** Fresh ``Pipeline`` objects fitted on all training rows
   only, with the selected hyperparameters and a preprocessor fingerprint equal
   to a training-only reference fit -- and different from a subset fit, so the
   equality is not vacuous.
6. **No test-split use.** Only split *labels* are read, to re-confirm the
   4,507/1,127/1,409 partition and that train+validation indices are disjoint
   from the test labels.
7. **No frozen statistics in ``src/``.** Measured scores are pinned here, in the
   test file, so a silent change fails loudly; the module holds no float
   constant and no import-time assertion compares a measurement.

Runtime
-------
The full 24-candidate search costs about 85 s, so it is computed once in a
module-scoped fixture. The cheap tests that need a *second* search run use a
120-row stratified slice (about 4 s per family) or one family on the full frame.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import pathlib

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

import src.data as data_module
import src.modeling as modeling_module
import src.preprocessing as preprocessing_module
import src.split as split_module
import src.tuning as tuning_module
from src.data import fitted_parameters_fingerprint
from src.modeling import (
    CV_FOLDS,
    fold_indices,
    load_validation_frame,
    score_probabilities,
)
from src.preprocessing import (
    build_model_pipeline,
    load_clean_train_frame,
    training_features_and_target,
    transform_pipeline_features,
)
from src.split import ID_COLUMN, INDICES_PATH, RAW_PATH, TARGET
from src.tuning import (
    BASELINE_PARAMS,
    CROSS_CHECK_COLUMNS,
    DEFAULT_COMPARISON_PATH,
    DEFAULT_REPORT_PATH,
    EXPECTED_CANDIDATES_PER_FAMILY,
    FAMILIES,
    MODEL_PREFIX,
    PARAM_GRIDS,
    PRIMARY_METRIC,
    REPORT_DECIMALS,
    SECONDARY_METRIC,
    SELECTION_BIAS_NOTE,
    SELECTION_SCORING,
    TUNING_COLUMNS,
    VALIDATION_CROSS_CHECK_LABEL,
    TuningError,
    baseline_pr_auc_means,
    build_estimator,
    build_search,
    chosen_estimators,
    cv_splitter,
    save_tuning_results,
    selected_parameters,
    tuning_table,
    validation_cross_check,
)

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

#: PLAN.md's T1.1 split sizes, re-measured here, never imported by ``src``.
TRAIN_ROWS = 4507
VALIDATION_ROWS = 1127
TEST_ROWS = 1409
TOTAL_ROWS = 7043

#: Loaders that would let a search reach validation/test rows.
FORBIDDEN_SPLIT_LOADERS = {
    "get_splits",
    "load_or_create_split_indices",
    "split_frames_for_verification",
    "clean_splits",
    "describe_splits",
    "load_raw",
}

#: The committed T3.5 winners and their CV PR-AUC means, copied from
#: ``reports/tuning_results.csv`` as evidence. They live in the test suite (never
#: in ``src``) so a silent change to the search fails loudly.
PINNED_SELECTION = {
    "logistic_regression": ("C=0.01|class_weight=balanced", 0.661772),
    "random_forest": ("n_estimators=300|max_depth=8|min_samples_leaf=1", 0.657037),
    "gradient_boosting": ("n_estimators=100|learning_rate=0.1|max_depth=2", 0.671890),
}

#: The committed T3.3/T3.4 unweighted CV PR-AUC means, re-read from the
#: comparison report and reproduced by the corresponding grid candidates.
PINNED_BASELINES = {
    "logistic_regression": 0.661088,
    "random_forest": 0.591990,
    "gradient_boosting": 0.662451,
}


# --------------------------------------------------------------------------- #
# Fixtures (the expensive search is measured once)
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
def tuning(train_frame) -> pd.DataFrame:
    """The full 24-candidate search, computed once for this module."""
    return tuning_table(train_frame)


@pytest.fixture(scope="module")
def chosen(train_frame, tuning) -> dict[str, object]:
    """The three winners refitted on all training rows (one search, three fits)."""
    return chosen_estimators(train_frame, table=tuning)


@pytest.fixture(scope="module")
def slice_frame(train_frame) -> pd.DataFrame:
    """Small stratified training slice (60 rows per class) for cheap re-searches."""
    sample = (
        train_frame.groupby(TARGET, group_keys=False)
        .sample(n=60, random_state=42)
        .sort_index()
        .reset_index(drop=True)
    )
    assert set(sample[TARGET].unique()) == {0, 1}
    assert len(sample) == 120
    return sample


def _row(frame: pd.DataFrame, family: str, params: str) -> pd.Series:
    """Return the single (family, params) row of a tuning table."""
    match = frame.loc[(frame["family"] == family) & (frame["params"] == params)]
    assert len(match) == 1, f"expected one row for {family}/{params}, got {len(match)}"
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
    source = (PROJECT_ROOT / "src" / "tuning.py").read_text(encoding="utf-8")
    return ast.parse(source)


# --------------------------------------------------------------------------- #
# 1. The documented search
# --------------------------------------------------------------------------- #


def test_families_and_grids_are_the_documented_small_search():
    assert FAMILIES == (
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    )
    assert set(PARAM_GRIDS) == set(FAMILIES) == set(BASELINE_PARAMS)
    assert PRIMARY_METRIC == "pr_auc"
    assert SECONDARY_METRIC == "roc_auc"
    assert SELECTION_SCORING == {"pr_auc": "average_precision", "roc_auc": "roc_auc"}
    assert EXPECTED_CANDIDATES_PER_FAMILY == 8

    assert PARAM_GRIDS["logistic_regression"] == {
        "C": (0.01, 0.1, 1.0, 10.0),
        "class_weight": (None, "balanced"),
    }
    assert PARAM_GRIDS["random_forest"] == {
        "n_estimators": (300, 600),
        "max_depth": (None, 8),
        "min_samples_leaf": (1, 5),
    }
    assert PARAM_GRIDS["gradient_boosting"] == {
        "n_estimators": (100, 200),
        "learning_rate": (0.05, 0.1),
        "max_depth": (2, 3),
    }

    for family, grid in PARAM_GRIDS.items():
        combinations = int(np.prod([len(values) for values in grid.values()]))
        assert combinations == EXPECTED_CANDIDATES_PER_FAMILY, family
        # The T3.3/T3.4 unweighted specification is a candidate, so "tuning did
        # not help" is representable instead of untested.
        for key, values in grid.items():
            assert BASELINE_PARAMS[family][key] in values, (family, key)

    assert BASELINE_PARAMS == {
        "logistic_regression": {"C": 1.0, "class_weight": None},
        "random_forest": {
            "n_estimators": 300,
            "max_depth": None,
            "min_samples_leaf": 1,
        },
        "gradient_boosting": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3,
        },
    }
    # Total fold fits stay bounded: 3 families x 8 candidates x 5 folds.
    assert len(FAMILIES) * EXPECTED_CANDIDATES_PER_FAMILY * CV_FOLDS <= 200


def test_build_search_configures_the_documented_protocol():
    for family in FAMILIES:
        search = build_search(family)
        assert isinstance(search, GridSearchCV)

        splitter = search.cv
        assert isinstance(splitter, StratifiedKFold), family
        assert (
            splitter.n_splits,
            splitter.shuffle,
            splitter.random_state,
        ) == (CV_FOLDS, True, 42), family
        assert splitter.get_n_splits() == CV_FOLDS

        assert search.scoring == {
            "pr_auc": "average_precision",
            "roc_auc": "roc_auc",
        }
        assert search.refit == "pr_auc", "the selected metric must be PR-AUC"
        assert search.n_jobs == 1, "nested parallelism is deliberately not used"
        assert search.return_train_score is False
        assert search.error_score == "raise", "a failing candidate must not become NaN"

        grid = PARAM_GRIDS[family]
        assert set(search.param_grid) == {MODEL_PREFIX + key for key in grid}
        combinations = int(
            np.prod([len(values) for values in search.param_grid.values()])
        )
        assert combinations == EXPECTED_CANDIDATES_PER_FAMILY
        for key, values in grid.items():
            assert list(search.param_grid[MODEL_PREFIX + key]) == list(values)

        pipeline = search.estimator
        assert isinstance(pipeline, Pipeline)
        assert [name for name, _ in pipeline.steps] == [
            "clean",
            "features",
            "preprocessor",
            "model",
        ], "the whole canonical pipeline must be refit inside every fold"

    # A fresh splitter (and pipeline) per call: no shared fitted state.
    first, second = build_search("logistic_regression"), build_search("logistic_regression")
    assert first.cv is not second.cv
    assert first.estimator is not second.estimator


def test_build_estimator_fixes_the_reproducibility_settings():
    logistic = build_estimator("logistic_regression", BASELINE_PARAMS["logistic_regression"])
    assert isinstance(logistic, LogisticRegression)
    assert logistic.max_iter == 1000 and logistic.random_state == 42
    assert logistic.C == 1.0 and logistic.class_weight is None

    forest = build_estimator("random_forest", BASELINE_PARAMS["random_forest"])
    assert isinstance(forest, RandomForestClassifier)
    assert forest.random_state == 42 and forest.n_jobs == -1
    assert forest.n_estimators == 300 and forest.max_depth is None
    assert forest.min_samples_leaf == 1

    boosting = build_estimator("gradient_boosting", BASELINE_PARAMS["gradient_boosting"])
    assert isinstance(boosting, GradientBoostingClassifier)
    assert boosting.random_state == 42
    assert boosting.n_estimators == 100 and boosting.learning_rate == 0.1
    assert boosting.max_depth == 3
    assert boosting.n_iter_no_change is None, "no fold may decide when to stop"

    # ``random_state``/``n_jobs`` are settings, not searched values.
    for family, grid in PARAM_GRIDS.items():
        assert "random_state" not in grid and "n_jobs" not in grid, family

    with pytest.raises(TuningError, match="unknown family"):
        build_estimator("extra_trees", {"n_estimators": 300})
    with pytest.raises(TuningError, match="is not one of the documented grid values"):
        build_estimator("logistic_regression", {"C": 0.5, "class_weight": None})
    with pytest.raises(TuningError, match="must name exactly"):
        build_estimator("logistic_regression", {"C": 1.0})


def test_parameter_labels_round_trip_through_the_grid():
    for family, grid in PARAM_GRIDS.items():
        for combination in itertools.product(*grid.values()):
            params = dict(zip(grid, combination))
            label = tuning_module._params_label(family, params)
            assert "=" in label and MODEL_PREFIX not in label
            assert tuning_module._parse_params_label(family, label) == params
        assert tuning_module._params_label(
            family, BASELINE_PARAMS[family]
        ) == "|".join(
            f"{key}={tuning_module._format_value(BASELINE_PARAMS[family][key])}"
            for key in grid
        )

    assert tuning_module._params_label(
        "logistic_regression", {"C": 1.0, "class_weight": None}
    ) == "C=1.0|class_weight=None"
    with pytest.raises(TuningError, match="parameters string names"):
        tuning_module._parse_params_label("logistic_regression", "C=1.0")
    with pytest.raises(TuningError, match="cannot read"):
        tuning_module._parse_params_label(
            "logistic_regression", "C=1.0|bogus=1"
        )
    with pytest.raises(TuningError, match="not a documented grid value"):
        tuning_module._parse_params_label(
            "logistic_regression", "C=0.5|class_weight=None"
        )


# --------------------------------------------------------------------------- #
# 2. Tidy, deterministic table
# --------------------------------------------------------------------------- #


def test_table_has_the_documented_schema(tuning):
    assert tuple(tuning.columns) == TUNING_COLUMNS
    assert len(tuning) == len(FAMILIES) * EXPECTED_CANDIDATES_PER_FAMILY == 24
    assert set(tuning["family"]) == set(FAMILIES)
    assert tuning["selection_metric"].eq(PRIMARY_METRIC).all()
    assert tuning["n_folds"].eq(CV_FOLDS).all()
    assert tuning["n_train_rows"].eq(TRAIN_ROWS).all()

    for column in ("pr_auc_mean", "pr_auc_std", "roc_auc_mean", "roc_auc_std"):
        assert np.isfinite(tuning[column]).all(), column
        assert tuning[column].between(0.0, 1.0).all(), column
    assert (tuning["pr_auc_std"] >= 0.0).all()
    assert (tuning["roc_auc_std"] >= 0.0).all()
    assert tuning["pr_auc_mean"].gt(0.5).all(), "every candidate must clear the floor"
    assert tuning["roc_auc_mean"].gt(0.5).all()

    # Exactly one selected row per family, and it is the rank-1 row.
    assert tuning["selected"].dtype == bool
    selected = tuning.loc[tuning["selected"]]
    assert selected["family"].value_counts().to_dict() == {
        family: 1 for family in FAMILIES
    }
    assert selected["rank_in_family"].eq(1).all()

    for family in FAMILIES:
        block = tuning.loc[tuning["family"] == family]
        assert len(block) == EXPECTED_CANDIDATES_PER_FAMILY
        assert sorted(block["rank_in_family"].tolist()) == list(
            range(1, EXPECTED_CANDIDATES_PER_FAMILY + 1)
        )
        assert block["params"].is_unique

    # delta_vs_baseline is this candidate's mean minus the committed baseline.
    np.testing.assert_allclose(
        tuning["delta_vs_baseline"],
        tuning["pr_auc_mean"] - tuning["baseline_pr_auc_mean"],
        atol=1e-12,
        rtol=0,
    )


def test_baseline_column_matches_the_committed_comparison_report(tuning):
    read = baseline_pr_auc_means(DEFAULT_COMPARISON_PATH)
    assert set(read) == set(FAMILIES)
    for family, value in read.items():
        block = tuning.loc[tuning["family"] == family]
        assert block["baseline_pr_auc_mean"].nunique() == 1
        assert round(float(block["baseline_pr_auc_mean"].iloc[0]), 6) == round(value, 6)
        assert round(value, 6) == PINNED_BASELINES[family]

    # The baseline candidate is in each grid and reproduces the committed row:
    # the search and the T3.3/T3.4 comparison are measured on the same folds.
    for family in FAMILIES:
        label = tuning_module._params_label(family, BASELINE_PARAMS[family])
        row = _row(tuning, family, label)
        assert not bool(row["selected"]) or row["rank_in_family"] == 1
        assert round(float(row["pr_auc_mean"]), 6) == PINNED_BASELINES[family]
        assert abs(float(row["delta_vs_baseline"])) <= 1e-6

    with pytest.raises(TuningError, match="does not exist"):
        baseline_pr_auc_means(pathlib.Path("/nonexistent/model_comparison.csv"))


def test_notes_state_the_selection_bias_on_selected_rows_only(tuning):
    assert SELECTION_BIAS_NOTE and "," not in SELECTION_BIAS_NOTE
    assert "optimistically biased" in SELECTION_BIAS_NOTE
    assert "nested CV" in SELECTION_BIAS_NOTE
    selected = tuning.loc[tuning["selected"]]
    assert selected["notes"].eq(SELECTION_BIAS_NOTE).all()
    assert tuning.loc[~tuning["selected"], "notes"].eq("").all()

    source = (PROJECT_ROOT / "src" / "tuning.py").read_text(encoding="utf-8")
    assert "optimistically biased" in source
    assert "nested cross-validation" in source


def test_sort_is_deterministic(tuning):
    family_rank = {name: rank for rank, name in enumerate(FAMILIES)}
    expected = tuning.assign(
        _family=tuning["family"].map(family_rank)
    ).sort_values(["_family", "rank_in_family", "params"], kind="stable")
    expected = expected.drop(columns="_family").reset_index(drop=True)
    pd.testing.assert_frame_equal(tuning, expected, check_exact=True)

    # Within one family the rows come out best-first, so the winner is on top.
    for family in FAMILIES:
        block = tuning.loc[tuning["family"] == family]
        assert block["rank_in_family"].tolist() == sorted(
            block["rank_in_family"].tolist()
        )
        assert float(block["pr_auc_mean"].iloc[0]) == block["pr_auc_mean"].max()


def test_two_calls_give_identical_frames(slice_frame):
    first = tuning_table(slice_frame, families=("logistic_regression",))
    second = tuning_table(slice_frame, families=("logistic_regression",))
    pd.testing.assert_frame_equal(first, second, check_exact=True)
    assert len(first) == EXPECTED_CANDIDATES_PER_FAMILY
    assert first["n_train_rows"].eq(len(slice_frame)).all()
    assert set(first["family"]) == {"logistic_regression"}


def test_full_frame_search_is_reproducible(train_frame, tuning):
    """One family re-searched on the real rows reproduces the committed numbers."""
    again = tuning_table(train_frame, families=("logistic_regression",))
    cached = tuning.loc[tuning["family"] == "logistic_regression"].reset_index(drop=True)
    pd.testing.assert_frame_equal(again, cached, check_exact=True)


def test_report_regenerates_byte_identically(tuning, tmp_path):
    first = save_tuning_results(tuning, tmp_path / "first.csv")
    second = save_tuning_results(tuning, tmp_path / "second.csv")
    assert first.read_bytes() == second.read_bytes()

    assert DEFAULT_REPORT_PATH.exists(), "reports/tuning_results.csv must be committed"
    committed = DEFAULT_REPORT_PATH.read_bytes()
    assert first.read_bytes() == committed, (
        "the committed report differs from a regeneration; re-run "
        "`.venv/bin/python -m src.tuning`"
    )

    written = pd.read_csv(first)
    assert tuple(written.columns) == TUNING_COLUMNS
    assert len(written) == len(tuning) == 24
    for column in (
        "pr_auc_mean",
        "pr_auc_std",
        "roc_auc_mean",
        "roc_auc_std",
        "baseline_pr_auc_mean",
        "delta_vs_baseline",
    ):
        assert written[column].round(REPORT_DECIMALS).equals(
            written[column].astype("float64")
        ), column
    # No negative zero: a rounded-to-zero delta must not read as a deficit.
    assert b"-0.000000" not in first.read_bytes()
    assert first.read_bytes().endswith(b"\n") and b"\r\n" not in first.read_bytes()


def test_main_writes_the_committed_bytes(
    tuning, train_frame, validation_frame, tmp_path, monkeypatch
):
    target = tmp_path / "tuning_results.csv"
    real_save = tuning_module.save_tuning_results

    def save_to_tmp(frame, path=target):
        return real_save(frame, path)

    monkeypatch.setattr(tuning_module, "tuning_table", lambda *a, **k: tuning)
    monkeypatch.setattr(tuning_module, "load_clean_train_frame", lambda *a, **k: train_frame)
    monkeypatch.setattr(
        tuning_module, "load_validation_frame", lambda *a, **k: validation_frame
    )
    monkeypatch.setattr(tuning_module, "save_tuning_results", save_to_tmp)

    tuning_module.main()
    assert target.exists()
    assert target.read_bytes() == DEFAULT_REPORT_PATH.read_bytes()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == hashlib.sha256(
        DEFAULT_REPORT_PATH.read_bytes()
    ).hexdigest()


# --------------------------------------------------------------------------- #
# 3. Training rows only
# --------------------------------------------------------------------------- #


def test_no_function_loads_a_split():
    tree = _module_source_tree()
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert functions, "expected the module functions"
    for node in functions:
        called = _called_function_names(node)
        assert not called & FORBIDDEN_SPLIT_LOADERS, (
            f"{node.name} must not load a split, "
            f"calls {sorted(called & FORBIDDEN_SPLIT_LOADERS)}"
        )
    # Nothing at module level (import time) may load or measure data either.
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            continue
        assert not _called_function_names(node) & FORBIDDEN_SPLIT_LOADERS


def test_only_main_reads_a_frame():
    """The sanctioned loaders are reachable from ``main`` and nowhere else."""
    tree = _module_source_tree()
    loaders = {"load_clean_train_frame", "load_validation_frame"}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        calls = _called_function_names(node) & loaders
        if calls:
            assert node.name == "main", (
                f"{node.name} loads rows; only main may, and only through the "
                "sanctioned training/validation loaders"
            )

    source = (PROJECT_ROOT / "src" / "tuning.py").read_text(encoding="utf-8")
    assert "get_splits(" not in source
    assert "split_frames_for_verification(" not in source
    assert "clean_splits(" not in source
    assert "describe_splits(" not in source


def test_tuning_runs_when_every_split_loader_raises(monkeypatch, slice_frame):
    """If a split loader were reachable, this call would fail. It must not."""
    def boom(*args, **kwargs):
        raise AssertionError("tuning_table must never load a split")

    for module in (
        split_module,
        data_module,
        preprocessing_module,
        modeling_module,
        tuning_module,
    ):
        for name in FORBIDDEN_SPLIT_LOADERS:
            if hasattr(module, name):
                monkeypatch.setattr(module, name, boom)

    before = slice_frame.copy(deep=True)
    frame = tuning_table(slice_frame, families=("logistic_regression",))
    assert len(frame) == EXPECTED_CANDIDATES_PER_FAMILY
    assert frame["n_train_rows"].eq(len(slice_frame)).all()
    assert frame["n_folds"].eq(CV_FOLDS).all()
    pd.testing.assert_frame_equal(slice_frame, before)


def test_unknown_families_are_rejected(train_frame):
    with pytest.raises(TuningError, match="unknown families"):
        tuning_table(train_frame, families=("extra_trees",))
    with pytest.raises(TuningError, match="must not be empty"):
        tuning_table(train_frame, families=())
    with pytest.raises(TuningError, match="repeats a family"):
        tuning_table(
            train_frame, families=("logistic_regression", "logistic_regression")
        )


# --------------------------------------------------------------------------- #
# 4. Falsifiability: the honest-vs-leaky distinction is measurable
# --------------------------------------------------------------------------- #


def test_a_leaky_search_produces_different_pr_auc_means(train_frame, tuning):
    """A pooled preprocessor must move the tuned means -- the control is real.

    The leaky variant is built here only (never in ``src/``): the preprocessor is
    fitted **once on all training rows** -- which includes every fold's held-out
    rows -- and only the estimator is tuned per fold. It is the exact shape of
    the mistake ``tuning_table`` avoids by handing the whole pipeline to
    ``GridSearchCV``.
    """
    features, target = training_features_and_target(train_frame)
    labels = target.to_numpy()
    folds = fold_indices(target, cv=CV_FOLDS)
    candidates = (0.1, 1.0)

    honest_search = GridSearchCV(
        build_model_pipeline(
            build_estimator("logistic_regression", BASELINE_PARAMS["logistic_regression"])
        ),
        {"model__C": list(candidates), "model__class_weight": [None]},
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42),
        scoring={"pr_auc": "average_precision"},
        refit="pr_auc",
        n_jobs=1,
        return_train_score=False,
    )
    honest_search.fit(features, target)
    honest = {
        float(searched["model__C"]): float(mean)
        for searched, mean in zip(
            honest_search.cv_results_["params"],
            honest_search.cv_results_["mean_test_pr_auc"],
        )
    }

    # The leaky path: one pooled fit, then the estimator alone per fold.
    pooled = build_model_pipeline().fit(features, target)
    pooled_matrix = transform_pipeline_features(pooled, features)
    honest_fingerprints = []
    for fit_positions, _ in folds:
        local = build_model_pipeline().fit(
            features.iloc[fit_positions], target.iloc[fit_positions]
        )
        honest_fingerprints.append(
            fitted_parameters_fingerprint(local.named_steps["preprocessor"])
        )
    assert len({repr(fingerprint) for fingerprint in honest_fingerprints}) == CV_FOLDS, (
        "the folds must learn different preprocessing parameters, otherwise the "
        "fingerprint comparison would be trivially equal"
    )
    assert (
        fitted_parameters_fingerprint(pooled.named_steps["preprocessor"])
        not in honest_fingerprints
    ), "the pooled fit produced an honest per-fold fingerprint; the control is vacuous"

    leaky: dict[float, float] = {}
    for c_value in candidates:
        scores = []
        for fit_positions, held_out_positions in folds:
            estimator = build_estimator(
                "logistic_regression", {"C": c_value, "class_weight": None}
            ).fit(pooled_matrix[fit_positions], labels[fit_positions])
            scores.append(
                average_precision_score(
                    labels[held_out_positions],
                    estimator.predict_proba(pooled_matrix[held_out_positions])[:, 1],
                )
            )
        leaky[c_value] = float(np.mean(scores))

    deltas = {c_value: abs(honest[c_value] - leaky[c_value]) for c_value in candidates}
    assert max(deltas.values()) > 1e-9, (
        "a preprocessor fitted once on all training rows reproduced the honest "
        f"PR-AUC means exactly (deltas {deltas}); the leakage claim is vacuous"
    )

    # The honest control is the same protocol the module uses: C=1.0 is the
    # baseline candidate and must reproduce the cached table's row.
    assert round(honest[1.0], 6) == round(
        float(_row(tuning, "logistic_regression", "C=1.0|class_weight=None")["pr_auc_mean"]),
        6,
    )


# --------------------------------------------------------------------------- #
# 5. Chosen estimators
# --------------------------------------------------------------------------- #


def test_selected_parameters_are_documented_grid_values(tuning):
    params = selected_parameters(tuning)
    assert list(params) == list(FAMILIES)
    for family, values in params.items():
        assert set(values) == set(PARAM_GRIDS[family])
        for key, value in values.items():
            assert value in PARAM_GRIDS[family][key], (family, key)
        selected_row = tuning.loc[
            (tuning["family"] == family) & tuning["selected"]
        ].iloc[0]
        assert tuning_module._params_label(family, values) == selected_row["params"]


def test_chosen_estimators_are_fitted_pipelines_on_all_training_rows(
    chosen, tuning, train_frame
):
    assert list(chosen) == list(FAMILIES)
    features, target = training_features_and_target(train_frame)
    assert len(features) == TRAIN_ROWS

    reference = build_model_pipeline().fit(features, target)
    reference_fingerprint = fitted_parameters_fingerprint(
        reference.named_steps["preprocessor"]
    )
    # Falsification: the equality above is only informative if a fit on *fewer*
    # rows learns something different.
    subset = build_model_pipeline().fit(features.iloc[:-400], target.iloc[:-400])
    assert (
        fitted_parameters_fingerprint(subset.named_steps["preprocessor"])
        != reference_fingerprint
    ), "a 400-row-smaller fit produced the same parameters; the check is vacuous"

    selected = tuning.loc[tuning["selected"]].set_index("family")
    expected_params = selected_parameters(tuning)

    for family, pipeline in chosen.items():
        assert isinstance(pipeline, Pipeline), family
        assert [name for name, _ in pipeline.steps] == [
            "clean",
            "features",
            "preprocessor",
            "model",
        ]
        assert hasattr(pipeline.named_steps["model"], "classes_"), "not fitted"
        assert pipeline.named_steps["model"].classes_.tolist() == [0, 1]

        # The fitted transformation is exactly the training-only reference fit,
        # i.e. all 4,507 training rows and no other row.
        assert (
            fitted_parameters_fingerprint(pipeline.named_steps["preprocessor"])
            == reference_fingerprint
        ), family

        model = pipeline.named_steps["model"]
        for key, value in expected_params[family].items():
            assert model.get_params()[key] == value, (family, key)
        assert model.get_params()["random_state"] == 42
        assert tuning_module._params_label(
            family,
            {key: model.get_params()[key] for key in PARAM_GRIDS[family]},
        ) == selected.loc[family, "params"]

        # The pipeline scores new rows without refitting.
        before = fitted_parameters_fingerprint(pipeline.named_steps["preprocessor"])
        probabilities = pipeline.predict_proba(features.iloc[:50])[:, 1]
        assert probabilities.shape == (50,)
        assert np.isfinite(probabilities).all()
        assert (
            fitted_parameters_fingerprint(pipeline.named_steps["preprocessor"]) == before
        )


def test_chosen_estimators_are_fresh_objects(train_frame, chosen, tuning):
    again = chosen_estimators(train_frame, table=tuning)
    for family in FAMILIES:
        assert again[family] is not chosen[family], family
        assert (
            fitted_parameters_fingerprint(again[family].named_steps["preprocessor"])
            == fitted_parameters_fingerprint(
                chosen[family].named_steps["preprocessor"]
            )
        ), family


def test_chosen_estimators_reject_a_table_from_other_rows(train_frame, tuning):
    wrong = tuning.copy(deep=True)
    wrong.loc[wrong.index[0], "n_train_rows"] = TRAIN_ROWS - 1
    with pytest.raises(TuningError, match="was computed on"):
        chosen_estimators(train_frame, table=wrong)

    duplicated = pd.concat([tuning, tuning.loc[tuning["selected"]].iloc[[0]]])
    with pytest.raises(TuningError, match="exactly one selected row per family"):
        chosen_estimators(train_frame, table=duplicated)

    missing = tuning.loc[tuning["family"] != "random_forest"]
    with pytest.raises(TuningError, match="expected"):
        chosen_estimators(train_frame, table=missing)


def test_no_test_row_is_touched(train_frame, validation_frame):
    """Only split labels are read here; no test row value is selected."""
    assert len(train_frame) == TRAIN_ROWS
    assert len(validation_frame) == VALIDATION_ROWS
    assert tuple(validation_frame.columns)[:2] == (ID_COLUMN, "gender")
    assert set(train_frame[ID_COLUMN]).isdisjoint(set(validation_frame[ID_COLUMN]))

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


# --------------------------------------------------------------------------- #
# 6. Report-only validation cross-check
# --------------------------------------------------------------------------- #


def test_validation_cross_check_is_report_only(
    train_frame, validation_frame, tuning, chosen
):
    cross = validation_cross_check(
        train_frame, validation_frame, table=tuning
    )
    assert tuple(cross.columns) == CROSS_CHECK_COLUMNS
    assert len(cross) == len(FAMILIES)
    assert cross["family"].tolist() == list(FAMILIES)
    assert cross["evaluation"].eq(VALIDATION_CROSS_CHECK_LABEL).all()
    assert cross["n_train_rows"].eq(TRAIN_ROWS).all()
    assert cross["n_validation_rows"].eq(VALIDATION_ROWS).all()
    assert cross["note"].str.contains("report only").all()
    for column in ("pr_auc", "roc_auc"):
        assert cross[column].between(0.0, 1.0).all()

    # It reproduces the chosen pipelines' own validation probabilities.
    validation_features, validation_target = training_features_and_target(
        validation_frame
    )

    for row in cross.itertuples(index=False):
        probabilities = chosen[row.family].predict_proba(validation_features)[:, 1]
        manual = score_probabilities(validation_target, probabilities)
        assert row.pr_auc == pytest.approx(manual["pr_auc"], abs=1e-12)
        assert row.roc_auc == pytest.approx(manual["roc_auc"], abs=1e-12)

    # The cross-check never reaches the written report: the CSV carries no
    # validation row and no second selection opportunity.
    committed = pd.read_csv(DEFAULT_REPORT_PATH)
    assert VALIDATION_CROSS_CHECK_LABEL not in set(committed["family"])
    assert set(committed["selection_metric"]) == {PRIMARY_METRIC}


def test_validation_cross_check_rejects_overlapping_frames(train_frame, tuning):
    overlap = pd.concat([train_frame.iloc[:10], train_frame.iloc[10:]]).reset_index(
        drop=True
    )
    with pytest.raises(TuningError, match="appear in both"):
        validation_cross_check(train_frame, overlap, table=tuning)


# --------------------------------------------------------------------------- #
# 7. Score regressions pinned as evidence (never in ``src/``)
# --------------------------------------------------------------------------- #


def test_selected_scores_are_pinned(tuning):
    for family, (params, mean) in PINNED_SELECTION.items():
        row = _row(tuning, family, params)
        assert bool(row["selected"]), f"{family} no longer selects {params}"
        assert row["rank_in_family"] == 1
        assert round(float(row["pr_auc_mean"]), 6) == mean, family

        # The gain is reported against the fold spread, not as a win by itself.
        baseline = PINNED_BASELINES[family]
        assert round(float(row["baseline_pr_auc_mean"]), 6) == baseline
        assert round(float(row["delta_vs_baseline"]), 6) == round(mean - baseline, 6)


def test_no_measured_value_is_frozen_in_src():
    float_constants = {
        name: value
        for name, value in vars(tuning_module).items()
        if name.isupper() and isinstance(value, float)
    }
    assert float_constants == {}, (
        f"measured floats must not be frozen in src: {sorted(float_constants)}"
    )
    for name, value in vars(tuning_module).items():
        if not name.isupper():
            continue
        if isinstance(value, (list, tuple)) and value and all(
            isinstance(item, float) for item in value
        ):
            raise AssertionError(f"{name} looks like a frozen list of measured values")

    source = (PROJECT_ROOT / "src" / "tuning.py").read_text(encoding="utf-8")
    for forbidden in ("EXPECTED_CV_MEAN", "MEASURED_CV", "TUNED_PR_AUC", "FOLD_SCORES"):
        assert forbidden not in source, f"{forbidden} must not be frozen in src"
    assert "0.661772" not in source and "0.657037" not in source
    assert "0.671890" not in source and "0.591990" not in source


def test_import_time_assertions_are_structural_only():
    tree = _module_source_tree()
    module_asserts = [node for node in tree.body if isinstance(node, ast.Assert)]
    assert module_asserts, "expected the structural import-time assertions"
    for node in module_asserts:
        assert not any(
            isinstance(child, ast.Constant) and isinstance(child.value, float)
            for child in ast.walk(node.test)
        ), "an import-time assertion compares against a float literal"


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256


def test_cv_splitter_is_the_documented_one():
    splitter = cv_splitter()
    assert isinstance(splitter, StratifiedKFold)
    assert (
        splitter.n_splits,
        splitter.shuffle,
        splitter.random_state,
    ) == (5, True, 42)
    assert cv_splitter() is not splitter
