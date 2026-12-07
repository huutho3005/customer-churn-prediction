"""T2.5 leakage tests: preprocessing is fitted on the training split only.

What is checked
---------------
The canonical pipeline (``clean -> features -> preprocessor``) must be *fitted*
on the training rows from the saved T1.1 split and only *transform* the
validation and test rows. This module proves that with three complementary
pieces of evidence:

1. **Equality.** A pipeline fitted through the training-only entry points has the
   same fitted-parameter fingerprint as one fitted while the validation/test
   frames are loaded and corrupted. Flipping every training label changes
   nothing either, because the preprocessing steps learn from ``X`` only.
2. **Sensitivity (negative control).** The comparison *can* fail: perturbing a
   continuous column, dropping a category level or appending rows to the fitting
   frame all move the fingerprint. Without this, the equality above would be
   unfalsifiable.
3. **Transform-only.** Passing validation/test rows through the fitted pipeline
   leaves the fingerprint untouched, and the matrices have the expected shape.

A note on method
----------------
Appending validation/test rows to the *fitting* frame and expecting an identical
``StandardScaler`` mean is arithmetically impossible: a mean over 7,043 rows
differs from a mean over the 4,507 training rows. Such an assertion would be
false rather than a leakage check, so the equality assertion is made on the
fitting *path* (the canonical entry points, which receive the training frame)
and the appended-rows scenario is asserted in the opposite direction, as the
negative control that shows a genuinely leaky fit would be detected.

The test split is used only as a ``transform`` input for these structural
checks: no metric, feature selection or tuning is computed from it.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import itertools
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

import src.data as data_module
from src.data import (
    CATEGORICAL_FEATURES,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    DataCleaningError,
    describe_leakage_verification,
    fitted_parameters_fingerprint,
    split_frames_for_verification,
    split_features_target,
    verify_fit_on_train_only,
)
from src.preprocessing import (
    BILLING_BLOCK,
    SELECTED_BILLING_COLUMNS,
    billing_column_experiment,
    build_engineered_preprocessor,
    build_model_pipeline,
    check_transformed,
    fit_model_pipeline,
    load_clean_train_frame,
    model_feature_names,
    training_features_and_target,
    transform_pipeline_features,
)
from src.split import (
    ID_COLUMN,
    INDICES_PATH,
    RAW_PATH,
    SPLIT_NAMES,
    TARGET,
    describe_splits,
    load_or_create_split_indices,
    load_raw,
    verify_split_indices,
)

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

#: Width of the canonical model matrix under the recorded T2.4 billing decision.
MODEL_MATRIX_COLUMNS = 47

#: Rows per split recorded in PLAN.md (T1.1), re-measured here, never imported.
PLAN_ROWS = {"train": 4507, "validation": 1127, "test": 1409}
PLAN_SHARES = {"train": 0.6399, "validation": 0.1600, "test": 0.2001}
PLAN_CHURN_RATES = {"train": 0.2654, "validation": 0.2653, "test": 0.2654}

FORBIDDEN_SPLIT_LOADERS = {
    "get_splits",
    "clean_splits",
    "split_frames_for_verification",
    "load_or_create_split_indices",
    "load_raw",
}


# --------------------------------------------------------------------------- #
# Fixtures (module scope: the heavy verification runs once)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def evidence() -> dict[str, object]:
    """The full T2.5 verification, measured once for this module."""
    return verify_fit_on_train_only()


@pytest.fixture(scope="module")
def splits() -> dict[str, pd.DataFrame]:
    """Cleaned train/validation/test frames from the saved indices (verification only)."""
    return split_frames_for_verification()


@pytest.fixture(scope="module")
def train_features_target(splits: dict[str, pd.DataFrame]):
    """``(X_train, y_train)`` from the training split only."""
    features, target, _ = split_features_target(splits["train"])
    return features, target


@pytest.fixture(scope="module")
def train_pipeline(train_features_target):
    """The canonical pipeline fitted on the training rows only."""
    features, target = train_features_target
    pipeline = build_model_pipeline()
    pipeline.fit(features, target)
    return pipeline


@pytest.fixture(scope="module")
def train_fingerprint(train_pipeline) -> dict[str, object]:
    """Fitted-parameter fingerprint of the train-only pipeline."""
    return fitted_parameters_fingerprint(train_pipeline)


def _corrupt_other_splits(
    splits: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Return corrupted copies of the validation and test frames.

    Every label is flipped and the numeric columns are moved far outside the
    observed range, so any fitting path that consumed these rows would shift a
    scaler mean by a large, unmistakable margin. Categorical levels are left
    inside the known domain so the frames stay valid input.
    """
    corrupted: dict[str, pd.DataFrame] = {}
    for name in ("validation", "test"):
        frame = splits[name].copy(deep=True)
        frame[TARGET] = (1 - frame[TARGET]).astype("int8")
        frame["MonthlyCharges"] = frame["MonthlyCharges"] * 7.0
        frame["TotalCharges"] = frame["TotalCharges"] * 7.0
        frame["tenure"] = (frame["tenure"] + 500).astype("int64")
        frame["SeniorCitizen"] = 1 - frame["SeniorCitizen"]
        corrupted[name] = frame
    return corrupted


# --------------------------------------------------------------------------- #
# 1. Fingerprint structure
# --------------------------------------------------------------------------- #


def test_fingerprint_covers_every_fitted_transformer(train_fingerprint):
    assert set(train_fingerprint) == {
        "output_features",
        "continuous",
        "binary",
        "nominal",
    }
    assert train_fingerprint["continuous"]["kind"] == "StandardScaler"
    assert train_fingerprint["binary"]["kind"] == "passthrough"
    assert train_fingerprint["nominal"]["kind"] == "OneHotEncoder"

    # The scaler block is the recorded billing selection, not the whole block.
    assert train_fingerprint["continuous"]["input_columns"] == SELECTED_BILLING_COLUMNS
    assert train_fingerprint["nominal"]["input_columns"] == CATEGORICAL_FEATURES

    output_features = train_fingerprint["output_features"]
    assert isinstance(output_features, tuple)
    assert len(output_features) == MODEL_MATRIX_COLUMNS
    assert len(set(output_features)) == len(output_features)


def test_fingerprint_is_hashable_and_deterministic(train_features_target):
    features, target = train_features_target
    first = fitted_parameters_fingerprint(build_model_pipeline().fit(features, target))
    second = fitted_parameters_fingerprint(build_model_pipeline().fit(features, target))

    assert first == second
    # A comparable summary of tuples/strings is hashable, so it can be stored as
    # a set member or dict key without touching a fitted object.
    hash((first["continuous"]["mean"], first["nominal"]["categories"]))


def test_fingerprint_requires_a_fitted_preprocessor():
    with pytest.raises(DataCleaningError, match="not fitted"):
        fitted_parameters_fingerprint(build_model_pipeline())

    with pytest.raises(DataCleaningError, match="not fitted"):
        fitted_parameters_fingerprint(build_engineered_preprocessor())


# --------------------------------------------------------------------------- #
# 2. Central equality: the fitted parameters ignore the other splits
# --------------------------------------------------------------------------- #


def test_fitting_on_training_rows_ignores_corrupted_other_splits(
    splits, train_fingerprint
):
    """Fit through the canonical entry point with validation/test corrupted.

    The equality is asserted on the fitting *path*: ``fit_model_pipeline`` is
    handed the training frame, so the corrupted frames sitting in memory cannot
    reach the scaler mean, the scaler scale or a category vocabulary. The
    appended-rows direction is the negative control below, because a scaler
    fitted on the concatenation necessarily differs.
    """
    corrupted = _corrupt_other_splits(splits)
    for name, frame in corrupted.items():
        assert not frame.equals(splits[name]), f"corruption of {name} did nothing"
        assert frame[TARGET].dtype == np.dtype("int8")
        assert set(frame[TARGET].unique()) == {0, 1}

    pipeline, matrix, target = fit_model_pipeline(splits["train"])
    assert len(target) == PLAN_ROWS["train"]
    assert matrix.shape == (PLAN_ROWS["train"], MODEL_MATRIX_COLUMNS)
    assert fitted_parameters_fingerprint(pipeline) == train_fingerprint


def test_fingerprint_equality_is_not_vacuous(splits, train_fingerprint):
    """Negative control for the equality above.

    A literal fit on the concatenation of all three (corrupted) splits *must*
    move the fingerprint. This is what a leaky implementation would do, and it
    proves the comparison can actually fail.
    """
    corrupted = _corrupt_other_splits(splits)
    combined = pd.concat(
        [splits["train"], corrupted["validation"], corrupted["test"]],
        ignore_index=True,
    )
    labels = pd.concat(
        [splits["train"][TARGET], corrupted["validation"][TARGET], corrupted["test"][TARGET]],
        ignore_index=True,
    )
    leaky = build_model_pipeline().fit(
        combined[list(FEATURE_COLUMNS)], labels.astype("int8")
    )
    leaky_fingerprint = fitted_parameters_fingerprint(leaky)

    assert leaky_fingerprint != train_fingerprint
    assert leaky_fingerprint["continuous"]["mean"] != train_fingerprint["continuous"]["mean"]
    assert leaky_fingerprint["continuous"]["scale"] != train_fingerprint["continuous"]["scale"]


def test_labels_do_not_influence_the_fitted_parameters(
    train_features_target, train_fingerprint
):
    """Flipping every training label leaves the preprocessing fingerprint intact."""
    features, target = train_features_target
    flipped = (1 - target).astype("int8")
    assert (flipped != target).all()

    pipeline = build_model_pipeline().fit(features, flipped)
    assert fitted_parameters_fingerprint(pipeline) == train_fingerprint


def test_train_only_loader_agrees_with_the_full_split_load(train_fingerprint):
    """A path that never materialises validation/test fits the same parameters."""
    train_frame = load_clean_train_frame()
    assert list(train_frame.columns) == list(EXPECTED_COLUMNS)
    assert len(train_frame) == PLAN_ROWS["train"]

    pipeline, matrix, target = fit_model_pipeline(train_frame)
    assert matrix.shape == (PLAN_ROWS["train"], MODEL_MATRIX_COLUMNS)
    assert len(target) == PLAN_ROWS["train"]
    assert fitted_parameters_fingerprint(pipeline) == train_fingerprint


# --------------------------------------------------------------------------- #
# 3. Fingerprint sensitivity (the check must be able to fail)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "column, transform, shift",
    [
        ("MonthlyCharges", lambda series: series * 2.0, lambda mean: mean * 2.0),
        ("tenure", lambda series: series + 50, lambda mean: mean + 50),
    ],
)
def test_fingerprint_detects_a_perturbed_continuous_column(
    train_features_target, train_fingerprint, column, transform, shift
):
    features, target = train_features_target
    perturbed = features.copy(deep=True)
    perturbed[column] = transform(perturbed[column])

    pipeline = build_model_pipeline().fit(perturbed, target)
    fingerprint = fitted_parameters_fingerprint(pipeline)

    assert fingerprint != train_fingerprint
    position = list(SELECTED_BILLING_COLUMNS).index(column)
    baseline_mean = train_fingerprint["continuous"]["mean"][position]
    assert fingerprint["continuous"]["mean"][position] == pytest.approx(
        shift(baseline_mean)
    )


def test_fingerprint_detects_a_lost_category_level(
    train_features_target, train_fingerprint
):
    """Dropping a level changes the one-hot vocabulary, so it must be visible."""
    features, target = train_features_target
    keep = features["Contract"] != "Two year"
    assert (~keep).sum() > 0, "the training split has no 'Two year' rows"

    fingerprint = fitted_parameters_fingerprint(
        build_model_pipeline().fit(features.loc[keep], target.loc[keep])
    )

    contract = list(CATEGORICAL_FEATURES).index("Contract")
    assert fingerprint["nominal"]["categories"][contract] == ("Month-to-month", "One year")
    assert "Two year" in train_fingerprint["nominal"]["categories"][contract]
    assert fingerprint != train_fingerprint


def test_fingerprint_detects_a_subset_fit(train_features_target, train_fingerprint):
    """Fitting on part of the training rows is a different fit, not the same one."""
    features, target = train_features_target
    subset = slice(0, 500)
    fingerprint = fitted_parameters_fingerprint(
        build_model_pipeline().fit(features.iloc[subset], target.iloc[subset])
    )
    assert fingerprint != train_fingerprint


# --------------------------------------------------------------------------- #
# 4. Transform-only path
# --------------------------------------------------------------------------- #


def test_transforming_validation_and_test_does_not_refit(
    splits, train_pipeline, train_fingerprint
):
    before = fitted_parameters_fingerprint(train_pipeline)
    preprocessor = train_pipeline.named_steps["preprocessor"]

    for name in ("validation", "test"):
        features, _, _ = split_features_target(splits[name])
        matrix = transform_pipeline_features(train_pipeline, features)
        assert matrix.shape == (PLAN_ROWS[name], MODEL_MATRIX_COLUMNS)
        check_transformed(matrix, preprocessor, n_rows=PLAN_ROWS[name])

    after = fitted_parameters_fingerprint(train_pipeline)
    assert after == before == train_fingerprint


def test_model_matrix_width_matches_the_recorded_billing_decision(
    train_pipeline, train_fingerprint
):
    names = model_feature_names(train_pipeline)
    assert len(names) == MODEL_MATRIX_COLUMNS == len(train_fingerprint["output_features"])
    assert names[: len(SELECTED_BILLING_COLUMNS)] == [
        f"continuous__{column}" for column in SELECTED_BILLING_COLUMNS
    ]

    excluded = set(BILLING_BLOCK) - set(SELECTED_BILLING_COLUMNS)
    assert excluded == {"TotalCharges", "implied_avg_price"}
    for column in excluded:
        assert not any(name.endswith(f"__{column}") for name in names), (
            f"{column} must be dropped by the recorded decision"
        )
        assert column not in train_fingerprint["continuous"]["input_columns"]


# --------------------------------------------------------------------------- #
# 5. Split re-confirmation (measured, compared with the PLAN table here only)
# --------------------------------------------------------------------------- #


def test_saved_split_still_passes_its_own_verification():
    raw = load_raw()
    indices = load_or_create_split_indices(raw)
    verify_split_indices(raw, indices)  # raises AssertionError on any violation


def test_split_rows_shares_and_churn_rates_match_the_plan(evidence):
    raw = load_raw()
    indices = load_or_create_split_indices(raw)
    summary = describe_splits(raw, indices).set_index("split")

    for name in SPLIT_NAMES:
        assert int(summary.loc[name, "n_rows"]) == PLAN_ROWS[name]
        assert float(summary.loc[name, "share_of_data"]) == pytest.approx(
            PLAN_SHARES[name], abs=1e-4
        )
        assert float(summary.loc[name, "churn_rate"]) == pytest.approx(
            PLAN_CHURN_RATES[name], abs=1e-4
        )

        # The same numbers must come back from the verification entry point.
        assert evidence["rows_per_split"][name] == PLAN_ROWS[name]
        assert evidence["shares_per_split"][name] == pytest.approx(
            PLAN_SHARES[name], abs=1e-4
        )
        assert evidence["churn_rates_per_split"][name] == pytest.approx(
            PLAN_CHURN_RATES[name], abs=1e-4
        )

    assert int(summary["n_rows"].sum()) == 7043 == evidence["rows_total"]
    assert int(summary["churn_yes"].sum()) == 1869


def test_verification_evidence_is_all_green(evidence):
    assert evidence["split_integrity_ok"] is True
    assert evidence["train_only_fits_equal"] is True
    assert evidence["label_flip_fits_equal"] is True
    assert evidence["isolated_train_fit_equal"] is True
    assert evidence["transform_preserves_fingerprint"] is True
    assert evidence["all_splits_fit_differs"] is True
    assert evidence["plain_all_splits_fit_differs"] is True

    assert evidence["train_rows_fitted"] == PLAN_ROWS["train"]
    assert evidence["appended_rows"] == PLAN_ROWS["validation"] + PLAN_ROWS["test"]
    assert evidence["validation_matrix_rows"] == PLAN_ROWS["validation"]
    assert evidence["test_matrix_rows"] == PLAN_ROWS["test"]
    assert evidence["model_matrix_columns"] == MODEL_MATRIX_COLUMNS

    assert evidence["selected_billing_columns"] == SELECTED_BILLING_COLUMNS
    assert evidence["billing_columns_excluded"] is True
    assert set(evidence["excluded_billing_columns"]) == {
        "TotalCharges",
        "implied_avg_price",
    }

    # The negative control must show a real, non-trivial parameter shift.
    assert evidence["all_splits_max_abs_mean_shift"] > 1e-6
    assert evidence["all_splits_max_abs_scale_shift"] > 1e-6
    # Even the uncorrupted concatenation moves the scaler statistics.
    assert evidence["plain_all_splits_max_abs_mean_shift"] > 1e-6
    assert evidence["plain_all_splits_max_abs_scale_shift"] > 1e-6

    # A different fingerprint for every fitting frame that is genuinely different.
    digests = {
        evidence["train_fit_fingerprint_sha256"],
        evidence["refitted_fit_fingerprint_sha256"],
        evidence["isolated_train_fit_fingerprint_sha256"],
        evidence["label_flipped_fit_fingerprint_sha256"],
    }
    assert len(digests) == 1, "the train-only fits must share one fingerprint"
    assert evidence["all_splits_fit_fingerprint_sha256"] not in digests
    assert evidence["plain_all_splits_fit_fingerprint_sha256"] not in digests


def test_verification_table_is_derived_from_the_evidence(evidence):
    table = describe_leakage_verification(evidence)
    assert list(table.columns) == ["check", "result", "detail"]
    assert len(table) >= 8
    assert set(table["result"]) == {"PASS"}
    assert table["check"].is_unique
    assert table["detail"].str.len().gt(0).all()

    # No refit when evidence is supplied, and a table from scratch must agree.
    again = describe_leakage_verification(evidence)
    pd.testing.assert_frame_equal(table, again)


# --------------------------------------------------------------------------- #
# 6. Split structure
# --------------------------------------------------------------------------- #


def test_verification_frames_cover_the_dataset_and_are_disjoint(splits):
    assert set(splits) == set(SPLIT_NAMES)
    assert {name: len(frame) for name, frame in splits.items()} == PLAN_ROWS
    assert sum(len(frame) for frame in splits.values()) == 7043

    ids = {name: set(splits[name][ID_COLUMN]) for name in SPLIT_NAMES}
    for name, values in ids.items():
        assert len(values) == PLAN_ROWS[name], f"{name} has duplicate customerIDs"
    for first, second in itertools.combinations(SPLIT_NAMES, 2):
        assert not ids[first] & ids[second], f"{first}/{second} share a customerID"
    assert len(set().union(*ids.values())) == 7043

    for name, frame in splits.items():
        validate = frame[TARGET]
        assert set(validate.unique()) == {0, 1}
        assert frame["TotalCharges"].notna().all()


# --------------------------------------------------------------------------- #
# 7. No import-time data access, no frozen measurement
# --------------------------------------------------------------------------- #


def test_importing_src_data_reads_no_data(tmp_path):
    """Import the module where the raw CSV and split indices do not exist."""
    shutil.copytree(
        PROJECT_ROOT / "src",
        tmp_path / "src",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    assert not (tmp_path / "data").exists()

    completed = subprocess.run(
        [sys.executable, "-c", "import src.data"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
    )
    assert completed.returncode == 0, completed.stderr
    # Nothing at import time created the derived-data directory either.
    assert not (tmp_path / "data").exists()


def test_module_holds_no_frozen_measurement():
    """A statistic is evidence, not an invariant: it lives in tests and reports."""
    assert not hasattr(data_module, "RAW_PATH")
    float_constants = {
        name: value
        for name, value in vars(data_module).items()
        if name.isupper() and isinstance(value, float)
    }
    assert float_constants == {}, f"measured floats frozen in src: {float_constants}"

    source = (PROJECT_ROOT / "src" / "data.py").read_text(encoding="utf-8")
    for forbidden in ("PLAN_ROWS", "EXPECTED_SPLIT_ROWS", "CHURN_RATE_", "SHARE_OF_DATA_"):
        assert forbidden not in source, f"{forbidden} must not be frozen in src"


# --------------------------------------------------------------------------- #
# 8. Fitting functions stay train-only (source inspection)
# --------------------------------------------------------------------------- #


def _called_function_names(function) -> set[str]:
    """Names of every function/method called inside ``function`` (AST, not text).

    A docstring may legitimately *mention* ``get_splits`` to explain that it is
    not used, so only actual call expressions are inspected.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Attribute):
                names.add(target.attr)
    return names


@pytest.mark.parametrize(
    "function",
    [fit_model_pipeline, training_features_and_target, billing_column_experiment],
)
def test_fitting_functions_never_load_a_split(function):
    called = _called_function_names(function)
    assert not called & FORBIDDEN_SPLIT_LOADERS, (
        f"{function.__name__} must not load a split, "
        f"calls {sorted(called & FORBIDDEN_SPLIT_LOADERS)}"
    )


def test_train_only_loader_slices_the_train_rows():
    """``load_clean_train_frame`` returns training rows only, in the saved order."""
    raw = load_raw()
    indices = load_or_create_split_indices(raw)
    positions = indices.loc[indices["split"] == "train", "row_index"].to_numpy()
    expected = raw.iloc[positions][ID_COLUMN].reset_index(drop=True)

    frame = load_clean_train_frame()
    pd.testing.assert_series_equal(
        frame[ID_COLUMN].reset_index(drop=True), expected, check_names=False
    )


# --------------------------------------------------------------------------- #
# 9. Data integrity
# --------------------------------------------------------------------------- #


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256
