"""Tests for the T2.4 canonical model pipeline and the billing-column decision."""

from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import pathlib
import pickle
import textwrap

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import src.preprocessing as preprocessing_module
from src.data import CATEGORICAL_FEATURES, FEATURE_COLUMNS, KNOWN_CATEGORIES, DataCleaningError
from src.features import ALL_FEATURE_COLUMNS, EngineeredFeatureTransformer
from src.preprocessing import (
    BILLING_CANDIDATES,
    BILLING_BLOCK,
    BILLING_SELECTION_TOLERANCE,
    ENGINEERED_BINARY_FEATURES,
    ENGINEERED_NOMINAL_FEATURES,
    SELECTED_BILLING_COLUMNS,
    CleaningTransformer,
    billing_column_experiment,
    build_engineered_preprocessor,
    build_model_pipeline,
    check_transformed,
    fit_model_pipeline,
    load_clean_train_frame,
    model_feature_names,
    select_billing_columns,
    select_from_experiment,
    training_features_and_target,
    transform_pipeline_features,
    transform_pipeline_inference,
)
from src.split import ID_COLUMN, INDICES_PATH, RAW_PATH, TARGET


RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"

#: 41 one-hot columns for the 15 text columns (same levels as the T2.2 baseline).
NOMINAL_OUTPUT_COLUMNS = 41

PIPELINE_STEPS = ["clean", "features", "preprocessor"]


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def train_frame() -> pd.DataFrame:
    """Cleaned training rows only; validation/test are never loaded."""
    return load_clean_train_frame()


@pytest.fixture(scope="module")
def train_features(train_frame: pd.DataFrame) -> pd.DataFrame:
    features, _ = training_features_and_target(train_frame)
    return features


@pytest.fixture(scope="module")
def fitted(train_frame: pd.DataFrame):
    """``(pipeline, X, y)`` for the canonical pipeline without a model step."""
    return fit_model_pipeline(train_frame)


@pytest.fixture(scope="module")
def experiment(train_frame: pd.DataFrame) -> pd.DataFrame:
    """Training-only 5-fold CV table for the billing candidates (measured once)."""
    return billing_column_experiment(train_frame)


@pytest.fixture(scope="module")
def small_train(train_frame: pd.DataFrame) -> pd.DataFrame:
    """Deterministic, stratified subsample of the training rows.

    Only for checks where the row count is irrelevant (determinism of the
    selection rule); the recorded table uses the full training frame.
    """
    sample = (
        train_frame.groupby(TARGET, group_keys=False)
        .sample(frac=0.15, random_state=42)
        .sort_index()
        .reset_index(drop=True)
    )
    assert set(sample[TARGET].unique()) == {0, 1}
    return sample


@pytest.fixture(scope="module")
def tiny_train(train_frame: pd.DataFrame) -> pd.DataFrame:
    """100 training rows per class: enough for a 2-fold, mutation-only check."""
    sample = (
        train_frame.groupby(TARGET, group_keys=False)
        .sample(n=100, random_state=42)
        .sort_index()
        .reset_index(drop=True)
    )
    assert sample[TARGET].value_counts().to_dict() == {0: 100, 1: 100}
    return sample


def as_raw_like(train_frame: pd.DataFrame) -> pd.DataFrame:
    """Return the same rows shaped like the raw CSV: text ``TotalCharges`` + id/target.

    ``TotalCharges`` is blank text for ``tenure == 0`` (the raw R2 case), so the
    frame exercises the cleaning step rather than a pre-cleaned matrix.
    """
    frame = train_frame.copy(deep=True)
    blank = frame["tenure"] == 0
    text = frame["TotalCharges"].map(str).where(~blank, "")
    frame["TotalCharges"] = text.astype("string")
    return frame


# --------------------------------------------------------------------------- #
# 1. Structure
# --------------------------------------------------------------------------- #


def test_pipeline_step_names_and_order():
    pipeline = build_model_pipeline()
    assert isinstance(pipeline, Pipeline)
    assert [name for name, _ in pipeline.steps] == PIPELINE_STEPS
    assert [name for name, _, _ in pipeline.named_steps["preprocessor"].transformers] == [
        "continuous",
        "binary",
        "nominal",
    ]
    assert pipeline.named_steps["preprocessor"].remainder == "drop"
    assert pipeline.named_steps["preprocessor"].sparse_threshold == 0.0
    assert pipeline.named_steps["preprocessor"].verbose_feature_names_out is True


def test_model_step_is_appended_last_when_an_estimator_is_given():
    estimator = LogisticRegression(max_iter=1000, random_state=42)
    pipeline = build_model_pipeline(estimator)
    assert [name for name, _ in pipeline.steps] == PIPELINE_STEPS + ["model"]
    assert pipeline.named_steps["model"] is estimator

    without_model = build_model_pipeline()
    assert "model" not in without_model.named_steps


def test_pipeline_is_unfitted_on_construction():
    pipeline = build_model_pipeline()
    assert not hasattr(pipeline.named_steps["preprocessor"], "transformers_")
    assert not hasattr(pipeline.named_steps["clean"], "feature_names_in_")
    assert not hasattr(pipeline.named_steps["features"], "feature_names_in_")
    assert vars(pipeline.named_steps["clean"]) == {}
    assert vars(pipeline.named_steps["features"]) == {}
    assert not hasattr(pipeline, "n_features_in_")

    first, second = build_model_pipeline(), build_model_pipeline()
    assert first is not second
    assert first.named_steps["preprocessor"] is not second.named_steps["preprocessor"]


def test_pipeline_is_cloneable_and_picklable(fitted, train_features):
    pipeline, matrix, target = fitted

    cloned = clone(pipeline)
    assert not hasattr(cloned.named_steps["preprocessor"], "transformers_")
    refitted = cloned.fit(train_features, target)
    np.testing.assert_array_equal(
        transform_pipeline_features(refitted, train_features), matrix
    )

    restored = pickle.loads(pickle.dumps(pipeline))
    np.testing.assert_array_equal(
        transform_pipeline_features(restored, train_features), matrix
    )
    assert [name for name, _ in restored.steps] == PIPELINE_STEPS


def test_two_builds_give_identical_feature_names(fitted, train_features):
    pipeline, _, target = fitted
    names = model_feature_names(pipeline)
    assert names == model_feature_names(pickle.loads(pickle.dumps(pipeline)))
    assert names == model_feature_names(
        build_model_pipeline().fit(train_features, target)
    )


def test_feature_names_are_unique_and_leak_free(fitted):
    pipeline, matrix, _ = fitted
    names = model_feature_names(pipeline)
    assert len(set(names)) == len(names), "duplicate output feature names"
    assert len(names) == matrix.shape[1]
    joined = " ".join(names)
    assert ID_COLUMN not in joined
    assert TARGET not in joined
    assert names[: len(SELECTED_BILLING_COLUMNS)] == [
        f"continuous__{column}" for column in SELECTED_BILLING_COLUMNS
    ]


def test_default_billing_columns_come_from_the_recorded_decision():
    preprocessor = build_model_pipeline().named_steps["preprocessor"]
    assert list(preprocessor.transformers[0][2]) == list(SELECTED_BILLING_COLUMNS)
    for dropped in set(BILLING_BLOCK) - set(SELECTED_BILLING_COLUMNS):
        grouped = {
            column
            for _, _, columns in preprocessor.transformers
            for column in columns
        }
        assert dropped not in grouped, f"{dropped} must be dropped by remainder='drop'"


def test_engineered_groups_partition_the_selected_columns():
    grouped = (
        SELECTED_BILLING_COLUMNS + ENGINEERED_BINARY_FEATURES + ENGINEERED_NOMINAL_FEATURES
    )
    assert len(set(grouped)) == len(grouped), "a column appears in two groups"
    assert ENGINEERED_NOMINAL_FEATURES == CATEGORICAL_FEATURES
    assert set(SELECTED_BILLING_COLUMNS) <= set(BILLING_BLOCK)
    assert "tenure" in SELECTED_BILLING_COLUMNS

    # The groups plus the deliberately dropped billing columns cover the 23
    # engineered columns exactly: nothing is lost and nothing appears twice.
    dropped = set(BILLING_BLOCK) - set(SELECTED_BILLING_COLUMNS)
    assert set(grouped) | dropped == set(ALL_FEATURE_COLUMNS)
    assert set(grouped) & dropped == set()
    assert ID_COLUMN not in grouped
    assert TARGET not in grouped


# --------------------------------------------------------------------------- #
# 2. Fit and transform
# --------------------------------------------------------------------------- #


def test_fit_uses_the_training_rows_only(fitted, train_frame):
    pipeline, matrix, target = fitted
    assert matrix.shape[0] == len(train_frame)
    assert target.shape[0] == len(train_frame)
    assert target.dtype == "int8"
    check_transformed(
        matrix, pipeline.named_steps["preprocessor"], n_rows=len(train_frame)
    )


def test_matrix_is_dense_float64_and_finite(fitted):
    _, matrix, _ = fitted
    assert isinstance(matrix, np.ndarray)
    assert matrix.dtype == np.float64
    assert matrix.ndim == 2
    assert np.isfinite(matrix).all()


def test_continuous_block_is_standardised(fitted):
    pipeline, matrix, _ = fitted
    scaler = pipeline.named_steps["preprocessor"].named_transformers_["continuous"]
    assert isinstance(scaler, StandardScaler)
    assert list(scaler.feature_names_in_) == list(SELECTED_BILLING_COLUMNS)

    block = matrix[:, : len(SELECTED_BILLING_COLUMNS)]
    np.testing.assert_allclose(block.mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(block.std(axis=0), 1.0, atol=1e-9)


def test_passthrough_block_is_unscaled_and_bit_identical(fitted, train_features):
    pipeline, matrix, _ = fitted
    engineered = EngineeredFeatureTransformer().transform(train_features)
    start = len(SELECTED_BILLING_COLUMNS)
    block = matrix[:, start : start + len(ENGINEERED_BINARY_FEATURES)]

    names = model_feature_names(pipeline)
    assert names[start : start + len(ENGINEERED_BINARY_FEATURES)] == [
        f"binary__{column}" for column in ENGINEERED_BINARY_FEATURES
    ]
    for position, column in enumerate(ENGINEERED_BINARY_FEATURES):
        np.testing.assert_array_equal(
            block[:, position], engineered[column].to_numpy(dtype=np.float64)
        )

    # Unscaled means the values are still the original units, not z-scores.
    flags = block[:, [1, 2]]
    assert set(np.unique(flags)) <= {0.0, 1.0}
    assert set(np.unique(block[:, 3])) <= {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0}


def test_one_hot_levels_are_sorted_and_sentinels_present(fitted):
    pipeline, _, _ = fitted
    names = model_feature_names(pipeline)
    for column in ENGINEERED_NOMINAL_FEATURES:
        prefix = f"nominal__{column}_"
        levels = [name[len(prefix) :] for name in names if name.startswith(prefix)]
        assert levels, f"{column} produced no one-hot columns"
        assert levels == sorted(levels), f"{column} one-hot levels are not sorted"

    assert "nominal__MultipleLines_No phone service" in names
    assert "nominal__OnlineSecurity_No internet service" in names
    assert "nominal__InternetService_No" in names
    assert "nominal__OnlineSecurity_No" in names

    encoder = pipeline.named_steps["preprocessor"].named_transformers_["nominal"]
    assert encoder.handle_unknown == "ignore"
    assert sum(len(levels) for levels in encoder.categories_) == NOMINAL_OUTPUT_COLUMNS


def test_output_width_matches_the_selected_columns(fitted):
    _, matrix, _ = fitted
    expected = (
        len(SELECTED_BILLING_COLUMNS)
        + len(ENGINEERED_BINARY_FEATURES)
        + NOMINAL_OUTPUT_COLUMNS
    )
    assert matrix.shape[1] == expected


# --------------------------------------------------------------------------- #
# 3. Reproducibility, raw vs cleaned path, idempotence, no mutation
# --------------------------------------------------------------------------- #


def test_two_fits_are_byte_identical(train_frame):
    _, first, _ = fit_model_pipeline(train_frame)
    _, second, _ = fit_model_pipeline(train_frame)
    assert first.tobytes() == second.tobytes()
    assert first.shape == second.shape


def test_raw_frame_path_matches_cleaned_feature_path(fitted, train_frame, train_features):
    pipeline, _, _ = fitted
    raw_like = as_raw_like(train_frame)
    assert ID_COLUMN in raw_like.columns and TARGET in raw_like.columns
    assert not pd.api.types.is_float_dtype(raw_like["TotalCharges"])

    from_raw = transform_pipeline_inference(pipeline, raw_like)
    from_cleaned = transform_pipeline_inference(pipeline, train_features)
    np.testing.assert_array_equal(from_raw, from_cleaned)

    # The cleaning step repaired the blank tenure == 0 TotalCharges the same way
    # on both paths.
    assert int((train_frame["tenure"] == 0).sum()) == 7
    assert (train_frame.loc[train_frame["tenure"] == 0, "TotalCharges"] == 0.0).all()


def test_cleaning_step_is_idempotent_and_stateless(train_features):
    cleaner = CleaningTransformer()
    once = cleaner.transform(train_features)
    twice = cleaner.transform(once)

    pd.testing.assert_frame_equal(once, train_features)
    pd.testing.assert_frame_equal(twice, once)
    assert tuple(once.columns) == FEATURE_COLUMNS
    assert vars(cleaner) == {}
    assert cleaner.get_feature_names_out() == list(FEATURE_COLUMNS)


def test_input_frames_are_not_mutated(fitted, train_frame, train_features):
    pipeline, _, _ = fitted
    raw_like = as_raw_like(train_frame)
    raw_before = raw_like.copy(deep=True)
    cleaned_before = train_features.copy(deep=True)

    transform_pipeline_inference(pipeline, raw_like)
    transform_pipeline_inference(pipeline, train_features)
    transform_pipeline_features(pipeline, raw_like)

    pd.testing.assert_frame_equal(raw_like, raw_before)
    pd.testing.assert_frame_equal(train_features, cleaned_before)


def test_fit_does_not_mutate_the_training_frame(train_frame):
    before = train_frame.copy(deep=True)
    fit_model_pipeline(train_frame)
    pd.testing.assert_frame_equal(train_frame, before)
    assert tuple(train_frame.columns)[:2] == (ID_COLUMN, "gender")
    assert train_frame[TARGET].dtype == np.dtype("int8")


def test_model_step_receives_the_pipeline_matrix(train_frame):
    """End-to-end: ``predict`` and the pre-model matrix use the same rows."""
    pipeline, matrix, target = fit_model_pipeline(
        train_frame, LogisticRegression(max_iter=1000, random_state=42)
    )
    assert [name for name, _ in pipeline.steps] == PIPELINE_STEPS + ["model"]

    raw_like = as_raw_like(train_frame).iloc[:20]
    expected = transform_pipeline_inference(pipeline, raw_like)
    assert expected.shape[1] == matrix.shape[1]

    predictions = pipeline.predict(raw_like)
    probabilities = pipeline.predict_proba(raw_like)[:, 1]
    assert predictions.shape == probabilities.shape == (20,)
    assert set(np.unique(predictions)) <= {0, 1}
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()

    # Manual forward pass through the serialised steps must agree exactly.
    engineered = EngineeredFeatureTransformer().transform(
        CleaningTransformer().transform(raw_like)
    )
    manual = pipeline.named_steps["preprocessor"].transform(engineered)
    np.testing.assert_array_equal(np.asarray(manual, dtype=np.float64), expected)


# --------------------------------------------------------------------------- #
# 4. No refit on transform
# --------------------------------------------------------------------------- #


def test_padded_known_category_is_encoded_exactly_like_the_unpadded_value(
    fitted, train_frame
):
    """Rule R8 regression: padding must not silently zero a known category.

    Before the fix, ``clean_inference_frame`` stored the padding while the
    domain check stripped it, so the value passed validation and then reached
    ``OneHotEncoder(handle_unknown="ignore")`` as an *unknown* level: the row was
    one-hot-encoded as an all-zero ``PaymentMethod`` block, losing that signal
    with no error. The padded rows must now produce exactly the unpadded matrix.
    """
    pipeline, _, _ = fitted
    scoring = as_raw_like(train_frame).iloc[:5].copy()
    assert set(scoring["PaymentMethod"]) <= KNOWN_CATEGORIES["PaymentMethod"]

    padded = scoring.copy(deep=True)
    padded["PaymentMethod"] = " " + padded["PaymentMethod"].astype("string") + " "

    from_padded = transform_pipeline_inference(pipeline, padded)
    from_unpadded = transform_pipeline_inference(pipeline, scoring)
    np.testing.assert_array_equal(from_padded, from_unpadded)

    names = model_feature_names(pipeline)
    columns = [
        position
        for position, name in enumerate(names)
        if name.startswith("nominal__PaymentMethod_")
    ]
    assert columns, "the fitted matrix has no PaymentMethod one-hot columns"
    block = from_padded[:, columns]
    assert not (block.sum(axis=1) == 0.0).any(), (
        "a padded known PaymentMethod was encoded as an all-zero block, so the "
        "value was treated as an unknown level"
    )


def test_transform_does_not_change_fitted_parameters(fitted, train_frame):
    pipeline, _, _ = fitted
    preprocessor = pipeline.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["nominal"]
    scaler = preprocessor.named_transformers_["continuous"]

    before_categories = copy.deepcopy(encoder.categories_)
    before_mean = scaler.mean_.copy()
    before_scale = scaler.scale_.copy()

    # A frame with deliberately different billing statistics.
    shifted = as_raw_like(train_frame).iloc[:50].copy()
    shifted["MonthlyCharges"] = shifted["MonthlyCharges"].astype("float64") * 10.0
    _ = transform_pipeline_inference(pipeline, shifted)

    for before, after in zip(before_categories, encoder.categories_):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(scaler.mean_, before_mean)
    np.testing.assert_array_equal(scaler.scale_, before_scale)


def test_unseen_category_is_ignored_by_the_fitted_preprocessor(train_features):
    """An unseen level produces an all-zero block of unchanged width, no refit."""
    engineered = EngineeredFeatureTransformer().transform(train_features)
    preprocessor = build_engineered_preprocessor().fit(engineered)
    encoder = preprocessor.named_transformers_["nominal"]
    before_categories = copy.deepcopy(encoder.categories_)
    names = [str(name) for name in preprocessor.get_feature_names_out()]

    scoring = engineered.iloc[:5].copy()
    scoring["PaymentMethod"] = "Crypto wallet"
    scoring["Contract"] = "Five year"
    matrix = np.asarray(preprocessor.transform(scoring), dtype=np.float64)

    assert matrix.shape == (5, len(names))
    for prefix in ("nominal__PaymentMethod_", "nominal__Contract_"):
        columns = [i for i, name in enumerate(names) if name.startswith(prefix)]
        assert columns, f"no output columns for {prefix}"
        assert matrix[:, columns].sum() == 0.0

    for before, after in zip(before_categories, encoder.categories_):
        np.testing.assert_array_equal(before, after)
    assert "Crypto wallet" not in set(
        encoder.categories_[ENGINEERED_NOMINAL_FEATURES.index("PaymentMethod")]
    )


def test_full_pipeline_does_not_refit_when_a_transform_fails(train_frame):
    """The T2.3 known-domain guard raises *before* the encoder; state is untouched.

    ``src.features.add_engineered_features`` validates the categorical domain
    (rule R6) and therefore rejects an unseen level with ``DataCleaningError``
    instead of letting ``OneHotEncoder`` absorb it. That guard is committed T2.3
    behaviour and is not bypassed here. What matters for this task is that the
    failed call leaves every fitted parameter exactly as it was.
    """
    pipeline, _, _ = fit_model_pipeline(train_frame)
    preprocessor = pipeline.named_steps["preprocessor"]
    encoder = preprocessor.named_transformers_["nominal"]
    scaler = preprocessor.named_transformers_["continuous"]
    before_categories = copy.deepcopy(encoder.categories_)
    before_mean = scaler.mean_.copy()
    before_scale = scaler.scale_.copy()

    scoring = as_raw_like(train_frame).iloc[:5].copy()
    scoring["PaymentMethod"] = "Crypto wallet"
    with pytest.raises(DataCleaningError, match="unknown categories"):
        transform_pipeline_inference(pipeline, scoring)

    for before, after in zip(before_categories, encoder.categories_):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(scaler.mean_, before_mean)
    np.testing.assert_array_equal(scaler.scale_, before_scale)


def test_fitting_on_a_raw_frame_matches_fitting_on_cleaned_features(
    train_frame, train_features
):
    """The pipeline may be given raw rows directly; cleaning happens inside a fold."""
    raw_like = as_raw_like(train_frame)
    target = train_frame[TARGET]

    from_raw = build_model_pipeline().fit(raw_like, target)
    from_cleaned = build_model_pipeline().fit(train_features, target)

    np.testing.assert_array_equal(
        transform_pipeline_features(from_raw, raw_like),
        transform_pipeline_features(from_cleaned, train_features),
    )
    assert model_feature_names(from_raw) == model_feature_names(from_cleaned)


def test_transform_requires_a_fitted_pipeline(train_features):
    with pytest.raises(DataCleaningError, match="not fitted"):
        transform_pipeline_features(build_model_pipeline(), train_features)


# --------------------------------------------------------------------------- #
# 5. Cross-validation compatibility
# --------------------------------------------------------------------------- #


def test_pipeline_is_cross_validation_compatible(train_frame):
    features, target = training_features_and_target(train_frame)
    pipeline = build_model_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    scores = cross_val_score(
        pipeline, features, target, cv=splitter, scoring="roc_auc", error_score="raise"
    )
    assert len(scores) == 3
    assert np.isfinite(scores).all()
    assert not hasattr(pipeline.named_steps["preprocessor"], "transformers_")


# --------------------------------------------------------------------------- #
# 6. Billing-column decision
# --------------------------------------------------------------------------- #


def test_experiment_has_one_row_per_candidate(experiment):
    assert list(experiment["candidate"]) == list(BILLING_CANDIDATES)
    assert list(experiment.columns) == [
        "candidate",
        "columns",
        "n_input_columns",
        "n_features",
        "mean_score",
        "std_score",
    ]
    assert experiment["columns"].tolist() == [
        ", ".join(columns) for columns in BILLING_CANDIDATES.values()
    ]
    assert experiment["n_input_columns"].tolist() == [
        len(columns) for columns in BILLING_CANDIDATES.values()
    ]
    assert np.isfinite(experiment["mean_score"]).all()
    assert np.isfinite(experiment["std_score"]).all()
    assert (experiment["std_score"] >= 0).all()
    assert experiment["mean_score"].between(0.0, 1.0).all()


def test_experiment_n_features_matches_the_fitted_matrix_width(experiment, train_features):
    engineered = EngineeredFeatureTransformer().transform(train_features)
    for row in experiment.itertuples(index=False):
        preprocessor = build_engineered_preprocessor(
            BILLING_CANDIDATES[row.candidate]
        ).fit(engineered)
        assert len(preprocessor.get_feature_names_out()) == row.n_features


def test_selection_prefers_fewer_columns_within_tolerance():
    table = _experiment_table(
        [("rich", 4, 0.8500), ("lean", 2, 0.8495)]
    )
    assert 0.8500 - 0.8495 < BILLING_SELECTION_TOLERANCE
    assert select_from_experiment(table) == "lean"


def test_selection_prefers_the_richer_configuration_beyond_tolerance():
    table = _experiment_table(
        [("rich", 4, 0.8520), ("lean", 2, 0.8500)]
    )
    assert 0.8520 - 0.8500 > BILLING_SELECTION_TOLERANCE
    assert select_from_experiment(table) == "rich"


def test_selection_ties_break_by_candidate_name():
    table = _experiment_table([("beta", 2, 0.84), ("alpha", 2, 0.84)])
    assert select_from_experiment(table) == "alpha"


def test_selection_is_independent_of_row_order():
    table = _experiment_table([("beta", 2, 0.84), ("alpha", 2, 0.84), ("rich", 4, 0.8405)])
    reversed_table = table.iloc[::-1].reset_index(drop=True)
    assert select_from_experiment(table) == select_from_experiment(reversed_table) == "alpha"


def test_selection_rejects_a_malformed_table():
    with pytest.raises(DataCleaningError, match="missing columns"):
        select_from_experiment(pd.DataFrame({"candidate": ["lean"]}))
    with pytest.raises(DataCleaningError, match="empty"):
        select_from_experiment(
            pd.DataFrame(
                columns=["candidate", "columns", "n_input_columns", "n_features",
                         "mean_score", "std_score"]
            )
        )


def _experiment_table(rows) -> pd.DataFrame:
    """Minimal table in the shape :func:`select_from_experiment` consumes."""
    return pd.DataFrame(
        [
            {
                "candidate": name,
                "columns": "tenure",
                "n_input_columns": n_columns,
                "n_features": n_columns + 4,
                "mean_score": mean,
                "std_score": 0.01,
            }
            for name, n_columns, mean in rows
        ]
    )


def test_selected_billing_columns_matches_the_recorded_decision(experiment):
    chosen = select_from_experiment(experiment)
    assert chosen in BILLING_CANDIDATES
    assert BILLING_CANDIDATES[chosen] == SELECTED_BILLING_COLUMNS


def test_select_billing_columns_is_deterministic(tiny_train):
    """Two independent runs of the selection rule must agree exactly.

    The rule itself is a pure function of the table, which the synthetic-table
    tests above already pin down; this checks the end-to-end reproducibility of
    the CV + rule combination. ``tiny_train`` is a deterministic subsample used
    only to keep the runtime down -- the recorded decision uses every training row.
    """
    first = select_billing_columns(tiny_train, cv=2)
    second = select_billing_columns(tiny_train, cv=2)
    assert first == second
    assert first in BILLING_CANDIDATES


def test_selected_configuration_is_a_valid_pipeline_input(train_frame, train_features):
    pipeline, matrix, _ = fit_model_pipeline(
        train_frame, billing_columns=SELECTED_BILLING_COLUMNS
    )
    check_transformed(
        matrix, pipeline.named_steps["preprocessor"], n_rows=len(train_features)
    )
    assert matrix.shape[1] == len(model_feature_names(pipeline))


def test_every_candidate_builds_a_usable_pipeline(train_frame):
    features, _ = training_features_and_target(train_frame)
    for name, columns in BILLING_CANDIDATES.items():
        pipeline, matrix, _ = fit_model_pipeline(train_frame, billing_columns=columns)
        check_transformed(
            matrix, pipeline.named_steps["preprocessor"], n_rows=len(features)
        )
        assert matrix.shape[1] == len(columns) + 4 + NOMINAL_OUTPUT_COLUMNS, name


@pytest.mark.parametrize(
    "bad_columns, message",
    [
        ((), "must not be empty"),
        (("tenure", "tenure"), "duplicate"),
        (("MonthlyCharges",), "include 'tenure'"),
        (("tenure", "gender"), "subset"),
    ],
)
def test_billing_configuration_validation(bad_columns, message):
    with pytest.raises(DataCleaningError, match=message):
        build_engineered_preprocessor(bad_columns)


def test_structural_invariants_hold_independently_of_the_module_asserts():
    """Re-derive the partition in the test.

    Module-level ``assert`` is stripped under ``python -O``, so the invariant is
    re-checked here from the exported constants, and the module is imported under
    ``-O`` to confirm nothing at import time depends on the assertions running.
    """
    grouped = (
        SELECTED_BILLING_COLUMNS + ENGINEERED_BINARY_FEATURES + ENGINEERED_NOMINAL_FEATURES
    )
    dropped = set(BILLING_BLOCK) - set(SELECTED_BILLING_COLUMNS)

    assert len(set(grouped)) == len(grouped)
    assert set(grouped) | dropped == set(ALL_FEATURE_COLUMNS)
    assert set(grouped) & dropped == set()
    assert {ID_COLUMN, TARGET}.isdisjoint(grouped)

    # A collision must be detectable from the groups alone: dropping one text
    # column leaves the selected set visibly incomplete.
    holey = tuple(c for c in ENGINEERED_NOMINAL_FEATURES if c != "Contract")
    assert set(SELECTED_BILLING_COLUMNS + ENGINEERED_BINARY_FEATURES + holey) != (
        set(ALL_FEATURE_COLUMNS) - dropped
    )

    import subprocess
    import sys

    completed = subprocess.run(
        [sys.executable, "-O", "-c", "import src.preprocessing"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr


def test_billing_columns_are_normalised_to_canonical_order():
    reversed_columns = tuple(reversed(SELECTED_BILLING_COLUMNS))
    preprocessor = build_engineered_preprocessor(reversed_columns)
    continuous = preprocessor.transformers[0][2]
    assert list(continuous) == list(SELECTED_BILLING_COLUMNS)


def _called_function_names(function) -> set[str]:
    """Names of every function/method called inside ``function`` (AST, not text).

    A docstring may legitimately *mention* ``load_raw`` to explain that it is not
    used, so a substring search would be a false positive; only actual call
    expressions are inspected.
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


def test_experiment_and_selection_never_load_a_split():
    """The decision must be made from the frame the caller passes, not a split."""
    forbidden = {"load_raw", "get_splits", "load_or_create_split_indices"}
    helpers = [
        billing_column_experiment,
        select_billing_columns,
        select_from_experiment,
        training_features_and_target,
        build_model_pipeline,
    ]
    for function in helpers:
        called = _called_function_names(function)
        assert not called & forbidden, (
            f"{function.__name__} must not load a split, calls {sorted(called & forbidden)}"
        )


def test_experiment_does_not_mutate_the_training_frame(tiny_train):
    before = tiny_train.copy(deep=True)
    billing_column_experiment(tiny_train, cv=2)
    pd.testing.assert_frame_equal(tiny_train, before)


def test_experiment_takes_the_frame_as_an_argument():
    for function in (billing_column_experiment, select_billing_columns):
        parameters = list(inspect.signature(function).parameters)
        assert parameters[0] == "train_frame"


def test_module_holds_no_frozen_cv_score_constant():
    """A CV score is evidence, not an invariant: it lives in tests, not in src."""
    source = pathlib.Path("src/preprocessing.py").read_text(encoding="utf-8")
    for forbidden in (
        "EXPECTED_CV_MEAN",
        "MEASURED_CV",
        "CV_ROC_AUC_MEAN",
        "SELECTED_CV_SCORE",
    ):
        assert forbidden not in source, f"{forbidden} must not be frozen in src"

    float_constants = {
        name: value
        for name, value in vars(preprocessing_module).items()
        if name.isupper() and isinstance(value, float)
    }
    assert set(float_constants) == {"BILLING_SELECTION_TOLERANCE"}
    assert float_constants["BILLING_SELECTION_TOLERANCE"] == 0.001

    # Importing the module must not read or measure any data.
    assert not hasattr(preprocessing_module, "RAW_PATH")


# --------------------------------------------------------------------------- #
# 7. Data integrity
# --------------------------------------------------------------------------- #


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256
