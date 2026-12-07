"""Tests for T2.2 transformations (src/preprocessing.py)."""

from __future__ import annotations

import copy
import hashlib
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    DataCleaningError,
    clean_frame,
    split_features_target,
)
from src.preprocessing import (
    BINARY_FEATURES,
    CONTINUOUS_FEATURES,
    NOMINAL_FEATURES,
    SENTINEL_CATEGORIES,
    TRANSFORMER_ORDER,
    build_pipeline,
    build_preprocessor,
    check_transformed,
    describe_preprocessor,
    feature_names,
    fit_preprocessor,
    fit_transform_train,
    load_clean_train_frame,
    transform_features,
    transform_inference,
)
from src.split import ID_COLUMN, INDICES_PATH, RAW_PATH, TARGET, load_raw

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"

EXPECTED_OUTPUT_COLUMNS = 45  # 3 continuous + 1 binary + 41 one-hot


@pytest.fixture(scope="module")
def train_frame() -> pd.DataFrame:
    return load_clean_train_frame()


@pytest.fixture(scope="module")
def train_features(train_frame: pd.DataFrame) -> pd.DataFrame:
    features, _, _ = split_features_target(train_frame)
    return features


@pytest.fixture(scope="module")
def fitted(train_features: pd.DataFrame):
    return fit_preprocessor(train_features)


# --------------------------------------------------------------------------- #
# Feature groups
# --------------------------------------------------------------------------- #


def test_groups_partition_all_features_exactly():
    grouped = CONTINUOUS_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES
    assert sorted(grouped) == sorted(FEATURE_COLUMNS)
    assert len(set(grouped)) == len(grouped) == 19


def test_groups_exclude_id_and_target():
    grouped = set(CONTINUOUS_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES)
    assert ID_COLUMN not in grouped
    assert TARGET not in grouped


def test_group_membership_is_as_documented():
    assert CONTINUOUS_FEATURES == ("tenure", "MonthlyCharges", "TotalCharges")
    assert BINARY_FEATURES == ("SeniorCitizen",)
    assert NOMINAL_FEATURES == CATEGORICAL_FEATURES


def test_sentinels_are_kept_as_own_categories(fitted):
    """'No phone service' / 'No internet service' must stay separate levels."""
    encoder = fitted.named_transformers_["nominal"]
    for column, sentinels in SENTINEL_CATEGORIES.items():
        learned = set(encoder.categories_[NOMINAL_FEATURES.index(column)])
        for sentinel in sentinels:
            assert sentinel in learned, f"{column} lost sentinel {sentinel!r}"
        assert "No" in learned, f"{column} lost the plain 'No' level"

    names = feature_names(fitted)
    assert "nominal__MultipleLines_No phone service" in names
    assert "nominal__InternetService_No" in names
    assert "nominal__OnlineSecurity_No internet service" in names


def test_binary_feature_is_passed_through_unscaled(fitted, train_features):
    names = feature_names(fitted)
    assert names.index("binary__SeniorCitizen") == len(CONTINUOUS_FEATURES)
    matrix = transform_features(fitted, train_features)
    column = matrix[:, names.index("binary__SeniorCitizen")]
    assert set(np.unique(column)) <= {0.0, 1.0}
    np.testing.assert_array_equal(
        column, train_features["SeniorCitizen"].to_numpy(dtype=np.float64)
    )


def test_continuous_features_are_standardised(fitted, train_features):
    scaler = fitted.named_transformers_["continuous"]
    assert isinstance(scaler, StandardScaler)

    matrix = transform_features(fitted, train_features)
    block = matrix[:, : len(CONTINUOUS_FEATURES)]
    np.testing.assert_allclose(block.mean(axis=0), 0.0, atol=1e-9)
    np.testing.assert_allclose(block.std(axis=0), 1.0, atol=1e-9)


# --------------------------------------------------------------------------- #
# Output shape, names and finiteness
# --------------------------------------------------------------------------- #


def test_output_shape_and_names(fitted, train_features):
    matrix = transform_features(fitted, train_features)
    assert matrix.shape == (len(train_features), EXPECTED_OUTPUT_COLUMNS)
    check_transformed(matrix, fitted, n_rows=len(train_features))

    names = feature_names(fitted)
    assert len(names) == EXPECTED_OUTPUT_COLUMNS
    assert len(set(names)) == len(names), "duplicate output feature names"
    assert names[:3] == [f"continuous__{c}" for c in CONTINUOUS_FEATURES]


def test_transformed_values_are_finite(fitted, train_features):
    matrix = transform_features(fitted, train_features)
    assert np.isfinite(matrix).all()
    assert matrix.dtype == np.float64


def test_check_transformed_rejects_non_finite(fitted):
    matrix = np.zeros((2, EXPECTED_OUTPUT_COLUMNS))
    check_transformed(matrix, fitted, n_rows=2)
    matrix[0, 0] = np.nan
    with pytest.raises(AssertionError, match="NaN or infinite"):
        check_transformed(matrix, fitted, n_rows=2)


def test_describe_preprocessor_matches_output_columns(fitted):
    summary = describe_preprocessor(fitted).set_index("transformer")
    assert list(summary.index) == list(TRANSFORMER_ORDER)
    assert summary["outputs"].sum() == EXPECTED_OUTPUT_COLUMNS
    assert summary.loc["continuous", "outputs"] == len(CONTINUOUS_FEATURES)
    assert summary.loc["binary", "outputs"] == len(BINARY_FEATURES)


def test_no_id_or_target_leaks_into_output(fitted):
    names = " ".join(feature_names(fitted))
    assert ID_COLUMN not in names
    assert f"__{TARGET}" not in names


# --------------------------------------------------------------------------- #
# Fit on training only / no refit on transform
# --------------------------------------------------------------------------- #


def test_fit_uses_only_the_training_rows(train_features):
    scaler = fit_preprocessor(train_features).named_transformers_["continuous"]
    np.testing.assert_allclose(
        scaler.mean_, train_features[list(CONTINUOUS_FEATURES)].mean().to_numpy()
    )
    encoder = fit_preprocessor(train_features).named_transformers_["nominal"]
    for i, column in enumerate(NOMINAL_FEATURES):
        assert set(encoder.categories_[i]) == set(train_features[column].unique())


def test_transform_does_not_refit(fitted, train_features):
    before_categories = copy.deepcopy(fitted.named_transformers_["nominal"].categories_)
    before_mean = fitted.named_transformers_["continuous"].mean_.copy()
    before_scale = fitted.named_transformers_["continuous"].scale_.copy()

    # A frame with deliberately different statistics and an unseen category.
    shifted = train_features.iloc[:50].copy()
    shifted["MonthlyCharges"] = shifted["MonthlyCharges"] * 10.0
    shifted["PaymentMethod"] = "Crypto wallet"
    transform_features(fitted, shifted)
    transform_inference(fitted, train_features.iloc[:5])

    encoder = fitted.named_transformers_["nominal"]
    for before, after in zip(before_categories, encoder.categories_):
        np.testing.assert_array_equal(before, after)
    assert "Crypto wallet" not in set(encoder.categories_[NOMINAL_FEATURES.index("PaymentMethod")])
    np.testing.assert_array_equal(fitted.named_transformers_["continuous"].mean_, before_mean)
    np.testing.assert_array_equal(fitted.named_transformers_["continuous"].scale_, before_scale)


def test_transform_requires_a_fitted_preprocessor(train_features):
    with pytest.raises(DataCleaningError, match="not fitted"):
        transform_features(build_preprocessor(), train_features)


def test_fit_preprocessor_rejects_non_feature_columns(train_frame):
    with pytest.raises(DataCleaningError, match="feature columns only"):
        fit_preprocessor(train_frame)  # includes customerID and Churn

    with pytest.raises(DataCleaningError, match="missing expected feature columns"):
        fit_preprocessor(train_frame.drop(columns=["Contract"]))


def test_fit_preprocessor_does_not_mutate_its_input(train_features):
    before = train_features.copy(deep=True)
    fit_preprocessor(train_features)
    pd.testing.assert_frame_equal(train_features, before)


# --------------------------------------------------------------------------- #
# Deterministic ordering and cloneability
# --------------------------------------------------------------------------- #


def test_feature_ordering_is_deterministic(train_features):
    first = fit_preprocessor(train_features)
    second = fit_preprocessor(train_features)
    assert feature_names(first) == feature_names(second)

    np.testing.assert_array_equal(
        transform_features(first, train_features),
        transform_features(second, train_features),
    )


def test_one_hot_columns_are_sorted_within_each_feature(fitted):
    names = feature_names(fitted)
    for column in NOMINAL_FEATURES:
        prefix = f"nominal__{column}_"
        levels = [n[len(prefix):] for n in names if n.startswith(prefix)]
        assert levels == sorted(levels), f"{column} one-hot levels are not sorted"
        assert len(levels) > 0


def test_preprocessor_is_cloneable_and_picklable(fitted, train_features):
    cloned = clone(fitted)
    assert not hasattr(cloned, "transformers_"), "clone must not carry fitted state"
    refitted = fit_preprocessor(train_features, cloned)
    np.testing.assert_array_equal(
        transform_features(refitted, train_features),
        transform_features(fitted, train_features),
    )

    restored = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(
        transform_features(restored, train_features),
        transform_features(fitted, train_features),
    )


def test_build_preprocessor_returns_independent_unfitted_objects():
    first, second = build_preprocessor(), build_preprocessor()
    assert first is not second
    assert not hasattr(first, "transformers_")
    assert not hasattr(second, "transformers_")
    assert [name for name, _, _ in first.transformers] == list(TRANSFORMER_ORDER)


def test_pipeline_is_cv_compatible(train_frame):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    pipeline = build_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["preprocessor", "model"]

    features, target, _ = split_features_target(train_frame)
    scores = cross_val_score(
        pipeline, features, target, cv=3, scoring="roc_auc", error_score="raise"
    )
    assert len(scores) == 3
    assert np.isfinite(scores).all()
    # CV refits the preprocessor per fold; the passed pipeline stays unfitted.
    assert not hasattr(pipeline.named_steps["preprocessor"], "transformers_")


def test_fit_transform_train_returns_fitted_preprocessor(train_frame):
    X, y, preprocessor = fit_transform_train(train_frame)
    assert X.shape == (len(train_frame), EXPECTED_OUTPUT_COLUMNS)
    assert len(y) == len(train_frame)
    assert y.dtype == "int8"
    check_transformed(X, preprocessor, n_rows=len(train_frame))
    assert not hasattr(build_preprocessor(), "transformers_")


# --------------------------------------------------------------------------- #
# Inference: unseen categories, missing id/target
# --------------------------------------------------------------------------- #


def test_inference_frame_without_id_and_target(fitted, train_frame):
    scoring = train_frame.iloc[:10].drop(columns=[ID_COLUMN, TARGET])
    matrix = transform_inference(fitted, scoring)
    assert matrix.shape == (10, EXPECTED_OUTPUT_COLUMNS)
    check_transformed(matrix, fitted, n_rows=10)


def test_inference_matches_training_transformation(fitted, train_frame):
    """The same rows must transform identically through either entry point."""
    features, _, _ = split_features_target(train_frame)
    expected = transform_features(fitted, features.iloc[:10])
    actual = transform_inference(fitted, train_frame.iloc[:10].drop(columns=[TARGET]))
    np.testing.assert_allclose(actual, expected)


def test_unseen_categories_are_ignored_not_crashing(fitted, train_frame):
    scoring = train_frame.iloc[:5].drop(columns=[ID_COLUMN, TARGET]).copy()
    scoring["PaymentMethod"] = "Crypto wallet"
    scoring["Contract"] = "Five year"

    matrix = transform_inference(fitted, scoring)
    assert matrix.shape == (5, EXPECTED_OUTPUT_COLUMNS)
    check_transformed(matrix, fitted, n_rows=5)

    names = feature_names(fitted)
    for prefix in ("nominal__PaymentMethod_", "nominal__Contract_"):
        columns = [i for i, n in enumerate(names) if n.startswith(prefix)]
        assert matrix[:, columns].sum() == 0.0, f"unseen level produced a hot {prefix}"


def test_unseen_category_is_not_added_to_the_encoder(fitted, train_frame):
    scoring = train_frame.iloc[:5].drop(columns=[ID_COLUMN, TARGET]).copy()
    scoring["Contract"] = "Five year"
    transform_inference(fitted, scoring)
    encoder = fitted.named_transformers_["nominal"]
    assert "Five year" not in set(encoder.categories_[NOMINAL_FEATURES.index("Contract")])


def test_inference_still_applies_cleaning_rules(fitted):
    """Blank TotalCharges with tenure == 0 is repaired on the scoring path too."""
    scoring = (
        load_raw()
        .drop(columns=[ID_COLUMN, TARGET])
        .loc[lambda d: d["tenure"] == 0]
        .iloc[:1]
        .copy()
    )
    assert scoring["TotalCharges"].str.strip().eq("").all()
    matrix = transform_inference(fitted, scoring)
    check_transformed(matrix, fitted, n_rows=1)

    bad = scoring.copy()
    bad["TotalCharges"] = "not-a-number"
    with pytest.raises(DataCleaningError, match="non-numeric"):
        transform_inference(fitted, bad)


# --------------------------------------------------------------------------- #
# Data integrity
# --------------------------------------------------------------------------- #


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256
