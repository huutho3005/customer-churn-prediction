"""Tests for T2.3 engineered features (src/features.py)."""

from __future__ import annotations

import hashlib
import pathlib
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, clone

import src.features as features_module
from src.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    DataCleaningError,
    split_features_target,
)
from src.features import (
    ADMITTED_FEATURES,
    ADDON_COLUMNS,
    ALL_FEATURE_COLUMNS,
    AUTOPAY_METHODS,
    EXPECTED_INPUT_COLUMNS,
    FEATURE_NAMES,
    NEW_CUSTOMER_MAX_TENURE,
    REJECTED_FEATURES,
    RISK_LEVELS,
    EngineeredFeatureTransformer,
    add_engineered_features,
    describe_features,
)
from src.preprocessing import load_clean_train_frame
from src.split import ID_COLUMN, INDICES_PATH, RAW_PATH, TARGET

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"

# Measured on the **training split only** (4,507 rows, deterministic, no
# ``random_state`` involved). Statistical evidence lives here and in
# ``reports/eda.md`` 7.6, never as a source constant or an import-time assertion:
# a correlation is a property of one snapshot, not an invariant of the code.
PEARSON_MONTHLY_CHARGES = 0.995
PEARSON_TOTAL_CHARGES = 0.653
PEARSON_TENURE = 0.264
#: Documented flag threshold: at or above this, the pair is treated as a
#: near-duplicate and the column combination becomes an explicit T2.4 decision.
NEAR_DUPLICATE_PEARSON_THRESHOLD = 0.99

#: A valid, already-cleaned 19-column row; override fields per test.
BASE_ROW: dict[str, object] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 5,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Mailed check",
    "MonthlyCharges": 50.0,
    "TotalCharges": 250.0,
}


def make_features(*overrides: dict[str, object]) -> pd.DataFrame:
    """Build a cleaned feature frame from ``BASE_ROW`` plus per-row overrides.

    With no arguments it returns a single default row; pass an empty frame
    explicitly (``make_features().iloc[0:0]``) when a zero-row input is wanted.
    """
    if not overrides:
        overrides = ({},)
    rows = []
    for override in overrides:
        row = dict(BASE_ROW)
        row.update(override)
        rows.append(row)
    return pd.DataFrame(rows, columns=list(FEATURE_COLUMNS))


# Five rows with hand-computed expectations.
# A: tenure 0  -> R2-filled TotalCharges 0.0 -> implied 0.0
# B: tenure 1  -> 56.95 / 1 = 56.95
# C: tenure 6  -> 600 / 6 = 100.0
# D: tenure 7  -> 490 / 7 = 70.0
# E: tenure 24 -> 1000 / 24 = 41.6666...
SENTINEL_ROW = {
    "tenure": 0,
    "MonthlyCharges": 29.85,
    "TotalCharges": 0.0,
    "InternetService": "No",
    "OnlineSecurity": "No internet service",
    "OnlineBackup": "No internet service",
    "DeviceProtection": "No internet service",
    "TechSupport": "No internet service",
    "StreamingTV": "No internet service",
    "StreamingMovies": "No internet service",
    "PaymentMethod": "Electronic check",
    "PaperlessBilling": "No",
}
ALL_YES_ROW = {
    "tenure": 1,
    "MonthlyCharges": 56.95,
    "TotalCharges": 56.95,
    "InternetService": "Fiber optic",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "PaymentMethod": "Credit card (automatic)",
}
BOUNDARY_6_ROW = {
    "tenure": 6,
    "MonthlyCharges": 100.0,
    "TotalCharges": 600.0,
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "Yes",
    "PaymentMethod": "Bank transfer (automatic)",
}
BOUNDARY_7_ROW = {
    "tenure": 7,
    "MonthlyCharges": 70.0,
    "TotalCharges": 490.0,
    "PaymentMethod": "Mailed check",
}
MIXED_ROW = {
    "tenure": 24,
    "MonthlyCharges": 80.0,
    "TotalCharges": 1000.0,
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "Yes",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "No",
    "PaymentMethod": "Electronic check",
}

EXPECTED_IMPLIED = np.array([0.0, 56.95, 100.0, 70.0, 1000.0 / 24.0])
EXPECTED_NEW = np.array([1, 1, 1, 0, 0], dtype="int8")
EXPECTED_AUTOPAY = np.array([0, 1, 1, 0, 0], dtype="int8")
EXPECTED_ADDONS = np.array([0, 6, 3, 0, 3], dtype="int8")


@pytest.fixture(scope="module")
def hand_frame() -> pd.DataFrame:
    return make_features(SENTINEL_ROW, ALL_YES_ROW, BOUNDARY_6_ROW, BOUNDARY_7_ROW, MIXED_ROW)


@pytest.fixture(scope="module")
def hand_engineered(hand_frame: pd.DataFrame) -> pd.DataFrame:
    return add_engineered_features(hand_frame)


@pytest.fixture(scope="module")
def train_features() -> pd.DataFrame:
    """Cleaned **training** features only (validation/test are never loaded)."""
    features, _, _ = split_features_target(load_clean_train_frame())
    return features


@pytest.fixture(scope="module")
def train_engineered(train_features: pd.DataFrame) -> pd.DataFrame:
    """The same training rows with the engineered columns, for redundancy checks."""
    return add_engineered_features(train_features)


# --------------------------------------------------------------------------- #
# 1. Registry integrity
# --------------------------------------------------------------------------- #


def test_registry_has_four_admitted_and_four_rejected():
    assert len(ADMITTED_FEATURES) == 4
    assert len(REJECTED_FEATURES) == 4
    assert FEATURE_NAMES == (
        "implied_avg_price",
        "new_customer_flag",
        "autopay_flag",
        "addon_count",
    )
    assert tuple(ADMITTED_FEATURES) == FEATURE_NAMES
    assert set(ADMITTED_FEATURES).isdisjoint(REJECTED_FEATURES)


def test_all_feature_columns_are_sources_plus_engineered():
    assert EXPECTED_INPUT_COLUMNS == FEATURE_COLUMNS
    assert len(FEATURE_COLUMNS) == 19
    assert ALL_FEATURE_COLUMNS == FEATURE_COLUMNS + FEATURE_NAMES
    assert len(ALL_FEATURE_COLUMNS) == 23
    assert len(set(ALL_FEATURE_COLUMNS)) == 23, "engineered name collides with a source"
    assert set(FEATURE_COLUMNS) <= set(ALL_FEATURE_COLUMNS)
    assert ID_COLUMN not in ALL_FEATURE_COLUMNS
    assert TARGET not in ALL_FEATURE_COLUMNS


def test_registry_order_is_stable_and_documented():
    assert [spec.name for spec in ADMITTED_FEATURES.values()] == list(FEATURE_NAMES)
    assert [spec.inherited_risk for spec in ADMITTED_FEATURES.values()] == [
        "medium",
        "low",
        "medium",
        "medium–high",
    ]


# --------------------------------------------------------------------------- #
# 2. Hand-computed calculations
# --------------------------------------------------------------------------- #


def test_implied_avg_price_hand_computed(hand_engineered):
    actual = hand_engineered["implied_avg_price"].to_numpy(dtype="float64")
    np.testing.assert_array_equal(actual, EXPECTED_IMPLIED)
    assert actual[0] == 0.0  # tenure 0, R2-filled TotalCharges 0.0
    assert actual[1] == 56.95  # 56.95 / 1
    assert actual[2] == 100.0  # 600 / 6
    assert actual[3] == 70.0  # 490 / 7
    assert actual[4] == pytest.approx(41.666666666666664, rel=0, abs=1e-12)


def test_flags_hand_computed(hand_engineered):
    np.testing.assert_array_equal(
        hand_engineered["new_customer_flag"].to_numpy(dtype="int8"), EXPECTED_NEW
    )
    np.testing.assert_array_equal(
        hand_engineered["autopay_flag"].to_numpy(dtype="int8"), EXPECTED_AUTOPAY
    )
    np.testing.assert_array_equal(
        hand_engineered["addon_count"].to_numpy(dtype="int8"), EXPECTED_ADDONS
    )


def test_autopay_flag_matches_documented_payment_levels(hand_frame, hand_engineered):
    expected = hand_frame["PaymentMethod"].isin(AUTOPAY_METHODS).to_numpy().astype("int8")
    np.testing.assert_array_equal(
        hand_engineered["autopay_flag"].to_numpy(dtype="int8"), expected
    )
    assert set(AUTOPAY_METHODS) == {
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    }
    manual = hand_frame["PaymentMethod"].isin(["Electronic check", "Mailed check"])
    assert (hand_engineered.loc[manual, "autopay_flag"] == 0).all()


def test_addon_count_hand_computed_row_by_row(hand_frame, hand_engineered):
    for position, column in enumerate(ADDON_COLUMNS):
        assert column in FEATURE_COLUMNS
    expected = (
        hand_frame.loc[:, list(ADDON_COLUMNS)]
        .eq("Yes")
        .sum(axis=1)
        .to_numpy(dtype="int8")
    )
    np.testing.assert_array_equal(
        hand_engineered["addon_count"].to_numpy(dtype="int8"), expected
    )


# --------------------------------------------------------------------------- #
# 3. Boundary cases
# --------------------------------------------------------------------------- #


def test_new_customer_boundary_six_versus_seven():
    frame = make_features({"tenure": 6}, {"tenure": 7})
    result = add_engineered_features(frame)
    assert NEW_CUSTOMER_MAX_TENURE == 6
    assert result["new_customer_flag"].tolist() == [1, 0]
    assert result["new_customer_flag"].dtype == np.dtype("int8")


def test_new_customer_flag_includes_zero_tenure():
    result = add_engineered_features(make_features({"tenure": 0}))
    assert result["new_customer_flag"].iloc[0] == 1


def test_all_addons_yes_counts_six():
    result = add_engineered_features(make_features(ALL_YES_ROW))
    assert result["addon_count"].iloc[0] == 6
    assert len(ADDON_COLUMNS) == 6


def test_all_addons_sentinel_counts_zero():
    result = add_engineered_features(make_features(SENTINEL_ROW))
    assert result["addon_count"].iloc[0] == 0
    assert (result.loc[:, list(ADDON_COLUMNS)] == "No internet service").all().all()


# --------------------------------------------------------------------------- #
# 4. Sentinels are never counted as adopted; "No" counts as 0
# --------------------------------------------------------------------------- #


def test_sentinel_and_no_both_count_as_zero():
    sentinel_only = make_features(SENTINEL_ROW)
    plain_no = make_features(
        {
            "InternetService": "DSL",
            **{column: "No" for column in ADDON_COLUMNS},
        }
    )
    assert add_engineered_features(sentinel_only)["addon_count"].iloc[0] == 0
    assert add_engineered_features(plain_no)["addon_count"].iloc[0] == 0


def test_sentinel_is_not_treated_as_yes_even_mixed():
    row = {
        "OnlineSecurity": "No internet service",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No internet service",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No internet service",
    }
    result = add_engineered_features(make_features(row))
    assert result["addon_count"].iloc[0] == 2


# --------------------------------------------------------------------------- #
# 5. Dtypes, column order, finiteness
# --------------------------------------------------------------------------- #


def test_output_dtypes_and_column_order(hand_frame, hand_engineered):
    assert tuple(hand_engineered.columns) == ALL_FEATURE_COLUMNS
    assert hand_engineered.shape == (len(hand_frame), 23)
    assert list(hand_engineered.columns[:19]) == list(FEATURE_COLUMNS)
    assert list(hand_engineered.columns[19:]) == list(FEATURE_NAMES)
    assert hand_engineered["implied_avg_price"].dtype == np.dtype("float64")
    for name in ("new_customer_flag", "autopay_flag", "addon_count"):
        assert hand_engineered[name].dtype == np.dtype("int8")


def test_output_has_no_missing_or_infinite_values(hand_engineered):
    assert not hand_engineered.isna().any().any()
    numeric = hand_engineered.select_dtypes("number").to_numpy(dtype="float64")
    assert np.isfinite(numeric).all()
    assert np.isfinite(
        hand_engineered["implied_avg_price"].to_numpy(dtype="float64")
    ).all()


# --------------------------------------------------------------------------- #
# 6. Guards (reuse src.data.DataCleaningError)
# --------------------------------------------------------------------------- #


def test_missing_column_raises():
    broken = make_features().drop(columns=["tenure"])
    with pytest.raises(DataCleaningError, match="missing expected feature columns"):
        add_engineered_features(broken)


def test_extra_column_raises():
    broken = make_features().assign(unexpected=1)
    with pytest.raises(DataCleaningError, match="unexpected columns"):
        add_engineered_features(broken)


def test_target_column_raises():
    broken = make_features().assign(Churn=0)
    with pytest.raises(DataCleaningError, match="Churn"):
        add_engineered_features(broken)


def test_identifier_column_raises():
    broken = make_features().assign(customerID="0001-AAAAA")
    with pytest.raises(DataCleaningError, match="customerID"):
        add_engineered_features(broken)


def test_unknown_category_raises():
    broken = make_features().assign(PaymentMethod="Crypto wallet")
    with pytest.raises(DataCleaningError, match="unknown categories"):
        add_engineered_features(broken)


def test_nan_in_numeric_source_raises():
    broken = make_features().assign(MonthlyCharges=np.nan)
    with pytest.raises(DataCleaningError, match="missing values"):
        add_engineered_features(broken)


@pytest.mark.parametrize("bad_value", [np.inf, -np.inf])
def test_infinite_numeric_source_raises(bad_value):
    broken = make_features().assign(TotalCharges=bad_value)
    with pytest.raises(DataCleaningError, match="non-finite"):
        add_engineered_features(broken)


def test_non_numeric_text_in_numeric_source_raises():
    broken = make_features().assign(TotalCharges="not-a-number")
    with pytest.raises(DataCleaningError, match="float dtype"):
        add_engineered_features(broken)


def test_empty_frame_raises():
    with pytest.raises(DataCleaningError, match="no rows"):
        add_engineered_features(make_features().iloc[0:0])


# --------------------------------------------------------------------------- #
# 7. No mutation, determinism, stacking guard
# --------------------------------------------------------------------------- #


def test_input_frame_is_not_mutated(hand_frame):
    before = hand_frame.copy(deep=True)
    add_engineered_features(hand_frame)
    pd.testing.assert_frame_equal(hand_frame, before)
    assert tuple(hand_frame.columns) == FEATURE_COLUMNS


def test_two_calls_are_deterministic(hand_frame):
    first = add_engineered_features(hand_frame)
    second = add_engineered_features(hand_frame)
    pd.testing.assert_frame_equal(first, second)


def test_engineering_its_own_output_raises(hand_engineered):
    with pytest.raises(DataCleaningError, match="unexpected columns"):
        add_engineered_features(hand_engineered)


# --------------------------------------------------------------------------- #
# 8. Statelessness / no leakage
# --------------------------------------------------------------------------- #


def test_module_import_creates_no_fitted_state():
    module_estimators = [
        value for value in vars(features_module).values() if isinstance(value, BaseEstimator)
    ]
    assert module_estimators == []
    assert isinstance(features_module.EngineeredFeatureTransformer, type)


def test_transformer_fit_records_nothing(hand_frame):
    transformer = EngineeredFeatureTransformer()
    assert vars(transformer) == {}
    assert transformer.fit(hand_frame) is transformer
    assert vars(transformer) == {}, "fit must not record data-dependent state"
    assert not hasattr(transformer, "feature_names_in_")
    assert not hasattr(transformer, "n_features_in_")


def test_fit_on_a_different_frame_does_not_change_transform(hand_frame, hand_engineered):
    other = make_features({"tenure": 72, "MonthlyCharges": 1.0, "TotalCharges": 72.0})
    transformer = EngineeredFeatureTransformer().fit(other)
    pd.testing.assert_frame_equal(transformer.transform(hand_frame), hand_engineered)
    pd.testing.assert_frame_equal(
        EngineeredFeatureTransformer().transform(hand_frame), hand_engineered
    )


def test_transformer_is_cloneable_and_picklable(hand_frame, hand_engineered):
    cloned = clone(EngineeredFeatureTransformer())
    assert vars(cloned) == {}
    pd.testing.assert_frame_equal(cloned.transform(hand_frame), hand_engineered)

    restored = pickle.loads(pickle.dumps(EngineeredFeatureTransformer()))
    pd.testing.assert_frame_equal(restored.transform(hand_frame), hand_engineered)


def test_transformer_feature_names_out(hand_frame):
    transformer = EngineeredFeatureTransformer().fit(hand_frame)
    assert transformer.get_feature_names_out() == list(ALL_FEATURE_COLUMNS)
    assert transformer.get_feature_names_out(["ignored"]) == list(ALL_FEATURE_COLUMNS)


def test_feature_is_row_wise_not_batch_dependent(train_features):
    """One row transforms identically alone or inside the full frame (no statistic)."""
    batch = add_engineered_features(train_features)
    for position in (0, 10, 100):
        single = add_engineered_features(train_features.loc[[position]])
        pd.testing.assert_frame_equal(single, batch.loc[[position]])


def test_training_rows_are_transformed_consistently(train_features):
    result = add_engineered_features(train_features)
    assert result.shape == (len(train_features), 23)

    expected = (
        train_features["TotalCharges"].to_numpy(dtype="float64")
        / np.maximum(train_features["tenure"].to_numpy(dtype="int64"), 1)
    )
    np.testing.assert_array_equal(
        result["implied_avg_price"].to_numpy(dtype="float64"), expected
    )

    tenure_zero = train_features["tenure"] == 0
    assert int(tenure_zero.sum()) == 7
    assert (result.loc[tenure_zero, "implied_avg_price"] == 0.0).all()

    addons = result.loc[:, list(ADDON_COLUMNS)].eq("Yes").sum(axis=1)
    np.testing.assert_array_equal(result["addon_count"].to_numpy(), addons.to_numpy())
    assert result["addon_count"].between(0, 6).all()
    assert set(result["new_customer_flag"].unique()) <= {0, 1}
    assert set(result["autopay_flag"].unique()) <= {0, 1}
    assert np.isfinite(result["implied_avg_price"]).all()
    assert not result.isna().any().any()


# --------------------------------------------------------------------------- #
# 8b. Redundancy with MonthlyCharges, pinned to real training data
# --------------------------------------------------------------------------- #


def test_implied_avg_price_is_near_duplicate_of_monthly_charges(train_engineered):
    """Measured on the training split only: 0.995 vs MonthlyCharges, 0.653, 0.264.

    Training-split-only access means no validation/test row influences the claim.
    This test, not ``src/features.py``, is where the statistical claim is checked:
    the module must stay free of frozen correlations and import-time statistics.
    """
    price = train_engineered["implied_avg_price"]
    assert len(train_engineered) == 4507

    pearson_monthly = float(price.corr(train_engineered["MonthlyCharges"]))
    pearson_total = float(price.corr(train_engineered["TotalCharges"]))
    pearson_tenure = float(price.corr(train_engineered["tenure"]))

    assert pearson_monthly == pytest.approx(PEARSON_MONTHLY_CHARGES, abs=0.01)
    assert pearson_total == pytest.approx(PEARSON_TOTAL_CHARGES, abs=0.01)
    assert pearson_tenure == pytest.approx(PEARSON_TENURE, abs=0.01)
    assert pearson_monthly > pearson_total > pearson_tenure

    # The measured pair is above the documented flag threshold.
    assert pearson_monthly >= NEAR_DUPLICATE_PEARSON_THRESHOLD

    # Excluding the tenure == 0 rows makes the redundancy stronger, not weaker.
    established = train_engineered["tenure"] > 0
    excluded = float(price[established].corr(train_engineered.loc[established, "MonthlyCharges"]))
    assert excluded == pytest.approx(0.996, abs=0.01)
    assert excluded >= NEAR_DUPLICATE_PEARSON_THRESHOLD


def test_high_correlation_does_not_remove_the_feature():
    """Correlation is a flag, not a drop rule: the feature stays admitted."""
    assert "implied_avg_price" in FEATURE_NAMES
    assert "implied_avg_price" in ADMITTED_FEATURES
    assert "implied_avg_price" in ALL_FEATURE_COLUMNS
    assert "implied_avg_price" not in REJECTED_FEATURES
    argument = ADMITTED_FEATURES["implied_avg_price"].availability_argument
    assert "not used to drop the feature" in argument


def test_module_has_no_import_time_statistical_assertion():
    """No frozen correlation constants and no data-dependent assert at import."""
    source = pathlib.Path("src/features.py").read_text(encoding="utf-8")
    for forbidden in (
        "IMPLIED_PRICE_PEARSON",
        "MAX_ALLOWED_PEARSON",
        "PEARSON_MONTHLY",
    ):
        assert forbidden not in source, f"{forbidden} must live in tests, not src"
    assert not hasattr(features_module, "IMPLIED_PRICE_PEARSON_MONTHLY")
    assert not hasattr(features_module, "MAX_ALLOWED_PEARSON_WITH_MONTHLY_CHARGES")
    # Importing the module must not depend on reading or measuring any data.
    assert not hasattr(features_module, "RAW_PATH")


def test_redundancy_documented_in_spec():
    argument = ADMITTED_FEATURES["implied_avg_price"].availability_argument
    assert "MonthlyCharges" in argument
    assert "near-duplicate" in argument.lower()
    assert "T2.4" in argument, "the combination decision must be delegated to T2.4"


def test_implied_avg_price_is_not_identical_to_monthly_charges(train_engineered):
    """Guard against a formula change that silently turns it into an alias."""
    deviation = (
        train_engineered["implied_avg_price"] - train_engineered["MonthlyCharges"]
    ).abs()
    mean_absolute_difference = float(deviation.mean())
    assert 0.5 < mean_absolute_difference < 5.0
    assert mean_absolute_difference == pytest.approx(1.8, abs=0.2)

    tenure_zero = train_engineered["tenure"] == 0
    assert int(tenure_zero.sum()) == 7
    assert (train_engineered.loc[tenure_zero, "implied_avg_price"] == 0.0).all()
    # Not an alias: a handful of rows coincide only because of billing regularity.
    assert int((deviation == 0).sum()) < len(train_engineered)


# --------------------------------------------------------------------------- #
# 9. Rejected features stay out
# --------------------------------------------------------------------------- #


def test_rejected_features_are_absent_from_output(hand_engineered):
    assert set(REJECTED_FEATURES).isdisjoint(hand_engineered.columns)
    assert set(REJECTED_FEATURES).isdisjoint(ALL_FEATURE_COLUMNS)
    for name in REJECTED_FEATURES:
        assert name not in hand_engineered.columns


def test_rejected_registry_is_fully_documented():
    assert set(REJECTED_FEATURES) == {
        "price_drift",
        "contract_risk_ordinal",
        "support_bundle_flag",
        "billing_friction_flag",
    }
    for name, spec in REJECTED_FEATURES.items():
        assert spec.name == name
        assert spec.reason.strip(), f"{name} has no rejection reason"
        assert spec.sources, f"{name} has no documented sources"
        assert set(spec.sources) <= set(FEATURE_COLUMNS), f"{name} cites a non-feature"


# --------------------------------------------------------------------------- #
# 10. Metadata completeness
# --------------------------------------------------------------------------- #


def test_every_admitted_spec_is_fully_documented():
    for name, spec in ADMITTED_FEATURES.items():
        assert spec.name == name
        assert spec.availability_argument.strip(), f"{name} lacks an availability argument"
        assert spec.formula.strip(), f"{name} lacks a formula"
        assert spec.dtype in {"float64", "int8"}
        assert spec.sources
        assert set(spec.sources) <= set(FEATURE_COLUMNS)
        assert spec.inherited_risk in RISK_LEVELS
    assert RISK_LEVELS == ("low", "medium", "medium–high")


def test_availability_arguments_mention_risk_inheritance():
    for spec in ADMITTED_FEATURES.values():
        text = spec.availability_argument.lower()
        assert "inherit" in text, f"{spec.name} does not explain inherited risk"
    assert "artefact" in ADMITTED_FEATURES["implied_avg_price"].availability_argument.lower()
    assert "consequence" in ADMITTED_FEATURES["addon_count"].availability_argument.lower()


def test_describe_features_table():
    table = describe_features()
    assert list(table.columns) == ["name", "sources", "dtype", "risk"]
    assert table["name"].tolist() == list(FEATURE_NAMES)
    assert len(table) == 4
    assert table.loc[table["name"] == "addon_count", "risk"].item() == "medium–high"


def test_source_columns_are_a_subset_of_the_nineteen():
    sources = {source for spec in ADMITTED_FEATURES.values() for source in spec.sources}
    assert sources <= set(FEATURE_COLUMNS)
    assert sources == {
        "TotalCharges",
        "tenure",
        "PaymentMethod",
        *ADDON_COLUMNS,
    }
    categorical_sources = sources & set(CATEGORICAL_FEATURES)
    assert categorical_sources == {"PaymentMethod", *ADDON_COLUMNS}


# --------------------------------------------------------------------------- #
# Data integrity
# --------------------------------------------------------------------------- #


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256
