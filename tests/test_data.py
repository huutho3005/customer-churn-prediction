"""Tests for T2.1 data cleaning (src/data.py): normal and edge cases."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from src.data import (
    CATEGORICAL_FEATURES,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    KNOWN_CATEGORIES,
    NUMERIC_FEATURES,
    DataCleaningError,
    audit_cleaning,
    clean_frame,
    clean_inference_frame,
    clean_splits,
    coerce_numeric_feature,
    coerce_total_charges,
    encode_target,
    fill_new_customer_total_charges,
    normalize_categorical_features,
    split_features_target,
    validate_cleaned_features,
    validate_cleaned_frame,
    validate_feature_schema,
    validate_schema,
)
from src.split import (
    ID_COLUMN,
    INDICES_PATH,
    RAW_PATH,
    TARGET,
    get_splits,
    load_or_create_split_indices,
    load_raw,
)

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_raw()


@pytest.fixture(scope="module")
def cleaned(raw: pd.DataFrame) -> pd.DataFrame:
    return clean_frame(raw)


def make_frame(**overrides) -> pd.DataFrame:
    """One valid, already-typed row; override individual fields per test."""
    row = {
        "customerID": "0001-AAAAA",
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
        "TotalCharges": "250.0",
        "Churn": "No",
    }
    row.update(overrides)
    return pd.DataFrame([row])


# --------------------------------------------------------------------------- #
# Schema and category validation
# --------------------------------------------------------------------------- #


def test_expected_schema_is_consistent():
    assert len(EXPECTED_COLUMNS) == 21
    assert len(CATEGORICAL_FEATURES) == 15
    assert len(NUMERIC_FEATURES) == 4
    assert len(FEATURE_COLUMNS) == 19
    assert ID_COLUMN not in FEATURE_COLUMNS
    assert TARGET not in FEATURE_COLUMNS
    assert set(KNOWN_CATEGORIES) == set(CATEGORICAL_FEATURES)


def test_validate_schema_accepts_raw_frame(raw):
    validate_schema(raw)  # must not raise


def test_validate_schema_rejects_missing_column(raw):
    with pytest.raises(DataCleaningError, match="missing expected columns"):
        validate_schema(raw.drop(columns=["TotalCharges"]))


def test_validate_schema_rejects_unexpected_column(raw):
    with pytest.raises(DataCleaningError, match="unexpected columns"):
        validate_schema(raw.assign(unexpected=1))
    validate_schema(raw.assign(unexpected=1), allow_extra=True)


def test_validate_schema_rejects_empty_frame(raw):
    with pytest.raises(DataCleaningError, match="no rows"):
        validate_schema(raw.iloc[0:0])


def test_clean_frame_rejects_unknown_category():
    frame = make_frame(gender="Unknown")
    with pytest.raises(DataCleaningError, match="unknown categories"):
        clean_frame(frame)


def test_training_schema_stays_strict_without_target():
    """The training path must still demand customerID and Churn."""
    frame = make_frame().drop(columns=[TARGET])
    with pytest.raises(DataCleaningError, match="missing expected columns"):
        clean_frame(frame)

    frame = make_frame().drop(columns=[ID_COLUMN])
    with pytest.raises(DataCleaningError, match="missing expected columns"):
        clean_frame(frame)


# --------------------------------------------------------------------------- #
# TotalCharges parsing (rule R1)
# --------------------------------------------------------------------------- #


def test_coerce_total_charges_parses_text():
    series = pd.Series(["250.0", " 12.5 ", "0"])
    result = coerce_total_charges(series)
    assert result.dtype == "float64"
    assert result.tolist() == [250.0, 12.5, 0.0]


def test_coerce_total_charges_blank_is_nan():
    result = coerce_total_charges(pd.Series(["", "  ", "10.0"]))
    assert result.isna().tolist() == [True, True, False]
    assert result.iloc[2] == 10.0


def test_coerce_total_charges_non_numeric_raises():
    with pytest.raises(DataCleaningError, match="non-numeric"):
        coerce_total_charges(pd.Series(["100.0", "n/a"]))


def test_coerce_total_charges_negative_raises():
    with pytest.raises(DataCleaningError, match="negative"):
        coerce_total_charges(pd.Series(["-1.0", "10.0"]))


def test_coerce_total_charges_accepts_numeric_input():
    result = coerce_total_charges(pd.Series([1.5, 2.5]))
    assert result.tolist() == [1.5, 2.5]


# --------------------------------------------------------------------------- #
# Blank TotalCharges rule (R2 / R3)
# --------------------------------------------------------------------------- #


def test_blank_total_charges_with_zero_tenure_becomes_zero():
    frame = make_frame(tenure=0, MonthlyCharges=52.55, TotalCharges="")
    result = fill_new_customer_total_charges(frame)
    assert result.tolist() == [0.0]
    assert result.dtype == "float64"


def test_blank_total_charges_with_positive_tenure_raises():
    frame = make_frame(tenure=3, TotalCharges="")
    with pytest.raises(DataCleaningError, match="tenure != 0"):
        fill_new_customer_total_charges(frame)


def test_non_blank_total_charges_is_not_modified():
    frame = make_frame(tenure=0, TotalCharges="12.75")
    assert fill_new_customer_total_charges(frame).tolist() == [12.75]


def test_invalid_nonblank_total_charges_raises_instead_of_becoming_zero():
    """A garbage value must fail loudly -- never be repaired to 0.0 (R1)."""
    for bad in ("N/A", "NULL", "12,75", "abc"):
        with pytest.raises(DataCleaningError):
            clean_frame(make_frame(tenure=0, TotalCharges=bad))


def test_infinite_total_charges_is_rejected():
    with pytest.raises(DataCleaningError, match="non-finite"):
        coerce_total_charges(pd.Series(["inf", "10.0"]))
    with pytest.raises(DataCleaningError, match="non-finite"):
        clean_frame(make_frame(TotalCharges="inf"))


def test_infinite_monthly_charges_is_rejected():
    with pytest.raises(DataCleaningError, match="non-finite"):
        clean_frame(make_frame(MonthlyCharges=float("inf")))


def test_validate_cleaned_features_rejects_infinite_values(cleaned):
    frame = cleaned.iloc[[0]].copy()
    frame["MonthlyCharges"] = float("inf")
    with pytest.raises(DataCleaningError, match="non-finite"):
        validate_cleaned_features(frame)


def test_negative_infinity_is_rejected():
    with pytest.raises(DataCleaningError, match="non-finite"):
        coerce_numeric_feature(pd.Series([float("-inf")]), "MonthlyCharges")


# --------------------------------------------------------------------------- #
# Numeric feature coercion (shared by training and inference paths)
# --------------------------------------------------------------------------- #


def test_coerce_numeric_feature_parses_text_and_keeps_integers():
    floats = coerce_numeric_feature(pd.Series(["50.5", " 10 "]), "MonthlyCharges")
    assert floats.dtype == "float64"
    assert floats.tolist() == [50.5, 10.0]

    integers = coerce_numeric_feature(pd.Series(["5", 0]), "tenure", integer=True)
    assert integers.dtype == "int64"
    assert integers.tolist() == [5, 0]


def test_coerce_numeric_feature_rejects_bad_input():
    with pytest.raises(DataCleaningError, match="non-numeric"):
        coerce_numeric_feature(pd.Series(["abc"]), "MonthlyCharges")
    with pytest.raises(DataCleaningError, match="blank"):
        coerce_numeric_feature(pd.Series([""]), "MonthlyCharges")
    with pytest.raises(DataCleaningError, match="whole numbers"):
        coerce_numeric_feature(pd.Series([5.5]), "tenure", integer=True)
    with pytest.raises(DataCleaningError, match="missing"):
        coerce_numeric_feature(pd.Series([float("nan")]), "MonthlyCharges")


# --------------------------------------------------------------------------- #
# Target encoding (R5)
# --------------------------------------------------------------------------- #


def test_encode_target_maps_labels():
    encoded = encode_target(pd.Series(["No", "Yes", "No"]))
    assert encoded.tolist() == [0, 1, 0]
    assert encoded.dtype == "int8"


def test_encode_target_accepts_already_encoded_values():
    encoded = encode_target(pd.Series([0, 1, 0]))
    assert encoded.tolist() == [0, 1, 0]
    assert encoded.dtype == "int8"


def test_encode_target_rejects_out_of_range_numeric_label():
    with pytest.raises(DataCleaningError, match="unknown target labels"):
        encode_target(pd.Series([0, 2]))


def test_encode_target_rejects_unknown_label():
    with pytest.raises(DataCleaningError, match="unknown target labels"):
        encode_target(pd.Series(["No", "Maybe"]))


def test_encode_target_rejects_missing_label():
    with pytest.raises(DataCleaningError, match="missing values"):
        encode_target(pd.Series(["No", None]))


# --------------------------------------------------------------------------- #
# Full cleaning on the real dataset
# --------------------------------------------------------------------------- #


def test_clean_frame_preserves_rows_and_repairs_only_blank_charges(raw, cleaned):
    assert len(cleaned) == len(raw) == 7043
    assert list(cleaned.columns) == list(EXPECTED_COLUMNS)
    assert cleaned["TotalCharges"].isna().sum() == 0
    assert cleaned[TARGET].isna().sum() == 0

    blank = raw["TotalCharges"].str.strip() == ""
    assert int(blank.sum()) == 11
    assert (raw.loc[blank, "tenure"] == 0).all()
    assert (cleaned.loc[blank, "TotalCharges"] == 0.0).all()
    # All other rows keep their original value.
    kept = ~blank
    assert (cleaned.loc[kept, "TotalCharges"].to_numpy()
            == pd.to_numeric(raw.loc[kept, "TotalCharges"]).to_numpy()).all()


def test_clean_frame_dtypes_and_domains(raw, cleaned):
    validate_cleaned_frame(cleaned)
    assert cleaned["TotalCharges"].dtype == "float64"
    assert cleaned["MonthlyCharges"].dtype == "float64"
    assert cleaned["tenure"].dtype.kind == "i"
    assert cleaned[TARGET].dtype == "int8"
    assert cleaned[TARGET].value_counts().to_dict() == {0: 5174, 1: 1869}
    assert cleaned["TotalCharges"].min() == 0.0
    for column in CATEGORICAL_FEATURES:
        assert cleaned[column].isna().sum() == 0
    pd.testing.assert_series_equal(
        cleaned["customerID"], raw["customerID"], check_names=False
    )


def test_clean_frame_is_idempotent(cleaned):
    pd.testing.assert_frame_equal(clean_frame(cleaned), cleaned)


def test_clean_frame_does_not_mutate_input(raw):
    before = raw.copy(deep=True)
    clean_frame(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_clean_frame_does_not_mutate_string_numeric_input():
    """The coercion path must not write through to the caller's frame."""
    frame = make_frame(tenure="0", MonthlyCharges="52.55", TotalCharges="")
    before = frame.copy(deep=True)
    cleaned = clean_frame(frame)

    pd.testing.assert_frame_equal(frame, before)
    assert frame["TotalCharges"].tolist() == [""]
    assert cleaned["TotalCharges"].tolist() == [0.0]
    assert cleaned["tenure"].dtype == "int64"


def test_clean_inference_frame_does_not_mutate_input(raw):
    scoring = raw.drop(columns=[ID_COLUMN, TARGET]).iloc[:3].copy()
    before = scoring.copy(deep=True)
    clean_inference_frame(scoring)
    pd.testing.assert_frame_equal(scoring, before)


def test_validate_cleaned_frame_rejects_unparsed_total_charges(raw):
    frame = raw.copy()
    frame["TotalCharges"] = frame["TotalCharges"].astype("string")
    with pytest.raises(DataCleaningError, match="float dtype"):
        validate_cleaned_frame(frame)


def test_validate_cleaned_frame_rejects_unencoded_target(raw, cleaned):
    frame = cleaned.copy()
    frame[TARGET] = frame[TARGET].map({0: "No", 1: "Yes"})
    with pytest.raises(DataCleaningError, match="integer dtype"):
        validate_cleaned_frame(frame)


def test_audit_cleaning_counts_repairs(raw, cleaned):
    audit = audit_cleaning(raw, cleaned)
    assert audit["rows_in"] == 7043
    assert audit["rows_out"] == 7043
    assert audit["rows_dropped"] == 0
    assert audit["total_charges_repaired"] == 11
    assert audit["total_charges_still_missing"] == 0
    assert audit["churn_yes"] == 1869


# --------------------------------------------------------------------------- #
# Feature/target separation
# --------------------------------------------------------------------------- #


def test_split_features_target_excludes_id_and_target(cleaned):
    features, target, customer_ids = split_features_target(cleaned)
    assert list(features.columns) == list(FEATURE_COLUMNS)
    assert ID_COLUMN not in features.columns
    assert TARGET not in features.columns
    assert len(features) == len(target) == len(customer_ids) == 7043
    pd.testing.assert_series_equal(target, cleaned[TARGET], check_names=False)
    assert customer_ids.nunique() == len(customer_ids)


def test_split_features_target_rejects_uncleaned_frame(raw):
    with pytest.raises(DataCleaningError, match="float dtype"):
        split_features_target(raw)


# --------------------------------------------------------------------------- #
# Inference path: scoring input without Churn or customerID
# --------------------------------------------------------------------------- #


def test_clean_inference_frame_works_without_id_and_target(raw):
    scoring = raw.drop(columns=[ID_COLUMN, TARGET]).iloc[[0]].copy()
    result = clean_inference_frame(scoring)

    assert list(result.columns) == list(FEATURE_COLUMNS)
    assert len(result) == 1
    validate_cleaned_features(result)

    expected = clean_frame(raw.iloc[[0]])[list(FEATURE_COLUMNS)]
    pd.testing.assert_frame_equal(result, expected)


def test_clean_inference_frame_ignores_id_and_target_columns(raw):
    result = clean_inference_frame(raw.iloc[[0]].copy())
    assert list(result.columns) == list(FEATURE_COLUMNS)
    assert ID_COLUMN not in result.columns
    assert TARGET not in result.columns
    assert result["TotalCharges"].dtype == "float64"


def test_clean_inference_frame_applies_the_same_blank_rule(raw):
    scoring = make_frame(tenure=0, TotalCharges="").drop(columns=[ID_COLUMN, TARGET])
    assert clean_inference_frame(scoring)["TotalCharges"].tolist() == [0.0]

    scoring = make_frame(tenure=2, TotalCharges="").drop(columns=[ID_COLUMN, TARGET])
    with pytest.raises(DataCleaningError, match="tenure != 0"):
        clean_inference_frame(scoring)


def test_clean_inference_frame_rejects_missing_feature():
    scoring = make_frame().drop(columns=["Contract", ID_COLUMN, TARGET])
    with pytest.raises(DataCleaningError, match="missing expected feature columns"):
        clean_inference_frame(scoring)


def test_clean_inference_frame_rejects_unexpected_column():
    scoring = make_frame().drop(columns=[ID_COLUMN, TARGET]).assign(score=0.5)
    with pytest.raises(DataCleaningError, match="unexpected columns"):
        clean_inference_frame(scoring)


def test_clean_inference_frame_allows_unseen_category():
    """A genuinely new category is a T2.2 encoding concern, not a cleaning error."""
    scoring = make_frame(PaymentMethod="Crypto wallet").drop(columns=[ID_COLUMN, TARGET])
    result = clean_inference_frame(scoring)
    assert result["PaymentMethod"].tolist() == ["Crypto wallet"]

    # The training path stays strict about its known domain (rule R6).
    with pytest.raises(DataCleaningError, match="unknown categories"):
        clean_frame(make_frame(PaymentMethod="Crypto wallet"))


def test_validate_feature_schema_allows_optional_id_and_target(raw):
    validate_feature_schema(raw)  # full 21-column frame is valid input
    validate_feature_schema(raw.drop(columns=[ID_COLUMN, TARGET]))
    validate_feature_schema(raw.drop(columns=[TARGET]))


# --------------------------------------------------------------------------- #
# Split-level behaviour (reuse of T1.1 indices, no leakage)
# --------------------------------------------------------------------------- #


def test_clean_splits_reuses_saved_indices_and_keeps_all_rows(raw):
    splits = clean_splits()
    assert set(splits) == {"train", "validation", "test"}
    assert {name: len(frame) for name, frame in splits.items()} == {
        "train": 4507,
        "validation": 1127,
        "test": 1409,
    }
    assert sum(len(frame) for frame in splits.values()) == 7043

    indices = load_or_create_split_indices(raw)
    expected = get_splits(raw, indices)
    for (name, frame), source in zip(splits.items(), expected):
        # Row order and identity preserved: no shuffle, no dropped rows.
        pd.testing.assert_series_equal(
            frame["customerID"].reset_index(drop=True),
            source["customerID"].reset_index(drop=True),
            check_names=False,
        )
        assert frame["TotalCharges"].isna().sum() == 0

    ids = [set(frame["customerID"]) for frame in splits.values()]
    assert not (ids[0] & ids[1])
    assert not (ids[0] & ids[2])
    assert not (ids[1] & ids[2])


def test_cleaning_does_not_depend_on_other_splits(raw):
    """Row-wise rules: cleaning a split equals cleaning the full frame's slice."""
    full = clean_frame(raw)
    splits = clean_splits()
    indices = load_or_create_split_indices(raw)

    for name, frame in splits.items():
        positions = indices.loc[indices["split"] == name, "row_index"].to_numpy()
        expected = full.iloc[positions].reset_index(drop=True)
        pd.testing.assert_frame_equal(frame, expected)


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256


# --------------------------------------------------------------------------- #
# Categorical whitespace normalisation (rule R8)
# --------------------------------------------------------------------------- #

PADDED_PAYMENT_METHOD = " Bank transfer (automatic) "
PADDED_CONTRACT = "  One year  "


def test_clean_frame_strips_a_padded_known_category(raw):
    frame = raw.iloc[[0]].copy()
    frame["PaymentMethod"] = PADDED_PAYMENT_METHOD

    cleaned = clean_frame(frame)

    assert cleaned["PaymentMethod"].tolist() == ["Bank transfer (automatic)"]
    # Normalisation only: `.str.strip()` keeps the raw column's dtype label.
    assert cleaned["PaymentMethod"].dtype == raw["PaymentMethod"].dtype


def test_clean_inference_frame_strips_a_padded_known_category(raw):
    scoring = raw.drop(columns=[ID_COLUMN, TARGET]).iloc[[0]].copy()
    scoring["PaymentMethod"] = PADDED_PAYMENT_METHOD

    cleaned = clean_inference_frame(scoring)

    assert cleaned["PaymentMethod"].tolist() == ["Bank transfer (automatic)"]
    assert cleaned["PaymentMethod"].dtype == raw["PaymentMethod"].dtype


@pytest.mark.parametrize(
    "column, padded, plain",
    [
        ("PaymentMethod", PADDED_PAYMENT_METHOD, "Bank transfer (automatic)"),
        ("Contract", PADDED_CONTRACT, "One year"),
    ],
)
def test_padded_known_category_cleans_to_the_same_row_as_unpadded(column, padded, plain):
    padded_cleaned = clean_frame(make_frame(**{column: padded}))
    plain_cleaned = clean_frame(make_frame(**{column: plain}))

    pd.testing.assert_frame_equal(padded_cleaned, plain_cleaned)


def test_padded_unknown_category_still_raises_on_the_training_path():
    """R8 normalises whitespace only; it must not turn an unknown level into one."""
    with pytest.raises(DataCleaningError, match="unknown categories"):
        clean_frame(make_frame(PaymentMethod=" Crypto wallet "))


def test_whitespace_only_category_raises_on_both_paths():
    with pytest.raises(DataCleaningError, match="rule R8"):
        clean_frame(make_frame(PaymentMethod="   "))

    scoring = make_frame(PaymentMethod="   ").drop(columns=[ID_COLUMN, TARGET])
    with pytest.raises(DataCleaningError, match="rule R8"):
        clean_inference_frame(scoring)


def test_non_string_categorical_column_is_still_rejected(raw):
    """The normaliser must not coerce a non-string column into passing the dtype check."""
    frame = raw.iloc[[0]].copy()
    frame["gender"] = 0
    normalize_categorical_features(frame)

    assert frame["gender"].dtype == "int64"
    assert frame["gender"].tolist() == [0]
    with pytest.raises(DataCleaningError, match="must be a string dtype"):
        validate_cleaned_features(frame)

    scoring = make_frame(gender=0).drop(columns=[ID_COLUMN, TARGET])
    with pytest.raises(DataCleaningError, match="must be a string dtype"):
        clean_inference_frame(scoring)


def test_padded_categorical_cleaning_is_idempotent_and_does_not_mutate_input():
    frame = make_frame(PaymentMethod=PADDED_PAYMENT_METHOD, Contract=PADDED_CONTRACT)
    before = frame.copy(deep=True)

    once = clean_frame(frame)
    twice = clean_frame(once)

    pd.testing.assert_frame_equal(frame, before)
    pd.testing.assert_frame_equal(twice, once)
    assert once["PaymentMethod"].tolist() == ["Bank transfer (automatic)"]
    assert once["Contract"].tolist() == ["One year"]


def test_inference_and_training_paths_agree_on_a_padded_row(raw):
    padded = raw.iloc[[0]].copy()
    padded["PaymentMethod"] = PADDED_PAYMENT_METHOD
    padded["Contract"] = PADDED_CONTRACT

    training = clean_frame(padded)[list(FEATURE_COLUMNS)]
    scoring = clean_inference_frame(padded.drop(columns=[ID_COLUMN, TARGET]))

    pd.testing.assert_frame_equal(scoring, training)
    assert training["PaymentMethod"].tolist() == ["Bank transfer (automatic)"]
    assert training["Contract"].tolist() == ["One year"]

