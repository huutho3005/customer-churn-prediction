"""Tests for T5.2: the four data-path stages compose, on one explicit frame.

The per-module suites (``tests/test_data.py``, ``tests/test_features.py``,
``tests/test_preprocessing.py``, ``tests/test_predict.py``) each prove their own
module in isolation. This file proves the property none of them can: that the
**same frame** survives cleaning, feature generation, preprocessing and
prediction with the documented columns, dtypes and contracts at every hop --
which is what makes a serialised model meaningful.

One frame path, no saved split
------------------------------
Every frame here is built by :func:`_raw_frame`, a synthetic raw-shaped frame
written in this file. Nothing calls ``get_splits``, ``load_raw``,
``split_frames_for_verification``, ``clean_splits``, ``describe_splits``,
``load_or_create_split_indices`` or ``load_validation_frame``, nothing reads a
CSV, and the artifact is a synthetic wrapper around a pipeline fitted here --
not the committed ``models/`` file. :func:`test_the_integration_test_never_
touches_a_saved_split` enforces that on this file's own AST, and
:func:`test_the_ast_guard_can_actually_fail` proves the guard is not vacuous.
The test split is therefore never opened, not even to read a row.

The synthetic frame is a *level-coverage* frame: five rows, cycling through
every level of every categorical column, so the fitted one-hot encoder owns the
full documented vocabulary and the pipeline width is the documented 47. It is
an input, not a measurement, and no value is taken from any split.

The frame carries the two documented repairs: row 0 has ``tenure == 0`` with a
blank (text) ``TotalCharges``, repaired to ``0.0`` under rule R2, and one
categorical value arrives padded with whitespace (rule R8).
"""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pandas as pd
import pytest
from pandas.api.types import is_float_dtype, is_integer_dtype, is_string_dtype
from sklearn.linear_model import LogisticRegression

from src.data import (
    CATEGORICAL_FEATURES,
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    KNOWN_CATEGORIES,
    TARGET,
    DataCleaningError,
    clean_frame,
    clean_inference_frame,
    fitted_parameters_fingerprint,
    split_features_target,
)
from src.features import (
    ADMITTED_FEATURES,
    ALL_FEATURE_COLUMNS,
    EngineeredFeatureTransformer,
)
from src.predict import (
    ARTIFACT_KEYS,
    FORMAT_VERSION,
    PREDICTION_COLUMNS,
    VALIDATION_METRIC_KEYS,
    predict_churn,
    predict_proba,
)
from src.preprocessing import (
    ENGINEERED_BINARY_FEATURES,
    ENGINEERED_NOMINAL_FEATURES,
    SELECTED_BILLING_COLUMNS,
    fit_model_pipeline,
    transform_pipeline_inference,
)

#: Five rows: enough for every known category domain (the widest has 4 levels).
N_ROWS = 5

#: Row 0 is the ``tenure == 0`` customer whose blank ``TotalCharges`` is repaired.
TENURE = (0, 1, 2, 3, 4)
MONTHLY_CHARGES = (29.85, 29.85, 56.95, 42.30, 70.70)
#: ``TotalCharges`` arrives as text, exactly as the raw CSV carries it; row 0 blank.
TOTAL_CHARGES = ("", "29.85", "59.7", "126.9", "282.8")
SENIOR_CITIZEN = (0, 0, 1, 0, 1)
CHURN = ("No", "Yes", "No", "No", "Yes")

#: The pipeline width documented by T2.4: 2 scaled + 4 binary + 41 one-hot.
EXPECTED_MODEL_COLUMNS = 47

#: Loaders that would let this file reach a saved split. ``load_clean_train_frame``
#: is the one frame source the brief allows, and this file does not need it either.
FORBIDDEN_SPLIT_ACCESS = {
    "get_splits",
    "load_raw",
    "split_frames_for_verification",
    "clean_splits",
    "describe_splits",
    "load_or_create_split_indices",
    "load_validation_frame",
}

#: Any file or artifact read would break "synthetic frames only".
FORBIDDEN_IO = {"read_csv", "read_pickle", "load_artifact"}


# --------------------------------------------------------------------------- #
# The one frame this file builds
# --------------------------------------------------------------------------- #


def _raw_frame() -> pd.DataFrame:
    """Return the synthetic raw-shaped frame, in ``EXPECTED_COLUMNS`` order.

    Every categorical column cycles through its known domain, so the frame
    covers the full documented vocabulary; row 0 pads its ``gender`` value with
    whitespace and is the ``tenure == 0`` / blank ``TotalCharges`` row.
    """
    rows: list[dict[str, object]] = []
    for position in range(N_ROWS):
        row: dict[str, object] = {"customerID": f"SYN-{position:03d}"}
        for column in CATEGORICAL_FEATURES:
            levels = sorted(KNOWN_CATEGORIES[column])
            row[column] = levels[position % len(levels)]
        row.update(
            SeniorCitizen=SENIOR_CITIZEN[position],
            tenure=TENURE[position],
            MonthlyCharges=MONTHLY_CHARGES[position],
            TotalCharges=TOTAL_CHARGES[position],
            Churn=CHURN[position],
        )
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame.loc[0, "gender"] = f"  {frame.loc[0, 'gender']}  "
    return frame.loc[:, list(EXPECTED_COLUMNS)]


def _artifact(
    pipeline,
    threshold: float,
    *,
    trained_rows: int,
    prevalence: float,
) -> dict[str, object]:
    """Wrap a locally fitted pipeline in the documented artifact schema.

    ``predict_churn`` reads only ``threshold`` and ``pipeline``, so a synthetic
    artifact exercises the real scoring path with no committed model file, no
    split and no measured evidence. The threshold is a test input (0.5), not a
    chosen operating point: T4.2 owns that number.
    """
    metrics = {key: 0.0 for key in VALIDATION_METRIC_KEYS}
    metrics["threshold"] = threshold
    return {
        "format_version": FORMAT_VERSION,
        "model": "synthetic_level_coverage_pipeline",
        "family": "logistic_regression",
        "params": {"C": 1.0},
        "threshold": threshold,
        "objective": "f2",
        "objective_value": 0.0,
        "beta": 2.0,
        "trained_rows": trained_rows,
        "n_validation_rows": trained_rows,
        "validation_prevalence": prevalence,
        "validation_metrics": metrics,
        "fingerprint": {},
        "fingerprint_digest": "0" * 64,
        "created_with": {"python": "synthetic"},
        "pipeline": pipeline,
    }


# --------------------------------------------------------------------------- #
# Fixtures (module scope: one fit per stage for the whole file)
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def raw_frame() -> pd.DataFrame:
    return _raw_frame()


@pytest.fixture(scope="module")
def cleaned(raw_frame: pd.DataFrame) -> pd.DataFrame:
    return clean_frame(raw_frame)


@pytest.fixture(scope="module")
def fitted_preprocessing(raw_frame: pd.DataFrame):
    """``(pipeline, matrix, target)`` fitted on the frame, no estimator."""
    return fit_model_pipeline(raw_frame)


@pytest.fixture(scope="module")
def fitted_model(raw_frame: pd.DataFrame):
    """``(pipeline, matrix, target)`` with a real classifier as the last step."""
    estimator = LogisticRegression(max_iter=2000, random_state=42)
    return fit_model_pipeline(raw_frame, estimator)


@pytest.fixture(scope="module")
def artifact(fitted_model):
    pipeline, matrix, target = fitted_model
    return _artifact(
        pipeline,
        0.5,
        trained_rows=len(matrix),
        prevalence=float(target.mean()),
    )


# --------------------------------------------------------------------------- #
# 1. Cleaning
# --------------------------------------------------------------------------- #


def test_clean_frame_yields_the_documented_schema_and_dtypes(raw_frame, cleaned):
    assert tuple(cleaned.columns) == EXPECTED_COLUMNS
    assert len(cleaned) == len(raw_frame) == N_ROWS

    for column in CATEGORICAL_FEATURES:
        assert is_string_dtype(cleaned[column]), column
        assert not cleaned[column].isna().any(), column

    assert is_integer_dtype(cleaned["SeniorCitizen"])
    assert is_integer_dtype(cleaned["tenure"])
    assert is_float_dtype(cleaned["MonthlyCharges"])
    assert is_float_dtype(cleaned["TotalCharges"])
    assert str(cleaned[TARGET].dtype) == "int8"


def test_clean_frame_encodes_churn_as_zero_one(cleaned):
    assert set(cleaned[TARGET].unique()) == {0, 1}
    assert cleaned[TARGET].tolist() == [0, 1, 0, 0, 1]


def test_clean_frame_applies_the_two_documented_repairs(raw_frame, cleaned):
    """R2: the ``tenure == 0`` blank becomes ``0.0``; R8: padding is stripped."""
    new_customer = cleaned["tenure"].eq(0)
    assert int(new_customer.sum()) == 1
    assert cleaned.loc[new_customer, "TotalCharges"].tolist() == [0.0]
    assert raw_frame.loc[0, "TotalCharges"] == ""

    assert cleaned.loc[0, "gender"] == "Female"
    assert raw_frame.loc[0, "gender"] == "  Female  "
    for column in CATEGORICAL_FEATURES:
        assert cleaned[column].eq(cleaned[column].str.strip()).all(), column

    # Cleaning never mutates the caller's frame and repairs no other value.
    pd.testing.assert_frame_equal(raw_frame, _raw_frame())
    assert cleaned.loc[~new_customer, "TotalCharges"].tolist() == [
        29.85,
        59.7,
        126.9,
        282.8,
    ]


# --------------------------------------------------------------------------- #
# 2. Feature generation
# --------------------------------------------------------------------------- #


def test_feature_generation_adds_exactly_the_four_admitted_columns(cleaned):
    features, target, _ = split_features_target(cleaned)
    transformer = EngineeredFeatureTransformer()
    engineered = transformer.fit(features, target).transform(features)

    assert tuple(engineered.columns) == ALL_FEATURE_COLUMNS
    added = tuple(
        column for column in engineered.columns if column not in FEATURE_COLUMNS
    )
    assert added == tuple(ADMITTED_FEATURES)
    assert len(added) == 4
    for name in added:
        assert str(engineered[name].dtype) == ADMITTED_FEATURES[name].dtype, name
    assert transformer.get_feature_names_out() == list(ALL_FEATURE_COLUMNS)


def test_the_engineered_values_follow_the_documented_formulas(cleaned):
    features, target, _ = split_features_target(cleaned)
    engineered = EngineeredFeatureTransformer().fit(features, target).transform(
        features
    )

    np.testing.assert_allclose(
        engineered["implied_avg_price"].to_numpy(),
        engineered["TotalCharges"].to_numpy()
        / np.maximum(engineered["tenure"].to_numpy(), 1),
    )
    assert engineered.loc[engineered["tenure"].eq(0), "implied_avg_price"].tolist() == [
        0.0
    ]
    assert set(engineered["new_customer_flag"].unique()) <= {0, 1}
    assert set(engineered["autopay_flag"].unique()) <= {0, 1}
    assert set(engineered["addon_count"].unique()) <= {0, 1, 2, 3, 4, 5, 6}


def test_a_second_feature_pass_is_rejected(cleaned):
    """Stacking the four columns twice must fail loudly, never silently."""
    features, target, _ = split_features_target(cleaned)
    transformer = EngineeredFeatureTransformer().fit(features, target)
    once = transformer.transform(features)
    with pytest.raises(DataCleaningError):
        transformer.transform(once)


# --------------------------------------------------------------------------- #
# 3. Preprocessing
# --------------------------------------------------------------------------- #


def test_the_fitted_pipeline_produces_the_documented_47_columns(fitted_preprocessing):
    pipeline, matrix, target = fitted_preprocessing

    documented = (
        len(SELECTED_BILLING_COLUMNS)
        + len(ENGINEERED_BINARY_FEATURES)
        + sum(
            len(KNOWN_CATEGORIES[column]) for column in ENGINEERED_NOMINAL_FEATURES
        )
    )
    assert documented == EXPECTED_MODEL_COLUMNS
    assert matrix.shape == (N_ROWS, EXPECTED_MODEL_COLUMNS)
    assert matrix.dtype == np.float64
    assert target.tolist() == [0, 1, 0, 0, 1]
    assert "preprocessor" in pipeline.named_steps


def test_transforming_a_separate_frame_does_not_move_the_fitted_parameters(
    fitted_preprocessing,
):
    """The scaler and the encoder are transform-only at scoring time."""
    pipeline, matrix, _ = fitted_preprocessing
    before = fitted_parameters_fingerprint(pipeline)

    separate = _raw_frame().tail(2)
    assert separate is not None
    scored = transform_pipeline_inference(pipeline, separate)

    assert scored.shape == (2, matrix.shape[1])
    assert fitted_parameters_fingerprint(pipeline) == before
    np.testing.assert_array_equal(scored, matrix[-2:])


def test_the_cleaning_step_accepts_raw_and_cleaned_input_alike(cleaned):
    features, _, _ = split_features_target(cleaned)
    pipeline, matrix, _ = fit_model_pipeline(cleaned)
    np.testing.assert_array_equal(transform_pipeline_inference(pipeline, features), matrix)


# --------------------------------------------------------------------------- #
# 4. Prediction
# --------------------------------------------------------------------------- #


def test_predict_churn_returns_one_row_per_input_in_order(raw_frame, artifact):
    result = predict_churn(raw_frame, artifact)

    assert list(result.columns) == list(PREDICTION_COLUMNS)
    assert len(result) == len(raw_frame) == N_ROWS

    probabilities = result["churn_probability"].to_numpy()
    assert probabilities.shape == (N_ROWS,)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0.0) & (probabilities <= 1.0)).all()

    np.testing.assert_array_equal(
        result["churn_prediction"].to_numpy(), (probabilities >= 0.5).astype("int64")
    )
    np.testing.assert_array_equal(
        result["threshold"].to_numpy(), np.full(N_ROWS, 0.5, dtype="float64")
    )

    reversed_result = predict_churn(raw_frame.iloc[::-1], artifact)
    np.testing.assert_array_equal(
        reversed_result["churn_probability"].to_numpy(), probabilities[::-1]
    )


def test_the_predict_path_reproduces_the_training_path(raw_frame, artifact, fitted_model):
    """``clean_frame`` + the fitted pipeline must agree with ``predict_churn``.

    This is the property that makes a serialised model meaningful: the rows the
    model scores at prediction time go through the same cleaning and the same
    fitted transformation it was trained on, so its probability is comparable
    with the validation evidence.
    """
    pipeline, _, _ = fitted_model
    features, _, _ = split_features_target(clean_frame(raw_frame))
    manual = pipeline.predict_proba(features)[:, 1]

    np.testing.assert_allclose(
        predict_proba(raw_frame, artifact), manual, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        predict_churn(raw_frame, artifact)["churn_probability"].to_numpy(),
        manual,
        rtol=0,
        atol=1e-12,
    )


def test_the_scoring_path_drops_the_identifier_and_the_target(raw_frame, artifact):
    """``customerID``/``Churn`` are not features: adding them changes nothing."""
    without_them = raw_frame.loc[:, list(FEATURE_COLUMNS)]
    np.testing.assert_array_equal(
        predict_proba(without_them, artifact), predict_proba(raw_frame, artifact)
    )
    assert tuple(clean_inference_frame(raw_frame).columns) == FEATURE_COLUMNS


def test_the_synthetic_artifact_matches_the_documented_schema(artifact):
    assert set(artifact) == set(ARTIFACT_KEYS)
    assert artifact["format_version"] == FORMAT_VERSION


# --------------------------------------------------------------------------- #
# 5. Composition guard: this file never opens a saved split or a model file
# --------------------------------------------------------------------------- #


def _called_names(source: str) -> set[str]:
    """Names of every function/method call in ``source`` (AST, not raw text)."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Attribute):
                names.add(target.attr)
    return names


def test_the_integration_test_never_touches_a_saved_split():
    source = pathlib.Path(__file__).read_text(encoding="utf-8")
    called = _called_names(source)

    assert not called & FORBIDDEN_SPLIT_ACCESS, sorted(called & FORBIDDEN_SPLIT_ACCESS)
    assert not called & FORBIDDEN_IO, sorted(called & FORBIDDEN_IO)
    frame_sources = {name for name in called if name.startswith("load_")}
    assert frame_sources <= {"load_clean_train_frame"}, frame_sources


def test_the_ast_guard_can_actually_fail():
    """The detector sees a forbidden loader when one is present (not vacuous)."""
    snippet = "frame = clean_splits()\ntable = load_raw()\n"
    detected = _called_names(snippet)
    assert {"clean_splits", "load_raw"} <= detected & FORBIDDEN_SPLIT_ACCESS
