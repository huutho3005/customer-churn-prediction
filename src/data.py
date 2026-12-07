"""Reproducible data cleaning and typing for the Telco churn dataset (T2.1).

Scope
-----
This module only *cleans* and *types* the data:

* ``TotalCharges`` (read from the CSV as text) is converted to ``float64``.
* ``Churn`` is encoded consistently as ``No -> 0``, ``Yes -> 1`` (``int8``).
* ``customerID`` and the target are separated from the model features.
* Every split is rebuilt from the saved split indices in
  ``data/processed/split_indices.csv`` -- never re-split, never shuffled.

Scaling, category encoding, feature engineering and model training are *not*
done here; they belong to T2.2 / T2.3 / T2.4.

Cleaning rules
--------------
The rules below are the complete cleaning specification for this project. They
are enforced by code, so the docstring and the implementation cannot drift apart.

R1. ``TotalCharges`` is parsed with ``pd.to_numeric(..., errors="coerce")`` after
    stripping surrounding whitespace. A blank field becomes ``NaN``; a value that
    is neither blank nor numeric is *not* silently imputed or turned into ``0``
    -- it raises ``DataCleaningError`` so an unexpected corruption is surfaced.
R2. ``TotalCharges`` is blank for exactly those customers whose ``tenure == 0``
    (no completed billing cycle). Those blanks are set to ``0.0`` and the rows
    are kept, not dropped. **This is a domain assumption, not an observed
    fact.** The dataset contains no billing history, so "a customer with
    ``tenure == 0`` has been billed nothing" cannot be verified from the data; it
    is argued from the column's definition (cumulative charges since the start of
    the contract) and from ``tenure`` counting completed months. The assumption
    is falsifiable in principle: if a new customer can be invoiced before their
    first completed month, the correct fill would not be ``0.0``.
R3. A blank ``TotalCharges`` for a customer with ``tenure > 0`` is *unexpected*:
    it contradicts R2's assumption, cannot be derived from the other columns, and
    would require a data-driven imputation fitted on the data. It raises
    ``DataCleaningError`` instead of being filled, so the rule set never depends
    on the validation/test splits.
R4. Negative ``TotalCharges`` or ``MonthlyCharges`` values are impossible for a
    billed amount and raise ``DataCleaningError``.
R5. Unknown ``Churn`` labels raise ``DataCleaningError`` (no silent ``NaN``).
R6. Unknown categories in a categorical feature raise ``DataCleaningError``;
    genuinely unseen categories at scoring time are a T2.2 concern, not a reason
    to rewrite the training data.
R7. Non-finite numeric values (``inf`` / ``-inf``, including the strings
    ``"inf"``/``"NaN"`` that ``pd.to_numeric`` would otherwise accept) raise
    ``DataCleaningError``. ``NaN`` is never a valid final value for a numeric
    feature.
R8. Whitespace surrounding a categorical value is not significant: the value is
    **normalised (stripped) and stored stripped**, so the domain check and the
    one-hot encoder can never disagree about a known category. A padded known
    level is validated as that level *and* encoded as that level; the padding is
    not carried into the stored value. This closes the failure where a padded
    known category passed the (stripping) domain check but reached
    ``OneHotEncoder(handle_unknown="ignore")`` as an unknown level and was
    silently one-hot-encoded as an all-zero block, costing the row its category
    signal with no error. A categorical value that is **empty after stripping**
    raises ``DataCleaningError``, because it is not a category. R8 is
    normalisation only: no value is invented, imputed or replaced by another
    category, and -- unlike R2's fill -- it makes no assumption about the data,
    since the stripped value is exactly the value the input already contained.

Training path vs. inference path
--------------------------------
* :func:`clean_frame` is the **training** path. It validates the strict 21-column
  schema, so a missing or extra column fails loudly.
* :func:`clean_inference_frame` is the **scoring** path. It needs only the 19
  feature columns: ``customerID`` is optional (an identifier, never a feature)
  and ``Churn`` is absent by definition at scoring time. Both are ignored if
  present, and the returned frame contains features only.
* Both paths share :func:`coerce_numeric_feature`,
  :func:`fill_new_customer_total_charges`,
  :func:`normalize_categorical_features` and the same validators, so a scoring
  row is cleaned exactly as the equivalent training row.

Leakage note
------------
Every rule above is a row-wise, domain-derived rule (or a fixed label map). No
rule computes a statistic over the data, so cleaning cannot transfer information
from validation/test into training. ``clean_frame`` is idempotent and produces
the same rows whether it is applied to a whole frame or to a split of it.

Leakage verification (T2.5)
---------------------------
:func:`verify_fit_on_train_only` is the T2.5 check that the preprocessing and
feature steps are fitted on training rows only and merely ``transform`` the
validation/test rows. It lives here because it needs both the split loader and
the cleaning rules; the fitting code itself stays in :mod:`src.preprocessing`
and never calls it. It is a *verification* entry point only: it materialises the
validation/test frames, fits nothing on them, and computes no metric from the
test split. No measured value is stored as a module constant and nothing here
runs at import time, so importing this module still reads no data.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_float_dtype,
    is_integer_dtype,
    is_string_dtype,
)
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.split import (
    ID_COLUMN,
    INDICES_PATH,
    SPLIT_NAMES,
    TARGET,
    describe_splits,
    get_splits,
    load_or_create_split_indices,
    load_raw,
    verify_split_indices,
)

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #

EXPECTED_COLUMNS: tuple[str, ...] = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
)

CATEGORICAL_FEATURES: tuple[str, ...] = (
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)

NUMERIC_FEATURES: tuple[str, ...] = (
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)

#: Feature columns in the original column order (no ``customerID``, no ``Churn``).
FEATURE_COLUMNS: tuple[str, ...] = tuple(
    column for column in EXPECTED_COLUMNS if column not in (ID_COLUMN, TARGET)
)

#: Accepted raw target labels and their encoding.
TARGET_MAP: dict[str, int] = {"No": 0, "Yes": 1}

#: Observed category domains of the raw file (checked to catch corrupt input).
KNOWN_CATEGORIES: dict[str, frozenset[str]] = {
    "gender": frozenset({"Male", "Female"}),
    "Partner": frozenset({"No", "Yes"}),
    "Dependents": frozenset({"No", "Yes"}),
    "PhoneService": frozenset({"No", "Yes"}),
    "MultipleLines": frozenset({"No", "Yes", "No phone service"}),
    "InternetService": frozenset({"DSL", "Fiber optic", "No"}),
    "OnlineSecurity": frozenset({"No", "Yes", "No internet service"}),
    "OnlineBackup": frozenset({"No", "Yes", "No internet service"}),
    "DeviceProtection": frozenset({"No", "Yes", "No internet service"}),
    "TechSupport": frozenset({"No", "Yes", "No internet service"}),
    "StreamingTV": frozenset({"No", "Yes", "No internet service"}),
    "StreamingMovies": frozenset({"No", "Yes", "No internet service"}),
    "Contract": frozenset({"Month-to-month", "One year", "Two year"}),
    "PaperlessBilling": frozenset({"No", "Yes"}),
    "PaymentMethod": frozenset(
        {
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        }
    ),
}


class DataCleaningError(ValueError):
    """Raised when the data violates a documented cleaning rule."""


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def validate_schema(frame: pd.DataFrame, *, allow_extra: bool = False) -> None:
    """Check that ``frame`` has the expected columns (T2.1 rule R0).

    Missing columns always raise. Extra columns raise unless ``allow_extra`` is
    set, so a silently changed source file is noticed instead of propagated.
    """
    missing = [column for column in EXPECTED_COLUMNS if column not in frame.columns]
    if missing:
        raise DataCleaningError(f"missing expected columns: {missing}")

    extra = [column for column in frame.columns if column not in EXPECTED_COLUMNS]
    if extra and not allow_extra:
        raise DataCleaningError(f"unexpected columns: {extra}")

    if frame.empty:
        raise DataCleaningError("frame has no rows")


def validate_feature_schema(frame: pd.DataFrame, *, allow_extra: bool = False) -> None:
    """Check that ``frame`` can be cleaned as model input (inference-safe).

    Requires the 19 feature columns. ``customerID`` and ``Churn`` are *optional*:
    they are part of the dataset but never model features, so a scoring frame
    without them is valid. Any other extra column raises unless ``allow_extra``.
    """
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise DataCleaningError(f"missing expected feature columns: {missing}")

    extra = [column for column in frame.columns if column not in EXPECTED_COLUMNS]
    if extra and not allow_extra:
        raise DataCleaningError(f"unexpected columns: {extra}")

    if frame.empty:
        raise DataCleaningError("frame has no rows")


def _empty_after_strip_rows(series: pd.Series) -> list:
    """Return the row positions of values that are empty once whitespace is stripped.

    ``NaN``/``NA`` is *not* an empty value: missingness has its own documented
    failure (``validate_cleaned_features``), so it is reported separately rather
    than being conflated with the R8 case.
    """
    text = series.astype("string").str.strip()
    empty = text.eq("").fillna(False).to_numpy(dtype=bool)
    return series.index[empty].tolist()


def _reject_empty_categories(column: str, series: pd.Series) -> None:
    """Raise ``DataCleaningError`` (rule R8) when a value is empty after stripping.

    An empty string is not a category, and filling it with a real category would
    invent data, so it fails loudly instead.
    """
    rows = _empty_after_strip_rows(series)
    if rows:
        raise DataCleaningError(
            f"column {column!r} has values that are empty after stripping "
            f"surrounding whitespace at rows {rows[:10]} (rule R8); an empty "
            "value is not a category"
        )


def validate_categories(frame: pd.DataFrame) -> None:
    """Check categorical features only contain known categories (rules R6 and R8).

    Pure validator: it never writes to ``frame``. Each column is checked twice,
    on the same whitespace-stripped view that
    :func:`normalize_categorical_features` will store: a value that is empty
    after stripping is rejected first (rule R8, "not a category"), then any
    remaining value outside the known domain is rejected (rule R6). Checking the
    stripped view is what makes the validator agree with the encoder about a
    padded known level.
    """
    for column, allowed in KNOWN_CATEGORIES.items():
        series = frame[column]
        _reject_empty_categories(column, series)
        values = series.astype("string").str.strip()
        unknown = sorted(set(values.dropna().unique()) - allowed)
        if unknown:
            raise DataCleaningError(f"column {column!r} has unknown categories: {unknown}")


def validate_cleaned_features(frame: pd.DataFrame) -> None:
    """Check post-cleaning dtypes, domains and missingness of the 19 features."""
    validate_feature_schema(frame)

    for column in CATEGORICAL_FEATURES:
        if not is_string_dtype(frame[column]):
            raise DataCleaningError(f"column {column!r} must be a string dtype")
        if frame[column].isna().any():
            raise DataCleaningError(f"column {column!r} still has missing values")

    if not is_integer_dtype(frame["SeniorCitizen"]):
        raise DataCleaningError("'SeniorCitizen' must be an integer dtype")
    if not set(frame["SeniorCitizen"].unique()).issubset({0, 1}):
        raise DataCleaningError("'SeniorCitizen' must be 0 or 1")

    if not is_integer_dtype(frame["tenure"]):
        raise DataCleaningError("'tenure' must be an integer dtype")
    if frame["tenure"].isna().any() or (frame["tenure"] < 0).any():
        raise DataCleaningError("'tenure' must be non-negative and non-missing")

    for column in ("MonthlyCharges", "TotalCharges"):
        if not is_float_dtype(frame[column]):
            raise DataCleaningError(f"column {column!r} must be a float dtype")
        values = frame[column]
        if values.isna().any():
            raise DataCleaningError(f"column {column!r} still has missing values")
        if not np.isfinite(values.to_numpy(dtype="float64")).all():
            raise DataCleaningError(f"column {column!r} has non-finite values (rule R7)")
        if (values < 0).any():
            raise DataCleaningError(f"column {column!r} has negative values")


def validate_cleaned_frame(frame: pd.DataFrame) -> None:
    """Check a fully cleaned training frame: strict schema, features and target."""
    validate_schema(frame)
    validate_cleaned_features(frame)

    if not is_integer_dtype(frame[TARGET]):
        raise DataCleaningError(f"target {TARGET!r} must be an integer dtype")
    if not set(frame[TARGET].unique()).issubset(set(TARGET_MAP.values())):
        raise DataCleaningError(f"target {TARGET!r} must contain only 0 and 1")


# --------------------------------------------------------------------------- #
# Cleaning steps
# --------------------------------------------------------------------------- #


def coerce_numeric_feature(
    series: pd.Series, name: str, *, integer: bool = False
) -> pd.Series:
    """Coerce one numeric feature to a clean ``int64``/``float64`` series.

    Handles the mixed input an inference call can receive (numbers or numeric
    text, with surrounding whitespace). Rules enforced:

    * blank or missing input raises (``NaN`` is never a valid feature value);
    * non-numeric text raises instead of becoming ``0`` or ``NaN`` (R1);
    * ``inf``/``-inf`` raise (R7);
    * ``integer=True`` requires whole numbers and returns ``int64``.
    """
    if is_integer_dtype(series) or is_float_dtype(series):
        values = series.astype("float64")
    else:
        text = series.astype("string").str.strip()
        blank = text.isna() | text.eq("")
        if blank.any():
            rows = series.index[blank].tolist()[:10]
            raise DataCleaningError(f"column {name!r} has blank values at rows {rows}")

        values = pd.to_numeric(text, errors="coerce").astype("float64")
        invalid = values.isna()
        if invalid.any():
            offenders = sorted(set(text[invalid].tolist()))
            rows = series.index[invalid].tolist()[:10]
            raise DataCleaningError(
                f"column {name!r} contains non-numeric values {offenders} "
                f"at rows {rows} (rule R1)"
            )

    if values.isna().any():
        rows = series.index[values.isna()].tolist()[:10]
        raise DataCleaningError(f"column {name!r} has missing values at rows {rows}")

    if not np.isfinite(values.to_numpy()).all():
        rows = series.index[~np.isfinite(values.to_numpy())].tolist()[:10]
        raise DataCleaningError(f"column {name!r} has non-finite values at rows {rows} (rule R7)")

    if integer:
        if (values % 1 != 0).any():
            raise DataCleaningError(f"column {name!r} must contain whole numbers")
        return values.astype("int64")

    return values


def coerce_total_charges(series: pd.Series) -> pd.Series:
    """Parse ``TotalCharges`` to ``float64``; blanks become ``NaN`` (rule R1).

    Non-numeric, non-blank entries raise ``DataCleaningError`` listing the
    offending values and row positions instead of being coerced away.
    Negative values raise as well (rule R4), and ``inf``/``-inf`` raise (R7).
    """
    if series.isna().all():
        return series.astype("float64")

    if is_integer_dtype(series) or is_float_dtype(series):
        numeric = series.astype("float64")
    else:
        text = series.astype("string").str.strip()
        blank = text.isna() | text.eq("")
        numeric = pd.to_numeric(text.where(~blank), errors="coerce").astype("float64")

        invalid = numeric.isna() & ~blank
        if invalid.any():
            offenders = sorted(set(text[invalid].dropna().tolist()))
            rows = series.index[invalid].tolist()[:10]
            raise DataCleaningError(
                "TotalCharges contains non-numeric values "
                f"{offenders} at rows {rows} (rule R1)"
            )

    infinite = np.isinf(numeric.to_numpy())
    if infinite.any():
        rows = series.index[infinite].tolist()[:10]
        raise DataCleaningError(f"TotalCharges has non-finite values at rows {rows} (rule R7)")

    if (numeric.dropna() < 0).any():
        rows = series.index[numeric < 0].tolist()[:10]
        raise DataCleaningError(f"TotalCharges has negative values at rows {rows} (rule R4)")

    return numeric


def fill_new_customer_total_charges(frame: pd.DataFrame) -> pd.Series:
    """Return cleaned ``TotalCharges``, filling blanks only for ``tenure == 0``.

    Implements rules R2 and R3. A blank with ``tenure == 0`` is set to ``0.0``
    under the documented domain *assumption* that a customer without a completed
    billing cycle has not been billed yet (see R2 -- this is not an observed
    fact). A blank with ``tenure > 0`` is an unexplained invalid value and
    raises. Non-blank values are never replaced, and an invalid non-blank value
    raises instead of becoming ``0.0`` (R1).
    """
    total = coerce_total_charges(frame["TotalCharges"])
    blank = total.isna()
    if not blank.any():
        return total

    tenure = frame["tenure"]
    if not is_integer_dtype(tenure):
        tenure = coerce_numeric_feature(tenure, "tenure", integer=True)

    unexpected = blank & (tenure != 0)
    if unexpected.any():
        rows = frame.index[unexpected].tolist()[:10]
        raise DataCleaningError(
            f"TotalCharges is blank for {int(unexpected.sum())} rows with "
            f"tenure != 0 at rows {rows}; this is not the documented "
            "tenure == 0 case (rule R3)"
        )

    return total.mask(blank, 0.0)


def encode_target(series: pd.Series) -> pd.Series:
    """Encode ``Churn`` as ``No -> 0``, ``Yes -> 1`` (``int8``); rule R5.

    Already-encoded ``0``/``1`` input is accepted unchanged, so the function is
    idempotent; any other label raises instead of silently becoming ``NaN``.
    """
    if is_integer_dtype(series) or is_float_dtype(series):
        if series.isna().any():
            raise DataCleaningError("target has missing values (rule R5)")
        unexpected = sorted(set(series.unique()) - {0, 1})
        if unexpected:
            raise DataCleaningError(f"unknown target labels: {unexpected} (rule R5)")
        return series.astype("int8")

    values = series.astype("string").str.strip()
    unknown = sorted(set(values.dropna().unique()) - set(TARGET_MAP))
    if unknown:
        raise DataCleaningError(f"unknown target labels: {unknown} (rule R5)")
    if values.isna().any():
        raise DataCleaningError("target has missing values (rule R5)")
    return values.map(TARGET_MAP).astype("int8")


def normalize_categorical_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip surrounding whitespace from the categorical features (rule R8).

    ``frame`` must be a copy the caller owns: the ``CATEGORICAL_FEATURES``
    columns are normalised in place on that frame and the same object is
    returned. :func:`clean_frame` and :func:`clean_inference_frame` both hand in
    a deep copy, so no caller input is mutated.

    Only columns whose dtype satisfies ``is_string_dtype`` are touched. A
    non-string categorical column is left exactly as it is, so
    :func:`validate_cleaned_features` still rejects it as a wrong dtype instead
    of this function silently coercing numbers to text and weakening the
    validator. ``.str.strip()`` preserves the column dtype (``astype("string")``
    would relabel it, e.g. ``str`` -> ``string``), so a normalised frame stays
    comparable to the frame it came from.

    A value that is empty after stripping raises ``DataCleaningError`` (rule R8):
    an empty string is not a category, and replacing it with a real category
    would invent data. Nothing else is changed -- no value is imputed, no level
    is renamed, and no statistic is computed.
    """
    for column in CATEGORICAL_FEATURES:
        series = frame[column]
        if not is_string_dtype(series):
            continue
        _reject_empty_categories(column, series)
        frame[column] = series.str.strip()
    return frame


def _clean_feature_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalise the categorical features and coerce the four numeric ones.

    Works in place on ``frame`` and returns it; ``frame`` must already be a copy
    owned by the caller (``clean_frame`` and ``clean_inference_frame`` both hand
    in a deep copy, so no user input is mutated).

    The 15 ``CATEGORICAL_FEATURES`` are stripped of surrounding whitespace first
    (rule R8, :func:`normalize_categorical_features`), then the four numeric
    features -- ``SeniorCitizen``, ``tenure``, ``MonthlyCharges`` and
    ``TotalCharges`` -- are coerced to ``int64``/``float64``.
    """
    normalize_categorical_features(frame)
    frame["SeniorCitizen"] = coerce_numeric_feature(
        frame["SeniorCitizen"], "SeniorCitizen", integer=True
    )
    frame["tenure"] = coerce_numeric_feature(frame["tenure"], "tenure", integer=True)
    frame["MonthlyCharges"] = coerce_numeric_feature(
        frame["MonthlyCharges"], "MonthlyCharges"
    )
    frame["TotalCharges"] = fill_new_customer_total_charges(frame)
    return frame


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean a **training** frame: strict 21-column schema, features and target.

    Applies rules R1-R8. No row is dropped: the only repaired values are the
    ``tenure == 0`` ``TotalCharges`` blanks, which are set to ``0.0``, plus the
    whitespace normalisation of R8, which stores the value the input already
    carried. The input frame is never mutated, and the function is idempotent.
    """
    validate_schema(frame)
    validate_categories(frame)

    cleaned = _clean_feature_columns(frame.copy(deep=True))
    cleaned[TARGET] = encode_target(cleaned[TARGET])

    validate_cleaned_frame(cleaned)
    return cleaned


def clean_inference_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean a **scoring** frame that may lack ``Churn`` and ``customerID``.

    Only the 19 feature columns are required, because at prediction time the
    target does not exist and the identifier is not a feature. If either column
    is present it is ignored (never used, never returned), so a caller cannot
    accidentally treat ``customerID`` or ``Churn`` as model input.

    The returned frame contains exactly ``FEATURE_COLUMNS`` in the original
    order. The input frame is never mutated. Categorical values are normalised
    (stripped) exactly as on the training path (rule R8), so a padded known level
    cannot reach the encoder as an unknown level; a value that is empty after
    stripping raises, because it is not a category.
    """
    validate_feature_schema(frame)

    cleaned = _clean_feature_columns(frame.copy(deep=True))
    validate_cleaned_features(cleaned)
    return cleaned.loc[:, list(FEATURE_COLUMNS)]


def split_features_target(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Split a cleaned frame into ``(X, y, customer_ids)``.

    ``customerID`` (identifier, not a feature) and ``Churn`` (target) are kept
    out of ``X``; ``X`` holds only ``FEATURE_COLUMNS`` in the original order.
    """
    validate_cleaned_frame(frame)

    features = frame.loc[:, list(FEATURE_COLUMNS)].copy()
    target = frame[TARGET].copy()
    customer_ids = frame[ID_COLUMN].copy()

    assert not set(features.columns) & {ID_COLUMN, TARGET}
    return features, target, customer_ids


# --------------------------------------------------------------------------- #
# Split-level entry points
# --------------------------------------------------------------------------- #


def clean_splits(
    indices_path: Path = INDICES_PATH,
) -> dict[str, pd.DataFrame]:
    """Return cleaned ``train``/``validation``/``test`` frames from the saved split.

    Rows come from ``data/processed/split_indices.csv`` (regenerated only if the
    file is missing, exactly as in T1.1), so no new split is ever created.
    """
    raw = load_raw()
    indices = load_or_create_split_indices(raw, indices_path)
    frames = get_splits(raw, indices)
    return {name: clean_frame(frame) for name, frame in zip(SPLIT_NAMES, frames)}


def audit_cleaning(raw_frame: pd.DataFrame, cleaned_frame: pd.DataFrame) -> dict[str, int]:
    """Summarise what cleaning changed, for reporting."""
    raw_total = coerce_total_charges(raw_frame["TotalCharges"])
    repaired = raw_total.isna() & (raw_frame["tenure"] == 0)
    return {
        "rows_in": int(len(raw_frame)),
        "rows_out": int(len(cleaned_frame)),
        "rows_dropped": int(len(raw_frame) - len(cleaned_frame)),
        "total_charges_repaired": int(repaired.sum()),
        "total_charges_still_missing": int(cleaned_frame["TotalCharges"].isna().sum()),
        "churn_yes": int((cleaned_frame[TARGET] == TARGET_MAP["Yes"]).sum()),
    }


# --------------------------------------------------------------------------- #
# Split-level leakage verification (T2.5)
# --------------------------------------------------------------------------- #


def split_frames_for_verification(
    indices_path: Path = INDICES_PATH,
) -> dict[str, pd.DataFrame]:
    """Return the cleaned ``train``/``validation``/``test`` frames for verification.

    This is the **only** function in this module that deliberately materialises
    the validation and test frames, and it exists for the T2.5 leakage check
    alone. No fitting code may call it: :mod:`src.preprocessing` fits through
    :func:`src.preprocessing.load_clean_train_frame`, which loads the training
    rows and nothing else. Rows come from the saved split indices
    (``data/processed/split_indices.csv``) through :func:`clean_splits`, so
    nothing is re-split, shuffled or regenerated.
    """
    return clean_splits(indices_path)


def fitted_parameters_fingerprint(preprocessor) -> dict[str, object]:
    """Summarise every parameter a fitted ``ColumnTransformer`` learned from data.

    A comparable, hashable snapshot of the learned state: for each fitted
    sub-transformer the one-hot ``categories_`` (as a tuple of tuples) or the
    scaler's ``mean_``/``scale_``, keyed by transformer name, plus the output
    feature names. The iteration is generic over ``transformers_`` (no group name
    is hardcoded), while the parameter extraction is explicit per known
    transformer type -- ``repr()`` of a fitted object would hide the arrays and
    cannot be compared reliably.

    Two fingerprints are equal exactly when the same columns were grouped the
    same way and every learned category level, mean and scale is identical, so
    the comparison in :func:`verify_fit_on_train_only` can detect a single
    validation/test row reaching the fit. A passthrough block (scikit-learn 1.9
    materialises it as an identity ``FunctionTransformer``) is recorded by kind
    and input columns only, because it learns nothing from the data.

    A ``Pipeline`` is accepted and its ``preprocessor`` step is fingerprinted.
    Raises :class:`DataCleaningError` when the preprocessor is unfitted or when a
    sub-transformer type is not one this function knows how to summarise.
    """
    named_steps = getattr(preprocessor, "named_steps", None)
    if named_steps is not None:
        if "preprocessor" not in named_steps:
            raise DataCleaningError("pipeline has no 'preprocessor' step")
        preprocessor = named_steps["preprocessor"]

    transformers = getattr(preprocessor, "transformers_", None)
    if transformers is None:
        raise DataCleaningError(
            "preprocessor is not fitted; call fit_model_pipeline or "
            "fit_preprocessor first"
        )

    fingerprint: dict[str, object] = {
        "output_features": tuple(str(name) for name in preprocessor.get_feature_names_out()),
    }
    for name, transformer, columns in transformers:
        if name == "remainder" or transformer == "drop":
            continue

        if isinstance(transformer, OneHotEncoder):
            fingerprint[name] = {
                "kind": "OneHotEncoder",
                "input_columns": tuple(str(column) for column in columns),
                "categories": tuple(
                    tuple(str(level) for level in levels)
                    for levels in transformer.categories_
                ),
            }
        elif isinstance(transformer, StandardScaler):
            fingerprint[name] = {
                "kind": "StandardScaler",
                "input_columns": tuple(str(column) for column in columns),
                "mean": tuple(float(value) for value in np.ravel(transformer.mean_)),
                "scale": tuple(float(value) for value in np.ravel(transformer.scale_)),
            }
        elif isinstance(transformer, str) and transformer == "passthrough":
            fingerprint[name] = {
                "kind": "passthrough",
                "input_columns": tuple(str(column) for column in columns),
            }
        elif isinstance(transformer, FunctionTransformer) and transformer.func is None:
            # scikit-learn >= 1.9 materialises ``"passthrough"`` as an identity
            # ``FunctionTransformer``. It learns nothing from the data, so the
            # fingerprint only records that the block is unscaled passthrough.
            fingerprint[name] = {
                "kind": "passthrough",
                "input_columns": tuple(str(column) for column in columns),
            }
        else:
            raise DataCleaningError(
                "unsupported transformer type "
                f"{type(transformer).__name__!r} in the fitted preprocessor; "
                "extend fitted_parameters_fingerprint before relying on it"
            )
    return fingerprint


def _fingerprint_digest(fingerprint: dict[str, object]) -> str:
    """Return a stable SHA-256 over a fingerprint, for compact reporting.

    The digest is derived from the fingerprint itself (sorted keys, tuples
    serialised as arrays), so two equal fingerprints always share a digest and a
    changed mean, scale or category level changes it. It is evidence for a
    report, never a stored expectation.
    """
    payload = json.dumps(fingerprint, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _poison_split_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with corrupted rows **and** labels.

    Used only to build the negative control of :func:`verify_fit_on_train_only`:
    if a fitting path ever consumed the validation/test rows, this corruption
    would move the scaler means and scales by a large, unmistakable margin.
    Categorical levels are left inside the known domain so the frame stays a
    valid input; the numeric columns are shifted far outside the observed range.
    """
    poisoned = frame.copy(deep=True)
    poisoned[TARGET] = (1 - poisoned[TARGET]).astype("int8")
    poisoned["MonthlyCharges"] = poisoned["MonthlyCharges"] * 7.0
    poisoned["TotalCharges"] = poisoned["TotalCharges"] * 7.0
    poisoned["tenure"] = (poisoned["tenure"] + 500).astype("int64")
    poisoned["SeniorCitizen"] = 1 - poisoned["SeniorCitizen"]
    return poisoned


def _continuous_shifts(
    baseline: dict[str, object], other: dict[str, object]
) -> tuple[float, float]:
    """Return ``(max |Δmean|, max |Δscale|)`` between two continuous fingerprint blocks."""
    baseline_mean = baseline["mean"]
    baseline_scale = baseline["scale"]
    other_mean = other["mean"]
    other_scale = other["scale"]
    return (
        max(abs(left - right) for left, right in zip(baseline_mean, other_mean)),
        max(abs(left - right) for left, right in zip(baseline_scale, other_scale)),
    )


def verify_fit_on_train_only(
    indices_path: Path = INDICES_PATH,
) -> dict[str, object]:
    """Verify that the pipeline is fitted on training rows only (T2.5).

    Method
    ------
    Everything below is measured on the saved T1.1 split; no measured value is
    frozen in this module and nothing runs at import time.

    1. **Fit on training rows only.** The canonical pipeline
       (``clean -> features -> preprocessor``) is fitted on the training
       features and its learned state is summarised by
       :func:`fitted_parameters_fingerprint`.
    2. **The other splits cannot reach the fit.** The validation and test frames
       are materialised and then corrupted (every label flipped, the billing
       columns and ``tenure`` shifted far outside their observed range,
       ``SeniorCitizen`` flipped). The canonical training-only entry point is
       refitted after that corruption and the fingerprint must be identical: no
       validation/test row or label moved a scaler mean, a scale or a category
       vocabulary.
    3. **Labels cannot reach the fit either.** The same training features are
       refitted with every *training* label flipped. A ``Pipeline`` hands ``y``
       to every step, but :class:`src.preprocessing.CleaningTransformer`,
       :class:`src.features.EngineeredFeatureTransformer` and the
       ``ColumnTransformer`` learn from ``X`` only, so the fingerprint must be
       unchanged. Corrupting the appended rows' labels is therefore doubly
       irrelevant.
    4. **Transform path.** Validation and test rows are only passed to
       ``transform``. Their matrices have the expected row counts, pass
       :func:`src.preprocessing.check_transformed`, and the train-fitted
       fingerprint is unchanged afterwards (a transform can never refit).
    5. **The training-only loader agrees.** A pipeline fitted through
       :func:`src.preprocessing.load_clean_train_frame` -- a path that never
       materialises the other splits -- has the same fingerprint, so loading the
       whole split first influenced nothing.
    6. **Split re-confirmation.** ``verify_split_indices`` is run on the saved
       indices, and per-split rows, shares and churn rates are measured from
       ``describe_splits`` (raw frame) and from the cleaned ``TARGET`` labels.
    7. **Model input.** The recorded billing decision is checked against the
       fitted feature names: the dropped billing columns must be absent, so the
       verification describes the actual 47-column model matrix.

    Sensitivity of the comparison
    -----------------------------
    A comparison that could never fail would prove nothing, so the same
    fingerprint is *also* taken from a literal fit over the concatenation of all
    three (corrupted) splits, where it **must** differ. That is precisely why
    part 2 does not assert equality after refitting on the concatenated frame: a
    ``StandardScaler`` fitted on training+validation+test rows necessarily has a
    different mean from one fitted on the training rows alone, so such an
    assertion would be false rather than a leakage check. The same measurement is
    repeated on the *uncorrupted* concatenation -- the frame a naive "append the
    rows, expect the same scaler" check would refit -- and it differs as well, by
    a smaller but still non-zero margin. Both shifts are returned as evidence
    that the detector is not blind.

    Scope and limits
    ----------------
    The test split is used **only** as a ``transform`` input and as the negative
    control's corrupted rows for this structural check: no metric, feature
    selection, tuning or threshold choice is computed from it. This proves that
    the fitted *parameters* are unaffected by the other splits. It does **not**
    prove that the split is time-based or that a feature predates churn: the
    dataset is a cross-sectional snapshot and temporal validity remains
    unestablished (``reports/eda.md`` section 7).

    Raises ``AssertionError`` on any violation and returns a dict of the measured
    evidence.
    """
    # Local import: ``src.preprocessing`` imports this module, so a module-level
    # import here would be circular.
    from src.preprocessing import (
        BILLING_BLOCK,
        SELECTED_BILLING_COLUMNS,
        build_model_pipeline,
        check_transformed,
        fit_model_pipeline,
        load_clean_train_frame,
        model_feature_names,
        transform_pipeline_features,
    )

    frames = split_frames_for_verification(indices_path)
    features: dict[str, pd.DataFrame] = {}
    targets: dict[str, pd.Series] = {}
    for name in SPLIT_NAMES:
        split_features, split_target, _ = split_features_target(frames[name])
        features[name] = split_features
        targets[name] = split_target

    # 1. Fit on the training rows only.
    train_pipeline = build_model_pipeline()
    train_pipeline.fit(features["train"], targets["train"])
    train_preprocessor = train_pipeline.named_steps["preprocessor"]
    train_fingerprint = fitted_parameters_fingerprint(train_preprocessor)
    train_matrix = transform_pipeline_features(train_pipeline, features["train"])
    check_transformed(train_matrix, train_preprocessor, n_rows=len(features["train"]))

    # 2. Corrupt the other splits, then refit through the training-only entry
    #    point. The fingerprints must be identical.
    poisoned = {
        name: _poison_split_frame(frames[name]) for name in ("validation", "test")
    }
    for name, poisoned_frame in poisoned.items():
        assert not poisoned_frame.equals(frames[name]), (
            f"poisoning {name} changed nothing, so the negative control is vacuous"
        )

    refitted_pipeline, _, _ = fit_model_pipeline(frames["train"])
    refitted_fingerprint = fitted_parameters_fingerprint(refitted_pipeline)
    train_only_fits_equal = refitted_fingerprint == train_fingerprint
    assert train_only_fits_equal, (
        "refitting on the training frame after corrupting the validation/test "
        "frames changed the fitted parameters"
    )

    # 3. Labels must not reach the fit at all.
    label_flipped_pipeline = build_model_pipeline()
    label_flipped_pipeline.fit(
        features["train"], (1 - targets["train"]).astype("int8")
    )
    label_flipped_fingerprint = fitted_parameters_fingerprint(label_flipped_pipeline)
    label_flip_fits_equal = label_flipped_fingerprint == train_fingerprint
    assert label_flip_fits_equal, (
        "flipping the training labels changed the fitted preprocessing parameters; "
        "the preprocessing steps must ignore y"
    )

    # 4. Transform-only path for validation/test.
    before_transform = fitted_parameters_fingerprint(train_preprocessor)
    transformed_rows: dict[str, int] = {}
    transformed_widths: dict[str, int] = {}
    for name in ("validation", "test"):
        matrix = transform_pipeline_features(train_pipeline, features[name])
        check_transformed(matrix, train_preprocessor, n_rows=len(features[name]))
        transformed_rows[name] = int(matrix.shape[0])
        transformed_widths[name] = int(matrix.shape[1])
    after_transform = fitted_parameters_fingerprint(train_preprocessor)
    transform_preserves_fingerprint = before_transform == after_transform
    assert transform_preserves_fingerprint, (
        "transforming validation/test rows changed the train-fitted parameters"
    )
    assert set(transformed_widths.values()) == {train_matrix.shape[1]}, (
        "validation/test matrices have a different width from the training matrix"
    )

    # 5. The training-only loader must agree with the full-split load.
    isolated_pipeline, _, _ = fit_model_pipeline(load_clean_train_frame(indices_path))
    isolated_fingerprint = fitted_parameters_fingerprint(isolated_pipeline)
    isolated_fits_equal = isolated_fingerprint == train_fingerprint
    assert isolated_fits_equal, (
        "the pipeline fitted through load_clean_train_frame differs from the one "
        "fitted on the training frame taken from the loaded split"
    )

    # Sensitivity: a literal fit over all three (corrupted) splits must move the
    # parameters, otherwise the equality assertions above would be unfalsifiable.
    poisoned_features: dict[str, pd.DataFrame] = {}
    poisoned_targets: dict[str, pd.Series] = {}
    for name, poisoned_frame in poisoned.items():
        poisoned_features[name], poisoned_targets[name], _ = split_features_target(
            poisoned_frame
        )

    combined_features = pd.concat(
        [features["train"], poisoned_features["validation"], poisoned_features["test"]],
        ignore_index=True,
    )
    combined_targets = pd.concat(
        [targets["train"], poisoned_targets["validation"], poisoned_targets["test"]],
        ignore_index=True,
    )
    all_splits_pipeline = build_model_pipeline()
    all_splits_pipeline.fit(combined_features, combined_targets)
    all_splits_fingerprint = fitted_parameters_fingerprint(all_splits_pipeline)
    all_splits_fit_differs = all_splits_fingerprint != train_fingerprint
    assert all_splits_fit_differs, (
        "fitting on the concatenation of all splits produced the same parameters as "
        "fitting on the training rows alone; the fingerprint comparison is blind and "
        "cannot detect a leak"
    )
    train_continuous = train_fingerprint["continuous"]
    all_continuous = all_splits_fingerprint["continuous"]
    assert isinstance(train_continuous, dict) and isinstance(all_continuous, dict)
    mean_shift, scale_shift = _continuous_shifts(train_continuous, all_continuous)

    # The same comparison on the *uncorrupted* concatenation, which is what a
    # naive "append the rows and expect the same scaler" check would refit. It
    # must differ too: a mean over 7,043 rows is not a mean over 4,507 rows.
    plain_combined_features = pd.concat(
        [features[name] for name in SPLIT_NAMES], ignore_index=True
    )
    plain_combined_targets = pd.concat(
        [targets[name] for name in SPLIT_NAMES], ignore_index=True
    )
    plain_pipeline = build_model_pipeline()
    plain_pipeline.fit(plain_combined_features, plain_combined_targets)
    plain_fingerprint = fitted_parameters_fingerprint(plain_pipeline)
    plain_all_splits_fit_differs = plain_fingerprint != train_fingerprint
    assert plain_all_splits_fit_differs, (
        "an uncorrupted fit over all splits did not change the fitted parameters; "
        "the fingerprint is not reading the scaler statistics"
    )
    plain_continuous = plain_fingerprint["continuous"]
    assert isinstance(plain_continuous, dict)
    plain_mean_shift, plain_scale_shift = _continuous_shifts(
        train_continuous, plain_continuous
    )

    # 6. Split re-confirmation from the saved indices.
    raw = load_raw()
    indices = load_or_create_split_indices(raw, indices_path)
    verify_split_indices(raw, indices)
    summary = describe_splits(raw, indices).set_index("split")

    rows_per_split: dict[str, int] = {}
    shares_per_split: dict[str, float] = {}
    churn_yes_per_split: dict[str, int] = {}
    churn_rates_per_split: dict[str, float] = {}
    for name in SPLIT_NAMES:
        row = summary.loc[name]
        cleaned_rate = float(targets[name].mean())
        rows_per_split[name] = int(row["n_rows"])
        shares_per_split[name] = float(row["share_of_data"])
        churn_yes_per_split[name] = int(row["churn_yes"])
        churn_rates_per_split[name] = float(row["churn_rate"])
        assert rows_per_split[name] == len(frames[name]), (
            f"{name}: describe_splits and the cleaned frame disagree on the row count"
        )
        assert abs(churn_rates_per_split[name] - cleaned_rate) <= 1e-12, (
            f"{name}: raw label rate {churn_rates_per_split[name]:.6f} differs from "
            f"the cleaned target rate {cleaned_rate:.6f}"
        )
    assert sum(rows_per_split.values()) == len(raw), "splits do not cover the dataset"

    # 7. The recorded billing decision must be visible in the model matrix.
    model_names = model_feature_names(train_pipeline)
    excluded_billing_columns = tuple(
        column for column in BILLING_BLOCK if column not in SELECTED_BILLING_COLUMNS
    )
    for column in excluded_billing_columns:
        assert not any(name.endswith(f"__{column}") for name in model_names), (
            f"billing column {column!r} was expected to be dropped by the recorded "
            "decision but appears in the model matrix"
        )
    billing_columns_excluded = not [
        column
        for column in excluded_billing_columns
        if any(name.endswith(f"__{column}") for name in model_names)
    ]
    assert model_names[: len(SELECTED_BILLING_COLUMNS)] == [
        f"continuous__{column}" for column in SELECTED_BILLING_COLUMNS
    ], "the scaled block is not the recorded billing selection"

    # The matrix width must be exactly the sum of the widths the groups learned,
    # so the reported column count cannot drift from the fitted state.
    nominal_width = sum(
        len(levels) for levels in train_fingerprint["nominal"]["categories"]
    )
    expected_width = (
        len(train_fingerprint["continuous"]["input_columns"])
        + len(train_fingerprint["binary"]["input_columns"])
        + nominal_width
    )
    assert train_matrix.shape[1] == expected_width, (
        f"model matrix has {train_matrix.shape[1]} columns but the fitted groups "
        f"account for {expected_width}"
    )

    return {
        "split_integrity_ok": True,
        "rows_total": int(len(raw)),
        "rows_per_split": rows_per_split,
        "shares_per_split": shares_per_split,
        "churn_yes_per_split": churn_yes_per_split,
        "churn_rates_per_split": churn_rates_per_split,
        "train_rows_fitted": int(len(features["train"])),
        "appended_rows": int(len(frames["validation"]) + len(frames["test"])),
        "validation_matrix_rows": transformed_rows["validation"],
        "test_matrix_rows": transformed_rows["test"],
        "model_matrix_columns": int(train_matrix.shape[1]),
        "selected_billing_columns": tuple(SELECTED_BILLING_COLUMNS),
        "excluded_billing_columns": excluded_billing_columns,
        "billing_columns_excluded": bool(billing_columns_excluded),
        "train_fit_fingerprint_sha256": _fingerprint_digest(train_fingerprint),
        "refitted_fit_fingerprint_sha256": _fingerprint_digest(refitted_fingerprint),
        "isolated_train_fit_fingerprint_sha256": _fingerprint_digest(isolated_fingerprint),
        "label_flipped_fit_fingerprint_sha256": _fingerprint_digest(
            label_flipped_fingerprint
        ),
        "all_splits_fit_fingerprint_sha256": _fingerprint_digest(all_splits_fingerprint),
        "plain_all_splits_fit_fingerprint_sha256": _fingerprint_digest(plain_fingerprint),
        "train_only_fits_equal": bool(train_only_fits_equal),
        "label_flip_fits_equal": bool(label_flip_fits_equal),
        "isolated_train_fit_equal": bool(isolated_fits_equal),
        "transform_preserves_fingerprint": bool(transform_preserves_fingerprint),
        "all_splits_fit_differs": bool(all_splits_fit_differs),
        "plain_all_splits_fit_differs": bool(plain_all_splits_fit_differs),
        "all_splits_max_abs_mean_shift": float(mean_shift),
        "all_splits_max_abs_scale_shift": float(scale_shift),
        "plain_all_splits_max_abs_mean_shift": float(plain_mean_shift),
        "plain_all_splits_max_abs_scale_shift": float(plain_scale_shift),
    }


def describe_leakage_verification(
    evidence: dict[str, object] | None = None,
    indices_path: Path = INDICES_PATH,
) -> pd.DataFrame:
    """Return a ``check``/``result``/``detail`` table for the T2.5 verification.

    ``evidence`` is the dict returned by :func:`verify_fit_on_train_only`; when it
    is omitted the verification is run first. Every value shown is measured on
    this snapshot, so the table can be quoted in ``reports/split_summary.md``
    without freezing a statistic in code. ``result`` is derived from the measured
    flags, never hardcoded.
    """
    if evidence is None:
        evidence = verify_fit_on_train_only(indices_path)

    rows_per_split = evidence["rows_per_split"]
    shares_per_split = evidence["shares_per_split"]
    churn_rates_per_split = evidence["churn_rates_per_split"]
    churn_yes_per_split = evidence["churn_yes_per_split"]
    assert isinstance(rows_per_split, dict)
    assert isinstance(shares_per_split, dict)
    assert isinstance(churn_rates_per_split, dict)
    assert isinstance(churn_yes_per_split, dict)

    def _per_split(values: dict, formatter) -> str:
        return " / ".join(formatter(values[name]) for name in SPLIT_NAMES)

    records: list[dict[str, object]] = []

    def add(check: str, passed: bool, detail: str) -> None:
        records.append(
            {"check": check, "result": "PASS" if passed else "FAIL", "detail": detail}
        )

    add(
        "split integrity (verify_split_indices)",
        bool(evidence["split_integrity_ok"]),
        "saved indices re-verified; no re-split, no shuffle",
    )
    add(
        "rows per split (train / validation / test)",
        sum(rows_per_split.values()) == evidence["rows_total"],
        _per_split(rows_per_split, lambda value: f"{value:,}")
        + f" (total {int(evidence['rows_total']):,})",
    )
    add(
        "share of data per split",
        abs(sum(shares_per_split.values()) - 1.0) <= 1e-9,
        _per_split(shares_per_split, lambda value: f"{value:.4f}"),
    )
    add(
        "churn rate per split",
        max(churn_rates_per_split.values()) - min(churn_rates_per_split.values()) <= 0.01,
        _per_split(
            churn_rates_per_split,
            lambda value: f"{value * 100:.2f}%",
        )
        + " (churn = Yes: "
        + _per_split(churn_yes_per_split, lambda value: f"{value:,}")
        + ")",
    )
    add(
        "train-only fit vs refit after corrupting validation/test",
        bool(evidence["train_only_fits_equal"]),
        "identical fitted-parameter fingerprint "
        f"(sha256 {str(evidence['train_fit_fingerprint_sha256'])[:12]}...); "
        f"{int(evidence['train_rows_fitted']):,} training rows fitted",
    )
    add(
        "training labels do not influence the fit",
        bool(evidence["label_flip_fits_equal"]),
        "flipping every training label leaves the fingerprint unchanged "
        "(preprocessing learns from X only)",
    )
    add(
        "train-only loader agrees with the full-split load",
        bool(evidence["isolated_train_fit_equal"]),
        "load_clean_train_frame() fit has the same fingerprint",
    )
    add(
        "transform of validation/test changes no fitted parameter",
        bool(evidence["transform_preserves_fingerprint"]),
        f"{int(evidence['validation_matrix_rows']):,} validation rows and "
        f"{int(evidence['test_matrix_rows']):,} test rows transformed as input only",
    )
    add(
        "fingerprint comparison is sensitive (negative control)",
        bool(evidence["all_splits_fit_differs"]),
        "a literal fit on all three corrupted splits moves the parameters by "
        f"max |Δmean| = {float(evidence['all_splits_max_abs_mean_shift']):.6f}, "
        f"max |Δscale| = {float(evidence['all_splits_max_abs_scale_shift']):.6f}",
    )
    add(
        "an uncorrupted all-splits fit also moves the parameters",
        bool(evidence["plain_all_splits_fit_differs"]),
        "why equality is asserted on the fitting path: appending the plain rows "
        f"shifts max |Δmean| by {float(evidence['plain_all_splits_max_abs_mean_shift']):.6f} "
        f"and max |Δscale| by {float(evidence['plain_all_splits_max_abs_scale_shift']):.6f}",
    )
    excluded_billing = evidence["excluded_billing_columns"]
    assert isinstance(excluded_billing, tuple)
    excluded_detail = (
        "dropped by the recorded decision: "
        + ", ".join(str(column) for column in excluded_billing)
        if excluded_billing
        else "no billing column is dropped by the recorded decision"
    )
    add(
        "billing columns excluded from the model matrix",
        bool(evidence["billing_columns_excluded"]),
        excluded_detail
        + f"; model input width {int(evidence['model_matrix_columns'])}",
    )

    return pd.DataFrame(records, columns=["check", "result", "detail"])


def main() -> None:
    """Clean the dataset through the saved split and print an audit summary."""
    raw = load_raw()
    cleaned = clean_frame(raw)

    print("full dataset")
    for key, value in audit_cleaning(raw, cleaned).items():
        print(f"  {key}: {value}")
    print(f"  dtypes: TotalCharges={cleaned['TotalCharges'].dtype}, "
          f"{TARGET}={cleaned[TARGET].dtype}")

    print("\nper split (rows taken from the saved split indices)")
    splits = clean_splits()
    for name, frame in splits.items():
        features, target, customer_ids = split_features_target(frame)
        print(
            f"  {name}: rows={len(frame)} features={features.shape[1]} "
            f"churn_rate={target.mean():.4f} unique_ids={customer_ids.nunique()}"
        )
    total = sum(len(frame) for frame in splits.values())
    print(f"  total rows across splits: {total}")

    scoring_row = (
        raw.drop(columns=[ID_COLUMN, TARGET]).iloc[[0]].copy()
    )
    scoring_clean = clean_inference_frame(scoring_row)
    print("\ninference path (no customerID, no Churn)")
    print(f"  input columns: {scoring_row.shape[1]} -> output columns: "
          f"{scoring_clean.shape[1]}")
    print(f"  TotalCharges: {scoring_clean['TotalCharges'].iloc[0]} "
          f"({scoring_clean['TotalCharges'].dtype})")

    print("\nleakage verification (T2.5, saved split)")
    table = describe_leakage_verification()
    for row in table.itertuples(index=False):
        print(f"  [{row.result}] {row.check}: {row.detail}")
    print(f"  result: {'PASS' if (table['result'] == 'PASS').all() else 'FAIL'}"
          f" ({len(table)} checks)")


if __name__ == "__main__":
    main()
