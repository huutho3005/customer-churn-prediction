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

Training path vs. inference path
--------------------------------
* :func:`clean_frame` is the **training** path. It validates the strict 21-column
  schema, so a missing or extra column fails loudly.
* :func:`clean_inference_frame` is the **scoring** path. It needs only the 19
  feature columns: ``customerID`` is optional (an identifier, never a feature)
  and ``Churn`` is absent by definition at scoring time. Both are ignored if
  present, and the returned frame contains features only.
* Both paths share :func:`coerce_numeric_feature`,
  :func:`fill_new_customer_total_charges` and the same validators, so a scoring
  row is cleaned exactly as the equivalent training row.

Leakage note
------------
Every rule above is a row-wise, domain-derived rule (or a fixed label map). No
rule computes a statistic over the data, so cleaning cannot transfer information
from validation/test into training. ``clean_frame`` is idempotent and produces
the same rows whether it is applied to a whole frame or to a split of it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import (
    is_float_dtype,
    is_integer_dtype,
    is_string_dtype,
)

from src.split import (
    ID_COLUMN,
    INDICES_PATH,
    SPLIT_NAMES,
    TARGET,
    get_splits,
    load_or_create_split_indices,
    load_raw,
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


def validate_categories(frame: pd.DataFrame) -> None:
    """Check categorical features only contain known categories (rule R6)."""
    for column, allowed in KNOWN_CATEGORIES.items():
        values = frame[column].astype("string").str.strip()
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


def _clean_feature_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce the four numeric features in place on ``frame`` and return it.

    ``frame`` must already be a copy owned by the caller; ``clean_frame`` and
    ``clean_inference_frame`` both hand in a deep copy, so no user input is
    mutated.
    """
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

    Applies rules R1-R7. No row is dropped: the only repaired values are the
    ``tenure == 0`` ``TotalCharges`` blanks, which are set to ``0.0``. The input
    frame is never mutated, and the function is idempotent.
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
    order. The input frame is never mutated.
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


if __name__ == "__main__":
    main()
