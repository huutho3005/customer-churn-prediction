"""Categorical and numerical transformations for the churn model (T2.2).

Scope
-----
This module defines *how each feature is transformed*, and nothing else. It does
not create new features (T2.3), does not build the final end-to-end pipeline
(T2.4), and does not train a model (Phase 3).

Feature groups
--------------
Every one of the 19 model features from :mod:`src.data` belongs to exactly one
group (the assertion at import time enforces this):

``CONTINUOUS_FEATURES`` -- ``tenure``, ``MonthlyCharges``, ``TotalCharges``
    Genuinely numeric, unbounded quantities measured on very different scales
    (months vs. dollars). ``StandardScaler`` is applied so that distance- and
    coefficient-based models are not dominated by ``TotalCharges`` (range
    ~0-8,685) while ``tenure`` stays in months (0-72). Scaling is fitted on the
    training split only; a scaler is invertible and keeps the ordering of values,
    so it cannot distort a monotone relationship.

``BINARY_FEATURES`` -- ``SeniorCitizen``
    Already encoded ``0``/``1`` in the raw file. It is passed through **unscaled**
    on purpose: scaling a 0/1 indicator would turn it into a z-score whose value
    depends on the training prevalence, making the coefficient ("senior vs.
    non-senior") harder to read. It is *not* sent through ``OneHotEncoder``
    either, because the column is numeric in the source and re-encoding it would
    hide the fact that it is a boolean flag.

``NOMINAL_FEATURES`` -- the 15 remaining text columns
    Unordered categories (``Contract``, ``PaymentMethod``, ...), including the
    ``Yes``/``No`` service flags. All are handled by one consistent rule --
    ``OneHotEncoder(handle_unknown="ignore")`` -- rather than mixing 0/1 mapping
    for some and one-hot for others. For a two-level column the one-hot result
    is the same information as a 0/1 mapping, so nothing is lost, and a single
    rule is easier to audit. ``drop="first"`` is **not** used: dropping a
    reference level makes the encoding depend on which level happens to be
    absent from the training split, and it silently changes the meaning of the
    remaining columns.

Service sentinel categories
---------------------------
``MultipleLines`` uses ``"No phone service"`` and the six internet add-on
columns use ``"No internet service"``. These are **kept as their own one-hot
categories**, never merged into ``"No"``. They are not missing values and not
synonyms for "the customer declined the add-on": they mean the customer cannot
have the add-on at all because they do not subscribe to the prerequisite
service. Merging them would claim that a customer without phone service made the
same choice as one who declined voicemail, and would erase a real group (1,526
customers have no internet service, 682 no phone service). Keeping them also
means the encoder learns one column per observed sentinel level, so the
distinction survives to the model.

Excluded columns
----------------
``customerID`` is a unique identifier: it carries no generalisable signal and
would let a model memorise rows, so it is never a feature. ``Churn`` is the
target and is returned separately as ``y``. Both are excluded by construction,
because the preprocessor only ever receives the 19 feature columns and
``remainder="drop"`` discards anything else.

Fit-on-train, transform-elsewhere
---------------------------------
* :func:`build_preprocessor` returns a **new, unfitted** ``ColumnTransformer``.
  Nothing is fitted at import time and no module-level fitted state exists.
* :func:`fit_preprocessor` fits on training features only.
* :func:`transform_features` / :func:`transform_inference` only *transform*; they
  never refit. A transform call cannot change ``categories_``, ``mean_`` or
  ``scale_``, so validation/test rows and labels cannot influence the fitted
  parameters (leakage guard, re-verified in T2.5).
* :func:`load_clean_train_frame` reads the saved split indices and keeps **only**
  the training rows, so a training workflow never even loads validation/test.

Cloneable and CV-compatible
---------------------------
Everything returned here is a plain scikit-learn estimator: no fitted object is
cached in a module global, no lambda or local function is used as a transformer
(``sklearn.base.clone`` and ``pickle`` both work), and ``get_feature_names_out``
is available. The preprocessor can therefore be dropped into a ``Pipeline`` and
cross-validated, where it is refitted inside each fold on that fold's training
part only. Transformed matrices are returned to the caller and are **never**
written to disk: a globally transformed dataset would leak validation folds.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    DataCleaningError,
    clean_frame,
    clean_inference_frame,
    split_features_target,
)
from src.split import (
    INDICES_PATH,
    SPLIT_NAMES,
    TARGET,
    get_splits,
    load_or_create_split_indices,
    load_raw,
)

# --------------------------------------------------------------------------- #
# Feature groups
# --------------------------------------------------------------------------- #

#: Continuous quantities -> ``StandardScaler``.
CONTINUOUS_FEATURES: tuple[str, ...] = ("tenure", "MonthlyCharges", "TotalCharges")

#: Already 0/1 in the source data -> passthrough (not scaled, not one-hot).
BINARY_FEATURES: tuple[str, ...] = ("SeniorCitizen",)

#: Unordered text categories -> ``OneHotEncoder``.
NOMINAL_FEATURES: tuple[str, ...] = CATEGORICAL_FEATURES

#: Categories that mean "prerequisite service absent"; kept as their own levels.
SENTINEL_CATEGORIES: dict[str, tuple[str, ...]] = {
    "MultipleLines": ("No phone service",),
    "OnlineSecurity": ("No internet service",),
    "OnlineBackup": ("No internet service",),
    "DeviceProtection": ("No internet service",),
    "TechSupport": ("No internet service",),
    "StreamingTV": ("No internet service",),
    "StreamingMovies": ("No internet service",),
}

#: Transformer output order, also the order of the output columns.
TRANSFORMER_ORDER: tuple[str, ...] = ("continuous", "binary", "nominal")

_GROUPED = CONTINUOUS_FEATURES + BINARY_FEATURES + NOMINAL_FEATURES
assert sorted(_GROUPED) == sorted(FEATURE_COLUMNS), (
    "feature groups must partition FEATURE_COLUMNS exactly"
)
assert len(set(_GROUPED)) == len(_GROUPED), "a feature appears in two groups"
assert not set(_GROUPED) & {"customerID", TARGET}, "id/target must not be a feature"


# --------------------------------------------------------------------------- #
# Preprocessor construction
# --------------------------------------------------------------------------- #


def build_preprocessor() -> ColumnTransformer:
    """Return a fresh, **unfitted** ``ColumnTransformer`` for the 19 features.

    Output order is fixed (``TRANSFORMER_ORDER``) and the result is dense
    ``float64``, so downstream code gets one predictable matrix. Every call
    returns an independent object that can be cloned, fitted and pickled.
    """
    return ColumnTransformer(
        transformers=[
            ("continuous", StandardScaler(), list(CONTINUOUS_FEATURES)),
            ("binary", "passthrough", list(BINARY_FEATURES)),
            (
                "nominal",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                list(NOMINAL_FEATURES),
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def build_pipeline(estimator=None) -> Pipeline:
    """Return ``Pipeline([("preprocessor", build_preprocessor())])``.

    Passing ``estimator`` appends it as the final step, which is the shape T2.4 /
    Phase 3 need. The pipeline is unfitted and CV-safe: refitting it in each fold
    refits the scaler and the encoder on that fold only.
    """
    steps = [("preprocessor", build_preprocessor())]
    if estimator is not None:
        steps.append(("model", estimator))
    return Pipeline(steps)


# --------------------------------------------------------------------------- #
# Fitting and transforming
# --------------------------------------------------------------------------- #


def fit_preprocessor(
    train_features: pd.DataFrame,
    preprocessor: ColumnTransformer | None = None,
) -> ColumnTransformer:
    """Fit ``preprocessor`` on **training features only** and return it.

    ``train_features`` must be a cleaned feature frame (19 columns, no
    ``customerID``, no ``Churn``) -- use :func:`load_clean_train_frame` or
    :func:`src.data.clean_frame` + :func:`src.data.split_features_target`.
    Passing validation/test rows here would leak their distribution into the
    scaler and the category vocabulary, so this function only ever sees what the
    caller hands it and the caller must hand it training rows.
    """
    missing = [column for column in FEATURE_COLUMNS if column not in train_features.columns]
    if missing:
        raise DataCleaningError(f"missing expected feature columns: {missing}")

    extras = [column for column in train_features.columns if column not in FEATURE_COLUMNS]
    if extras:
        raise DataCleaningError(
            f"preprocessor must receive feature columns only, got extra: {extras}"
        )
    if train_features.empty:
        raise DataCleaningError("training features are empty")

    preprocessor = build_preprocessor() if preprocessor is None else clone(preprocessor)
    preprocessor.fit(train_features)
    return preprocessor


def transform_features(
    preprocessor: ColumnTransformer, features: pd.DataFrame
) -> np.ndarray:
    """Transform cleaned feature rows **without refitting**.

    Raises if ``preprocessor`` is unfitted, so a transform can never silently
    double as a fit. The returned matrix is dense ``float64``; it is not saved.
    """
    if not hasattr(preprocessor, "transformers_"):
        raise DataCleaningError("preprocessor is not fitted; call fit_preprocessor first")

    extras = [column for column in features.columns if column not in FEATURE_COLUMNS]
    if extras:
        raise DataCleaningError(
            f"preprocessor must receive feature columns only, got extra: {extras}"
        )

    matrix = preprocessor.transform(features)
    return np.asarray(matrix, dtype=np.float64)


def transform_inference(
    preprocessor: ColumnTransformer, frame: pd.DataFrame
) -> np.ndarray:
    """Clean a raw scoring frame and transform it with an already-fitted model input.

    Reuses :func:`src.data.clean_inference_frame`, so inference rows go through
    exactly the same cleaning rules as training rows, and the frame may omit
    ``customerID`` and ``Churn``. Categories never seen during training are
    ignored by the encoder (they produce an all-zero block), which keeps the
    output shape identical to training.
    """
    features = clean_inference_frame(frame)
    return transform_features(preprocessor, features)


def fit_transform_train(
    train_frame: pd.DataFrame,
    preprocessor: ColumnTransformer | None = None,
) -> tuple[np.ndarray, pd.Series, ColumnTransformer]:
    """Clean the training frame, split features/target, fit and transform.

    Returns ``(X_train, y_train, fitted_preprocessor)``. Only the training frame
    is used, so no validation/test information reaches the fitted parameters.
    """
    cleaned = clean_frame(train_frame)
    features, target, _ = split_features_target(cleaned)
    fitted = fit_preprocessor(features, preprocessor)
    return transform_features(fitted, features), target, fitted


# --------------------------------------------------------------------------- #
# Verification helpers
# --------------------------------------------------------------------------- #


def feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return output column names in a deterministic order."""
    return [str(name) for name in preprocessor.get_feature_names_out()]


def check_transformed(
    matrix: np.ndarray,
    preprocessor: ColumnTransformer,
    *,
    n_rows: int | None = None,
) -> None:
    """Assert shape, dtype, finite values and column/name consistency.

    Catches the failure modes that silently break a model: an unexpected number
    of columns, a sparse/object matrix, ``NaN`` from a failed coercion, or ``inf``
    from a division by a zero-variance feature.
    """
    names = feature_names(preprocessor)
    if matrix.ndim != 2:
        raise AssertionError(f"expected a 2-D matrix, got shape {matrix.shape}")
    if matrix.shape[1] != len(names):
        raise AssertionError(
            f"matrix has {matrix.shape[1]} columns but {len(names)} feature names"
        )
    if n_rows is not None and matrix.shape[0] != n_rows:
        raise AssertionError(f"expected {n_rows} rows, got {matrix.shape[0]}")
    if matrix.dtype != np.float64:
        raise AssertionError(f"expected float64 output, got {matrix.dtype}")
    if not np.isfinite(matrix).all():
        raise AssertionError("transformed matrix contains NaN or infinite values")


def describe_preprocessor(preprocessor: ColumnTransformer) -> pd.DataFrame:
    """Per-transformer summary of input columns and output column count."""
    names = feature_names(preprocessor)
    rows = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "remainder" or transformer == "drop":
            continue
        prefix = f"{name}__"
        rows.append(
            {
                "transformer": name,
                "inputs": len(columns),
                "input_columns": ", ".join(str(c) for c in columns),
                "outputs": sum(1 for n in names if n.startswith(prefix)),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Train-only data access
# --------------------------------------------------------------------------- #


def load_clean_train_frame(indices_path: Path = INDICES_PATH) -> pd.DataFrame:
    """Return the cleaned **training** frame only, from the saved split indices.

    Validation and test rows are never materialised here, so a training workflow
    cannot accidentally look at them. No new split is created.
    """
    raw = load_raw()
    indices = load_or_create_split_indices(raw, indices_path)
    train = get_splits(raw, indices)[SPLIT_NAMES.index("train")]
    return clean_frame(train)


def main() -> None:
    """Fit on the training split only and report the transformed shape."""
    train = load_clean_train_frame()
    X, y, preprocessor = fit_transform_train(train)

    print(describe_preprocessor(preprocessor)[["transformer", "inputs", "outputs"]].to_string(index=False))
    print(f"\ninput features: {len(FEATURE_COLUMNS)}")
    print(f"training rows: {len(X)}")
    print(f"output matrix: {X.shape[0]} x {X.shape[1]} ({X.dtype})")
    print(f"target: {y.shape[0]} rows, churn rate {y.mean():.4f}")
    print(f"continuous scaled on {len(CONTINUOUS_FEATURES)} columns, "
          f"binary passthrough {len(BINARY_FEATURES)}, "
          f"nominal one-hot {len(NOMINAL_FEATURES)}")
    check_transformed(X, preprocessor, n_rows=len(train))
    print("checks: dense float64, finite values, names match columns -> OK")


if __name__ == "__main__":
    main()
