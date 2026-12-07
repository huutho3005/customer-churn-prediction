"""Preprocessing, feature wiring and the canonical model pipeline (T2.2 / T2.4).

Scope
-----
This module defines *how each feature is transformed* (T2.2) and assembles the
end-to-end, scikit-learn-compatible pipeline that turns a raw customer row into a
model matrix (T2.4). It trains no production model (Phase 3), reads no validation
or test rows and never writes a transformed dataset to disk.

Two pipelines, two purposes
---------------------------
* :func:`build_pipeline` is the **T2.2 baseline**: a single ``preprocessor`` step
  over the 19 cleaned columns of :mod:`src.data`, with no cleaning step and no
  engineered features. It is kept exactly as it was so the T2.2 contract and its
  tests stay valid.
* :func:`build_model_pipeline` is the **canonical Phase 3+ pipeline**. Its steps
  are ``clean -> features -> preprocessor``, optionally followed by ``model``:

  1. ``clean`` -- :class:`CleaningTransformer`, a *stateless* wrapper around
     :func:`src.data.clean_inference_frame`. It accepts either a raw customer
     frame (``customerID`` and ``Churn`` optional, ``TotalCharges`` possibly blank
     text for ``tenure == 0``) or an already-cleaned 19-column feature frame, and
     returns exactly the 19 cleaned feature columns. Both paths apply the same
     cleaning rules, so they produce the same matrix for the same rows, and the
     step is idempotent on cleaned input.
  2. ``features`` -- :class:`src.features.EngineeredFeatureTransformer`, stateless,
     19 -> 23 columns.
  3. ``preprocessor`` -- :func:`build_engineered_preprocessor`, a
     ``ColumnTransformer`` over the *selected* engineered columns (see "Billing
     column selection (T2.4)" below).
  4. ``model`` -- optional; appended only when an estimator is supplied.

Feature groups (19-column T2.2 preprocessor)
-------------------------------------------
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
target and is returned separately as ``y``. Both are excluded by construction:
the T2.2 preprocessor only ever receives the 19 feature columns, the T2.4
pipeline starts with a cleaning step that drops both if present, and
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
is available. Both pipelines can therefore be cross-validated, where they are
refitted inside each fold on that fold's training part only. Transformed matrices
are returned to the caller and are **never** written to disk: a globally
transformed dataset would leak validation folds.

Engineered feature groups (T2.4)
--------------------------------
The 23 engineered columns of :mod:`src.features` are partitioned into three
groups, and the import-time assertion enforces that the groups cover **exactly**
the selected input columns (no missing column, no duplicate, no id/target):

``continuous`` -- the selected billing block (:data:`SELECTED_BILLING_COLUMNS`)
    ``tenure`` plus the admitted billing columns, standardised with
    ``StandardScaler`` for the same reason as in T2.2: the columns are unbounded
    and measured on very different scales (months vs. dollars). The group is the
    *selected* billing block only: a billing column the T2.4 decision dropped is
    not an input at all, so it never reaches the model matrix.

``binary`` -- ``SeniorCitizen``, ``new_customer_flag``, ``autopay_flag``,
``addon_count``
    Passed through **unscaled**, for the T2.2 ``SeniorCitizen`` rationale: these
    are already-meaningful integer indicators, and scaling them would make each
    value depend on the training prevalence, turning "senior vs. non-senior" or
    "one more add-on" into a z-score. ``addon_count`` is a bounded 0-6 count, not
    a 0/1 flag, but it shares the property that matters here -- its unit is
    already interpretable -- so it stays in the same unscaled block. They are not
    one-hot encoded either: the columns are integers in the source and re-encoding
    them would hide the fact that they are boolean/ordinal.

``nominal`` -- the 15 text columns
    Handled by one consistent ``OneHotEncoder(handle_unknown="ignore")`` rule, as
    in T2.2, with the sentinel levels preserved as their own categories.

Runtime note on unseen categories
---------------------------------
``handle_unknown="ignore"`` would give an unseen level an all-zero block, but in
the full pipeline it never gets that far: :func:`src.features.add_engineered_features`
validates the known categorical domain first (rule R6 of :mod:`src.data`) and
raises :class:`src.data.DataCleaningError`. That guard belongs to T2.3 and is
deliberately not bypassed here -- an unknown level is surfaced, not silently
absorbed. The encoder setting still matters when the preprocessor is used
directly, and it keeps a failed transform from changing any fitted parameter.

Billing column selection (T2.4)
-------------------------------
:mod:`src.features` flags ``implied_avg_price`` as a near-duplicate of
``MonthlyCharges`` (the measured Pearson on the training split is recorded in
``reports/eda.md`` section 7.6 and re-computed by ``tests/test_features.py``) and
explicitly defers the column choice to this task. High pairwise correlation is
**not** by itself a reason to drop a feature, so the choice is settled
empirically rather than by a correlation threshold. The value is deliberately not
repeated here: a measurement belongs to the evidence, not to the code.

* Candidates (:data:`BILLING_CANDIDATES`): ``all_billing`` (``tenure``,
  ``MonthlyCharges``, ``TotalCharges``, ``implied_avg_price``),
  ``drop_total_charges`` (``tenure``, ``MonthlyCharges``,
  ``implied_avg_price``), ``drop_monthly_charges`` (``tenure``,
  ``TotalCharges``, ``implied_avg_price``), ``drop_implied_avg_price``
  (``tenure``, ``MonthlyCharges``, ``TotalCharges``) and ``lean`` (``tenure``,
  ``MonthlyCharges``).
* Method: :func:`billing_column_experiment` runs **training-only**, shuffled
  ``StratifiedKFold`` cross-validation (5 folds, ``random_state=42``) of the full
  model pipeline with a fixed ``LogisticRegression(max_iter=1000,
  random_state=42)`` and ``scoring="roc_auc"``. It takes the training frame as an
  argument and never loads a split itself.
* Rule (:func:`select_billing_columns`): the highest mean CV ROC-AUC wins, but a
  configuration with more input columns must beat a leaner one by **more than**
  :data:`BILLING_SELECTION_TOLERANCE` (0.001) to be preferred; remaining ties
  break by candidate name. The tolerance exists because a difference that small
  is not evidence of a real advantage on a few thousand training rows, and the
  leaner input is cheaper to maintain and less collinear.
* Recorded decision: :data:`SELECTED_BILLING_COLUMNS`, which is also the default
  of :func:`build_model_pipeline`.
* **Consequence of the recorded decision:** ``implied_avg_price`` and
  ``TotalCharges`` are **not** inputs to the canonical model. The engineered
  ``implied_avg_price`` is still defined, documented and tested in
  :mod:`src.features`, but under the selected configuration the preprocessor's
  ``remainder="drop"`` discards it (and ``TotalCharges``) before the model
  matrix. The three engineered flags that remain -- ``new_customer_flag``,
  ``autopay_flag`` and ``addon_count`` -- are passed through unscaled. This is
  the empirical answer to the collinearity question T2.3 deferred, not a
  retraction of that feature's availability argument.
* **The rule's resolution is coarser than the measurement.** The tolerance
  (:data:`BILLING_SELECTION_TOLERANCE`, 0.001) is deliberately smaller than the
  fold-to-fold spread of the CV estimate (a standard deviation near 0.01 over
  five folds), so a candidate whose mean differs only within that noise cannot
  displace a leaner one. The rule therefore reads: **the leanest configuration
  wins unless a richer one shows a difference larger than 0.001.** That is a
  parsimony choice made explicit on purpose, not a claim that the lean input is
  measurably more accurate; the measured means must never be reported as
  evidence that dropping columns improved performance.
* **Scope of the evidence.** The comparison used one fixed linear estimator
  (:class:`~sklearn.linear_model.LogisticRegression`) so that the test isolates
  the input columns. A tree-based model in Phase 3 could exploit
  ``TotalCharges`` or ``implied_avg_price`` differently, so if such a model
  needs them the choice may be revisited **with training-only CV or validation
  evidence only** -- never the test split -- and the revision recorded here.
  Note also that comparing five candidates on the same folds is itself a mild
  model-selection step over that evidence, so the small differences should not
  be over-read.
* **The numbers are not frozen in this module.** No CV score, mean or correlation
  is stored as a constant and no import-time assertion measures data: a statistic
  describes one snapshot, never an invariant (AGENTS.md). The table is reproduced
  by ``tests/test_pipeline.py`` from the same training rows.
* The **test split was never used** and the **validation split was not used
  either**: the decision comes from training-only CV, so no held-out row
  influenced it. The choice is retrospective classification on a static snapshot;
  it makes no temporal or prospective claim (``reports/eda.md`` section 7).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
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
from src.features import (
    ALL_FEATURE_COLUMNS,
    FEATURE_NAMES,
    EngineeredFeatureTransformer,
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
# Engineered feature groups and the billing decision (T2.4)
# --------------------------------------------------------------------------- #

#: Columns passed through **unscaled** by the engineered preprocessor.
ENGINEERED_BINARY_FEATURES: tuple[str, ...] = (
    "SeniorCitizen",
    "new_customer_flag",
    "autopay_flag",
    "addon_count",
)

#: Unordered text categories -> ``OneHotEncoder`` (same 15 columns as T2.2).
ENGINEERED_NOMINAL_FEATURES: tuple[str, ...] = CATEGORICAL_FEATURES

#: The columns whose inclusion is the T2.4 decision, in canonical column order.
BILLING_BLOCK: tuple[str, ...] = (
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "implied_avg_price",
)

#: Documented candidate billing configurations, in canonical column order.
#:
#: ``tenure`` appears in every candidate: it is the only continuous source column
#: that is not part of the near-duplicate pair, and removing it would remove the
#: customer-lifetime signal rather than resolve a collinearity.
BILLING_CANDIDATES: dict[str, tuple[str, ...]] = {
    "all_billing": ("tenure", "MonthlyCharges", "TotalCharges", "implied_avg_price"),
    "drop_total_charges": ("tenure", "MonthlyCharges", "implied_avg_price"),
    "drop_monthly_charges": ("tenure", "TotalCharges", "implied_avg_price"),
    "drop_implied_avg_price": ("tenure", "MonthlyCharges", "TotalCharges"),
    "lean": ("tenure", "MonthlyCharges"),
}

#: A richer configuration must beat a leaner one by **more than** this much mean
#: CV ROC-AUC to be preferred. A rule parameter, not a measured score: it is the
#: smallest difference this project is willing to call an advantage on one
#: training snapshot.
BILLING_SELECTION_TOLERANCE: float = 0.001

#: The recorded T2.4 decision: the billing block the canonical pipeline receives.
#: Selected by :func:`select_billing_columns` with training-only 5-fold CV; the
#: measured table lives in ``tests/test_pipeline.py`` and ``reports/``, never here.
SELECTED_BILLING_COLUMNS: tuple[str, ...] = BILLING_CANDIDATES["lean"]

for _candidate_name, _candidate_columns in BILLING_CANDIDATES.items():
    assert _candidate_columns, f"candidate {_candidate_name} is empty"
    assert len(set(_candidate_columns)) == len(_candidate_columns), (
        f"candidate {_candidate_name} repeats a column"
    )
    assert set(_candidate_columns) <= set(BILLING_BLOCK), (
        f"candidate {_candidate_name} cites a non-billing column"
    )
    assert "tenure" in _candidate_columns, f"candidate {_candidate_name} drops tenure"
    assert _candidate_columns == tuple(
        column for column in BILLING_BLOCK if column in _candidate_columns
    ), f"candidate {_candidate_name} is not in canonical column order"
del _candidate_name, _candidate_columns

assert SELECTED_BILLING_COLUMNS in BILLING_CANDIDATES.values(), (
    "SELECTED_BILLING_COLUMNS must be one of the documented candidates"
)
_DROPPED_BILLING = set(BILLING_BLOCK) - set(SELECTED_BILLING_COLUMNS)
_ENGINEERED_GROUPED = (
    SELECTED_BILLING_COLUMNS + ENGINEERED_BINARY_FEATURES + ENGINEERED_NOMINAL_FEATURES
)
assert len(set(_ENGINEERED_GROUPED)) == len(_ENGINEERED_GROUPED), (
    "an engineered feature appears in two groups"
)
assert set(_ENGINEERED_GROUPED) == set(ALL_FEATURE_COLUMNS) - _DROPPED_BILLING, (
    "engineered feature groups must partition the selected input columns exactly"
)
assert not set(_ENGINEERED_GROUPED) & {"customerID", TARGET}, (
    "id/target must not be a feature"
)
assert set(ALL_FEATURE_COLUMNS) - set(BILLING_BLOCK) == set(
    ENGINEERED_BINARY_FEATURES + ENGINEERED_NOMINAL_FEATURES
), "a non-billing engineered column is missing from the groups"
# Engineered names are disjoint from the 19 source names, and no engineered name
# may shadow a text column: a collision would silently merge two groups.
assert not set(FEATURE_NAMES) & set(FEATURE_COLUMNS), (
    "an engineered name collides with a source column"
)
assert not set(FEATURE_NAMES) & set(ENGINEERED_NOMINAL_FEATURES), (
    "an engineered name collides with a text column"
)
# The unscaled block is exactly ``SeniorCitizen`` plus every engineered flag;
# ``implied_avg_price`` is the one engineered column that is a billing column, so
# it belongs to the scaled block when it is selected.
assert set(ENGINEERED_BINARY_FEATURES) == {"SeniorCitizen"} | (
    set(FEATURE_NAMES) - {"implied_avg_price"}
), "the unscaled passthrough block must hold SeniorCitizen and every flag"
del _DROPPED_BILLING, _ENGINEERED_GROUPED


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
    """Return the **T2.2 baseline** ``Pipeline([("preprocessor", ...)])``.

    This is the 19-column baseline kept for the T2.2 contract: no cleaning step
    and no engineered features. The canonical Phase 3+ pipeline is
    :func:`build_model_pipeline` (``clean -> features -> preprocessor``).

    Passing ``estimator`` appends it as the final step. The pipeline is unfitted
    and CV-safe: refitting it in each fold refits the scaler and the encoder on
    that fold only.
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
# T2.4: cleaning step and the canonical model pipeline
# --------------------------------------------------------------------------- #


class CleaningTransformer(BaseEstimator, TransformerMixin):
    """Stateless pipeline step that cleans a raw or already-cleaned frame.

    It delegates to :func:`src.data.clean_inference_frame`, so the scoring path of
    the dataset is applied to *every* row a model sees: ``customerID`` and
    ``Churn`` are dropped if present, ``TotalCharges`` text (including the blank
    field of a ``tenure == 0`` customer) is parsed and repaired by the documented
    R1/R2 rules, and the output is always exactly the 19 feature columns.

    ``fit`` records nothing: there is no learned parameter, so fitting on one
    frame and transforming another cannot move information between them. The step
    is idempotent -- transforming its own output returns the same frame -- which
    is why the pipeline accepts raw and cleaned input interchangeably.
    """

    def fit(self, X, y=None):
        """Return ``self``; nothing is computed or stored from the data."""
        return self

    def transform(self, X):
        """Clean ``X`` (no refit, no mutation of the caller's frame)."""
        return clean_inference_frame(X)

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Return the 19 cleaned feature column names in their source order."""
        return list(FEATURE_COLUMNS)


def _resolve_billing_columns(
    billing_columns: tuple[str, ...] | list[str] | None = None,
) -> tuple[str, ...]:
    """Validate a billing configuration and return it in canonical column order.

    ``None`` means "use the recorded decision" (:data:`SELECTED_BILLING_COLUMNS`).
    Reordering into :data:`BILLING_BLOCK` order keeps the output column order
    stable no matter how the caller ordered the argument, so two configurations
    that differ only in argument order cannot produce differently ordered
    matrices.
    """
    if billing_columns is None:
        return SELECTED_BILLING_COLUMNS

    columns = tuple(billing_columns)
    if not columns:
        raise DataCleaningError("billing_columns must not be empty")
    if len(set(columns)) != len(columns):
        raise DataCleaningError(f"duplicate billing columns: {list(columns)}")

    unknown = [column for column in columns if column not in BILLING_BLOCK]
    if unknown:
        raise DataCleaningError(
            f"billing_columns must be a subset of {list(BILLING_BLOCK)}, got unknown: {unknown}"
        )
    if "tenure" not in columns:
        raise DataCleaningError(
            "billing_columns must include 'tenure'; it is the customer-lifetime "
            "signal, not a near-duplicate billing column"
        )
    return tuple(column for column in BILLING_BLOCK if column in columns)


def build_engineered_preprocessor(
    billing_columns: tuple[str, ...] | list[str] | None = None,
) -> ColumnTransformer:
    """Return a fresh, **unfitted** ``ColumnTransformer`` over the 23 columns.

    The three groups (documented in the module docstring) cover exactly the
    selected input columns: the selected billing block is scaled, the integer
    indicators/count are passed through unscaled, and the 15 text columns are
    one-hot encoded with the sentinels kept as their own levels.
    ``remainder="drop"`` discards anything else, so a stray ``customerID`` or
    ``Churn`` column can never reach the model even if a caller forgets to strip
    it, and ``sparse_threshold=0.0`` guarantees a dense ``float64`` matrix.
    """
    selected = _resolve_billing_columns(billing_columns)
    return ColumnTransformer(
        transformers=[
            ("continuous", StandardScaler(), list(selected)),
            ("binary", "passthrough", list(ENGINEERED_BINARY_FEATURES)),
            (
                "nominal",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                list(ENGINEERED_NOMINAL_FEATURES),
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )


def build_model_pipeline(
    estimator=None,
    *,
    billing_columns: tuple[str, ...] | list[str] | None = None,
) -> Pipeline:
    """Return the canonical, **unfitted** ``clean -> features -> preprocessor`` pipeline.

    ``billing_columns=None`` uses the recorded T2.4 decision
    (:data:`SELECTED_BILLING_COLUMNS`); any candidate from
    :data:`BILLING_CANDIDATES` can be passed explicitly, which is what
    :func:`billing_column_experiment` does. ``estimator`` appends a final
    ``model`` step.

    The pipeline accepts a raw customer frame or an already-cleaned 19-column
    frame (see :class:`CleaningTransformer`). Nothing is fitted here, so the same
    object can be cloned and refitted inside each cross-validation fold without
    carrying state between folds.
    """
    steps = [
        ("clean", CleaningTransformer()),
        ("features", EngineeredFeatureTransformer()),
        ("preprocessor", build_engineered_preprocessor(billing_columns)),
    ]
    if estimator is not None:
        steps.append(("model", estimator))
    return Pipeline(steps)


def training_features_and_target(
    train_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned **training** frame into 19 features and the target.

    The strict 21-column training schema is required (``customerID`` and
    ``Churn`` present) and re-validated by :func:`src.data.clean_frame`, which is
    idempotent. This is the only door through which :func:`fit_model_pipeline`
    and :func:`billing_column_experiment` obtain ``y``, so a caller has to hand in
    training rows explicitly; neither function loads a split on its own.
    """
    cleaned = clean_frame(train_frame)
    features, target, _ = split_features_target(cleaned)
    return features, target


def fit_model_pipeline(
    train_frame: pd.DataFrame,
    estimator=None,
    *,
    billing_columns: tuple[str, ...] | list[str] | None = None,
) -> tuple[Pipeline, np.ndarray, pd.Series]:
    """Fit the canonical pipeline on **training rows only**.

    Returns ``(pipeline, X_train, y_train)`` where ``X_train`` is the dense
    ``float64`` matrix the model step receives. Only ``train_frame`` is read;
    validation and test rows are never loaded here, so the scaler, the encoder
    vocabulary and (if given) the estimator are fitted on training data alone.
    """
    features, target = training_features_and_target(train_frame)
    pipeline = build_model_pipeline(estimator, billing_columns=billing_columns)
    pipeline.fit(features, target)
    matrix = transform_pipeline_features(pipeline, features)
    return pipeline, matrix, target


def transform_pipeline_features(pipeline: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Transform a frame with a **fitted** model pipeline, stopping before ``model``.

    The frame may be raw (``customerID``/``Churn`` present, ``TotalCharges``
    text) or already cleaned; the ``clean`` step makes both paths equivalent.
    Raises if the pipeline is unfitted, so a transform can never silently double
    as a fit. The returned matrix is dense ``float64`` and is not written to disk.
    """
    if not isinstance(pipeline, Pipeline):
        raise DataCleaningError(
            f"pipeline must be a sklearn Pipeline, got {type(pipeline).__name__}"
        )
    if "preprocessor" not in pipeline.named_steps:
        raise DataCleaningError("pipeline has no 'preprocessor' step")
    if not hasattr(pipeline.named_steps["preprocessor"], "transformers_"):
        raise DataCleaningError("pipeline is not fitted; call fit_model_pipeline first")

    steps = pipeline.steps[:-1] if pipeline.steps[-1][0] == "model" else pipeline.steps
    transformed = frame
    for _, step in steps:
        transformed = step.transform(transformed)
    return np.asarray(transformed, dtype=np.float64)


def transform_pipeline_inference(pipeline: Pipeline, frame: pd.DataFrame) -> np.ndarray:
    """Transform a raw scoring frame through a fitted pipeline (no refit).

    Same mechanics as :func:`transform_pipeline_features`; the separate name marks
    the scoring use case. One behaviour worth stating plainly: an *unseen*
    categorical level is caught by the T2.3 feature step, which validates the
    known domain (rule R6 of :mod:`src.data`) and raises ``DataCleaningError``, so
    it never silently reaches ``OneHotEncoder(handle_unknown="ignore")``. The
    encoder still ignores unknown levels if the preprocessor is used directly, and
    either way a failed transform changes no fitted parameter.
    """
    return transform_pipeline_features(pipeline, frame)


def model_feature_names(pipeline: Pipeline) -> list[str]:
    """Return the model input column names of a fitted model pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    if not hasattr(preprocessor, "transformers_"):
        raise DataCleaningError("pipeline is not fitted; call fit_model_pipeline first")
    return [str(name) for name in preprocessor.get_feature_names_out()]


# --------------------------------------------------------------------------- #
# Billing column experiment (training-only CV)
# --------------------------------------------------------------------------- #


def _default_estimator(random_state: int) -> LogisticRegression:
    """The fixed, deliberately simple estimator used for the billing comparison.

    A linear model is chosen so the comparison isolates the *input columns*: a
    flexible learner could exploit a redundant column in a way that depends on
    this particular snapshot. The factory returns a new instance per call, so no
    fitted or mutable estimator is shared at module level.
    """
    return LogisticRegression(max_iter=1000, random_state=random_state)


def billing_column_experiment(
    train_frame: pd.DataFrame,
    *,
    cv: int = 5,
    scoring: str = "roc_auc",
    random_state: int = 42,
) -> pd.DataFrame:
    """Cross-validate each billing candidate on **training rows only**.

    One row per candidate from :data:`BILLING_CANDIDATES`, with the candidate
    name, its columns, the number of input columns, the width of the resulting
    model matrix, and the mean/std of the CV score.

    ``StratifiedKFold(shuffle=True, random_state=42)`` is used so folds are
    reproducible and keep the churn rate. The frame is supplied by the caller:
    this function never calls ``load_raw``/``get_splits``/
    ``load_or_create_split_indices`` and therefore cannot reach the validation or
    test split. Scores are returned, never stored: a CV score describes one
    snapshot and must not become a source constant.
    """
    if cv < 2:
        raise DataCleaningError(f"cv must be at least 2, got {cv}")

    features, target = training_features_and_target(train_frame)
    engineered = EngineeredFeatureTransformer().transform(features)
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    rows = []
    for candidate, columns in BILLING_CANDIDATES.items():
        # Width of the matrix a model would receive. Measured from a real
        # preprocessor fitted on the training rows only, so the reported column
        # count cannot drift from the groups. This fit contributes the *shape*
        # only; no fitted statistic of it enters a score.
        preprocessor = build_engineered_preprocessor(columns).fit(engineered)
        n_features = len(preprocessor.get_feature_names_out())

        pipeline = build_model_pipeline(
            _default_estimator(random_state), billing_columns=columns
        )
        scores = cross_val_score(
            pipeline,
            features,
            target,
            cv=splitter,
            scoring=scoring,
            error_score="raise",
        )
        rows.append(
            {
                "candidate": candidate,
                "columns": ", ".join(columns),
                "n_input_columns": len(columns),
                "n_features": n_features,
                "mean_score": float(np.mean(scores)),
                "std_score": float(np.std(scores)),
            }
        )

    return pd.DataFrame(
        rows,
        columns=[
            "candidate",
            "columns",
            "n_input_columns",
            "n_features",
            "mean_score",
            "std_score",
        ],
    )


def select_from_experiment(experiment: pd.DataFrame) -> str:
    """Apply the documented selection rule to a :func:`billing_column_experiment` table.

    Rule: the highest mean CV score wins, but a configuration with more input
    columns is only preferred when it beats a leaner one by **more than**
    :data:`BILLING_SELECTION_TOLERANCE`. Practically: keep every candidate within
    the tolerance of the best mean, then take the fewest input columns, then the
    first candidate name in lexicographic order. Ties are therefore resolved
    without randomness, and a tiny score difference never buys extra columns.
    """
    required = {"candidate", "n_input_columns", "mean_score"}
    missing = sorted(required - set(experiment.columns))
    if missing:
        raise DataCleaningError(f"experiment table is missing columns: {missing}")
    if experiment.empty:
        raise DataCleaningError("experiment table is empty")

    best = float(experiment["mean_score"].max())
    threshold = best - BILLING_SELECTION_TOLERANCE
    eligible = experiment.loc[experiment["mean_score"] >= threshold]
    # ``kind="stable"`` plus an explicit column order keeps the result independent
    # of the input row order: the smallest input set wins, then the earliest name.
    ordered = eligible.sort_values(["n_input_columns", "candidate"], kind="stable")
    return str(ordered.iloc[0]["candidate"])


def select_billing_columns(
    train_frame: pd.DataFrame,
    *,
    cv: int = 5,
    scoring: str = "roc_auc",
    random_state: int = 42,
) -> str:
    """Return the candidate name chosen by the documented rule (training-only CV).

    Thin, reproducible wrapper: :func:`billing_column_experiment` plus
    :func:`select_from_experiment`. It takes the training frame as an argument and
    loads no split itself, so the validation and test rows cannot influence the
    choice.
    """
    experiment = billing_column_experiment(
        train_frame, cv=cv, scoring=scoring, random_state=random_state
    )
    return select_from_experiment(experiment)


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

    print(describe_preprocessor(preprocessor)[["transformer", "inputs", "outputs"]].to_string(
        index=False
    ))
    print(f"\ninput features: {len(FEATURE_COLUMNS)}")
    print(f"training rows: {len(X)}")
    print(f"output matrix: {X.shape[0]} x {X.shape[1]} ({X.dtype})")
    print(f"target: {y.shape[0]} rows, churn rate {y.mean():.4f}")
    print(f"continuous scaled on {len(CONTINUOUS_FEATURES)} columns, "
          f"binary passthrough {len(BINARY_FEATURES)}, "
          f"nominal one-hot {len(NOMINAL_FEATURES)}")
    check_transformed(X, preprocessor, n_rows=len(train))
    print("checks: dense float64, finite values, names match columns -> OK")

    print("\ncanonical model pipeline (T2.4)")
    model_pipeline, model_matrix, model_target = fit_model_pipeline(train)
    print(f"  steps: {' -> '.join(name for name, _ in model_pipeline.steps)}")
    print(f"  billing columns: {', '.join(SELECTED_BILLING_COLUMNS)}")
    print(f"  model matrix: {model_matrix.shape[0]} x {model_matrix.shape[1]} "
          f"({model_matrix.dtype})")
    check_transformed(
        model_matrix,
        model_pipeline.named_steps["preprocessor"],
        n_rows=len(train),
    )
    print(f"  target: {model_target.shape[0]} rows, churn rate {model_target.mean():.4f}")
    print("  checks: dense float64, finite values, names match columns -> OK")


if __name__ == "__main__":
    main()
