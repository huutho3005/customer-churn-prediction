"""Feature importance for the fitted churn models (T4.3).

Purpose
-------
T4.1 fixed how a churn model is measured, T4.2 selected a decision threshold and
designated **one** candidate for the final evaluation (T4.4). This module answers
the question those two leave open: **which columns does the fitted model actually
use, and how much of its ranking rests on each one?** It writes
``reports/feature_importance.md`` and the per-encoded-column evidence table
``reports/feature_importance.csv``.

Two model-appropriate methods, not one universal score
------------------------------------------------------
A single importance number does not exist. Each method below answers a different
question, and each is only meaningful for the model class it fits:

1. **Signed coefficients of the linear model.** The designated candidate
   (``tuned_logistic_regression`` under T4.2's pre-specified rule) is a logistic
   regression, i.e. one additive function of the 45 preprocessed columns. Its
   coefficients are *exactly* the model: the predicted log-odds is a sum of
   ``coefficient_j * x_j``, so a coefficient is the model's own contribution, not
   an approximation of it. There is nothing to sample and nothing to refit. The
   **sign convention** is stated once and used everywhere:

   * **positive coefficient = the encoded column pushes the predicted churn
     probability up** (it raises the log-odds of ``Churn = 1``, which is the
     positive class of the pipeline);
   * **negative = it pushes the predicted probability down.**

   The scale is **not** uniform across the encoded column set: the continuous
   billing block (``tenure``, ``MonthlyCharges``) is standardised by the training
   split's ``StandardScaler``, so those coefficients are per training standard
   deviation, while the binary flags and the one-hot levels are 0/1 indicators,
   so those coefficients are per level. A coefficient magnitude is therefore
   **scale-dependent and comparable only within one encoded column set** -- it is
   not a common currency, and this module does not pretend to rank columns on
   one.

2. **Permutation importance for the two tuned tree families**, computed with
   :func:`sklearn.inspection.permutation_importance`,
   ``scoring="average_precision"`` (the project's headline ranking metric),
   ``n_repeats=10`` and ``random_state=42``, **on the 1,127 validation rows**.
   The quantity is the drop in out-of-sample average precision when one encoded
   column's values are shuffled: it asks "how much of this model's *ranking of
   unseen customers* rests on this column?", which is the question a reader of a
   churn model actually has. It is measured out-of-sample on purpose -- see
   "Why not impurity importance" below.

   The **model-native** ``feature_importances_`` (mean impurity decrease) is also
   reported for the same two models, **for contrast only**. It is in-sample (it
   is computed from the training rows the trees were grown on) and it is biased
   toward high-cardinality and continuous columns, because a column with many
   distinct split points offers more opportunities to reduce impurity even when
   it carries no more information. Where the two disagree, the permutation column
   is the one this report reads.

Why permutation is measured on validation, not read from the model's own gain
-----------------------------------------------------------------------------
Impurity importance is a property of how the trees were *grown*, not of how well
they *rank*. On a 4,507-row training set a tree can lower impurity by memorising
noise, and a continuous column with 4,507 candidate split points is offered more
of those chances than a two-level one-hot column. Measuring the drop in average
precision on the validation rows removes both problems: the labels there were
never used to grow the trees, so a column only scores highly if destroying it
damages the ranking of *unseen* customers. That is also why the same permutation
procedure is applied to the linear model as a cross-check: it puts the two model
classes on one yardstick (a validation average-precision drop) without claiming
the coefficient and the drop are the same quantity.

Aggregation back to source columns
----------------------------------
The model matrix is one-hot encoded, so a single source column such as
``Contract`` owns several encoded columns (``nominal__Contract_Month-to-month``,
``nominal__Contract_One year``, ``nominal__Contract_Two year``). The readable
top-N tables aggregate **every encoded column back to its source column** by
matching the encoded name against the documented input columns:

* the ``ColumnTransformer`` group prefix (``continuous__`` / ``binary__`` /
  ``nominal__``) is stripped, and
* the remaining text is matched to the **longest** input column that equals it or
  is followed by ``_`` (so ``nominal__PaymentMethod_Credit card (automatic)`` ->
  ``PaymentMethod``).

The aggregation rule is then fixed and stated in the report: the aggregated
importance is the **sum** of the per-encoded-column importances (a permutation
drop is additive in the information destroyed, and summing keeps the total
attributable to the source column visible), the direction of a signed column is
the sign of the **sum of its signed coefficients**, and a source column whose
encoded columns disagree in sign is flagged ``mixed_sign`` -- in that case the
signed sum is a net direction, not a statement that every level points the same
way. The raw per-encoded-column values stay available in
``reports/feature_importance.csv`` so the aggregation can be audited.

Correlated columns split the credit (required caveat)
-----------------------------------------------------
``implied_avg_price`` is a near-duplicate of ``MonthlyCharges``
(``reports/eda.md`` section 7.6) and this project deliberately **keeps** admitted
features rather than dropping them on a correlation threshold; the column
combination was settled empirically on training-only CV (``src/preprocessing.py``
T2.4). Permutation importance inherits that decision: when two columns carry the
same information, shuffling one leaves the other intact, so the model barely
loses accuracy and the credit is split arbitrarily between them -- a genuinely
useful column can look unimportant because its information is duplicated
elsewhere. The numbers below are therefore a description of **this fitted model
on this sample**, not a ranking of business levers.

No causal reading (required)
----------------------------
A large importance does **not** mean that intervening on that column would change
churn. The dataset is a cross-sectional snapshot: no signup, snapshot or churn
date exists, so no column is verified to be recorded before the churn event (0 of
8 availability hypotheses verified, ``reports/eda.md`` section 7). Everything here
is **retrospective association within one fitted model** -- a statement about
which columns this model's ranking rests on, not a causal effect and **not a
forecast** of future churn. Nothing in this module may be read as "column X
causes churn" or "changing X would reduce churn".

No test-set use
---------------
This module never calls ``load_raw``, ``get_splits``,
``load_or_create_split_indices``, ``split_frames_for_verification``,
``clean_splits`` or ``describe_splits``. It reads the training rows through
:func:`src.preprocessing.load_clean_train_frame` and the validation rows through
:func:`src.modeling.load_validation_frame`, exactly like ``src/evaluation.py`` and
``src/threshold.py``, and ``tests/test_importance.py`` enforces that on the source
with an AST guard. T4.4 owns the single, final test evaluation.

No frozen statistics
--------------------
No importance, score, rank or coefficient is stored in this module and nothing at
import time reads or measures data. The module-level constants are **names and
rule parameters only** (which method belongs to which model class, the
aggregation rule, ``TOP_N``, the permutation repeat count and the seed), and
there is **no module-level float at all**. Measured values live in the report and
the CSV and are re-derived by the tests. The import-time assertions below are
structural (names, orders, prefix unambiguity), never measurements.

Reproducibility
---------------
Both artifacts are byte-identical on re-run: no timestamp, six decimals for every
float, ``\\n`` line endings, and a fixed row order (documented model order, then
method order, then source column, then encoded feature). ``random_state=42`` is
passed to every randomised step.

Standing limitation
-------------------
One 1,127-row validation fold and one fit per model: the permutation values are a
single noisy estimate with no confidence interval, and the ``n_repeats`` spread is
reported only as a within-column stability indicator. The tuned hyperparameters
carry the T3.5 selection optimism documented in ``reports/tuning_results.csv``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.data import fitted_parameters_fingerprint
from src.evaluation import (
    MODEL_LABELS,
    TUNED_MODELS,
    TUNED_PREFIX,
    ValidationPredictions,
    validation_predictions,
)
from src.features import ADMITTED_FEATURES
from src.modeling import load_validation_frame
from src.preprocessing import (
    ENGINEERED_BINARY_FEATURES,
    ENGINEERED_NOMINAL_FEATURES,
    SELECTED_BILLING_COLUMNS,
    build_model_pipeline,
    load_clean_train_frame,
    model_feature_names,
    training_features_and_target,
    transform_pipeline_features,
)
from src.split import PROJECT_ROOT
from src.threshold import DESIGNATED_KEY, designate_candidate
from src.tuning import FAMILIES, chosen_estimators, selected_parameters

# --------------------------------------------------------------------------- #
# Protocol constants (names and rules, never measured values)
# --------------------------------------------------------------------------- #

#: Signed coefficients of a linear model: the model's own additive contribution.
METHOD_COEFFICIENT: str = "coefficient"

#: Out-of-sample permutation importance with ``scoring="average_precision"``.
METHOD_PERMUTATION: str = "permutation_average_precision"

#: Model-native ``feature_importances_`` (in-sample impurity decrease), reported
#: for contrast only.
METHOD_NATIVE: str = "native_impurity"

#: The documented method order of the evidence table.
METHODS: tuple[str, ...] = (METHOD_COEFFICIENT, METHOD_PERMUTATION, METHOD_NATIVE)

#: The linear family. Its fitted model exposes ``coef_``, so the coefficient
#: method is applicable to it and to nothing else here.
LINEAR_FAMILY: str = "logistic_regression"

#: The tree families, whose fitted models expose ``feature_importances_``.
TREE_FAMILIES: tuple[str, ...] = ("random_forest", "gradient_boosting")

#: The three T3.5 tuned pipelines explained here, in documented family order:
#: the linear model first (the designated candidate under T4.2's rule), then the
#: two tree families as the cross-check.
IMPORTANCE_MODELS: tuple[str, ...] = TUNED_MODELS

#: How many source columns each top table shows.
TOP_N: int = 15

#: Permutation repeats per encoded column. More repeats reduce the Monte-Carlo
#: noise of the mean at a linear cost; 10 is the documented protocol value.
PERMUTATION_REPEATS: int = 10

#: The single seed used by every randomised step.
RANDOM_STATE: int = 42

#: The scorer of the permutation importance: the project's headline ranking
#: metric (``reports/metrics.md`` section 3), not accuracy and not ROC-AUC.
SCORING: str = "average_precision"

#: Prefix of the ``ColumnTransformer`` output names, added by
#: ``verbose_feature_names_out=True`` in :func:`src.preprocessing.build_engineered_preprocessor`.
GROUP_SEPARATOR: str = "__"

#: The source columns the fitted model matrix is built from, in documented order.
MODEL_INPUT_COLUMNS: tuple[str, ...] = (
    SELECTED_BILLING_COLUMNS + ENGINEERED_BINARY_FEATURES + ENGINEERED_NOMINAL_FEATURES
)

#: Admission labels: an engineered feature, a selected billing column, or another
#: (already audited) source column.
ADMISSION_ENGINEERED: str = "engineered"
ADMISSION_BILLING: str = "billing"
ADMISSION_SOURCE: str = "source"

#: Tidy schema of the per-encoded-column evidence table.
ENCODED_COLUMNS: tuple[str, ...] = (
    "model",
    "method",
    "feature",
    "source_column",
    "importance",
    "importance_std",
    "admitted",
)

#: Tidy schema of the aggregated per-source-column table.
AGGREGATE_COLUMNS: tuple[str, ...] = (
    "source_column",
    "absolute_importance",
    "signed_importance",
    "n_encoded_columns",
    "mixed_sign",
)

#: Tidy schema of a top-N table. ``aggregated_importance`` is the sum of the
#: absolute per-encoded-column values (the ranking magnitude); ``direction`` is
#: the sign of the signed sum and is empty for a non-negative measure.
TOP_COLUMNS: tuple[str, ...] = (
    "rank",
    "source_column",
    "aggregated_importance",
    "direction",
    "mixed_sign",
    "n_encoded_columns",
    "admitted",
)

#: Where :func:`main` writes the report and the evidence table.
DEFAULT_REPORT_PATH: Path = PROJECT_ROOT / "reports" / "feature_importance.md"
DEFAULT_TABLE_PATH: Path = PROJECT_ROOT / "reports" / "feature_importance.csv"

#: The committed T3.5 table the tuned hyperparameters are read from (evidence,
#: not a constant: :func:`src.tuning.selected_parameters` validates it).
DEFAULT_TUNING_PATH: Path = PROJECT_ROOT / "reports" / "tuning_results.csv"

#: Decimals kept in the written report and CSV, so a re-run is byte-identical.
REPORT_DECIMALS: int = 6

# --------------------------------------------------------------------------- #
# Structural import-time assertions (names, orders, prefix unambiguity)
# --------------------------------------------------------------------------- #

assert len(METHODS) == len(set(METHODS)), "METHODS repeats a method"
assert len(IMPORTANCE_MODELS) == len(set(IMPORTANCE_MODELS)), "IMPORTANCE_MODELS repeats"
assert set(IMPORTANCE_MODELS) == {TUNED_PREFIX + family for family in FAMILIES}, (
    "the explained models must be exactly the three T3.5 tuned pipelines"
)
assert TUNED_PREFIX + LINEAR_FAMILY in IMPORTANCE_MODELS, "the linear model must be explained"
assert set(TREE_FAMILIES) <= set(FAMILIES), "a tree family is not a T3.5 family"
assert LINEAR_FAMILY not in TREE_FAMILIES, "the linear family is not a tree family"
assert set(TREE_FAMILIES) | {LINEAR_FAMILY} == set(FAMILIES), (
    "the linear and tree families must partition FAMILIES"
)
assert set(IMPORTANCE_MODELS) <= set(MODEL_LABELS), "an explained model has no display label"
assert len(MODEL_INPUT_COLUMNS) == len(set(MODEL_INPUT_COLUMNS)), (
    "MODEL_INPUT_COLUMNS repeats a column"
)
assert not any(GROUP_SEPARATOR in column for column in MODEL_INPUT_COLUMNS), (
    "an input column contains the group separator, so the prefix split is ambiguous"
)
# Longest-prefix matching is only unambiguous when no input column is the other
# followed by an underscore; otherwise two source columns would claim one name.
for _outer in MODEL_INPUT_COLUMNS:
    for _inner in MODEL_INPUT_COLUMNS:
        if _outer != _inner:
            assert not _inner.startswith(_outer + "_"), (
                f"{_inner!r} is {_outer!r} plus a suffix, so aggregation is ambiguous"
            )
del _outer, _inner
assert SCORING == "average_precision", "the permutation scorer is average precision"
assert isinstance(TOP_N, int) and TOP_N > 0
assert isinstance(PERMUTATION_REPEATS, int) and PERMUTATION_REPEATS > 0
assert RANDOM_STATE == 42, "the project fixes random_state=42"
assert len(ENCODED_COLUMNS) == len(set(ENCODED_COLUMNS))
assert len(AGGREGATE_COLUMNS) == len(set(AGGREGATE_COLUMNS))
assert len(TOP_COLUMNS) == len(set(TOP_COLUMNS))
assert DEFAULT_REPORT_PATH.suffix == ".md"
assert DEFAULT_TABLE_PATH.suffix == ".csv"
assert DEFAULT_TUNING_PATH.suffix == ".csv"
assert isinstance(REPORT_DECIMALS, int) and REPORT_DECIMALS > 0


class ImportanceError(ValueError):
    """Raised when an importance request violates the documented protocol."""


# --------------------------------------------------------------------------- #
# Aggregation: encoded column -> source column
# --------------------------------------------------------------------------- #


def _strip_group(feature: str) -> str:
    """Drop the ``ColumnTransformer`` group prefix from an output feature name."""
    _, separator, remainder = str(feature).partition(GROUP_SEPARATOR)
    return remainder if separator else str(feature)


def source_column(feature: str) -> str:
    """Return the source column an encoded model-matrix column came from.

    The group prefix is stripped first, then the longest input column that equals
    the remainder or is followed by ``_`` wins. The import-time assertion above
    guarantees that at most one column can match, so the mapping is total and
    deterministic; an unknown name raises instead of falling back to the raw text
    (which would silently create a fake source column).
    """
    remainder = _strip_group(feature)
    matches = [
        column
        for column in MODEL_INPUT_COLUMNS
        if remainder == column or remainder.startswith(column + "_")
    ]
    if not matches:
        raise ImportanceError(
            f"{feature!r} does not start with any documented input column "
            f"{list(MODEL_INPUT_COLUMNS)}"
        )
    return max(matches, key=len)


def admission_label(column: str) -> str:
    """Return ``engineered`` / ``billing`` / ``source`` for a source column.

    This records *why* a column is in the model matrix: a T2.3 admitted engineered
    feature, a T2.4 selected billing column, or one of the other audited source
    columns. A name outside the model input set raises.
    """
    if column not in MODEL_INPUT_COLUMNS:
        raise ImportanceError(f"{column!r} is not a model input column")
    if column in ADMITTED_FEATURES:
        return ADMISSION_ENGINEERED
    if column in SELECTED_BILLING_COLUMNS:
        return ADMISSION_BILLING
    return ADMISSION_SOURCE


def aggregate_by_source(per_column: pd.DataFrame) -> pd.DataFrame:
    """Sum per-encoded-column importances back to their source column.

    Columns of the result (:data:`AGGREGATE_COLUMNS`): ``source_column``,
    ``absolute_importance`` (sum of ``|importance|``, the ranking magnitude),
    ``signed_importance`` (plain sum, whose sign gives the direction of a linear
    column), ``n_encoded_columns`` and ``mixed_sign`` (whether the encoded columns
    disagree in sign, so the signed sum is only a net direction). Rows are sorted
    by ``source_column``, so the result does not depend on the input order.
    """
    if not isinstance(per_column, pd.DataFrame):
        raise ImportanceError(
            f"per_column must be a DataFrame, got {type(per_column).__name__}"
        )
    missing = [column for column in ("source_column", "importance") if column not in per_column.columns]
    if missing:
        raise ImportanceError(f"per_column is missing columns: {missing}")
    if per_column.empty:
        raise ImportanceError("per_column is empty")

    rows: list[dict[str, object]] = []
    for name, block in per_column.groupby("source_column", sort=True):
        values = np.asarray(block["importance"], dtype="float64")
        if not np.isfinite(values).all():
            raise ImportanceError(f"{name}: importance contains NaN or inf")
        rows.append(
            {
                "source_column": str(name),
                "absolute_importance": float(np.abs(values).sum()),
                "signed_importance": float(values.sum()),
                "n_encoded_columns": int(values.size),
                "mixed_sign": bool((values > 0).any() and (values < 0).any()),
            }
        )
    frame = pd.DataFrame(rows, columns=list(AGGREGATE_COLUMNS))
    frame["n_encoded_columns"] = frame["n_encoded_columns"].astype("int64")
    frame["mixed_sign"] = frame["mixed_sign"].astype(bool)
    for column in ("absolute_importance", "signed_importance"):
        frame[column] = frame[column].astype("float64")
    return frame.sort_values("source_column", kind="stable").reset_index(drop=True)


def top_table(
    aggregated: pd.DataFrame,
    *,
    n: int = TOP_N,
    direction: bool = False,
) -> pd.DataFrame:
    """Return the top ``n`` source columns of an aggregated table.

    Rows are ordered by descending ``absolute_importance``, ties broken by
    ``source_column`` ascending, so the ranking is total and deterministic. With
    ``direction=True`` (the coefficient method) the ``direction`` column is
    ``up``/``down`` from the sign of the signed sum and ``none`` when it is zero;
    without it the column is empty, because a non-negative measure has no
    direction. ``mixed_sign`` warns that the source column's encoded columns do
    not all point the same way.
    """
    if not isinstance(aggregated, pd.DataFrame):
        raise ImportanceError(
            f"aggregated must be a DataFrame, got {type(aggregated).__name__}"
        )
    missing = [column for column in AGGREGATE_COLUMNS if column not in aggregated.columns]
    if missing:
        raise ImportanceError(f"aggregated is missing columns: {missing}")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ImportanceError(f"n must be a positive integer, got {n!r}")
    if n > len(aggregated):
        raise ImportanceError(
            f"n={n} exceeds the {len(aggregated)} aggregated source column(s)"
        )

    ordered = aggregated.sort_values(
        ["absolute_importance", "source_column"],
        ascending=[False, True],
        kind="stable",
    ).head(n)

    rows: list[dict[str, object]] = []
    for rank, row in enumerate(ordered.itertuples(index=False), start=1):
        sign = ""
        if direction:
            signed = float(row.signed_importance)
            sign = "up" if signed > 0 else ("down" if signed < 0 else "none")
        rows.append(
            {
                "rank": rank,
                "source_column": str(row.source_column),
                "aggregated_importance": float(row.absolute_importance),
                "direction": sign,
                "mixed_sign": bool(row.mixed_sign),
                "n_encoded_columns": int(row.n_encoded_columns),
                "admitted": admission_label(str(row.source_column)),
            }
        )
    frame = pd.DataFrame(rows, columns=list(TOP_COLUMNS))
    frame["rank"] = frame["rank"].astype("int64")
    frame["n_encoded_columns"] = frame["n_encoded_columns"].astype("int64")
    frame["mixed_sign"] = frame["mixed_sign"].astype(bool)
    for column in ("source_column", "direction", "admitted"):
        frame[column] = frame[column].astype(str)
    frame["aggregated_importance"] = frame["aggregated_importance"].astype("float64")
    return frame.reset_index(drop=True)


def rank_agreement(left: pd.DataFrame, right: pd.DataFrame) -> float:
    """Return the Spearman rank correlation of two aggregated importance tables.

    Both tables must cover the same source columns. A value near one means the
    two methods rank the columns alike; a low value means the choice of method
    changes the ordering, which is exactly what the report has to disclose. The
    value is computed, never stored.
    """
    for name, frame in (("left", left), ("right", right)):
        if "source_column" not in frame.columns or "absolute_importance" not in frame.columns:
            raise ImportanceError(f"{name} is not an aggregated importance table")
    merged = left.loc[:, ["source_column", "absolute_importance"]].merge(
        right.loc[:, ["source_column", "absolute_importance"]],
        on="source_column",
        suffixes=("_left", "_right"),
        how="inner",
    )
    if len(merged) != len(left) or len(merged) != len(right):
        raise ImportanceError("the two tables do not cover the same source columns")
    value = merged["absolute_importance_left"].corr(
        merged["absolute_importance_right"], method="spearman"
    )
    return float(value)


# --------------------------------------------------------------------------- #
# The two methods
# --------------------------------------------------------------------------- #


def _model_of(pipeline):
    """Return the fitted ``model`` step of a fitted model pipeline."""
    named_steps = getattr(pipeline, "named_steps", None)
    if named_steps is None or "model" not in named_steps:
        raise ImportanceError("expected a fitted pipeline with a 'model' step")
    return named_steps["model"]


def _per_column_frame(
    features: list[str],
    values: np.ndarray,
    *,
    stds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build the tidy per-encoded-column frame shared by every method."""
    values = np.asarray(values, dtype="float64").ravel()
    if len(features) != values.size:
        raise ImportanceError(
            f"{len(features)} feature names but {values.size} values"
        )
    if not np.isfinite(values).all():
        raise ImportanceError("importance contains NaN or inf")
    if stds is None:
        std = np.zeros_like(values)
    else:
        std = np.asarray(stds, dtype="float64").ravel()
        if std.size != values.size:
            raise ImportanceError("the importance spread does not match the values")
        if not np.isfinite(std).all():
            raise ImportanceError("the importance spread contains NaN or inf")
    frame = pd.DataFrame(
        {
            "feature": [str(name) for name in features],
            "importance": values,
            "importance_std": std,
        }
    )
    frame["source_column"] = frame["feature"].map(source_column)
    return frame


def coefficient_table(pipeline) -> pd.DataFrame:
    """Return the signed coefficients of a fitted linear model pipeline.

    **Sign convention: positive = the encoded column pushes the predicted churn
    probability up** (it raises the log-odds of the positive class). The class
    order is asserted, because a model fitted with the classes reversed would
    silently invert every sign. Coefficients are the model's exact additive
    contribution and are not resampled; the magnitude is scale-dependent (see the
    module docstring), so it is only comparable within this encoded column set.
    """
    model = _model_of(pipeline)
    coefficients = getattr(model, "coef_", None)
    if coefficients is None:
        raise ImportanceError(
            f"{type(model).__name__} has no coef_; the coefficient method fits a "
            "linear model"
        )
    classes = np.asarray(getattr(model, "classes_", []))
    if classes.tolist() != [0, 1]:
        raise ImportanceError(
            f"expected classes [0, 1] so a positive coefficient raises the churn "
            f"probability, got {classes.tolist()}"
        )
    features = model_feature_names(pipeline)
    return _per_column_frame(features, np.ravel(coefficients))


def permutation_table(
    pipeline,
    validation_features: pd.DataFrame,
    validation_target,
    *,
    n_repeats: int = PERMUTATION_REPEATS,
    random_state: int = RANDOM_STATE,
    scoring: str = SCORING,
) -> pd.DataFrame:
    """Return out-of-sample permutation importances per encoded column.

    The fitted pipeline is only *scored*: the validation features are transformed
    once into the model matrix and the **fitted model step** is handed to
    :func:`sklearn.inspection.permutation_importance`, which shuffles one encoded
    column at a time and measures the drop in ``scoring`` on the same validation
    rows. Nothing is refitted, so the validation labels cannot influence the
    fitted parameters; they only price the damage a shuffled column does to the
    out-of-sample ranking. ``random_state=42`` and ``n_jobs=1`` make the result
    reproducible.
    """
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, int) or n_repeats < 1:
        raise ImportanceError(f"n_repeats must be a positive integer, got {n_repeats!r}")
    labels = np.asarray(validation_target, dtype="int64").ravel()
    if labels.size == 0:
        raise ImportanceError("the validation labels are empty")
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ImportanceError(
            "the validation labels must contain both classes; average precision is "
            "undefined on a single-class sample"
        )
    matrix = transform_pipeline_features(pipeline, validation_features)
    if matrix.shape[0] != labels.size:
        raise ImportanceError(
            f"the transformed matrix has {matrix.shape[0]} rows but there are "
            f"{labels.size} labels"
        )
    features = model_feature_names(pipeline)
    if matrix.shape[1] != len(features):
        raise ImportanceError(
            f"the matrix has {matrix.shape[1]} columns but {len(features)} names"
        )
    result = permutation_importance(
        _model_of(pipeline),
        matrix,
        labels,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    return _per_column_frame(
        features,
        np.asarray(result.importances_mean, dtype="float64"),
        stds=np.asarray(result.importances_std, dtype="float64"),
    )


def native_importance_table(pipeline) -> pd.DataFrame:
    """Return the model-native ``feature_importances_`` (contrast only).

    This is the mean impurity decrease the trees recorded while growing on the
    training rows: **in-sample** and biased toward high-cardinality/continuous
    columns. It is reported next to the permutation column precisely so the bias
    is visible, never as the primary evidence.
    """
    model = _model_of(pipeline)
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        raise ImportanceError(
            f"{type(model).__name__} has no feature_importances_; the native method "
            "reports a tree model's impurity decrease"
        )
    features = model_feature_names(pipeline)
    return _per_column_frame(features, importances)


# --------------------------------------------------------------------------- #
# The analysis bundle
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FeatureImportance:
    """Every artifact of one importance analysis, computed once.

    ``encoded`` is the long per-encoded-column table (:data:`ENCODED_COLUMNS`)
    that is written to CSV; ``tops`` maps ``(model, method)`` to its top-N table
    (:data:`TOP_COLUMNS`); ``aggregated`` maps the same key to the full
    per-source-column aggregation, so the report can compute rank agreement
    without re-deriving it.
    """

    models: tuple[str, ...]
    designated: str
    decision: dict[str, object]
    encoded: pd.DataFrame
    tops: dict[tuple[str, str], pd.DataFrame]
    aggregated: dict[tuple[str, str], pd.DataFrame]
    n_train_rows: int
    n_eval_rows: int
    validation_prevalence: float
    n_repeats: int
    random_state: int
    scoring: str

    def __post_init__(self) -> None:
        if not self.models:
            raise ImportanceError("no model was explained")
        if tuple(self.encoded.columns) != ENCODED_COLUMNS:
            raise ImportanceError("the encoded table columns differ from ENCODED_COLUMNS")
        if set(self.encoded["model"]) != set(self.models):
            raise ImportanceError("the encoded table does not cover the explained models")
        if self.designated not in self.models:
            raise ImportanceError(
                f"the designated candidate {self.designated!r} is not explained here"
            )
        if not self.tops:
            raise ImportanceError("no top table was produced")
        for key, frame in self.tops.items():
            if tuple(frame.columns) != TOP_COLUMNS:
                raise ImportanceError(f"{key}: the top table columns are wrong")
            if frame.empty:
                raise ImportanceError(f"{key}: the top table is empty")
            if tuple(frame["rank"]) != tuple(range(1, len(frame) + 1)):
                raise ImportanceError(f"{key}: ranks are not 1..n in order")
        if self.n_train_rows < 1 or self.n_eval_rows < 1:
            raise ImportanceError("row counts must be positive")
        if not 0.0 < self.validation_prevalence < 1.0:
            raise ImportanceError("the validation prevalence must lie inside (0, 1)")


def load_tuning_table(tuning_path: Path | str = DEFAULT_TUNING_PATH) -> pd.DataFrame:
    """Read and validate the committed T3.5 table.

    A read of committed evidence, not a constant: a missing or malformed file
    raises instead of falling back to guessed hyperparameters.
    """
    path = Path(tuning_path)
    if not path.exists():
        raise ImportanceError(
            f"{path} does not exist; T3.5 owns it, so run "
            "`.venv/bin/python -m src.tuning` before the importance analysis"
        )
    table = pd.read_csv(path)
    try:
        selected_parameters(table)
    except ValueError as error:  # src.tuning.TuningError
        raise ImportanceError(f"{path} cannot be read as a T3.5 result: {error}") from error
    return table


def feature_importance(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    *,
    tuning_path: Path | str = DEFAULT_TUNING_PATH,
    n_repeats: int = PERMUTATION_REPEATS,
    random_state: int = RANDOM_STATE,
) -> FeatureImportance:
    """Explain the three tuned pipelines: coefficients and permutation importance.

    Every pipeline is fitted **once on the training rows only** through
    :func:`src.tuning.chosen_estimators`, whose preprocessing fingerprint is
    compared with a training-only reference fit and whose validation
    probabilities are compared with :func:`src.evaluation.validation_predictions`
    (the same fits T4.1/T4.2 scored). The validation rows are then only
    *transformed* and *scored*: no permutation or label-flip can move a fitted
    parameter. The designated candidate comes from T4.2's pre-specified rule
    (:func:`src.threshold.designate_candidate`), never from a score chosen here.
    """
    table = load_tuning_table(tuning_path)
    predictions: ValidationPredictions = validation_predictions(
        train_frame,
        validation_frame,
        tuned_parameters=selected_parameters(table),
        tuning_path=tuning_path,
        models=IMPORTANCE_MODELS,
    )
    decision = designate_candidate(predictions, tuning_path=tuning_path)
    designated = str(decision[DESIGNATED_KEY])
    if designated not in IMPORTANCE_MODELS:  # pragma: no cover - pool is the same three
        raise ImportanceError(
            f"the designated candidate {designated!r} is not among the explained models"
        )

    chosen = chosen_estimators(train_frame, table=table)
    features, _ = training_features_and_target(train_frame)
    validation_features, validation_target = training_features_and_target(
        validation_frame
    )
    overlap = set(train_frame["customerID"]) & set(validation_frame["customerID"])
    if overlap:
        raise ImportanceError(
            f"{len(overlap)} customer(s) appear in both frames; the permutation "
            "importance would not be out-of-sample"
        )
    reference_fingerprint = fitted_parameters_fingerprint(
        build_model_pipeline().fit(features).named_steps["preprocessor"]
    )

    rows: list[dict[str, object]] = []
    tops: dict[tuple[str, str], pd.DataFrame] = {}
    aggregated: dict[tuple[str, str], pd.DataFrame] = {}

    def add(model: str, method: str, per_column: pd.DataFrame, *, direction: bool) -> None:
        block = per_column.copy()
        block.insert(0, "method", method)
        block.insert(0, "model", model)
        block["admitted"] = block["source_column"].map(admission_label)
        rows.extend(block.loc[:, list(ENCODED_COLUMNS)].to_dict("records"))
        summary = aggregate_by_source(per_column)
        aggregated[(model, method)] = summary
        tops[(model, method)] = top_table(summary, direction=direction)

    for model_name in IMPORTANCE_MODELS:
        family = model_name[len(TUNED_PREFIX):]
        pipeline = chosen[family]
        fingerprint = fitted_parameters_fingerprint(
            pipeline.named_steps["preprocessor"]
        )
        if fingerprint != reference_fingerprint:
            raise ImportanceError(
                f"{model_name}: the preprocessing fitted here differs from a "
                "training-only reference fit; the explanation would not describe "
                "the model T4.1/T4.2 scored"
            )
        before = fitted_parameters_fingerprint(pipeline.named_steps["preprocessor"])
        scored = pipeline.predict_proba(validation_features)[:, 1]
        if fitted_parameters_fingerprint(pipeline.named_steps["preprocessor"]) != before:
            raise ImportanceError(
                f"{model_name}: scoring the validation rows changed the fitted "
                "parameters; the validation rows must only be transformed"
            )
        expected = np.asarray(predictions.probabilities[model_name], dtype="float64")
        if not np.allclose(scored, expected, rtol=0.0, atol=1e-12):
            raise ImportanceError(
                f"{model_name}: the refitted pipeline does not reproduce the "
                "validation probabilities T4.1 scored; the explanation would "
                "describe a different fit"
            )

        if hasattr(_model_of(pipeline), "coef_"):
            add(model_name, METHOD_COEFFICIENT, coefficient_table(pipeline), direction=True)
        add(
            model_name,
            METHOD_PERMUTATION,
            permutation_table(
                pipeline,
                validation_features,
                validation_target,
                n_repeats=n_repeats,
                random_state=random_state,
            ),
            direction=False,
        )
        if hasattr(_model_of(pipeline), "feature_importances_"):
            add(model_name, METHOD_NATIVE, native_importance_table(pipeline), direction=False)

    encoded = pd.DataFrame(rows, columns=list(ENCODED_COLUMNS))
    encoded["model"] = encoded["model"].astype(str)
    encoded["method"] = encoded["method"].astype(str)
    encoded["feature"] = encoded["feature"].astype(str)
    encoded["source_column"] = encoded["source_column"].astype(str)
    encoded["admitted"] = encoded["admitted"].astype(str)
    for column in ("importance", "importance_std"):
        encoded[column] = encoded[column].astype("float64")
    model_rank = {name: position for position, name in enumerate(IMPORTANCE_MODELS)}
    method_rank = {name: position for position, name in enumerate(METHODS)}
    encoded = (
        encoded.assign(
            _model=encoded["model"].map(model_rank),
            _method=encoded["method"].map(method_rank),
        )
        .sort_values(
            ["_model", "_method", "source_column", "feature"], kind="stable"
        )
        .drop(columns=["_model", "_method"])
        .reset_index(drop=True)
    )

    labels = np.asarray(validation_target, dtype="int64")
    return FeatureImportance(
        models=IMPORTANCE_MODELS,
        designated=designated,
        decision=decision,
        encoded=encoded,
        tops=tops,
        aggregated=aggregated,
        n_train_rows=int(len(features)),
        n_eval_rows=int(labels.shape[0]),
        validation_prevalence=float(labels.mean()),
        n_repeats=int(n_repeats),
        random_state=int(random_state),
        scoring=SCORING,
    )


# --------------------------------------------------------------------------- #
# Writing the evidence
# --------------------------------------------------------------------------- #


def save_importance_table(
    encoded: pd.DataFrame,
    path: Path | str = DEFAULT_TABLE_PATH,
) -> Path:
    """Write the per-encoded-column table as CSV; return the written path.

    Scores are rounded to :data:`REPORT_DECIMALS`, ``-0.0`` is normalised to
    ``0.0``, the line terminator is ``"\\n"`` and the row order is the frame's
    documented order, so the same analysis always produces byte-identical bytes.
    """
    path = Path(path)
    if path.suffix != ".csv":
        raise ImportanceError(f"the evidence table is a CSV, got {path.suffix!r}")
    missing = [column for column in ENCODED_COLUMNS if column not in encoded.columns]
    if missing:
        raise ImportanceError(f"the encoded frame is missing columns: {missing}")
    if encoded.empty:
        raise ImportanceError("the encoded frame is empty")

    to_write = encoded.loc[:, list(ENCODED_COLUMNS)].copy()
    for column in ("importance", "importance_std"):
        to_write[column] = (
            to_write[column].astype("float64").round(REPORT_DECIMALS) + 0.0
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    to_write.to_csv(
        path,
        index=False,
        float_format=f"%.{REPORT_DECIMALS}f",
        lineterminator="\n",
    )
    return path


# --------------------------------------------------------------------------- #
# The written report
# --------------------------------------------------------------------------- #


def _fixed(value: object, decimals: int = REPORT_DECIMALS) -> str:
    """Format a number with a fixed number of decimals (byte-stable output)."""
    return f"{float(value):.{decimals}f}"


def _md_cell(text: object) -> str:
    """Escape a table cell: a literal ``|`` would end the markdown cell."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a GitHub markdown table from pre-formatted cells."""
    lines = ["| " + " | ".join(_md_cell(cell) for cell in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
    return "\n".join(lines)


def _top_rows(frame: pd.DataFrame) -> list[list[str]]:
    """Render a top-N table as markdown rows."""
    rows: list[list[str]] = []
    for row in frame.itertuples(index=False):
        rows.append(
            [
                str(int(row.rank)),
                f"`{row.source_column}`",
                _fixed(row.aggregated_importance),
                str(row.direction) if str(row.direction) else "-",
                "yes" if bool(row.mixed_sign) else "no",
                str(int(row.n_encoded_columns)),
                str(row.admitted),
            ]
        )
    return rows


_TOP_HEADERS = [
    "rank",
    "source column",
    "aggregated importance",
    "direction",
    "mixed sign",
    "encoded columns",
    "admitted as",
]


def render_importance_report(analysis: FeatureImportance) -> str:
    """Render ``reports/feature_importance.md`` as a deterministic string.

    Every number comes from ``analysis``; nothing is a constant and no timestamp
    is written, so two renders of the same evidence are byte-identical.
    """
    designated = analysis.designated
    decision = analysis.decision
    n_train = int(analysis.n_train_rows)
    n_eval = int(analysis.n_eval_rows)
    prevalence = float(analysis.validation_prevalence)
    positives = int(round(prevalence * n_eval))
    linear_model = TUNED_PREFIX + LINEAR_FAMILY
    tree_models = tuple(TUNED_PREFIX + family for family in TREE_FAMILIES)
    coefficient_key = (designated, METHOD_COEFFICIENT)
    permutation_key = (designated, METHOD_PERMUTATION)
    has_coefficients = coefficient_key in analysis.tops
    n_encoded_columns = int(
        analysis.encoded.loc[
            (analysis.encoded["model"] == designated)
            & (analysis.encoded["method"] == METHOD_PERMUTATION)
        ].shape[0]
    )

    lines: list[str] = []
    add = lines.append

    add("# Feature importance of the fitted churn models (T4.3)")
    add("")
    add(
        "This report explains **which columns the fitted models actually use** and "
        "how much of each model's ranking rests on them. It explains the model "
        "T4.2 designated for the final evaluation, and uses the two tuned tree "
        "families as a cross-check. It selects nothing: no model, threshold, "
        "feature or hyperparameter is changed here."
    )
    add("")
    add(
        f"> **Scope.** Every model is fitted once on the **{n_train:,}** training "
        f"rows and explained on the **{n_eval:,}** validation rows "
        f"({positives:,} churners, prevalence {prevalence:.6f}). **No test row was "
        "loaded, selected or scored by this task**; T4.4 owns the single, final "
        "test evaluation."
    )
    add("")
    add(
        "> **Standing classification.** Retrospective classification on a "
        "cross-sectional snapshot: the dataset has no signup, snapshot or churn "
        "date, so no column is verified to be recorded before the churn event "
        "(0 of 8 availability hypotheses verified, `reports/eda.md` section 7). "
        "Everything below is a **retrospective association within one fitted "
        "model**, not a causal effect and **not a forecast** of future churn."
    )
    add("")

    add("## 1. Which model is explained, and with which method")
    add("")
    add(
        "The designated candidate is the output of T4.2's pre-specified rule "
        "(`designate_candidate` in `src/threshold.py`: rank the three T3.5 tuned "
        "pipelines by validation PR-AUC, keep the ones inside one fold standard "
        "deviation of the best, take the structurally simplest). Recomputed here "
        "rather than assumed:"
    )
    add("")
    add(
        _md_table(
            ["pool model", "validation PR-AUC", "within the band", "designated"],
            [
                [
                    f"`{name}`",
                    _fixed(decision["pr_auc"][name]),
                    "yes" if name in decision["within_band"] else "no",
                    "**yes**" if name == designated else "no",
                ]
                for name in IMPORTANCE_MODELS
            ],
        )
    )
    add("")
    add(
        f"Designated candidate: **`{designated}`** (best validation PR-AUC "
        f"{_fixed(decision['best_pr_auc'])}, band "
        f"{_fixed(decision['band'])}, floor {_fixed(decision['floor'])}). "
        "The importance methods are chosen per model class, because no single "
        "number is meaningful for both a linear model and an ensemble of trees:"
    )
    add("")
    add(
        _md_table(
            ["model", "method", "what it measures", "why it fits this model", "where it is measured"],
            [
                [
                    f"`{linear_model}`",
                    f"`{METHOD_COEFFICIENT}`",
                    "signed coefficient per encoded column (log-odds units)",
                    "a logistic regression is exactly additive in the encoded "
                    "columns, so a coefficient is the model's own contribution, "
                    "not an approximation",
                    "the fitted parameters (fitted on training rows only)",
                ],
                [
                    f"`{linear_model}`",
                    f"`{METHOD_PERMUTATION}`",
                    "drop in average precision when one column is shuffled",
                    "puts the linear model on the same yardstick as the trees, so "
                    "the two methods can be compared",
                    f"{n_eval:,} validation rows (out-of-sample)",
                ],
                [
                    "`" + "`, `".join(tree_models) + "`",
                    f"`{METHOD_PERMUTATION}`",
                    "drop in average precision when one column is shuffled",
                    "the question a reader has is how well the model ranks unseen "
                    "customers, which is what this measures",
                    f"{n_eval:,} validation rows (out-of-sample)",
                ],
                [
                    "`" + "`, `".join(tree_models) + "`",
                    f"`{METHOD_NATIVE}`",
                    "mean impurity decrease while growing the trees",
                    "**contrast only**: in-sample, and biased toward "
                    "high-cardinality/continuous columns",
                    "the training rows the trees were grown on",
                ],
            ],
        )
    )
    add("")
    add(
        f"The model matrix has **{n_encoded_columns} encoded columns** for "
        f"{len(MODEL_INPUT_COLUMNS)} source columns, so every table below "
        "aggregates the one-hot levels back to their source column (section 4)."
    )
    add("")

    add("## 2. The designated candidate: signed coefficients")
    add("")
    add(
        "**Sign convention, used everywhere in this report: a positive "
        "coefficient means the encoded column pushes the predicted churn "
        "probability up** (it raises the log-odds of `Churn = 1`, the positive "
        "class); a negative coefficient pushes the predicted probability down. "
        "The class order is asserted in `coefficient_table`, so a model fitted "
        "with reversed classes cannot silently invert every sign."
    )
    add("")
    if has_coefficients:
        top = analysis.tops[coefficient_key]
        add(
            f"Top {len(top)} source columns of `{designated}`, aggregated over "
            "their encoded columns:"
        )
        add("")
        add(_md_table(_TOP_HEADERS, _top_rows(top)))
        add("")
        leaders = top.head(3)
        add(
            "Reading the top of the table: the largest aggregated magnitude is "
            + ", ".join(
                f"`{row.source_column}` ({_fixed(row.aggregated_importance)}, "
                f"direction {row.direction})"
                for row in leaders.itertuples(index=False)
            )
            + ". The direction is the sign of the **sum of the encoded "
            "coefficients** of that source column; `mixed sign = yes` means the "
            "levels of that column do not all point the same way, so the signed "
            "sum is a net direction rather than a statement about every level."
        )
        add("")
        add(
            "**Scale caveat (required).** The magnitude is scale-dependent and is "
            "therefore only comparable **within one encoded column set**. The "
            "continuous billing block (`tenure`, `MonthlyCharges`) passes through "
            "the training split's `StandardScaler`, so those coefficients are per "
            "training standard deviation; the binary flags and the one-hot levels "
            "are 0/1 indicators, so those coefficients are per level. No attempt "
            "is made to convert them to a common scale, and a raw coefficient is "
            "not a percentage or a probability."
        )
        add("")
    else:  # pragma: no cover - the designated candidate is the linear model
        add(
            "The designated candidate is not a linear model, so no coefficient "
            "table applies to it; its permutation table in section 3 is the "
            "primary evidence."
        )
        add("")

    add("## 3. Cross-check: out-of-sample permutation importance")
    add("")
    add(
        "Permutation importance is measured with "
        "`sklearn.inspection.permutation_importance`, "
        f"`scoring=\"{analysis.scoring}\"` (the project's headline ranking metric, "
        f"`reports/metrics.md` section 3), `n_repeats={analysis.n_repeats}` and "
        f"`random_state={analysis.random_state}`, **on the {n_eval:,} validation "
        "rows**. Each encoded column is shuffled in turn and the drop in average "
        "precision is recorded, so the value is the loss in out-of-sample ranking "
        "quality when that column's information is destroyed. Nothing is "
        "refitted, and the fitted-parameter fingerprint is asserted unchanged "
        "across the scoring call, so the validation rows cannot enter a fit."
    )
    add("")
    add(
        "**Why not the model's own `feature_importances_`?** That number is the "
        "mean impurity decrease recorded while the trees were **grown on the "
        "training rows**: it is in-sample, and it favours high-cardinality and "
        "continuous columns, which offer more candidate split points and therefore "
        "more chances to reduce impurity regardless of how much information they "
        "carry. Permutation on held-out rows answers the question that matters "
        "instead: does the ranking of unseen customers depend on this column? The "
        "native values are reported below only so the bias is visible."
    )
    add("")
    if permutation_key in analysis.tops:
        top = analysis.tops[permutation_key]
        add(
            f"Top {len(top)} source columns of `{designated}` by permutation "
            "importance (no direction: the measure is a non-negative loss):"
        )
        add("")
        add(_md_table(_TOP_HEADERS, _top_rows(top)))
        add("")
        if has_coefficients:
            agreement = rank_agreement(
                analysis.aggregated[coefficient_key], analysis.aggregated[permutation_key]
            )
            add(
                "Agreement between the two methods on the designated candidate: "
                f"Spearman rank correlation of the aggregated importances = "
                f"**{_fixed(agreement)}** over all "
                f"{len(analysis.aggregated[coefficient_key])} source columns. A "
                "coefficient and a permutation drop are different quantities (one "
                "is a signed log-odds contribution, the other a loss in average "
                "precision), so the correlation is a consistency check, not an "
                "identity: where they disagree, the model's ranking uses a column "
                "differently from what its coefficient magnitude suggests."
            )
            add("")
    for model_name in tree_models:
        key = (model_name, METHOD_PERMUTATION)
        top = analysis.tops[key]
        add(f"### `{model_name}` -- permutation importance (top {len(top)})")
        add("")
        add(_md_table(_TOP_HEADERS, _top_rows(top)))
        add("")
        native_key = (model_name, METHOD_NATIVE)
        native = analysis.tops[native_key]
        overlap = len(
            set(top["source_column"]) & set(native["source_column"])
        )
        agreement = rank_agreement(
            analysis.aggregated[key], analysis.aggregated[native_key]
        )
        if overlap == len(top):
            verdict = (
                "The two lists happen to agree on this model and sample, which "
                "does not make the native number unbiased: the in-sample/impurity "
                "bias is a property of the method, not of this one comparison."
            )
        else:
            verdict = (
                f"{len(top) - overlap} source column(s) appear in only one of the "
                "two lists, which is the disagreement the bias produces."
            )
        add(
            f"**Contrast with the model-native impurity importance.** The two "
            f"methods share {overlap} of the top {len(top)} source columns, and "
            f"the Spearman rank correlation of the aggregated values is "
            f"**{_fixed(agreement)}**. {verdict} The native top {len(native)} is:"
        )
        add("")
        add(_md_table(_TOP_HEADERS, _top_rows(native)))
        add("")
        add(
            "The native list is in-sample and impurity-biased, so a column that "
            "appears there and not in the permutation list is a column the trees "
            "split on often without the held-out ranking depending on it; the "
            "reverse is a column whose information the ranking uses even though "
            "the trees did not spend much impurity reduction on it. The "
            "permutation column is the one this report reads."
        )
        add("")

    add("## 4. How one-hot columns are aggregated back to source columns")
    add("")
    add(
        "The model matrix is one-hot encoded, so a source column such as "
        "`Contract` owns several encoded columns "
        "(`nominal__Contract_Month-to-month`, `nominal__Contract_One year`, "
        "`nominal__Contract_Two year`). The readable tables above aggregate them:"
    )
    add("")
    add(
        "1. the `ColumnTransformer` group prefix (`continuous__` / `binary__` / "
        "`nominal__`, added by `verbose_feature_names_out=True`) is stripped;"
    )
    add(
        "2. the remainder is matched to the **longest** documented input column "
        "that equals it or is followed by `_`, so "
        "`nominal__PaymentMethod_Credit card (automatic)` maps to "
        "`PaymentMethod`; an unmatched name raises instead of inventing a column;"
    )
    add(
        "3. the **aggregated importance is the sum** of the per-encoded-column "
        "importances (the ranking magnitude), and the **direction of a signed "
        "column is the sign of the sum of its signed coefficients**, with "
        "`mixed sign` flagging a column whose levels disagree;"
    )
    add(
        "4. `admitted as` records why the column is in the matrix: `engineered` "
        "for a T2.3 admitted feature (`src/features.py` `ADMITTED_FEATURES`), "
        "`billing` for a T2.4 selected billing column "
        "(`SELECTED_BILLING_COLUMNS`), `source` otherwise."
    )
    add("")
    add(
        "`mixed sign` needs one clarification per method. A **coefficient** is "
        "signed, so mixed sign means the levels of that column point in opposite "
        "directions and the signed sum is only a net direction. A **permutation "
        "drop** is non-negative by intent but not by arithmetic: a repeat can "
        "shuffle a column into a marginally better validation ranking by chance, "
        "so a negative mean means *the shuffle did not hurt this sample*, and "
        "mixed sign flags a column where some encoded levels' mean drop is "
        "negative. Such a value is noise around zero, not evidence of a "
        "protective column."
    )
    add("")
    add(
        "The **raw per-encoded-column values are committed** as "
        "`reports/feature_importance.csv` (one row per model, method and encoded "
        "column, six decimals, byte-identical on re-run), so every aggregated "
        "number above can be audited and re-summed."
    )
    add("")

    add("## 5. Correlated columns split the credit (required caveat)")
    add("")
    add(
        "Permutation importance splits credit arbitrarily between correlated or "
        "redundant columns: when two columns carry the same information, shuffling "
        "one leaves the other intact, the model barely loses ranking quality, and "
        "**a genuinely useful column can look unimportant because its information "
        "is duplicated elsewhere**. The same applies to a linear model, where "
        "collinear columns share one coefficient between them."
    )
    add("")
    add(
        "This project deliberately keeps admitted features rather than dropping "
        "them for high pairwise correlation: `implied_avg_price` is a "
        "near-duplicate of `MonthlyCharges` (Pearson 0.995 on the training split, "
        "`reports/eda.md` section 7.6) and stays admitted, and the billing column "
        "combination was settled empirically on training-only cross-validation "
        "(`src/preprocessing.py`, T2.4), never on the test split. Under the "
        "selected configuration only `tenure` and `MonthlyCharges` of that block "
        "reach the model, but the principle is unchanged: **high pairwise "
        "correlation is a flag, not a drop rule**, so the numbers here describe "
        "this fitted model on this sample rather than a ranking of business "
        "levers. A low importance is not evidence that a column is useless, and a "
        "high importance is not evidence that it is indispensable."
    )
    add("")

    add("## 6. What this is not: no causal reading (required)")
    add("")
    add(
        "A large importance does **not** mean that intervening on that column "
        "would change churn. These are the internal weights of one fitted model "
        "on one cross-sectional snapshot: they say which columns the model's "
        "ranking rests on, not what happens to a customer if a column changes. "
        "The dataset has no treatment, no counterfactual, no time ordering and no "
        "churn date, and 0 of 8 feature-availability hypotheses are verified "
        "(`reports/eda.md` section 7), so an association may even reflect "
        "information recorded at or after the churn event. **This is "
        "retrospective association, not a causal effect and not a forecast.** No "
        "statement in this report may be read as a causal claim about a column, "
        "or as a claim that changing a column would lower a customer's churn "
        "risk."
    )
    add("")

    add("## 7. Limitations")
    add("")
    add(
        f"- **One {n_eval:,}-row validation fold, one fit per model.** The "
        "permutation values are a single noisy estimate; the reported spread is "
        "the within-column repeat variation, not a confidence interval, and small "
        "differences between neighbouring rows are not evidence."
    )
    add(
        "- **Importance is not stability.** A different seed, fold or resample "
        "would move these numbers; nothing here is a significance test."
    )
    add(
        "- **The explained hyperparameters carry T3.5's selection optimism.** They "
        "were selected on the same five training folds they were scored on "
        "(`reports/tuning_results.csv`), so the model being explained is itself "
        "the winner of a search."
    )
    add(
        "- **Aggregation is a choice.** Summing one-hot levels into their source "
        "column is readable and auditable, but a source column's levels can have "
        "opposite effects (`mixed sign`), and the raw CSV keeps the unaggregated "
        "values for that reason."
    )
    add(
        "- **No calibration, no causal identification, no temporal validity.** "
        "Importance says nothing about whether the predicted probabilities are "
        "calibrated, nothing about causal identification, and nothing about "
        "future churn."
    )
    add(
        "- **The test split was never touched.** No row of it was loaded, "
        "selected or scored here; T4.4 owns its single use."
    )
    add("")

    add("## 8. Reproducibility")
    add("")
    add("```bash")
    add(".venv/bin/python -m src.importance")
    add(".venv/bin/pytest -q tests/test_importance.py")
    add("```")
    add("")
    add(
        "The report and `reports/feature_importance.csv` are byte-identical on "
        f"re-run: no timestamp, fixed rounding at {REPORT_DECIMALS} decimals, "
        "`\\n` line endings, a fixed row order (model, method, source column, "
        f"encoded feature) and `random_state={analysis.random_state}` on every "
        "randomised step. No measured importance is stored in `src/`; the values "
        "are recomputed every run and re-derived by the test suite."
    )
    add("")
    return "\n".join(lines)


def write_importance_report(
    analysis: FeatureImportance,
    *,
    path: Path | str = DEFAULT_REPORT_PATH,
) -> Path:
    """Render and write ``reports/feature_importance.md``; return the path."""
    text = render_importance_report(analysis)
    path = Path(path)
    if path.suffix != ".md":
        raise ImportanceError(f"the report is markdown, got {path.suffix!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> None:
    """Explain the three tuned pipelines and write the report and CSV."""
    train_frame = load_clean_train_frame()
    validation_frame = load_validation_frame()
    analysis = feature_importance(train_frame, validation_frame)
    report_path = write_importance_report(analysis)
    table_path = save_importance_table(analysis.encoded)
    report_digest = hashlib.sha256(report_path.read_bytes()).hexdigest()
    table_digest = hashlib.sha256(table_path.read_bytes()).hexdigest()

    print(
        f"feature importance: {len(analysis.models)} models fitted on "
        f"{analysis.n_train_rows:,} training rows and explained on "
        f"{analysis.n_eval_rows:,} validation rows"
    )
    print(
        f"designated candidate: {analysis.designated} "
        f"(T4.2 rule, best validation PR-AUC "
        f"{float(analysis.decision['best_pr_auc']):.6f})"
    )
    print(
        f"methods: {METHOD_COEFFICIENT} (linear), {METHOD_PERMUTATION} "
        f"(scoring={analysis.scoring}, n_repeats={analysis.n_repeats}, "
        f"random_state={analysis.random_state}), {METHOD_NATIVE} (contrast only)"
    )
    print(f"the test split is never loaded")
    print()
    for key in analysis.tops:
        model, method = key
        top = analysis.tops[key]
        print(f"{model} / {method}: top {len(top)}")
        for row in top.head(5).itertuples(index=False):
            direction = f" {row.direction}" if row.direction else ""
            print(
                f"  {int(row.rank):2d}. {row.source_column:26s}"
                f"{float(row.aggregated_importance):>14.6f}{direction}"
            )
        print()
    for path, digest in ((report_path, report_digest), (table_path, table_digest)):
        try:
            shown = path.relative_to(PROJECT_ROOT)
        except ValueError:
            shown = path
        print(f"written: {shown} ({path.stat().st_size:,} bytes)")
        print(f"sha256:  {digest}")
    print(
        "reminder: importance describes this fitted model on this snapshot; it is "
        "not a causal effect and not a forecast. T4.4 owns the test split."
    )


if __name__ == "__main__":
    main()
