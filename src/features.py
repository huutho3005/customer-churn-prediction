"""Deterministic feature engineering for the churn model (T2.3).

Scope
-----
This module *derives* new columns from the 19 cleaned feature columns of
:mod:`src.data` (``FEATURE_COLUMNS``) and nothing else:

* every engineered column is a **row-wise deterministic function** of those 19
  columns -- no cross-row statistic, no target, no fitted parameter;
* the input frame is never mutated and the output is returned to the caller,
  never written to disk (a globally saved transformed dataset would leak
  validation/test rows into later fitting);
* wiring these columns into a ``ColumnTransformer`` / final ``Pipeline`` is
  T2.4, not this module.

Core availability principle
---------------------------
A derived feature **cannot be more available than its worst source column**. Its
scoring-time availability is bounded above by the availability of every column it
reads. Because all 19 source columns are already admitted modelling features (each
audited in ``reports/eda.md`` section 7), a derived feature introduces **no new
availability risk** -- only inherited risk. That is why the registry below records
``inherited_risk`` instead of a fresh, unfounded risk grade, and why no engineered
feature may be described as "more trustworthy" than its sources.

Availability is *argued, never proven*: the Telco sample is cross-sectional (one
row per customer, no timestamps, no snapshot date, no churn date), so the data
cannot establish that any column was recorded before the churn event. The
standing classification of this project therefore still applies: **retrospective
classification on a static snapshot, with no prospective/temporal validity
claim** (``reports/eda.md`` sections 7.4 and 9).

Admitted features (4)
---------------------
1. ``implied_avg_price`` (``float64``) -- ``TotalCharges / max(tenure, 1)``.
   Sources: ``TotalCharges``, ``tenure``.

   *What it actually does (measured).* It converts the cumulative
   ``TotalCharges`` into a per-month quantity, which drops the correlation with
   ``tenure`` and ``TotalCharges``: on the **training split only** (4,507 rows,
   deterministic computation, no ``random_state`` involved) Pearson is **0.264**
   with ``tenure`` and **0.653** with ``TotalCharges``. It does **not**, however,
   add an independent price signal: Pearson with ``MonthlyCharges`` is **0.995**
   (**0.996** excluding the ``tenure == 0`` rows) and the mean absolute deviation
   from ``MonthlyCharges`` is only about **1.8** (405 of 4,507 rows are exactly
   equal). ``implied_avg_price`` is therefore a **near-duplicate of
   ``MonthlyCharges``**, not a new dimension of price.

   *Role and combination rule.* Its legitimate role is to be an *alternative* to
   raw ``TotalCharges`` -- the same information as a per-month rate instead of a
   cumulative total -- so it reduces the ``tenure`` vs. ``TotalCharges``
   collinearity flagged in ``reports/eda.md`` section 6. It **must not** be used
   together with *both* ``MonthlyCharges`` and ``TotalCharges``; feeding all three
   into one model re-creates the variance inflation described in section 6 with a
   different pair. **T2.4 chooses the combination** (e.g. keep
   ``MonthlyCharges``, replace ``TotalCharges`` with ``implied_avg_price``) and
   records that decision there; this module only publishes the measurements and
   the guardrail (see "Redundancy guardrail" below).

   *When known:* both inputs sit on the customer record at scoring time; nothing
   about a future or past churn event is read.

   *Inherited risk:* **medium** (from ``TotalCharges``, which a post-cancellation
   billing snapshot could already reflect).

   *Disclosed artefact:* for ``tenure == 0`` the denominator is forced to 1 and
   ``TotalCharges`` is ``0.0`` by cleaning rule R2 of :mod:`src.data`, so the
   value is ``0.0``. For the 7 training rows with ``tenure == 0`` this is an
   artefact of the documented R2 domain assumption ("no completed billing cycle
   -> billed nothing"), not an observed average price. It is accepted only
   because R2 is disclosed and falsifiable; if a customer can be invoiced before
   their first completed month, both R2 and this feature change.

2. ``new_customer_flag`` (``int8``) -- ``1`` if ``tenure <= 6`` else ``0``.
   Source: ``tenure``.

   *When known:* ``tenure`` is a counter over elapsed time at the snapshot, known
   at scoring by construction; no post-churn state is needed.

   *Inherited risk:* **low** -- the lowest-risk source in the audit, and the only
   engineered feature that does not inherit a medium-or-worse column. The
   6-month cut-off comes from the Phase 1 insight that the highest observed churn
   rate sits in the first months; it is fixed here and must not be re-tuned on
   validation/test rows.

3. ``autopay_flag`` (``int8``) -- ``1`` if ``PaymentMethod`` is
   ``"Bank transfer (automatic)"`` or ``"Credit card (automatic)"``, else ``0``.
   Source: ``PaymentMethod``.

   *When known:* the payment method is recorded on the account before the
   customer is scored; the column is a standing billing preference, not an event.

   *Inherited risk:* **medium** (``PaymentMethod`` may be updated at the moment of
   cancellation).

4. ``addon_count`` (``int8``) -- number of ``"Yes"`` among ``OnlineSecurity``,
   ``OnlineBackup``, ``DeviceProtection``, ``TechSupport``, ``StreamingTV``,
   ``StreamingMovies``. ``"No"`` and the sentinels ``"No internet service"`` both
   count as 0: a sentinel means the prerequisite service is absent, not that the
   add-on was declined (``reports/eda.md`` sections 7 and 9).

   *When known:* add-on subscriptions are observed on the account before scoring.

   *Inherited risk:* **medium-high** -- and this must not be glossed over:
   add-ons are often dropped *as part of* leaving, so a ``0`` (or a low count) can
   be a **consequence** of churn rather than a precursor. The feature is admitted
   because the same risk already applies to the six raw columns it summarises; it
   does not add a new column to the model's input set in T2.4, so the risk is
   inherited, not created. Any model using it must still be described as
   retrospective.

Rejected features (4)
---------------------
Each rejected candidate is recorded in :data:`REJECTED_FEATURES` with its sources
and the reason it failed the availability/usefulness argument. Rejected names
never appear in the output frame, and :func:`add_engineered_features` has no code
path that produces them.

1. ``price_drift`` (``MonthlyCharges - implied_avg_price``) -- at ``tenure == 0``
   it reduces to ``MonthlyCharges`` and elsewhere the division by
   ``max(tenure, 1)`` amplifies noise, so it measures the R2 fill assumption
   rather than billing behaviour; also redundant with ``MonthlyCharges`` plus
   ``implied_avg_price``.
2. ``contract_risk_ordinal`` -- imposes an untested linear ordering on a nominal
   column that is already fully one-hot encoded; a wrong monotone assumption
   injects bias and removes no information need.
3. ``support_bundle_flag`` (``OnlineSecurity == "Yes" or TechSupport == "Yes"``)
   -- a strict subset of ``addon_count``, so it adds no independent information
   while duplicating the add-on block's availability risk.
4. ``billing_friction_flag`` (``PaperlessBilling == "Yes"`` and manual payment) --
   a hand-picked interaction between two already-admitted columns; a tree can
   learn it, and admitting it invites choosing the "right" interaction on
   validation data, which is a model-selection leakage path. Deferred to T4.3
   evidence.

Redundancy guardrail
--------------------
The measured correlations of ``implied_avg_price`` on the training split only
(4,507 rows) pin the claim in code instead of prose:

==========================  =======
column                      Pearson
==========================  =======
``tenure``                  0.264
``TotalCharges``            0.653
``MonthlyCharges``          0.995
==========================  =======

``MAX_ALLOWED_PEARSON_WITH_MONTHLY_CHARGES`` (0.99) is the documented threshold
above which the pair counts as a near-duplicate. The measured
``IMPLIED_PRICE_PEARSON_MONTHLY`` (0.995) is *above* it, and an import-time
assertion enforces that ordering, so the documentation cannot silently drift away
from the measurement. Consequences: this feature is a near-duplicate of
``MonthlyCharges``, **do not combine it without an explicit T2.4 decision**, and
no model should receive ``MonthlyCharges`` + ``TotalCharges`` +
``implied_avg_price`` together. Nothing here changes the computation or the
output columns.

Guards and leakage notes
------------------------
* The target ``Churn`` must never reach feature creation, and ``customerID`` is
  an identifier that would let a model memorise rows, so **any** extra column --
  including those two -- raises :class:`src.data.DataCleaningError`. Scoring
  frames come from :func:`src.data.clean_inference_frame`, which already returns
  exactly the 19 feature columns.
* Missing columns, non-numeric/wrong dtypes, unknown categories and
  ``NaN``/``inf`` in a numeric source raise the same exception, reusing
  :func:`src.data.validate_categories` and
  :func:`src.data.validate_cleaned_features`.
* Nothing is fitted: :class:`EngineeredFeatureTransformer` is a stateless
  scikit-learn transformer (``fit`` returns ``self`` and records nothing), so it
  is cloneable, picklable and safe inside cross-validation, where it cannot carry
  information from one fold to another.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.data import (
    FEATURE_COLUMNS,
    DataCleaningError,
    validate_categories,
    validate_cleaned_features,
)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: The frame accepted by :func:`add_engineered_features`.
EXPECTED_INPUT_COLUMNS: tuple[str, ...] = FEATURE_COLUMNS

#: ``tenure <= NEW_CUSTOMER_MAX_TENURE`` defines a new customer.
NEW_CUSTOMER_MAX_TENURE: int = 6

#: Add-on columns summarised by ``addon_count`` (``"No internet service"`` -> 0).
ADDON_COLUMNS: tuple[str, ...] = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

#: ``PaymentMethod`` levels that mean the bill is paid automatically.
AUTOPAY_METHODS: frozenset[str] = frozenset(
    {"Bank transfer (automatic)", "Credit card (automatic)"}
)

#: Risk scale inherited from the source-column audit in ``reports/eda.md`` 7.2.
RISK_LEVELS: tuple[str, ...] = ("low", "medium", "medium–high")

#: Threshold above which ``implied_avg_price`` counts as a near-duplicate of
#: ``MonthlyCharges``: this feature duplicates the current-bill column, so do not
#: combine the two without an explicit T2.4 decision.
MAX_ALLOWED_PEARSON_WITH_MONTHLY_CHARGES: float = 0.99

#: Measured Pearson of ``implied_avg_price`` vs ``MonthlyCharges`` on the
#: **training split only** (4,507 rows, from the saved split indices; a
#: deterministic computation, so ``random_state`` is not involved).
IMPLIED_PRICE_PEARSON_MONTHLY: float = 0.995

#: Companion measurements (same training-split computation) for the redundancy
#: discussion in the module docstring and in ``reports/eda.md`` 7.6.
IMPLIED_PRICE_PEARSON_TENURE: float = 0.264
IMPLIED_PRICE_PEARSON_TOTAL_CHARGES: float = 0.653

assert IMPLIED_PRICE_PEARSON_MONTHLY >= MAX_ALLOWED_PEARSON_WITH_MONTHLY_CHARGES, (
    "implied_avg_price is documented as a near-duplicate of MonthlyCharges "
    f"(measured Pearson {IMPLIED_PRICE_PEARSON_MONTHLY}), which must stay at or "
    f"above the guardrail {MAX_ALLOWED_PEARSON_WITH_MONTHLY_CHARGES}; if a "
    "measurement or formula change invalidates that claim, update the docstring "
    "and the T2.4 combination rule instead of lowering the threshold silently"
)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class FeatureSpec:
    """Documented definition and availability argument of one admitted feature."""

    name: str
    dtype: str
    sources: tuple[str, ...]
    formula: str
    availability_argument: str
    inherited_risk: str


@dataclass(frozen=True)
class RejectedFeature:
    """One candidate feature that failed the argument, with the reason."""

    name: str
    sources: tuple[str, ...]
    reason: str


_ADMITTED_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="implied_avg_price",
        dtype="float64",
        sources=("TotalCharges", "tenure"),
        formula="TotalCharges / max(tenure, 1)",
        availability_argument=(
            "Both inputs are already present on the customer record at scoring "
            "time, so the ratio needs no post-churn billing state. It inherits "
            "the medium risk of TotalCharges: a billing snapshot taken after "
            "cancellation could already reflect the departure. For tenure == 0 "
            "the value is 0.0 because cleaning rule R2 filled TotalCharges with "
            "0.0; for the 7 training rows with tenure == 0 this is an artefact "
            "of that disclosed domain assumption, not an observed average price. "
            "Redundancy: on the training split Pearson is 0.264 with tenure and "
            "0.653 with TotalCharges, but 0.995 with MonthlyCharges (0.996 "
            "excluding tenure == 0; mean absolute deviation about 1.8), so this "
            "feature is a near-duplicate of MonthlyCharges and adds no "
            "independent price signal. It is an alternative to raw TotalCharges "
            "only: do not combine it with both MonthlyCharges and TotalCharges, "
            "and let T2.4 record the chosen combination."
        ),
        inherited_risk="medium",
    ),
    FeatureSpec(
        name="new_customer_flag",
        dtype="int8",
        sources=("tenure",),
        formula="1 if tenure <= 6 else 0",
        availability_argument=(
            "tenure is a counter over elapsed time at the snapshot and is known "
            "at scoring by construction; it reads no churn state, so the flag "
            "inherits the lowest risk in the audit (low). The 6-month cut-off is "
            "fixed from the Phase 1 insight and is never re-tuned on validation "
            "or test rows."
        ),
        inherited_risk="low",
    ),
    FeatureSpec(
        name="autopay_flag",
        dtype="int8",
        sources=("PaymentMethod",),
        formula=(
            '1 if PaymentMethod in {"Bank transfer (automatic)", '
            '"Credit card (automatic)"} else 0'
        ),
        availability_argument=(
            "The payment method is a standing billing preference recorded on the "
            "account before the customer is scored; the flag reads no event and "
            "no target. It inherits the medium risk of PaymentMethod, which may "
            "be updated at the moment of cancellation."
        ),
        inherited_risk="medium",
    ),
    FeatureSpec(
        name="addon_count",
        dtype="int8",
        sources=ADDON_COLUMNS,
        formula='count of "Yes" across the six internet add-on columns; "No" and '
        '"No internet service" count as 0',
        availability_argument=(
            "Add-on subscriptions are observed on the account before scoring, so "
            "the count needs no post-churn data. It inherits medium-high risk: "
            "add-ons are often dropped as part of leaving, so a 0 may be a "
            "consequence of churn rather than a precursor. The risk is inherited "
            "from the six raw add-on columns, which are already admitted "
            "features; the derived count does not add a new availability risk."
        ),
        inherited_risk="medium–high",
    ),
)

#: Admitted features, in the stable order used by the output frame.
FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in _ADMITTED_SPECS)

#: The 19 source columns followed by the 4 engineered columns.
ALL_FEATURE_COLUMNS: tuple[str, ...] = FEATURE_COLUMNS + FEATURE_NAMES

#: Admitted feature registry, keyed by name (insertion order == ``FEATURE_NAMES``).
ADMITTED_FEATURES: dict[str, FeatureSpec] = {spec.name: spec for spec in _ADMITTED_SPECS}

#: Rejected candidates: documented, never produced.
REJECTED_FEATURES: dict[str, RejectedFeature] = {
    "price_drift": RejectedFeature(
        name="price_drift",
        sources=("MonthlyCharges", "TotalCharges", "tenure"),
        reason=(
            "At tenure == 0 it reduces to MonthlyCharges, and elsewhere the "
            "division by max(tenure, 1) amplifies noise, so the feature measures "
            "the R2 fill assumption rather than billing behaviour; it is also "
            "redundant with MonthlyCharges plus implied_avg_price."
        ),
    ),
    "contract_risk_ordinal": RejectedFeature(
        name="contract_risk_ordinal",
        sources=("Contract",),
        reason=(
            "Imposes an untested linear ordering on a nominal column that is "
            "already fully one-hot encoded; a wrong monotone assumption injects "
            "bias and removes no information need."
        ),
    ),
    "support_bundle_flag": RejectedFeature(
        name="support_bundle_flag",
        sources=("OnlineSecurity", "TechSupport"),
        reason=(
            "A strict subset of addon_count, so it adds no independent "
            "information while duplicating the add-on block's availability risk."
        ),
    ),
    "billing_friction_flag": RejectedFeature(
        name="billing_friction_flag",
        sources=("PaperlessBilling", "PaymentMethod"),
        reason=(
            "A hand-picked interaction between two already-admitted columns; a "
            "tree can learn it, and admitting it invites choosing the 'right' "
            "interaction on validation data, which is a model-selection leakage "
            "path. Deferred to T4.3 evidence."
        ),
    ),
}

assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 4, "4 unique admitted names"
assert tuple(ADMITTED_FEATURES) == FEATURE_NAMES, "registry order must match FEATURE_NAMES"
assert not set(FEATURE_NAMES) & set(FEATURE_COLUMNS), "engineered names collide with sources"
assert not set(FEATURE_NAMES) & set(REJECTED_FEATURES), "admitted and rejected overlap"
assert len(REJECTED_FEATURES) == 4, "4 rejected candidates are documented"
assert set(FEATURE_COLUMNS) <= set(ALL_FEATURE_COLUMNS), "a source column was dropped"
assert len(ALL_FEATURE_COLUMNS) == len(set(ALL_FEATURE_COLUMNS)) == 23, "23 unique columns"
assert all(spec.inherited_risk in RISK_LEVELS for spec in _ADMITTED_SPECS), "risk scale"
assert all(spec.sources and set(spec.sources) <= set(FEATURE_COLUMNS) for spec in _ADMITTED_SPECS)


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def _validate_input_columns(features: pd.DataFrame) -> None:
    """Require exactly ``FEATURE_COLUMNS``: no target, no identifier, no extras."""
    if not isinstance(features, pd.DataFrame):
        raise DataCleaningError(
            f"features must be a pandas DataFrame, got {type(features).__name__}"
        )

    missing = [column for column in FEATURE_COLUMNS if column not in features.columns]
    if missing:
        raise DataCleaningError(f"missing expected feature columns: {missing}")

    extra = [column for column in features.columns if column not in FEATURE_COLUMNS]
    if extra:
        raise DataCleaningError(
            f"unexpected columns for feature engineering: {extra}; only the 19 "
            "feature columns are accepted (the target 'Churn' and the identifier "
            "'customerID' must never reach feature creation)"
        )


def _validate_cleaned_input(features: pd.DataFrame) -> None:
    """Reuse the ``src.data`` validators: dtypes, finiteness, category domains."""
    validate_categories(features)
    validate_cleaned_features(features)


# --------------------------------------------------------------------------- #
# Feature creation
# --------------------------------------------------------------------------- #


def add_engineered_features(features: pd.DataFrame) -> pd.DataFrame:
    """Return a new frame with the 19 source columns followed by the 4 features.

    The input must be a cleaned feature frame (the output of
    :func:`src.data.clean_frame` + :func:`src.data.split_features_target`, or of
    :func:`src.data.clean_inference_frame`): exactly ``FEATURE_COLUMNS``, correct
    dtypes, known categories and finite numeric values.

    The function is row-wise, deterministic and stateless: it fits nothing,
    computes no cross-row statistic, reads no target, never mutates ``features``
    and writes nothing to disk. Calling it on its own output raises, because the
    engineered columns are then unexpected inputs -- that guard is what stops a
    caller from silently stacking features twice.
    """
    _validate_input_columns(features)
    _validate_cleaned_input(features)

    result = features.loc[:, list(FEATURE_COLUMNS)].copy(deep=True)

    tenure = result["tenure"].to_numpy(dtype="int64")
    total_charges = result["TotalCharges"].to_numpy(dtype="float64")
    implied_avg_price = total_charges / np.maximum(tenure, 1)
    if not np.isfinite(implied_avg_price).all():
        raise DataCleaningError(
            "implied_avg_price is not finite; TotalCharges/tenure produced NaN or inf"
        )

    addon_block = result.loc[:, list(ADDON_COLUMNS)].apply(
        lambda series: series.astype("string").str.strip().eq("Yes")
    )
    addon_count = addon_block.sum(axis=1).to_numpy(dtype="int64")

    result["implied_avg_price"] = implied_avg_price.astype("float64")
    result["new_customer_flag"] = (tenure <= NEW_CUSTOMER_MAX_TENURE).astype("int8")
    result["autopay_flag"] = (
        result["PaymentMethod"]
        .astype("string")
        .str.strip()
        .isin(AUTOPAY_METHODS)
        .to_numpy()
        .astype("int8")
    )
    result["addon_count"] = addon_count.astype("int8")

    if result.loc[:, list(FEATURE_NAMES)].isna().any().any():
        raise DataCleaningError("an engineered feature contains missing values")
    assert tuple(result.columns) == ALL_FEATURE_COLUMNS, "output column order changed"
    return result


class EngineeredFeatureTransformer(BaseEstimator, TransformerMixin):
    """Stateless scikit-learn wrapper around :func:`add_engineered_features`.

    ``fit`` records nothing data-dependent (there is no learned parameter), so
    fitting on one frame and transforming another cannot transfer information
    between them. The transformer is cloneable and picklable, which is what
    cross-validation and T2.4 pipeline wiring need.
    """

    def fit(self, X, y=None):
        """Return ``self``; nothing is computed or stored from the data."""
        return self

    def transform(self, X):
        """Delegate to :func:`add_engineered_features` (no refit, no mutation)."""
        return add_engineered_features(X)

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Return the 23 output column names in documented order."""
        return list(ALL_FEATURE_COLUMNS)


# --------------------------------------------------------------------------- #
# Documentation helper
# --------------------------------------------------------------------------- #


def describe_features() -> pd.DataFrame:
    """One row per admitted feature: name, sources, dtype and inherited risk."""
    return pd.DataFrame(
        [
            {
                "name": spec.name,
                "sources": ", ".join(spec.sources),
                "dtype": spec.dtype,
                "risk": spec.inherited_risk,
            }
            for spec in _ADMITTED_SPECS
        ],
        columns=["name", "sources", "dtype", "risk"],
    )


def main() -> None:
    """Print the feature registry; no data file is read or written."""
    print(f"input columns: {len(EXPECTED_INPUT_COLUMNS)}")
    print(f"admitted engineered features: {len(ADMITTED_FEATURES)}")
    print(f"rejected candidate features: {len(REJECTED_FEATURES)}")
    print(f"output columns: {len(ALL_FEATURE_COLUMNS)}")
    print()
    print(describe_features().to_string(index=False))
    print("\nrejected (documented, not created):")
    for spec in REJECTED_FEATURES.values():
        print(f"  {spec.name}: {spec.reason}")
    print("\navailability: inherited from source columns, argued not proven")
    print("classification: retrospective on a static snapshot, no forecasting claim")


if __name__ == "__main__":
    main()
