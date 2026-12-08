"""Streamlit demo: score one customer with the committed churn pipeline (T5.4).

What this file is
-----------------
A thin, single-customer form on top of T5.1. It adds **no modelling**: the
pipeline, the cleaning rules, the feature engineering and the decision threshold
all come from :mod:`src.predict`, so the demo cannot score a row differently from
``.venv/bin/python -m src.predict --sample``. What this file does own is the part
the command line does not do: a form, and the *input validation* a human typist
needs.

Why ``import streamlit`` is confined to function bodies
-------------------------------------------------------
The whole module is importable in a plain interpreter (``python -c "import app"``)
because :func:`main` is the only place ``streamlit`` is imported. Every rule that
matters -- the field specs, :func:`default_row`, :func:`validate_row`,
:func:`score` -- is therefore ordinary Python that ``tests/test_app.py`` exercises
without starting a server. An AST test enforces the confinement, so the demo
cannot quietly become untestable.

Why the levels are validated here, before the pipeline
------------------------------------------------------
The fitted preprocessor uses ``OneHotEncoder(handle_unknown="ignore")``. That is
the right training-time setting (a genuinely unseen category at scoring time must
not crash a batch job), but in a *typing* form it is a trap: a mistyped level
such as ``"Fibre optic"`` would be silently encoded as an all-zero block, and the
demo would show a confident number computed from a row that lost its category.
The T2.3 domain guard (rule R6) does raise for an unseen level, and
:func:`validate_row` raises the same class of error *earlier*, with a message a
non-technical user can act on: which column, which value, and which levels are
allowed.

No frozen statistics, no test split
-----------------------------------
The threshold is never written here: it is read from the loaded artifact (through
:func:`src.predict.predict_churn`, which echoes it back) and displayed with six
decimals. Nothing at import time reads a dataset, and no split loader is
referenced anywhere in this file -- the forbidden names are listed and enforced by
``tests/test_app.py``. The app scores the one row the user types -- never a test
row, never a dataset.

The illustrative row
--------------------
:func:`default_row` returns a **synthetic, documented** example (the T5.1 sample
row), not a customer taken from any split. It exists so the form starts on a valid
input and so a reviewer can press *Score* immediately.

Standing limitation
-------------------
Retrospective classification on a cross-sectional snapshot: the dataset has no
signup, snapshot or churn date, so no column is verified to be recorded before the
churn event (0 of 8 availability hypotheses, ``reports/eda.md`` section 7). The app
shows a risk score for one row of this schema; it is **not a forecast** of future
churn, and a working form does not turn the artifact into a deployment (no
monitoring, no drift detection, no retraining schedule, no serving contract).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.data import FEATURE_COLUMNS, KNOWN_CATEGORIES
from src.importance import (
    DEFAULT_TABLE_PATH as DEFAULT_IMPORTANCE_PATH,
    METHOD_PERMUTATION,
    aggregate_by_source,
    top_table,
)
from src.predict import (
    DEFAULT_MODEL_PATH,
    REBUILD_COMMAND,
    SAMPLE_ROW,
    PredictionError,
    load_artifact,
    predict_churn,
)

# --------------------------------------------------------------------------- #
# Protocol constants (names, rules and widget bounds -- never measured values)
# --------------------------------------------------------------------------- #

#: Widget kinds a :class:`FeatureField` may use.
WIDGET_KINDS: tuple[str, ...] = ("number", "select", "slider")

#: Columns the training path drops before cleaning; accepted and ignored here so a
#: pasted dataset row validates exactly as it would through ``src.data``.
DROPPED_COLUMNS: tuple[str, ...] = ("customerID", "Churn")

#: Accepted ``SeniorCitizen`` levels. A documented rule of the data contract
#: (``src.data.validate_cleaned_features`` enforces the same set), not a
#: measurement.
SENIOR_CITIZEN_LEVELS: tuple[int, int] = (0, 1)

#: Documented ``tenure`` bound: 72 completed months is the six-year horizon this
#: demo prices; a value outside it is a typo, not a customer.
TENURE_MINIMUM: int = 0
TENURE_MAXIMUM: int = 72

#: Widget ranges for the two billed amounts. The maximum is a **UI convenience**
#: only: it is not a validation bound (higher charges are unusual, not invalid), so
#: :func:`validate_row` enforces only the documented floor of 0. The ranges and
#: steps are written inline in :data:`FEATURE_FIELDS` on purpose: a module-level
#: float container would look like a frozen statistic, and the AST guard in
#: ``tests/test_app.py`` rejects one.

#: How many associated columns the "why" line names.
TOP_ASSOCIATIONS: int = 3

#: The fixed scope banner. It states the project's standing classification, the
#: absence of any test-split read and the fact that the threshold comes from the
#: artifact, so the demo cannot over-claim by omission.
BANNER: str = (
    "Retrospective classification on a cross-sectional snapshot -- this is **not a "
    "forecast** of future churn. The app scores only the single customer you enter, "
    "with the pipeline and the validation-derived threshold stored in the artifact "
    "(never a hardcoded cut), and it reads no test-split row. The dataset has no "
    "signup, snapshot or churn date, so no column is verified to be recorded before "
    "the churn event."
)

#: One-line help per feature column, shown under each widget.
HELP: dict[str, str] = {
    "gender": "Recorded customer gender (no ordering, no effect on the form).",
    "SeniorCitizen": "1 if the customer is a senior citizen, 0 otherwise.",
    "Partner": "Whether the customer has a partner.",
    "Dependents": "Whether the customer has dependents.",
    "tenure": "Completed months of tenure; 0 is a brand-new customer.",
    "PhoneService": "Whether the customer has phone service.",
    "MultipleLines": "Multiple lines, or 'No phone service' when there is no phone.",
    "InternetService": "Internet technology: DSL, fibre optic or none.",
    "OnlineSecurity": "Optional security add-on; 'No internet service' when none.",
    "OnlineBackup": "Optional backup add-on; 'No internet service' when none.",
    "DeviceProtection": "Optional device-protection add-on.",
    "TechSupport": "Optional technical-support add-on.",
    "StreamingTV": "Optional TV streaming add-on.",
    "StreamingMovies": "Optional movie streaming add-on.",
    "Contract": "Contract term; month-to-month, one year or two year.",
    "PaperlessBilling": "Whether the bill is paperless.",
    "PaymentMethod": "Payment method as recorded on the bill.",
    "MonthlyCharges": "Current monthly bill in the dataset's currency units.",
    "TotalCharges": "Cumulative charges in the dataset's currency units.",
}


@dataclass(frozen=True)
class FeatureField:
    """One form field of the model's input contract.

    ``levels`` is the closed set of a select field (categorical levels are taken
    from :data:`src.data.KNOWN_CATEGORIES`, never retyped). ``minimum`` and
    ``maximum`` bound the widget only; ``hard_maximum`` is the documented bound
    :func:`validate_row` enforces, and is ``None`` when there is no upper bound.
    """

    name: str
    kind: str
    levels: tuple[Any, ...] | None = None
    minimum: float | int | None = None
    maximum: float | int | None = None
    step: float | int | None = None
    help: str = ""
    integer: bool = False
    hard_maximum: float | int | None = None


def _levels(column: str) -> tuple[str, ...]:
    """Return the documented levels of a categorical feature, sorted stably."""
    return tuple(sorted(KNOWN_CATEGORIES[column]))


#: The form specification, in :data:`src.data.FEATURE_COLUMNS` order.
FEATURE_FIELDS: tuple[FeatureField, ...] = (
    FeatureField("gender", "select", _levels("gender"), help=HELP["gender"]),
    FeatureField(
        "SeniorCitizen",
        "select",
        SENIOR_CITIZEN_LEVELS,
        minimum=0,
        maximum=1,
        help=HELP["SeniorCitizen"],
        integer=True,
        hard_maximum=1,
    ),
    FeatureField("Partner", "select", _levels("Partner"), help=HELP["Partner"]),
    FeatureField("Dependents", "select", _levels("Dependents"), help=HELP["Dependents"]),
    FeatureField(
        "tenure",
        "slider",
        minimum=TENURE_MINIMUM,
        maximum=TENURE_MAXIMUM,
        step=1,
        help=HELP["tenure"],
        integer=True,
        hard_maximum=TENURE_MAXIMUM,
    ),
    FeatureField("PhoneService", "select", _levels("PhoneService"), help=HELP["PhoneService"]),
    FeatureField("MultipleLines", "select", _levels("MultipleLines"), help=HELP["MultipleLines"]),
    FeatureField(
        "InternetService", "select", _levels("InternetService"), help=HELP["InternetService"]
    ),
    FeatureField("OnlineSecurity", "select", _levels("OnlineSecurity"), help=HELP["OnlineSecurity"]),
    FeatureField("OnlineBackup", "select", _levels("OnlineBackup"), help=HELP["OnlineBackup"]),
    FeatureField(
        "DeviceProtection", "select", _levels("DeviceProtection"), help=HELP["DeviceProtection"]
    ),
    FeatureField("TechSupport", "select", _levels("TechSupport"), help=HELP["TechSupport"]),
    FeatureField("StreamingTV", "select", _levels("StreamingTV"), help=HELP["StreamingTV"]),
    FeatureField("StreamingMovies", "select", _levels("StreamingMovies"), help=HELP["StreamingMovies"]),
    FeatureField("Contract", "select", _levels("Contract"), help=HELP["Contract"]),
    FeatureField(
        "PaperlessBilling", "select", _levels("PaperlessBilling"), help=HELP["PaperlessBilling"]
    ),
    FeatureField("PaymentMethod", "select", _levels("PaymentMethod"), help=HELP["PaymentMethod"]),
    FeatureField(
        "MonthlyCharges",
        "slider",
        minimum=0.0,
        maximum=200.0,
        step=0.5,
        help=HELP["MonthlyCharges"],
    ),
    FeatureField(
        "TotalCharges",
        "slider",
        minimum=0.0,
        maximum=10_000.0,
        step=1.0,
        help=HELP["TotalCharges"],
    ),
)

# --------------------------------------------------------------------------- #
# Structural import-time assertions (names, orders and levels only)
# --------------------------------------------------------------------------- #

assert tuple(field.name for field in FEATURE_FIELDS) == FEATURE_COLUMNS, (
    "the form must cover exactly the model features, in the model's column order"
)
assert len(FEATURE_FIELDS) == len(FEATURE_COLUMNS) == 19, "the contract has 19 features"
assert len({field.name for field in FEATURE_FIELDS}) == len(FEATURE_FIELDS), (
    "a feature is described twice"
)
assert set(DROPPED_COLUMNS).isdisjoint(FEATURE_COLUMNS), (
    "customerID and Churn are not model features"
)
assert set(HELP) == set(FEATURE_COLUMNS), "every feature needs a one-line help text"
for _field in FEATURE_FIELDS:
    assert _field.kind in WIDGET_KINDS, f"{_field.name}: unknown widget kind {_field.kind!r}"
    if _field.name in KNOWN_CATEGORIES:
        assert _field.kind == "select" and _field.levels is not None, (
            f"{_field.name}: a categorical feature needs a closed set of levels"
        )
        assert set(_field.levels) == KNOWN_CATEGORIES[_field.name], (
            f"{_field.name}: the levels must be the documented categories"
        )
    else:
        assert _field.minimum is not None and _field.maximum is not None, (
            f"{_field.name}: a numeric feature needs widget bounds"
        )
        assert _field.maximum > _field.minimum, f"{_field.name}: empty widget range"
        if _field.hard_maximum is not None:
            assert _field.minimum <= _field.hard_maximum <= _field.maximum, (
                f"{_field.name}: the validated bound must lie inside the widget range"
            )
    assert _field.help.strip(), f"{_field.name}: help text must not be empty"
assert set(SENIOR_CITIZEN_LEVELS) == {0, 1}, "SeniorCitizen is a 0/1 flag"
assert TENURE_MINIMUM == 0 and TENURE_MAXIMUM == 72, (
    "the documented tenure range is 0-72 completed months"
)
del _field


class DemoInputError(ValueError):
    """Raised when the row typed into the demo is not valid model input.

    The message names the offending column and, for a rejected level, the allowed
    values, so a non-technical user can fix the form instead of reading a
    traceback.
    """


# --------------------------------------------------------------------------- #
# The illustrative row
# --------------------------------------------------------------------------- #


def default_row() -> dict[str, object]:
    """Return a documented **illustrative** row that validates and scores.

    It is the synthetic example T5.1 ships (a month-to-month, fibre-optic,
    electronic-check customer with short tenure), not a customer taken from any
    split, so no measured value is embedded here. A fresh dict is returned, so a
    caller cannot mutate the documented row.
    """
    return dict(SAMPLE_ROW)


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #


def _number(field: FeatureField, value: object) -> float:
    """Return ``value`` as a finite float, or raise :class:`DemoInputError`."""
    if isinstance(value, bool) or value is None:
        raise DemoInputError(f"{field.name} must be a number, got {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise DemoInputError(f"{field.name} is empty; enter a number")
        try:
            value = float(text)
        except ValueError:
            raise DemoInputError(
                f"{field.name} must be a number, got the text {text!r}"
            ) from None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise DemoInputError(f"{field.name} must be a number, got {value!r}") from None
    if math.isnan(number):
        raise DemoInputError(
            f"{field.name} is not a number (NaN); enter a value for this customer"
        )
    if math.isinf(number):
        raise DemoInputError(f"{field.name} must be finite, got {number!r}")
    return number


def _level(field: FeatureField, value: object) -> str:
    """Return ``value`` as one of the field's documented text levels (stripped)."""
    if not isinstance(value, str):
        raise DemoInputError(
            f"{field.name} must be one of {list(field.levels)}, got "
            f"{type(value).__name__} {value!r}"
        )
    text = value.strip()
    if not text:
        raise DemoInputError(
            f"{field.name} is empty; choose one of {list(field.levels)}"
        )
    if text not in (field.levels or ()):
        raise DemoInputError(
            f"{field.name} = {text!r} is not one of the recorded values "
            f"{list(field.levels)}; the model was never fitted on it, and passing it "
            "on would silently drop this column's signal"
        )
    return text


def _clean_field(field: FeatureField, value: object) -> object:
    """Normalise and range-check one field; return the cleaned value."""
    if field.levels is not None and any(isinstance(level, str) for level in field.levels):
        return _level(field, value)

    number = _number(field, value)
    if field.levels is not None:  # a closed integer set (SeniorCitizen)
        if number != int(number) or int(number) not in field.levels:
            raise DemoInputError(
                f"{field.name} must be one of {list(field.levels)}, got {value!r}"
            )
    if field.integer and number != int(number):
        raise DemoInputError(
            f"{field.name} must be a whole number, got {value!r}"
        )
    if field.minimum is not None and number < float(field.minimum):
        raise DemoInputError(
            f"{field.name} must be at least {field.minimum}, got {value!r}"
        )
    if field.hard_maximum is not None and number > float(field.hard_maximum):
        bound = (
            " (the documented range is 0-72 completed months)"
            if field.name == "tenure"
            else ""
        )
        raise DemoInputError(
            f"{field.name} must be at most {field.hard_maximum}, got {value!r}{bound}"
        )
    return int(number) if field.integer else float(number)


def validate_row(row: Mapping[str, object]) -> dict[str, object]:
    """Validate one customer row and return it cleaned as the 19 model features.

    Checks, in order:

    * ``row`` must be a mapping that contains **all 19** feature columns; a missing
      column raises :class:`DemoInputError` naming it;
    * a column that is neither a feature nor ``customerID``/``Churn`` raises, so a
      pasted extra column is a visible mistake rather than silent dead weight;
    * ``customerID`` and ``Churn`` are dropped with a :class:`UserWarning`, exactly
      as the training path ignores them (the target is never an input);
    * a categorical value must be one of :data:`src.data.KNOWN_CATEGORIES`
      (whitespace is stripped first, rule R8), so an unseen level is rejected here
      instead of reaching ``OneHotEncoder(handle_unknown="ignore")`` as an all-zero
      block;
    * a numeric value must be a real, finite number inside the documented range:
      ``tenure`` 0-72 whole months, ``MonthlyCharges`` >= 0, ``TotalCharges`` >= 0,
      ``SeniorCitizen`` in {0, 1}. ``NaN``, ``inf`` and numeric text are rejected
      with a message naming the column.

    The returned dict has exactly :data:`src.data.FEATURE_COLUMNS` as keys, in that
    order, and is what :func:`score` hands to :mod:`src.predict`.
    """
    if not isinstance(row, Mapping):
        raise DemoInputError(
            f"one customer row must be a mapping of column -> value, got "
            f"{type(row).__name__}"
        )

    unknown = [
        name for name in row if name not in FEATURE_COLUMNS and name not in DROPPED_COLUMNS
    ]
    if unknown:
        raise DemoInputError(
            f"unexpected column(s) {sorted(unknown)}: the model takes only the 19 "
            f"customer features; {list(DROPPED_COLUMNS)} are dropped automatically"
        )

    missing = [name for name in FEATURE_COLUMNS if name not in row]
    if missing:
        raise DemoInputError(
            f"missing value for {missing[0]!r}: all 19 customer features are "
            f"required (missing {missing})"
        )

    dropped = [name for name in DROPPED_COLUMNS if name in row]
    if dropped:
        warnings.warn(
            f"{dropped} ignored: the identifier is never a feature and the target "
            "does not exist at scoring time (the training path drops both)",
            UserWarning,
            stacklevel=2,
        )

    cleaned: dict[str, object] = {
        field.name: _clean_field(field, row[field.name]) for field in FEATURE_FIELDS
    }
    assert tuple(cleaned) == FEATURE_COLUMNS, (
        "the cleaned row must follow the model's column order"
    )
    return cleaned


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #


def score(
    row: Mapping[str, object],
    artifact: dict[str, object] | None = None,
) -> dict[str, object]:
    """Validate ``row`` and score it with the T5.1 pipeline.

    Returns ``{"churn_probability", "churn_prediction", "threshold", "decision"}``:
    the probability on the model's own 0-1 scale, the 0/1 class
    (``probability >= threshold``), the threshold that produced it (read back from
    the artifact, never a constant) and the campaign decision as text. The same
    input returns an identical probability.

    ``artifact=None`` loads the saved artifact, which raises
    :class:`src.predict.PredictionError` -- naming the rebuild command -- when the
    git-ignored file is missing. A validation failure raises
    :class:`DemoInputError`; a rejected category or a schema problem inside the
    pipeline surfaces as :class:`src.predict.PredictionError`.
    """
    cleaned = validate_row(row)
    result = predict_churn(cleaned, artifact)
    record = result.iloc[0]
    probability = float(record["churn_probability"])
    predicted = int(record["churn_prediction"])
    threshold = float(record["threshold"])
    return {
        "churn_probability": probability,
        "churn_prediction": predicted,
        "threshold": threshold,
        "decision": "contact" if predicted == 1 else "no contact",
    }


# --------------------------------------------------------------------------- #
# The "why" line: associations from the committed importance table
# --------------------------------------------------------------------------- #


def top_associations(
    model: str,
    path: Path | str = DEFAULT_IMPORTANCE_PATH,
    *,
    n: int = TOP_ASSOCIATIONS,
) -> tuple[str, ...]:
    """Return the ``n`` source columns with the largest permutation importance.

    The ranking is read from the committed ``reports/feature_importance.csv`` and
    aggregated with the report's own helpers (:func:`src.importance.aggregate_by_source`
    and :func:`src.importance.top_table`), so the demo names exactly the columns
    ``reports/feature_importance.md`` section 3 ranks first -- no constant list is
    frozen here. Missing or malformed evidence raises ``OSError``/``ValueError``,
    which :func:`why_line` turns into a neutral sentence.
    """
    table = pd.read_csv(Path(path))
    required = {"model", "method", "source_column", "importance"}
    absent = sorted(required - set(table.columns))
    if absent:
        raise ValueError(f"{path} is not an importance table: missing {absent}")
    block = table[
        (table["model"].astype(str) == str(model))
        & (table["method"].astype(str) == METHOD_PERMUTATION)
    ]
    if block.empty:
        raise ValueError(f"{path} has no permutation rows for {model!r}")
    ranked = top_table(aggregate_by_source(block), n=min(n, len(block)))
    return tuple(str(name) for name in ranked["source_column"])


def _and_list(names: tuple[str, ...]) -> str:
    """Render ``("a", "b")`` as ``"`a` and `b`"`` (Oxford comma for three or more)."""
    quoted = [f"`{name}`" for name in names]
    if len(quoted) <= 1:
        return "".join(quoted)
    return ", ".join(quoted[:-1]) + f" and {quoted[-1]}"


def why_line(model: str, path: Path | str = DEFAULT_IMPORTANCE_PATH) -> str:
    """Return one sentence naming the top associated columns, or a neutral fallback.

    The sentence says **association**, not cause: a large permutation importance
    means destroying that column's information hurts the ranking, not that
    changing the column changes a customer's churn.
    """
    try:
        names = top_associations(model, path)
    except (OSError, ValueError, KeyError):
        return (
            "Feature associations are not available here "
            "(reports/feature_importance.csv is missing), so no explanation is shown."
        )
    return (
        f"Why this score moves: out-of-sample permutation importance in "
        f"reports/feature_importance.md ranks {_and_list(names)} highest for "
        f"{model} on the validation rows. That is an **association within one "
        "fitted model on one snapshot**, not a cause and not a probability."
    )


# --------------------------------------------------------------------------- #
# The Streamlit app
# --------------------------------------------------------------------------- #


def _widget(st, field: FeatureField):
    """Render one form widget for ``field`` (the streamlit module is passed in).

    The defaults come from :func:`default_row`, so the form opens on the documented
    illustrative row. Nothing here validates: the widgets constrain typing, and
    :func:`validate_row` is the single authority on what a row means.
    """
    default = default_row()[field.name]
    if field.kind == "select":
        options = list(field.levels or ())
        index = options.index(default) if default in options else 0
        return st.selectbox(field.name, options, index=index, help=field.help)
    value = int(default) if field.integer else float(default)  # type: ignore[arg-type]
    return st.slider(
        field.name,
        min_value=field.minimum,
        max_value=field.maximum,
        value=value,
        step=field.step,
        help=field.help,
    )


def main() -> None:
    """Run the Streamlit form. The only place ``streamlit`` is imported."""
    import streamlit as st

    st.set_page_config(page_title="Churn risk demo", page_icon=None, layout="centered")
    st.title("Churn risk demo")
    st.caption(
        "One customer per form, scored with the same pipeline, cleaning rules and "
        "artifact threshold as `python -m src.predict --sample`."
    )
    st.info(BANNER)

    with st.form("customer_form"):
        left, right = st.columns(2)
        widgets: dict[str, object] = {}
        for position, field in enumerate(FEATURE_FIELDS):
            column = left if position % 2 == 0 else right
            widgets[field.name] = _widget(column, field)
        submitted = st.form_submit_button("Score this customer")

    if not submitted:
        st.caption("The form starts on the documented illustrative row; press the button to score it.")
        return

    try:
        artifact = load_artifact()
    except PredictionError as error:
        st.error(str(error))
        st.code(REBUILD_COMMAND, language="bash")
        return

    try:
        result = score(widgets, artifact)
    except DemoInputError as error:
        st.error(str(error))
        return
    except PredictionError as error:
        st.error(str(error))
        st.code(REBUILD_COMMAND, language="bash")
        return

    probability = float(result["churn_probability"])
    threshold = float(result["threshold"])
    predicted = int(result["churn_prediction"])

    st.subheader("Result")
    left, right = st.columns(2)
    left.metric("Churn probability", f"{probability:.1%}")
    right.metric("Class", "contact" if predicted == 1 else "no contact")
    st.write(f"Probability on the model's 0-1 scale: **{probability:.6f}**")
    st.write(
        f"Class **{predicted}** -- the rule is *contact if probability >= "
        f"{threshold:.6f}*"
    )
    st.write(f"Decision: **{result['decision']}**")
    st.caption(why_line(str(artifact["model"])))
    st.caption(
        f"Threshold read from the loaded artifact ({DEFAULT_MODEL_PATH.name}); this "
        "app never hardcodes it."
    )


if __name__ == "__main__":
    main()
