"""Hyperparameter tuning on training-only cross-validation (T3.5).

Purpose
-------
T3.3/T3.4 measured five pre-specified estimators under three imbalance
strategies and deliberately tuned nothing. This module answers the next
question -- *does a small, documented hyperparameter search improve the three
learners on the training rows?* -- and writes ``reports/tuning_results.csv``.

It does **not** declare a final model, does not choose a decision threshold and
does not touch the test split. T4.x owns the model/threshold decision.

Selection metric: PR-AUC
------------------------
The search selects on ``average_precision`` (PR-AUC) and records ROC-AUC as a
secondary column. The reason is the class balance T3.1/T3.2 measured and
documented: 26.5% of the training rows churned (73.5/26.5 imbalance), so

* accuracy is dominated by the majority class -- a constant "no churn" predictor
  already scores 0.7346, which is why accuracy cannot rank two models;
* the dummy floor is *measured*: ``DummyClassifier(strategy="prior")`` predicts
  the training prevalence, so its PR-AUC equals that prevalence (0.2654) and its
  ROC-AUC is exactly 0.5. PR-AUC therefore has an interpretable zero point and
  is not inflated by the large true-negative pool the way ROC-AUC is;
* churn is the minority, operationally interesting class: precision on the
  positive class is what a retention action can use.

ROC-AUC is reported for every candidate because it is insensitive to prevalence
and makes the table comparable with T3.3, but **it is never the selection
criterion**: ``refit="pr_auc"`` and every ranking below read only the PR-AUC
mean. Selecting on one metric and reporting the second is what keeps the search
honest instead of silently choosing the best of two.

Protocol
--------
* **Training rows only**, through the explicit ``train_frame`` argument. The
  only row source is the caller's frame; in :func:`main` that frame comes from
  :func:`src.preprocessing.load_clean_train_frame`, which materialises training
  rows only. No function here calls ``get_splits``,
  ``split_frames_for_verification``, ``clean_splits``, ``describe_splits``,
  ``load_or_create_split_indices`` or ``load_raw``; the AST test in
  ``tests/test_tuning.py`` enforces that on the source.
* **``StratifiedKFold(n_splits=5, shuffle=True, random_state=42)``** over the
  training rows. Stratification keeps the churn rate in every fold, the shuffle
  plus the fixed seed makes the five folds reproducible, and the split is the
  same construction T3.3/T3.4 used, so the baseline candidate's search score is
  directly comparable with the committed ``reports/model_comparison.csv`` row.
* **The whole canonical pipeline is refit inside every fold.** The estimator
  handed to ``GridSearchCV`` is :func:`src.preprocessing.build_model_pipeline`,
  i.e. ``clean -> features -> preprocessor -> model``. Cleaning rules, engineered
  features, the ``StandardScaler`` means/scales and the ``OneHotEncoder``
  vocabulary of a fold are therefore derived from that fold's training rows
  alone. Only the *estimator hyperparameters* are searched; the transformation
  is never fitted on the pooled rows. A search that fitted the preprocessor once
  on all training rows and then tuned the estimator per fold would let every
  held-out fold's distribution into the scaler and the category vocabulary --
  that is exactly the leak ``tests/test_tuning.py`` builds as a negative control
  and shows to change the scores.
* **Both reported means come from the same five folds.** ``scoring`` maps two
  names to two scorers and ``return_train_score=False``, so
  ``mean_test_pr_auc``/``std_test_pr_auc`` and
  ``mean_test_roc_auc``/``std_test_roc_auc`` describe the same five held-out
  folds and are never a train-score/cv-score mix.
* **``n_jobs=1`` on ``GridSearchCV``.** The random forest already parallelises
  its own trees (``n_jobs=-1``); nesting a joblib pool around that makes the run
  slower and, in practice, less reproducible, so candidates are fitted serially.
* **``refit="pr_auc"``** makes scikit-learn pick the PR-AUC winner on the same
  folds. The fitted winner is *not* reused: :func:`chosen_estimators` refits a
  fresh pipeline on all training rows, so no object handed to T4.x carries state
  from the search.

Grids (three families, 8 candidates each, 120 fold fits in total)
-----------------------------------------------------------------
The grids are deliberately small. A grid search is itself a selection step over
the same folds, so every extra candidate raises the winner's optimism; a large
grid on 4,507 rows and five folds mostly buys the ability to overfit the folds.
Each grid therefore contains a documented extreme, its library default and one
intermediate value, plus (for logistic regression) the weighted variant T3.4
already measured:

``logistic_regression`` -- ``C`` in {0.01, 0.1, 1.0, 10.0} x ``class_weight`` in
{None, "balanced"} (8 combos). ``C`` is the inverse L2 strength:
``0.01`` is strong regularisation (nearly a constant log-odds), ``0.1`` mild,
``1.0`` is the scikit-learn default and the T3.3 specification, ``10.0`` is
weak regularisation (nearly unpenalised coefficients). The decade spacing covers
the plausible range without pretending to resolve a value inside it.
``class_weight="balanced"`` is T3.4's strategy: it changes the objective, and the
search settles whether it helps PR-AUC (T3.4 found it flat on discrimination and
only moved the 0.5 operating point), so "the imbalance strategy is irrelevant"
stays a representable outcome.

``random_forest`` -- ``n_estimators`` {300, 600} x ``max_depth`` {None, 8} x
``min_samples_leaf`` {1, 5} (8 combos), with ``random_state=42, n_jobs=-1``
fixed. ``n_estimators`` is an averaging budget: 300 is the T3.3 specification,
600 halves the Monte-Carlo variance of the ensemble but doubles the fit cost.
``max_depth=None`` is the untuned default (fully grown trees, the T3.3
specification); ``8`` is a generic depth ceiling on a 47-column matrix and tests
whether holding the trees back helps. ``min_samples_leaf=1`` is the default;
``5`` smooths each leaf, the standard first lever against tree noise on a few
thousand rows. ``random_state``/``n_jobs`` are *not* searched: they are
reproducibility/runtime settings, not model choices.

``gradient_boosting`` -- ``n_estimators`` {100, 200} x ``learning_rate``
{0.05, 0.1} x ``max_depth`` {2, 3} (8 combos), with ``random_state=42`` fixed.
``n_estimators=100`` / ``learning_rate=0.1`` / ``max_depth=3`` are exactly the
T3.3 library defaults; ``200``/``0.05`` is half the step size for twice the
rounds (the same total shrinkage with more additive terms); ``max_depth=2``
limits each tree to one interaction (a shallower, more additive booster) while
``3`` keeps the default order of interaction.

**The T3.3/T3.4 ``unweighted`` specification is an explicit candidate in every
grid** -- ``C=1.0|class_weight=None``, ``n_estimators=300|max_depth=None|
min_samples_leaf=1`` and ``n_estimators=100|learning_rate=0.1|max_depth=3`` --
so "tuning did not help" is a representable outcome rather than an untested
possibility. The import-time assertions below re-check that inclusion
structurally, from the grid tuples, not from a measurement.

Selection bias (required honesty)
---------------------------------
The winning candidate is chosen on the same five folds whose mean is then
reported for it. That mean is therefore **optimistically biased**: it is the
maximum of eight noisy estimates (or twenty-four, across families), and the
maximum of noisy estimates is biased upward even when every candidate has the
same true skill. The correct unbiased estimate of the *selection procedure*
requires **nested cross-validation** (an inner search per outer fold). Nested CV
is out of scope and runtime here, so this task records it as a limitation and
**does not report any winning score as a generalisation estimate**. The
``notes`` column of each selected row restates this, and the fold standard
deviation (not the winner's margin) is the yardstick used when a difference is
called meaningful.

Validation is report-only
-------------------------
The validation split was already spent by T3.3/T3.4 as a *reporting* view.
:func:`validation_cross_check` repeats the chosen configurations once on the
validation rows so the tuned numbers can be read next to the committed ones. It
informed **no** choice in this module: the grids, the metric, the ranking and the
selected parameters were fixed before it ran, and it is never written to
``reports/tuning_results.csv``. T4.2/T4.4 own later use of the validation and
test rows.

No frozen statistics
--------------------
No score, mean, standard deviation, delta or prevalence is stored in this
module, and nothing at import time reads or measures data. The module-level
assertions are structural (names, orders, grid membership, candidate counts).
Measured values live in ``reports/tuning_results.csv`` and
``reports/model_comparison.csv`` and are re-derived by ``tests/test_tuning.py``.
:func:`baseline_pr_auc_means` reads the committed comparison report at call
time -- an evidence file, not a constant -- and raises rather than falling back
to a guessed baseline if the file or a row is missing.

Standing limitation
-------------------
Everything here is retrospective classification on a cross-sectional snapshot.
No column is verified to be recorded before the churn event (0 of 8 availability
hypotheses, ``reports/eda.md`` section 7), so a better CV number is better
*discrimination within this sample*; nothing here is temporal, prospective or a
forecast of future churn.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.data import fitted_parameters_fingerprint
from src.modeling import (
    CV_EVALUATION,
    CV_FOLDS,
    UNWEIGHTED_STRATEGY,
    load_validation_frame,
    score_probabilities,
)
from src.preprocessing import (
    build_model_pipeline,
    fit_model_pipeline,
    load_clean_train_frame,
    training_features_and_target,
)
from src.split import PROJECT_ROOT

# --------------------------------------------------------------------------- #
# Protocol constants (rules and names, never measured scores)
# --------------------------------------------------------------------------- #

#: The three searched families, in documented table order. These are the three
#: estimators that produced the two competing best T3.3 CV PR-AUCs and the
#: established tree baseline; ``dummy_prior`` is a floor (nothing to tune) and
#: ``extra_trees`` is the weakest T3.3 specification, so searching it would add
#: folds of work without changing the comparison of interest.
FAMILIES: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
)

#: Selection metric. PR-AUC only: see the module docstring.
PRIMARY_METRIC: str = "pr_auc"

#: Secondary, reported-not-selected metric.
SECONDARY_METRIC: str = "roc_auc"

#: scikit-learn scorer names. ``average_precision`` is PR-AUC.
SELECTION_SCORING: dict[str, str] = {
    PRIMARY_METRIC: "average_precision",
    SECONDARY_METRIC: "roc_auc",
}

#: Documented grids, in the order the parameters are rendered in ``params``.
#: Each value is justified in the module docstring.
PARAM_GRIDS: dict[str, dict[str, tuple]] = {
    "logistic_regression": {
        "C": (0.01, 0.1, 1.0, 10.0),
        "class_weight": (None, "balanced"),
    },
    "random_forest": {
        "n_estimators": (300, 600),
        "max_depth": (None, 8),
        "min_samples_leaf": (1, 5),
    },
    "gradient_boosting": {
        "n_estimators": (100, 200),
        "learning_rate": (0.05, 0.1),
        "max_depth": (2, 3),
    },
}

#: The T3.3/T3.4 ``unweighted`` specification per family. Every entry is also a
#: grid candidate, so "tuning did not help" is representable.
BASELINE_PARAMS: dict[str, dict[str, object]] = {
    "logistic_regression": {"C": 1.0, "class_weight": None},
    "random_forest": {
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_leaf": 1,
    },
    "gradient_boosting": {
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
    },
}

#: Prefix the pipeline step imposes on a searched parameter name.
MODEL_PREFIX: str = "model__"

#: Candidates per family. A structural protocol parameter (3 families x 8
#: candidates x 5 folds = 120 fits), not a measured quantity.
EXPECTED_CANDIDATES_PER_FAMILY: int = 8

#: Honest note written on every selected row. No comma, so the CSV stays simple.
SELECTION_BIAS_NOTE: str = (
    "selected on the same folds it was scored on; the winning CV score is "
    "optimistically biased; an unbiased estimate needs nested CV (not run here)"
)

#: Label of the report-only validation view (never a second selection chance).
VALIDATION_CROSS_CHECK_LABEL: str = "validation_report_only"

#: Report-only note for the validation table.
VALIDATION_NOTE: str = (
    "report only; no grid, metric, rank or parameter in this module used it"
)

#: Tidy schema of the tuning report, in output order.
TUNING_COLUMNS: tuple[str, ...] = (
    "family",
    "params",
    "n_folds",
    "n_train_rows",
    "selection_metric",
    "pr_auc_mean",
    "pr_auc_std",
    "roc_auc_mean",
    "roc_auc_std",
    "rank_in_family",
    "selected",
    "baseline_pr_auc_mean",
    "delta_vs_baseline",
    "notes",
)

#: Schema of the report-only validation view.
CROSS_CHECK_COLUMNS: tuple[str, ...] = (
    "family",
    "evaluation",
    "n_train_rows",
    "n_validation_rows",
    "pr_auc",
    "roc_auc",
    "note",
)

#: Score columns rounded in the written table (byte-identical regeneration).
SCORE_COLUMNS: tuple[str, ...] = (
    "pr_auc_mean",
    "pr_auc_std",
    "roc_auc_mean",
    "roc_auc_std",
    "baseline_pr_auc_mean",
    "delta_vs_baseline",
)
COUNT_COLUMNS: tuple[str, ...] = ("n_folds", "n_train_rows", "rank_in_family")

#: Where :func:`main` writes the tuning table.
DEFAULT_REPORT_PATH: Path = PROJECT_ROOT / "reports" / "tuning_results.csv"

#: The committed T3.3/T3.4 comparison report the baseline column is read from.
DEFAULT_COMPARISON_PATH: Path = PROJECT_ROOT / "reports" / "model_comparison.csv"

#: Decimals kept in the written table.
REPORT_DECIMALS: int = 6

# --------------------------------------------------------------------------- #
# Structural import-time assertions (names, orders, grid membership)
# --------------------------------------------------------------------------- #

assert len(FAMILIES) == 3, "T3.5 searches exactly three families"
assert len(set(FAMILIES)) == len(FAMILIES), "FAMILIES repeats a family"
assert set(PARAM_GRIDS) == set(FAMILIES), "PARAM_GRIDS and FAMILIES disagree"
assert set(BASELINE_PARAMS) == set(FAMILIES), "BASELINE_PARAMS and FAMILIES disagree"
assert PRIMARY_METRIC in SELECTION_SCORING and SECONDARY_METRIC in SELECTION_SCORING
assert PRIMARY_METRIC != SECONDARY_METRIC, "the selected metric must be one metric"
assert set(SELECTION_SCORING) == {PRIMARY_METRIC, SECONDARY_METRIC}
assert DEFAULT_REPORT_PATH.suffix == ".csv"
assert DEFAULT_COMPARISON_PATH.suffix == ".csv"
assert isinstance(REPORT_DECIMALS, int) and REPORT_DECIMALS > 0
assert SELECTION_BIAS_NOTE and "," not in SELECTION_BIAS_NOTE, "keep the note comma-free"

for _family in FAMILIES:
    _grid = PARAM_GRIDS[_family]
    _baseline = BASELINE_PARAMS[_family]
    assert _grid, f"{_family} has an empty grid"
    assert set(_grid) == set(_baseline), (
        f"{_family}: the baseline specification must name exactly the searched "
        "parameters"
    )
    _candidates = 1
    for _key, _values in _grid.items():
        assert len(_values) >= 2, f"{_family}.{_key} has fewer than two values"
        assert len(set(_values)) == len(_values), f"{_family}.{_key} repeats a value"
        _candidates *= len(_values)
    assert _candidates == EXPECTED_CANDIDATES_PER_FAMILY, (
        f"{_family} has {_candidates} candidates, expected "
        f"{EXPECTED_CANDIDATES_PER_FAMILY}"
    )
    # The T3.3/T3.4 unweighted specification must be *in* the grid: "tuning did
    # not help" has to be representable. Compared value-by-value against the grid
    # tuples, never against a measured score.
    for _key in _grid:
        assert _baseline[_key] in _grid[_key], (
            f"{_family}.{_key}: the baseline value is not a grid candidate"
        )
del _family, _grid, _baseline, _candidates, _key, _values


class TuningError(ValueError):
    """Raised when a tuning request violates the documented protocol."""


# --------------------------------------------------------------------------- #
# Estimators and the search object
# --------------------------------------------------------------------------- #


def _grid_for(family: str) -> dict[str, tuple]:
    """Return the documented grid of ``family`` (raises on an unknown name)."""
    if family not in PARAM_GRIDS:
        raise TuningError(
            f"unknown family {family!r}; expected one of {list(FAMILIES)}"
        )
    return PARAM_GRIDS[family]


def _check_params(family: str, params: dict[str, object]) -> None:
    """Raise unless ``params`` names exactly the grid keys with grid values.

    Validating against the grid tuples means a caller cannot smuggle an
    undocumented hyperparameter (or a mistyped value) into a "tuned" model.
    """
    grid = _grid_for(family)
    missing = [key for key in grid if key not in params]
    extra = [key for key in params if key not in grid]
    if missing or extra:
        raise TuningError(
            f"{family}: params must name exactly {list(grid)}; "
            f"missing {missing}, unexpected {extra}"
        )
    for key, values in grid.items():
        if params[key] not in values:
            raise TuningError(
                f"{family}.{key}={params[key]!r} is not one of the documented "
                f"grid values {list(values)}"
            )


def build_estimator(family: str, params: dict[str, object]):
    """Return a fresh, **unfitted** estimator for one grid candidate.

    ``random_state=42`` is fixed on every estimator; ``max_iter=1000`` matches
    T3.3 so a candidate can converge rather than silently stop at the default
    iteration cap; ``n_jobs=-1`` lets the random forest parallelise its own
    trees (the outer ``GridSearchCV`` stays serial). These settings are
    reproducibility/runtime controls and are **not** searched.
    """
    _check_params(family, params)
    if family == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=42, **params)
    if family == "random_forest":
        return RandomForestClassifier(n_jobs=-1, random_state=42, **params)
    return GradientBoostingClassifier(random_state=42, **params)


def cv_splitter() -> StratifiedKFold:
    """Return the documented, fresh CV splitter: 5 stratified shuffled folds."""
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)


def build_search(family: str) -> GridSearchCV:
    """Return the **unfitted** ``GridSearchCV`` for ``family``, fully configured.

    Exposed separately from :func:`tuning_table` so the protocol (splitter,
    scorers, ``refit``, ``n_jobs``, ``return_train_score``, grid size) can be
    asserted on the constructed object without paying for a fit.

    The searched estimator is the *whole* canonical pipeline
    (``clean -> features -> preprocessor -> model``), so ``GridSearchCV`` refits
    cleaning, feature engineering, scaling and one-hot encoding inside every
    fold. Only the ``model__`` parameters appear in the grid.
    """
    grid = _grid_for(family)
    prototype = build_estimator(family, dict(BASELINE_PARAMS[family]))
    return GridSearchCV(
        estimator=build_model_pipeline(prototype),
        param_grid={
            MODEL_PREFIX + key: list(values) for key, values in grid.items()
        },
        cv=cv_splitter(),
        scoring=dict(SELECTION_SCORING),
        refit=PRIMARY_METRIC,
        n_jobs=1,
        return_train_score=False,
        error_score="raise",
    )


# --------------------------------------------------------------------------- #
# Human-readable parameter labels
# --------------------------------------------------------------------------- #


def _format_value(value: object) -> str:
    """Render one hyperparameter value stably (``None`` -> ``"None"``)."""
    if value is None:
        return "None"
    if isinstance(value, str):
        return value
    return str(value)


def _params_label(family: str, params: dict[str, object]) -> str:
    """Render a candidate as ``C=1.0|class_weight=None`` in grid-key order."""
    grid = _grid_for(family)
    return "|".join(f"{key}={_format_value(params[key])}" for key in grid)


def _parse_params_label(family: str, label: str) -> dict[str, object]:
    """Invert :func:`_params_label` by matching against the grid tuples.

    The label is *not* parsed with ``float(text)``: each token is resolved to the
    one grid object whose rendering matches, so a value can only come back as
    the documented object it was rendered from (and an unknown token raises).
    """
    grid = _grid_for(family)
    resolved: dict[str, object] = {}
    for token in str(label).split("|"):
        key, separator, text = token.partition("=")
        if not separator or key not in grid:
            raise TuningError(
                f"{family}: cannot read {token!r} as a documented parameter"
            )
        matches = [value for value in grid[key] if _format_value(value) == text]
        if len(matches) != 1:
            raise TuningError(
                f"{family}.{key}={text!r} is not a documented grid value"
            )
        resolved[key] = matches[0]
    if set(resolved) != set(grid):
        raise TuningError(
            f"{family}: the parameters string names {sorted(resolved)}, "
            f"expected {list(grid)}"
        )
    return {key: resolved[key] for key in grid}


# --------------------------------------------------------------------------- #
# Baseline read from the committed comparison report
# --------------------------------------------------------------------------- #


def baseline_pr_auc_means(
    path: Path | str = DEFAULT_COMPARISON_PATH,
) -> dict[str, float]:
    """Read the unweighted ``cv_train`` PR-AUC mean per family from the report.

    This is a *read of committed evidence*, not a constant in the source: the
    value tracks ``reports/model_comparison.csv`` (T3.3/T3.4) so the tuning
    table cannot silently disagree with the comparison it extends. A missing
    file, a missing column or a missing/duplicated row raises
    :class:`TuningError` instead of defaulting to a guessed floor.
    """
    path = Path(path)
    if not path.exists():
        raise TuningError(
            f"{path} does not exist; T3.3/T3.4 own it, so run "
            "`.venv/bin/python -m src.modeling` before tuning"
        )
    report = pd.read_csv(path)
    required = {"model", "strategy", "evaluation", "metric", "mean", "n_train_rows"}
    missing = sorted(required - set(report.columns))
    if missing:
        raise TuningError(f"{path} is missing columns: {missing}")

    block = report.loc[
        (report["evaluation"] == CV_EVALUATION)
        & (report["strategy"] == UNWEIGHTED_STRATEGY)
        & (report["metric"] == PRIMARY_METRIC)
    ]
    means: dict[str, float] = {}
    for family in FAMILIES:
        match = block.loc[block["model"] == family, "mean"]
        if len(match) != 1:
            raise TuningError(
                f"{path} has {len(match)} {CV_EVALUATION}/"
                f"{UNWEIGHTED_STRATEGY}/{PRIMARY_METRIC} rows for {family}, "
                "expected exactly one"
            )
        value = float(match.iloc[0])
        if not np.isfinite(value):
            raise TuningError(f"{path}: baseline PR-AUC for {family} is not finite")
        means[family] = value
    return means


# --------------------------------------------------------------------------- #
# The search table
# --------------------------------------------------------------------------- #


def _resolve_families(families) -> tuple[str, ...]:
    """Validate a family selection and return it in the documented order."""
    if families is None:
        return FAMILIES
    resolved = tuple(families)
    if not resolved:
        raise TuningError("families must not be empty")
    if len(set(resolved)) != len(resolved):
        raise TuningError(f"families repeats a family: {list(resolved)}")
    unknown = [name for name in resolved if name not in FAMILIES]
    if unknown:
        raise TuningError(
            f"unknown families {sorted(unknown)}; expected a subset of {list(FAMILIES)}"
        )
    return tuple(name for name in FAMILIES if name in resolved)


def tuning_table(
    train_frame: pd.DataFrame,
    *,
    families: tuple[str, ...] | list[str] | None = None,
    comparison_path: Path | str = DEFAULT_COMPARISON_PATH,
) -> pd.DataFrame:
    """Search every family on **training rows only** and return the tidy table.

    One row per (family, candidate) with ``family``, the human-readable
    ``params``, ``n_folds``, ``n_train_rows``, ``selection_metric``,
    ``pr_auc_mean``/``pr_auc_std`` and ``roc_auc_mean``/``roc_auc_std`` (both
    from the same five held-out folds), ``rank_in_family`` (1 = best PR-AUC,
    ties broken by the ``params`` string), ``selected`` (exactly one ``True`` per
    family), ``baseline_pr_auc_mean`` (from the committed comparison report),
    ``delta_vs_baseline`` (this row's PR-AUC mean minus the baseline) and
    ``notes`` (the optimism warning on the selected row).

    ``train_frame`` is an explicit training frame, so nothing is loaded here and
    validation/test rows are unreachable. ``families`` restricts the search (used
    by tests for runtime); ``comparison_path`` points at the committed T3.3/T3.4
    report the baseline column is read from.

    Row order is deterministic: documented family order, then rank, then the
    ``params`` string. The in-memory frame keeps full precision; only
    :func:`save_tuning_results` rounds.
    """
    resolved = _resolve_families(families)
    features, target = training_features_and_target(train_frame)
    baselines = baseline_pr_auc_means(comparison_path)

    rows: list[dict[str, object]] = []
    for family in resolved:
        search = build_search(family)
        search.fit(features, target)
        results = search.cv_results_
        grid = PARAM_GRIDS[family]

        candidates: list[dict[str, object]] = []
        for position, searched in enumerate(results["params"]):
            params = {key: searched[MODEL_PREFIX + key] for key in grid}
            candidates.append(
                {
                    "family": family,
                    "params": _params_label(family, params),
                    "n_folds": int(search.cv.get_n_splits()),
                    "n_train_rows": int(len(features)),
                    "selection_metric": PRIMARY_METRIC,
                    "pr_auc_mean": float(results["mean_test_pr_auc"][position]),
                    "pr_auc_std": float(results["std_test_pr_auc"][position]),
                    "roc_auc_mean": float(results["mean_test_roc_auc"][position]),
                    "roc_auc_std": float(results["std_test_roc_auc"][position]),
                    "baseline_pr_auc_mean": float(baselines[family]),
                }
            )

        # Rank on the reported precision, then on the parameters string: the
        # ordering is total, deterministic and independent of the insertion order
        # scikit-learn's own (score-sorted) result table happens to use.
        ordered = sorted(
            candidates,
            key=lambda row: (-round(row["pr_auc_mean"], REPORT_DECIMALS), row["params"]),
        )
        for rank, row in enumerate(ordered, start=1):
            row["rank_in_family"] = rank
            row["selected"] = rank == 1
            row["delta_vs_baseline"] = row["pr_auc_mean"] - row["baseline_pr_auc_mean"]
            row["notes"] = SELECTION_BIAS_NOTE if rank == 1 else ""
            rows.append(row)

    return _finalise(rows)


def _finalise(rows: list[dict[str, object]]) -> pd.DataFrame:
    """Return the table in the documented column and row order."""
    if not rows:
        raise TuningError("no tuning rows were produced")
    frame = pd.DataFrame(rows)
    missing = [column for column in TUNING_COLUMNS if column not in frame.columns]
    if missing:
        raise TuningError(f"tuning rows are missing columns: {missing}")

    family_rank = {name: rank for rank, name in enumerate(FAMILIES)}
    frame["_family"] = frame["family"].map(family_rank)
    unknown = frame.loc[frame["_family"].isna(), "family"].unique()
    if len(unknown):
        raise TuningError(f"unknown family value(s): {sorted(map(str, unknown))}")

    ordered = frame.sort_values(
        ["_family", "rank_in_family", "params"], kind="stable"
    ).drop(columns="_family")
    ordered = ordered.loc[:, list(TUNING_COLUMNS)].reset_index(drop=True)

    for column in SCORE_COLUMNS:
        ordered[column] = ordered[column].astype("float64")
    for column in COUNT_COLUMNS:
        ordered[column] = ordered[column].astype("int64")
    ordered["selected"] = ordered["selected"].astype(bool)
    ordered["family"] = ordered["family"].astype(str)
    ordered["params"] = ordered["params"].astype(str)
    ordered["selection_metric"] = ordered["selection_metric"].astype(str)
    ordered["notes"] = ordered["notes"].fillna("").astype(str)
    return ordered


# --------------------------------------------------------------------------- #
# Refit the winners on all training rows (for T4.x)
# --------------------------------------------------------------------------- #


def _check_chosen_table(table: pd.DataFrame, n_train_rows: int) -> None:
    """Raise unless ``table`` has exactly one selected row per documented family."""
    if not isinstance(table, pd.DataFrame):
        raise TuningError(
            f"table must be a DataFrame, got {type(table).__name__}"
        )
    missing = [column for column in TUNING_COLUMNS if column not in table.columns]
    if missing:
        raise TuningError(f"tuning frame is missing columns: {missing}")
    if table.empty:
        raise TuningError("tuning frame is empty")

    families = set(table["family"])
    if families != set(FAMILIES):
        raise TuningError(
            f"tuning frame describes {sorted(families)}, expected {list(FAMILIES)}"
        )
    counts = table["n_train_rows"].astype("int64").unique()
    if len(counts) != 1 or int(counts[0]) != int(n_train_rows):
        raise TuningError(
            f"tuning frame was computed on {sorted(int(c) for c in counts)} rows "
            f"but the training frame has {int(n_train_rows)}; the selected "
            "parameters would be refitted on the wrong rows"
        )
    selected = table.loc[table["selected"].astype(bool)]
    per_family = selected.groupby("family").size().to_dict()
    if per_family != {family: 1 for family in FAMILIES}:
        raise TuningError(
            f"expected exactly one selected row per family, got {per_family}"
        )
    if not selected["rank_in_family"].eq(1).all():
        raise TuningError("a selected row is not rank 1 in its family")


def selected_parameters(table: pd.DataFrame) -> dict[str, dict[str, object]]:
    """Return the selected hyperparameters per family, read from the table.

    Each ``params`` string is resolved back to the documented grid objects (see
    :func:`_parse_params_label`), so the returned dict is exactly what
    :func:`build_estimator` accepts.
    """
    _check_chosen_table(
        table, int(table["n_train_rows"].astype("int64").iloc[0])
    )
    selected = table.loc[table["selected"].astype(bool)].set_index("family")
    return {
        family: _parse_params_label(family, selected.loc[family, "params"])
        for family in FAMILIES
    }


def chosen_estimators(
    train_frame: pd.DataFrame,
    *,
    table: pd.DataFrame | None = None,
    comparison_path: Path | str = DEFAULT_COMPARISON_PATH,
) -> dict[str, object]:
    """Return one **freshly fitted** pipeline per family, ready for T4.x.

    The winning hyperparameters come from ``table`` (the selected row of each
    family). ``table=None`` runs :func:`tuning_table` first; passing the cached
    table avoids paying for the search twice.

    Each pipeline is rebuilt from scratch and fitted with
    :func:`src.preprocessing.fit_model_pipeline` on **all** ``train_frame`` rows
    only -- the search's own fitted winner is deliberately not reused -- so the
    preprocessor fingerprint equals a training-only reference fit and no
    validation/test row can be inside the fitting set. The objects are
    ``Pipeline`` instances (``clean -> features -> preprocessor -> model``) with
    ``predict_proba`` available, which is what a threshold/evaluation task needs.

    This function does **not** pick a best family: it returns all three so T4.x
    can make that decision with its own evidence.
    """
    if table is None:
        table = tuning_table(train_frame, comparison_path=comparison_path)
    _check_chosen_table(table, len(train_frame))

    chosen: dict[str, object] = {}
    for family, params in selected_parameters(table).items():
        pipeline, _, _ = fit_model_pipeline(train_frame, build_estimator(family, params))
        chosen[family] = pipeline
    return chosen


# --------------------------------------------------------------------------- #
# Report-only validation cross-check (informs nothing)
# --------------------------------------------------------------------------- #


def validation_cross_check(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    *,
    table: pd.DataFrame | None = None,
    comparison_path: Path | str = DEFAULT_COMPARISON_PATH,
) -> pd.DataFrame:
    """Score the chosen configurations once on validation rows -- report only.

    Every grid, metric, ranking and selected parameter in this module was fixed
    before this function ran, and its output is never written to
    ``reports/tuning_results.csv``: the numbers exist so a reader can put the
    tuned CV view next to the committed validation view, nothing more. T4.2/T4.4
    own later validation use.

    The two frames must be customer-disjoint. Validation rows are only passed to
    ``predict_proba``; the fitted-parameter fingerprint is asserted unchanged
    across the scoring call, so no validation row can enter a fit.
    """
    overlap = set(train_frame["customerID"]) & set(validation_frame["customerID"])
    if overlap:
        raise TuningError(
            f"{len(overlap)} customer(s) appear in both frames; the validation "
            "score would not be out-of-sample"
        )

    chosen = chosen_estimators(train_frame, table=table, comparison_path=comparison_path)
    train_features, _ = training_features_and_target(train_frame)
    validation_features, validation_target = training_features_and_target(
        validation_frame
    )
    reference = build_model_pipeline().fit(train_features)
    reference_fingerprint = fitted_parameters_fingerprint(
        reference.named_steps["preprocessor"]
    )

    rows: list[dict[str, object]] = []
    for family, pipeline in chosen.items():
        preprocessor = pipeline.named_steps["preprocessor"]
        if fitted_parameters_fingerprint(preprocessor) != reference_fingerprint:
            raise TuningError(
                f"{family}: the preprocessing fitted for scoring differs from a "
                "training-only reference fit"
            )
        before = fitted_parameters_fingerprint(preprocessor)
        probabilities = pipeline.predict_proba(validation_features)[:, 1]
        if fitted_parameters_fingerprint(preprocessor) != before:
            raise TuningError(
                f"{family}: scoring the validation rows changed the fitted parameters"
            )
        scores = score_probabilities(validation_target, probabilities)
        rows.append(
            {
                "family": family,
                "evaluation": VALIDATION_CROSS_CHECK_LABEL,
                "n_train_rows": int(len(train_features)),
                "n_validation_rows": int(len(validation_features)),
                "pr_auc": float(scores[PRIMARY_METRIC]),
                "roc_auc": float(scores[SECONDARY_METRIC]),
                "note": VALIDATION_NOTE,
            }
        )
    missing = [column for column in CROSS_CHECK_COLUMNS if column not in pd.DataFrame(rows)]
    if missing:  # pragma: no cover - guards the literal row construction above
        raise TuningError(f"cross-check rows are missing columns: {missing}")
    return pd.DataFrame(rows, columns=list(CROSS_CHECK_COLUMNS))


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def save_tuning_results(
    frame: pd.DataFrame,
    path: Path | str = DEFAULT_REPORT_PATH,
) -> Path:
    """Write ``frame`` as CSV with stable rounding; return the written path.

    Score columns are rounded to :data:`REPORT_DECIMALS` decimals and formatted
    with a fixed pattern, the line terminator is fixed at ``"\\n"`` and the column
    order is :data:`TUNING_COLUMNS`, so the same computed table always produces
    byte-identical output. Nothing is appended: the file is the table.
    """
    path = Path(path)
    missing = [column for column in TUNING_COLUMNS if column not in frame.columns]
    if missing:
        raise TuningError(f"tuning frame is missing columns: {missing}")
    if frame.empty:
        raise TuningError("tuning frame is empty")

    to_write = frame.loc[:, list(TUNING_COLUMNS)].copy()
    for column in SCORE_COLUMNS:
        # ``+ 0.0`` normalises a rounded ``-0.0`` to ``0.0``: a candidate whose
        # mean differs from the six-decimal baseline by less than a rounding unit
        # would otherwise print as ``-0.000000`` and read as a real deficit.
        to_write[column] = (
            to_write[column].astype("float64").round(REPORT_DECIMALS) + 0.0
        )
    for column in COUNT_COLUMNS:
        to_write[column] = to_write[column].astype("int64")
    to_write["selected"] = to_write["selected"].astype(bool)
    for column in ("family", "params", "selection_metric", "notes"):
        to_write[column] = to_write[column].fillna("").astype(str)

    path.parent.mkdir(parents=True, exist_ok=True)
    to_write.to_csv(
        path,
        index=False,
        float_format=f"%.{REPORT_DECIMALS}f",
        lineterminator="\n",
    )
    return path


def _fold_spreads(table: pd.DataFrame) -> dict[str, float]:
    """Return the selected row's PR-AUC fold std per family (for the console)."""
    selected = table.loc[table["selected"].astype(bool)].set_index("family")
    return {family: float(selected.loc[family, "pr_auc_std"]) for family in selected.index}


def main() -> None:
    """Search on the saved training rows and write ``reports/tuning_results.csv``.

    The validation rows are loaded only for :func:`validation_cross_check`, which
    is labelled report-only and informed nothing here.
    """
    train_frame = load_clean_train_frame()
    table = tuning_table(train_frame)
    path = save_tuning_results(table)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()

    selected = table.loc[table["selected"].astype(bool)].set_index("family")
    spreads = _fold_spreads(table)

    print(
        f"hyperparameter search: stratified {CV_FOLDS}-fold CV on training rows only "
        f"(shuffle=True, random_state=42), whole pipeline refit per fold"
    )
    print(
        f"selection metric: {PRIMARY_METRIC} (average_precision); "
        f"{SECONDARY_METRIC} recorded but never selected"
    )
    print(
        f"candidates: {len(FAMILIES)} families x "
        f"{EXPECTED_CANDIDATES_PER_FAMILY} each x {CV_FOLDS} folds = "
        f"{len(FAMILIES) * EXPECTED_CANDIDATES_PER_FAMILY * CV_FOLDS} fold fits"
    )
    print(f"training rows: {len(train_frame)}; the test split is never touched")
    print()
    for family in FAMILIES:
        row = selected.loc[family]
        delta = float(row["delta_vs_baseline"])
        spread = spreads[family]
        folds_of_spread = delta / spread if spread else float("nan")
        print(f"family: {family}")
        print(f"  selected:             {row['params']}")
        print(
            f"  CV PR-AUC (selected): {float(row['pr_auc_mean']):.6f} "
            f"± {float(row['pr_auc_std']):.6f} (fold std, {CV_FOLDS} folds)"
        )
        print(
            f"  CV ROC-AUC (selected, secondary): {float(row['roc_auc_mean']):.6f} "
            f"± {float(row['roc_auc_std']):.6f}"
        )
        print(f"  T3.3/T3.4 unweighted CV PR-AUC baseline: {float(row['baseline_pr_auc_mean']):.6f}")
        print(
            f"  delta vs baseline: {delta:+.6f} "
            f"= {folds_of_spread:+.2f} x the selected fold std"
        )
        for _, candidate in table.loc[table["family"] == family].iterrows():
            marker = "*" if bool(candidate["selected"]) else " "
            print(
                f"   {marker} {candidate['rank_in_family']}. "
                f"{candidate['params']:58s} PR-AUC "
                f"{float(candidate['pr_auc_mean']):.6f} ± {float(candidate['pr_auc_std']):.6f}"
            )
        print()

    print(f"selection bias: the winner was chosen on the same {CV_FOLDS} folds it was")
    print("  scored on, so its CV mean is optimistically biased; nested CV would be")
    print("  needed for an unbiased estimate of the selection procedure (not run here).")
    print("  no winning score is reported as a generalisation estimate.")
    print()

    validation_frame = load_validation_frame()
    cross = validation_cross_check(train_frame, validation_frame, table=table)
    print(
        f"report-only validation cross-check on {int(cross['n_validation_rows'].iloc[0])} rows "
        f"({VALIDATION_CROSS_CHECK_LABEL}); it informed no grid, metric, rank or "
        "parameter above"
    )
    for row in cross.itertuples(index=False):
        print(
            f"  {row.family:20s} PR-AUC {row.pr_auc:.6f}  ROC-AUC {row.roc_auc:.6f}"
        )
    print("  T4.2/T4.4 own the threshold and the final evaluation.")

    try:
        shown = path.relative_to(PROJECT_ROOT)
    except ValueError:
        shown = path
    print(f"\nrows written: {len(table)} "
          f"({len(FAMILIES)} families x {EXPECTED_CANDIDATES_PER_FAMILY} candidates)")
    print(f"path: {shown}")
    print(f"sha256: {digest}")


if __name__ == "__main__":
    main()
