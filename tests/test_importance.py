"""Tests for T4.3 feature importance (``src/importance.py``).

What is checked
---------------
1. **The protocol constants.** Which models are explained, which method belongs
   to which model class, the top-N size, the permutation repeats and the seed.
2. **The aggregation rule.** An encoded ``ColumnTransformer`` name is mapped back
   to its source column, and all dummies of one source column collapse to one
   row; a synthetic one-hot frame proves it, and an unknown name raises instead
   of inventing a column.
3. **The sign convention.** A synthetic logistic model with a known positive and
   a known negative column yields the expected coefficient signs, and raising
   that column's value really moves the predicted probability in the direction
   the sign claims.
4. **Permutation importance.** Two calls with ``random_state=42`` give identical
   values; the procedure only *scores*, so flipping the validation labels leaves
   the fitted coefficients identical while the permutation values change -- which
   is what makes "out-of-sample" a measurement rather than a claim.
5. **The real analysis.** Three tuned models, the designated candidate from
   T4.2's rule, a top-N table per method, aggregation that preserves the total,
   and a designated-candidate top table whose ranking is deterministic.
6. **The artifacts.** The report and the CSV regenerate byte-identically, the
   committed files match a regeneration, and the report carries the required
   caveats (correlation, no causal reading, retrospective, not a forecast, T4.4).
7. **No test-set use.** An AST guard shows the module calls no split loader, and
   a labels-only check confirms 4,507 / 1,127 with train and validation disjoint
   from the 1,409 test rows.
8. **No frozen statistics.** No uppercase module-level float exists at all, no
   import-time assertion compares a float literal, and
   ``python -O -c "import src.importance"`` succeeds.

Runtime
-------
Fitting the three tuned pipelines and permuting 45 encoded columns ten times
costs about 30 s, so the whole analysis is computed once in a module-scoped
fixture and every test below reads that object.
"""

from __future__ import annotations

import ast
import hashlib
import pathlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import src.importance as importance_module
from src.importance import (
    AGGREGATE_COLUMNS,
    DEFAULT_REPORT_PATH,
    DEFAULT_TABLE_PATH,
    ENCODED_COLUMNS,
    IMPORTANCE_MODELS,
    METHOD_COEFFICIENT,
    METHOD_NATIVE,
    METHOD_PERMUTATION,
    METHODS,
    MODEL_INPUT_COLUMNS,
    PERMUTATION_REPEATS,
    RANDOM_STATE,
    SCORING,
    TOP_COLUMNS,
    TOP_N,
    ImportanceError,
    admission_label,
    aggregate_by_source,
    coefficient_table,
    feature_importance,
    native_importance_table,
    permutation_table,
    rank_agreement,
    render_importance_report,
    save_importance_table,
    source_column,
    top_table,
    write_importance_report,
)
from src.modeling import load_validation_frame
from src.preprocessing import load_clean_train_frame
from src.split import ID_COLUMN, INDICES_PATH, RAW_PATH, TARGET

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
INDICES_SHA256 = "e9f5e59d81d4a6d63b675c12a41b23cf1160e08e71200950b69688212d4261ac"

#: PLAN.md's T1.1 split sizes, re-measured here, never imported by ``src``.
TRAIN_ROWS = 4507
VALIDATION_ROWS = 1127
TEST_ROWS = 1409
TOTAL_ROWS = 7043

#: Loaders that would let the module reach validation/test rows directly.
FORBIDDEN_SPLIT_LOADERS = {
    "get_splits",
    "load_or_create_split_indices",
    "split_frames_for_verification",
    "clean_splits",
    "describe_splits",
    "load_raw",
}

#: The designated candidate T4.2's rule selects on this snapshot. A name, not a
#: measurement; it lives here (never in ``src``) so a silent change fails loudly.
PINNED_DESIGNATED = "tuned_logistic_regression"

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def analysis():
    """The whole importance analysis, computed once for every test below."""
    return feature_importance(load_clean_train_frame(), load_validation_frame())


@pytest.fixture(scope="module")
def report_text(analysis) -> str:
    """The rendered report, rendered once."""
    return render_importance_report(analysis)


# --------------------------------------------------------------------------- #
# Synthetic helpers (small and fast; they never touch the project data)
# --------------------------------------------------------------------------- #


def _synthetic_frame(n_rows: int = 160, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """A tiny frame with one clearly positive and one clearly negative column."""
    generator = np.random.default_rng(seed)
    # Real input names: the aggregation maps encoded columns back to the
    # documented model input columns, so a synthetic name would be rejected.
    tenure = generator.normal(size=n_rows)
    monthly = generator.normal(size=n_rows)
    contract = generator.choice(["a", "b", "c"], size=n_rows)
    logit = 2.0 * tenure - 2.0 * monthly
    target = (generator.random(n_rows) < 1.0 / (1.0 + np.exp(-logit))).astype("int64")
    frame = pd.DataFrame(
        {"tenure": tenure, "MonthlyCharges": monthly, "Contract": contract}
    )
    return frame, pd.Series(target, name=TARGET)


def _synthetic_pipeline(frame: pd.DataFrame, target: pd.Series) -> Pipeline:
    """A fitted ``preprocessor -> logistic`` pipeline over the synthetic frame."""
    preprocessor = ColumnTransformer(
        [
            ("continuous", StandardScaler(), ["tenure", "MonthlyCharges"]),
            (
                "nominal",
                OneHotEncoder(
                    handle_unknown="ignore", sparse_output=False, dtype=np.float64
                ),
                ["Contract"],
            ),
        ],
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True,
    )
    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(frame, target)
    return pipeline


def _one_hot_per_column() -> pd.DataFrame:
    """A synthetic per-encoded-column frame: two ``Contract`` dummies + tenure."""
    return pd.DataFrame(
        {
            "feature": [
                "nominal__Contract_Month-to-month",
                "nominal__Contract_Two year",
                "continuous__tenure",
            ],
            "source_column": [
                "Contract",
                "Contract",
                "tenure",
            ],
            "importance": [1.5, -0.5, 4.0],
            "importance_std": [0.1, 0.1, 0.0],
        }
    )


def _called_function_names(node) -> set[str]:
    """Names of every function/method call inside an AST node (not raw text)."""
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            target = child.func
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Attribute):
                names.add(target.attr)
    return names


def _module_tree() -> ast.Module:
    source = (PROJECT_ROOT / "src" / "importance.py").read_text(encoding="utf-8")
    return ast.parse(source)


# --------------------------------------------------------------------------- #
# 1. Protocol constants
# --------------------------------------------------------------------------- #


def test_protocol_constants():
    assert METHODS == (METHOD_COEFFICIENT, METHOD_PERMUTATION, METHOD_NATIVE)
    assert IMPORTANCE_MODELS == (
        "tuned_logistic_regression",
        "tuned_random_forest",
        "tuned_gradient_boosting",
    )
    assert TOP_N == 15
    assert PERMUTATION_REPEATS == 10
    assert RANDOM_STATE == 42
    assert SCORING == "average_precision"
    assert len(MODEL_INPUT_COLUMNS) == 21
    assert len(set(MODEL_INPUT_COLUMNS)) == len(MODEL_INPUT_COLUMNS)


# --------------------------------------------------------------------------- #
# 2. Aggregation: encoded column -> source column
# --------------------------------------------------------------------------- #


def test_source_column_strips_the_group_and_matches_the_longest_input_column():
    assert source_column("continuous__tenure") == "tenure"
    assert source_column("binary__new_customer_flag") == "new_customer_flag"
    assert source_column("nominal__Contract_Two year") == "Contract"
    assert (
        source_column("nominal__PaymentMethod_Credit card (automatic)")
        == "PaymentMethod"
    )
    # ``addon_count`` and ``OnlineSecurity`` share no prefix, so the longest match
    # is the only match; the guard is what keeps the mapping total.
    assert source_column("nominal__OnlineSecurity_No internet service") == "OnlineSecurity"
    assert source_column("binary__addon_count") == "addon_count"


def test_source_column_rejects_an_unknown_name():
    with pytest.raises(ImportanceError, match="does not start with any documented"):
        source_column("nominal__NotAColumn_level")


def test_admission_labels_cover_the_three_cases():
    assert admission_label("new_customer_flag") == "engineered"
    assert admission_label("addon_count") == "engineered"
    assert admission_label("tenure") == "billing"
    assert admission_label("MonthlyCharges") == "billing"
    assert admission_label("Contract") == "source"
    with pytest.raises(ImportanceError, match="not a model input column"):
        admission_label("customerID")


def test_dummies_of_one_source_column_collapse_to_one_row():
    per_column = _one_hot_per_column()
    aggregated = aggregate_by_source(per_column)
    assert tuple(aggregated.columns) == AGGREGATE_COLUMNS
    assert tuple(aggregated["source_column"]) == ("Contract", "tenure")
    contract = aggregated.set_index("source_column").loc["Contract"]
    assert int(contract["n_encoded_columns"]) == 2
    assert float(contract["absolute_importance"]) == pytest.approx(2.0, abs=1e-12)
    assert float(contract["signed_importance"]) == pytest.approx(1.0, abs=1e-12)
    assert bool(contract["mixed_sign"]) is True
    tenure = aggregated.set_index("source_column").loc["tenure"]
    assert int(tenure["n_encoded_columns"]) == 1
    assert bool(tenure["mixed_sign"]) is False


def test_aggregation_is_order_independent():
    per_column = _one_hot_per_column()
    shuffled = per_column.iloc[[2, 0, 1]].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        aggregate_by_source(per_column), aggregate_by_source(shuffled)
    )


def test_aggregate_rejects_a_missing_column_and_an_empty_frame():
    with pytest.raises(ImportanceError, match="missing columns"):
        aggregate_by_source(pd.DataFrame({"feature": ["continuous__tenure"]}))
    with pytest.raises(ImportanceError, match="empty"):
        aggregate_by_source(pd.DataFrame(columns=["source_column", "importance"]))


# --------------------------------------------------------------------------- #
# 3. The top-N table
# --------------------------------------------------------------------------- #


def test_top_table_schema_ordering_and_size():
    # Real input names: ``top_table`` labels each row with its admission, so a
    # made-up column name is (correctly) rejected rather than labelled.
    columns = list(MODEL_INPUT_COLUMNS[:20])
    per_column = pd.DataFrame(
        {
            "source_column": columns,
            "importance": [float(index) for index in range(20)],
        }
    )
    aggregated = aggregate_by_source(per_column)
    top = top_table(aggregated)
    assert tuple(top.columns) == TOP_COLUMNS
    assert len(top) == TOP_N
    assert tuple(top["rank"]) == tuple(range(1, TOP_N + 1))
    values = list(top["aggregated_importance"])
    assert values == sorted(values, reverse=True)
    assert top["source_column"].iloc[0] == columns[-1]
    assert set(top["direction"]) == {""}
    # An exact tie is broken by the source column name, so the order is total.
    tied = aggregate_by_source(
        pd.DataFrame(
            {
                "source_column": ["OnlineBackup", "Contract"],
                "importance": [1.0, 1.0],
            }
        )
    )
    assert tuple(top_table(tied, n=2)["source_column"]) == ("Contract", "OnlineBackup")


def test_top_table_marks_direction_for_a_signed_measure():
    aggregated = aggregate_by_source(
        pd.DataFrame(
            {
                "source_column": ["tenure", "Contract"],
                "importance": [0.4, -0.9],
            }
        )
    )
    top = top_table(aggregated, n=2, direction=True)
    # ``Contract`` has the larger magnitude, so it ranks first with direction down.
    assert tuple(top["source_column"]) == ("Contract", "tenure")
    assert tuple(top["direction"]) == ("down", "up")


def test_top_table_rejects_impossible_requests():
    aggregated = aggregate_by_source(_one_hot_per_column())
    for bad in (0, -1, 1.5, True):
        with pytest.raises(ImportanceError, match="positive integer"):
            top_table(aggregated, n=bad)
    with pytest.raises(ImportanceError, match="exceeds"):
        top_table(aggregated, n=99)
    with pytest.raises(ImportanceError, match="missing columns"):
        top_table(pd.DataFrame({"source_column": ["Contract"]}))


# --------------------------------------------------------------------------- #
# 4. The coefficient method and its sign convention
# --------------------------------------------------------------------------- #


def test_coefficient_sign_convention_matches_the_probability_direction():
    frame, target = _synthetic_frame()
    pipeline = _synthetic_pipeline(frame, target)
    table = coefficient_table(pipeline).set_index("feature")

    assert float(table.loc["continuous__tenure", "importance"]) > 0.0
    assert float(table.loc["continuous__MonthlyCharges", "importance"]) < 0.0
    assert set(table["source_column"]) == {"tenure", "MonthlyCharges", "Contract"}

    # The sign must describe what the model does: raising the column's value moves
    # the predicted churn probability in the direction the sign claims.
    baseline = float(pipeline.predict_proba(frame.iloc[[0]])[0, 1])
    raised_positive = frame.copy()
    raised_positive.loc[raised_positive.index[0], "tenure"] += 1.0
    raised_negative = frame.copy()
    raised_negative.loc[raised_negative.index[0], "MonthlyCharges"] += 1.0
    assert float(pipeline.predict_proba(raised_positive)[0, 1]) > baseline
    assert float(pipeline.predict_proba(raised_negative)[0, 1]) < baseline


def test_coefficient_table_rejects_a_model_without_coefficients():
    from sklearn.tree import DecisionTreeClassifier

    frame, target = _synthetic_frame()
    pipeline = Pipeline(
        [
            ("preprocessor", ColumnTransformer([("pass", "passthrough", ["tenure"])])),
            ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(frame, target)
    with pytest.raises(ImportanceError, match="no coef_"):
        coefficient_table(pipeline)
    with pytest.raises(ImportanceError, match="no feature_importances_"):
        native_importance_table(_synthetic_pipeline(frame, target))


# --------------------------------------------------------------------------- #
# 5. Permutation importance: determinism and out-of-sample scoring
# --------------------------------------------------------------------------- #


def test_permutation_importance_is_deterministic():
    frame, target = _synthetic_frame()
    pipeline = _synthetic_pipeline(frame, target)
    first = permutation_table(pipeline, frame, target, n_repeats=3)
    second = permutation_table(pipeline, frame, target, n_repeats=3)
    pd.testing.assert_frame_equal(first, second)


def test_permutation_scores_validation_rows_without_refitting():
    frame, target = _synthetic_frame(seed=1)
    other, other_target = _synthetic_frame(seed=2)
    pipeline = _synthetic_pipeline(frame, target)

    coefficients_before = coefficient_table(pipeline)
    fingerprint_before = importance_module.fitted_parameters_fingerprint(
        pipeline.named_steps["preprocessor"]
    )
    honest = permutation_table(pipeline, other, other_target, n_repeats=3)
    flipped = permutation_table(pipeline, other, 1 - other_target, n_repeats=3)

    # Flipping the validation labels cannot move a fitted parameter: the method
    # only scores. That is what makes the importance out-of-sample rather than a
    # property of the model's own training fit.
    pd.testing.assert_frame_equal(coefficients_before, coefficient_table(pipeline))
    assert (
        importance_module.fitted_parameters_fingerprint(
            pipeline.named_steps["preprocessor"]
        )
        == fingerprint_before
    )
    # ... and it does change the measured values, so the labels are really used.
    assert not np.allclose(
        np.asarray(honest["importance"]), np.asarray(flipped["importance"])
    )
    # The strong synthetic signal is worth a positive drop when the labels agree.
    strongest = honest.set_index("source_column").loc["tenure", "importance"]
    assert float(strongest) > 0.0


def test_permutation_rejects_bad_requests():
    frame, target = _synthetic_frame()
    pipeline = _synthetic_pipeline(frame, target)
    with pytest.raises(ImportanceError, match="positive integer"):
        permutation_table(pipeline, frame, target, n_repeats=0)
    with pytest.raises(ImportanceError, match="both classes"):
        permutation_table(pipeline, frame, np.zeros(len(frame), dtype="int64"))


# --------------------------------------------------------------------------- #
# 6. The real analysis
# --------------------------------------------------------------------------- #


def test_analysis_explains_three_models_with_the_right_methods(analysis):
    assert analysis.models == IMPORTANCE_MODELS
    assert analysis.n_train_rows == TRAIN_ROWS
    assert analysis.n_eval_rows == VALIDATION_ROWS
    assert 0.0 < analysis.validation_prevalence < 1.0
    assert analysis.scoring == SCORING
    assert analysis.n_repeats == PERMUTATION_REPEATS
    assert analysis.random_state == RANDOM_STATE

    pairs = set(zip(analysis.encoded["model"], analysis.encoded["method"]))
    linear = "tuned_logistic_regression"
    trees = {"tuned_random_forest", "tuned_gradient_boosting"}
    assert (linear, METHOD_COEFFICIENT) in pairs
    assert (linear, METHOD_NATIVE) not in pairs, "a linear model has no impurity importance"
    for tree in trees:
        assert (tree, METHOD_PERMUTATION) in pairs
        assert (tree, METHOD_NATIVE) in pairs
        assert (tree, METHOD_COEFFICIENT) not in pairs, "a tree has no coefficients"
    for model in IMPORTANCE_MODELS:
        assert (model, METHOD_PERMUTATION) in pairs


def test_designated_candidate_is_t4_2_choice(analysis):
    assert analysis.designated == PINNED_DESIGNATED
    assert analysis.designated in analysis.models
    assert analysis.decision["designated_candidate"] == analysis.designated
    assert set(analysis.decision["pr_auc"]) == set(IMPORTANCE_MODELS)


def test_encoded_table_schema_and_deterministic_order(analysis):
    encoded = analysis.encoded
    assert tuple(encoded.columns) == ENCODED_COLUMNS
    assert not encoded.duplicated(["model", "method", "feature"]).any()
    assert set(encoded["admitted"]) <= {"engineered", "billing", "source"}
    assert set(encoded["source_column"]) == set(MODEL_INPUT_COLUMNS)
    # Coefficient rows carry no spread; the permutation rows do.
    coefficient_rows = encoded.loc[encoded["method"] == METHOD_COEFFICIENT]
    assert (coefficient_rows["importance_std"] == 0.0).all()

    model_rank = {name: index for index, name in enumerate(IMPORTANCE_MODELS)}
    method_rank = {name: index for index, name in enumerate(METHODS)}
    expected = (
        encoded.assign(
            _model=encoded["model"].map(model_rank),
            _method=encoded["method"].map(method_rank),
        )
        .sort_values(["_model", "_method", "source_column", "feature"], kind="stable")
        .drop(columns=["_model", "_method"])
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(encoded, expected)


def test_aggregation_preserves_the_per_column_total(analysis):
    for (model, method), aggregated in analysis.aggregated.items():
        block = analysis.encoded.loc[
            (analysis.encoded["model"] == model) & (analysis.encoded["method"] == method)
        ]
        assert tuple(aggregated.columns) == AGGREGATE_COLUMNS
        assert set(aggregated["source_column"]) == set(block["source_column"])
        assert float(aggregated["absolute_importance"].sum()) == pytest.approx(
            float(np.abs(block["importance"]).sum()), abs=1e-9
        )
        assert int(aggregated["n_encoded_columns"].sum()) == len(block)


def test_top_tables_are_complete_and_ordered(analysis):
    for (model, method), top in analysis.tops.items():
        assert tuple(top.columns) == TOP_COLUMNS
        assert len(top) == TOP_N
        assert tuple(top["rank"]) == tuple(range(1, TOP_N + 1))
        assert set(top["source_column"]) <= set(MODEL_INPUT_COLUMNS)
        assert set(top["admitted"]) <= {"engineered", "billing", "source"}
        values = list(top["aggregated_importance"])
        assert values == sorted(values, reverse=True)
        if method == METHOD_COEFFICIENT:
            assert set(top["direction"]) <= {"up", "down", "none"}
        else:
            assert set(top["direction"]) == {""}, "a non-negative measure has no direction"


def test_permutation_importance_is_positive_for_a_model_with_signal(analysis):
    for model in IMPORTANCE_MODELS:
        aggregated = analysis.aggregated[(model, METHOD_PERMUTATION)]
        assert float(aggregated["absolute_importance"].sum()) > 0.0
        assert np.isfinite(np.asarray(aggregated["absolute_importance"])).all()


def test_native_and_permutation_importance_disagree_somewhere(analysis):
    """The contrast is not cosmetic: the two methods do not rank identically."""
    tree = "tuned_random_forest"
    permutation_top = analysis.tops[(tree, METHOD_PERMUTATION)]
    native_top = analysis.tops[(tree, METHOD_NATIVE)]
    agreement = rank_agreement(
        analysis.aggregated[(tree, METHOD_PERMUTATION)],
        analysis.aggregated[(tree, METHOD_NATIVE)],
    )
    assert 0.0 <= agreement <= 1.0
    assert (
        agreement < 1.0
        or permutation_top["source_column"].iloc[0] != native_top["source_column"].iloc[0]
    )


def test_rank_agreement_rejects_mismatched_tables(analysis):
    left = analysis.aggregated[("tuned_logistic_regression", METHOD_PERMUTATION)]
    with pytest.raises(ImportanceError, match="not an aggregated importance table"):
        rank_agreement(left, pd.DataFrame({"source_column": ["tenure"]}))
    with pytest.raises(ImportanceError, match="same source columns"):
        rank_agreement(left, left.iloc[:3])


# --------------------------------------------------------------------------- #
# 7. The written artifacts
# --------------------------------------------------------------------------- #


def test_report_regenerates_byte_identically(analysis, report_text, tmp_path):
    first = write_importance_report(analysis, path=tmp_path / "first.md")
    second = write_importance_report(analysis, path=tmp_path / "second.md")
    assert first.read_bytes() == second.read_bytes()
    assert first.read_text(encoding="utf-8") == report_text


def test_committed_report_matches_a_regeneration(analysis, report_text):
    assert DEFAULT_REPORT_PATH.exists(), "run `.venv/bin/python -m src.importance`"
    assert DEFAULT_REPORT_PATH.read_text(encoding="utf-8") == report_text


def test_csv_regenerates_byte_identically_and_uses_six_decimals(analysis, tmp_path):
    first = save_importance_table(analysis.encoded, tmp_path / "first.csv")
    second = save_importance_table(analysis.encoded, tmp_path / "second.csv")
    assert first.read_bytes() == second.read_bytes()
    assert first.read_bytes() == DEFAULT_TABLE_PATH.read_bytes(), (
        "the committed CSV must match a regeneration"
    )
    text = first.read_text(encoding="utf-8")
    header = text.splitlines()[0]
    assert header == ",".join(ENCODED_COLUMNS)
    assert text.endswith("\n")
    sample = text.splitlines()[1].split(",")
    for column in ("importance", "importance_std"):
        value = sample[ENCODED_COLUMNS.index(column)]
        assert value.count(".") == 1
        assert len(value.split(".")[1]) == 6


def test_report_states_the_required_caveats(report_text):
    for phrase in (
        "correlation",
        "not a causal effect",
        "retrospective",
        "not a forecast",
        "T4.4",
        "average_precision",
        "permutation",
        "mixed sign",
        "ADMITTED_FEATURES",
        "SELECTED_BILLING_COLUMNS",
        "n_repeats=10",
        "random_state=42",
    ):
        assert phrase in report_text, f"the report must state {phrase!r}"


def test_report_avoids_causal_verbs(report_text):
    lowered = report_text.lower()
    for verb in ("drives", "causes", "leads to", "reduces churn", "lowers churn"):
        assert verb not in lowered, f"the report must not use the causal verb {verb!r}"


def test_report_shows_the_designated_top_tables(report_text, analysis):
    top = analysis.tops[(analysis.designated, METHOD_PERMUTATION)]
    assert f"`{analysis.designated}`" in report_text
    for row in top.head(3).itertuples(index=False):
        assert f"`{row.source_column}`" in report_text
    # One row per rank in the rendered top-15 table of the designated candidate.
    assert f"| 15 |" in report_text
    assert "| 16 |" not in report_text


# --------------------------------------------------------------------------- #
# 8. No test-set use
# --------------------------------------------------------------------------- #


def test_no_split_loader_is_called():
    tree = _module_tree()
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
            called |= _called_function_names(node)
    assert not (called & FORBIDDEN_SPLIT_LOADERS), (
        f"src/importance.py must not call {sorted(called & FORBIDDEN_SPLIT_LOADERS)}"
    )


def test_loaded_frames_have_the_documented_sizes_and_are_disjoint_from_test(analysis):
    train_frame = load_clean_train_frame()
    validation_frame = load_validation_frame()
    assert len(train_frame) == TRAIN_ROWS
    assert len(validation_frame) == VALIDATION_ROWS
    assert analysis.n_train_rows == TRAIN_ROWS
    assert analysis.n_eval_rows == VALIDATION_ROWS
    assert not set(train_frame[ID_COLUMN]) & set(validation_frame[ID_COLUMN])
    assert set(validation_frame[TARGET].unique()) == {0, 1}

    # Labels only: the split membership, never a test row's features.
    indices = pd.read_csv(INDICES_PATH)
    by_split = {
        name: set(indices.loc[indices["split"] == name, "row_index"].astype("int64"))
        for name in ("train", "validation", "test")
    }
    assert {name: len(rows) for name, rows in by_split.items()} == {
        "train": TRAIN_ROWS,
        "validation": VALIDATION_ROWS,
        "test": TEST_ROWS,
    }
    assert not (by_split["train"] | by_split["validation"]) & by_split["test"]
    assert by_split["train"] | by_split["validation"] | by_split["test"] == set(
        range(TOTAL_ROWS)
    )
    assert not by_split["train"] & by_split["validation"]


# --------------------------------------------------------------------------- #
# 9. No frozen statistics in src/
# --------------------------------------------------------------------------- #


def test_module_holds_no_frozen_float():
    """A measured importance is evidence, not an invariant: ``src`` stores none."""
    float_constants = {
        name: value
        for name, value in vars(importance_module).items()
        if name.isupper() and isinstance(value, float)
    }
    assert set(float_constants) == set(), (
        f"measured floats must not be frozen in src: {sorted(float_constants)}"
    )

    source = (PROJECT_ROOT / "src" / "importance.py").read_text(encoding="utf-8")
    for forbidden in (
        "MEASURED_IMPORTANCE",
        "EXPECTED_IMPORTANCE",
        "FROZEN_IMPORTANCE",
        "TOP_FEATURES",
        "IMPORTANCE_VALUES",
        "EXPECTED_ROWS",
    ):
        assert forbidden not in source, f"{forbidden} must not be frozen in src"
    # The measured top source column of the designated candidate is evidence too.
    assert '"tenure"' not in source
    assert "'tenure'" not in source

    for name, value in vars(importance_module).items():
        if not name.isupper():
            continue
        if isinstance(value, (list, tuple)) and value and all(
            isinstance(item, float) for item in value
        ):
            raise AssertionError(f"{name} looks like a frozen list of measured values")


def test_import_time_assertions_are_structural_only():
    tree = _module_tree()
    module_asserts = [node for node in tree.body if isinstance(node, ast.Assert)]
    assert module_asserts, "expected the structural import-time assertions"
    for node in module_asserts:
        assert not any(
            isinstance(child, ast.Constant) and isinstance(child.value, float)
            for child in ast.walk(node.test)
        ), "an import-time assertion compares against a float literal"


def test_module_imports_under_python_optimised_mode():
    result = subprocess.run(
        [sys.executable, "-O", "-c", "import src.importance"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_raw_data_and_split_indices_unchanged():
    assert hashlib.sha256(RAW_PATH.read_bytes()).hexdigest() == RAW_SHA256
    assert hashlib.sha256(INDICES_PATH.read_bytes()).hexdigest() == INDICES_SHA256
