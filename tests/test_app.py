"""Tests for the single-customer Streamlit demo in ``app.py`` (T5.4).

No Streamlit server is started and no test row is read: ``app`` is imported as an
ordinary module (its ``import streamlit`` lives inside :func:`app.main`), and the
one artifact used here is built from the training and validation rows only and
kept in memory, so nothing depends on the git-ignored ``models/`` directory.

The pinned ``0.368587`` is the validation-derived threshold recorded in
``reports/model_card.md`` / ``reports/threshold_analysis.md``; it is asserted
against the **artifact**, never against a constant in ``app.py``.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import app
from app import FEATURE_FIELDS, DemoInputError, default_row, score, validate_row
from src.data import FEATURE_COLUMNS, KNOWN_CATEGORIES
from src.predict import build_artifact

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
APP_SOURCE = PROJECT_ROOT / "app.py"

#: The threshold the committed model card records (measured on validation).
PINNED_THRESHOLD = 0.368587

#: Functions the app must never call: they materialise the saved splits, including
#: the test split.
FORBIDDEN_SPLIT_LOADERS = {
    "get_splits",
    "load_raw",
    "split_frames_for_verification",
    "clean_splits",
    "describe_splits",
    "load_or_create_split_indices",
}


@pytest.fixture(scope="module")
def artifact() -> dict[str, object]:
    """The real T5.1 artifact, built once from training + validation rows only."""
    return build_artifact()


def _module_tree() -> ast.Module:
    return ast.parse(APP_SOURCE.read_text(encoding="utf-8"))


def _imports(node, inside_function: bool = False) -> list[tuple[str, bool]]:
    """Return ``(top_level_module, inside_function)`` for every import statement."""
    found: list[tuple[str, bool]] = []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        inside_function = True
    if isinstance(node, ast.Import):
        found.extend(
            (alias.name.split(".")[0], inside_function) for alias in node.names
        )
    elif isinstance(node, ast.ImportFrom):
        found.append(((node.module or "").split(".")[0], inside_function))
    for child in ast.iter_child_nodes(node):
        found.extend(_imports(child, inside_function))
    return found


def _called_names(node) -> set[str]:
    """Names of every function/method called inside an AST node (not raw text)."""
    names: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            target = child.func
            if isinstance(target, ast.Name):
                names.add(target.id)
            elif isinstance(target, ast.Attribute):
                names.add(target.attr)
    return names


# --------------------------------------------------------------------------- #
# 1. The form cannot drift from the model's input contract
# --------------------------------------------------------------------------- #


def test_feature_fields_match_the_model_input_contract():
    assert tuple(field.name for field in FEATURE_FIELDS) == FEATURE_COLUMNS
    assert len(FEATURE_FIELDS) == len(FEATURE_COLUMNS) == 19
    assert all(field.kind in app.WIDGET_KINDS for field in FEATURE_FIELDS)
    assert all(field.help.strip() for field in FEATURE_FIELDS)


def test_every_categorical_level_comes_from_known_categories():
    categorical = [field for field in FEATURE_FIELDS if field.name in KNOWN_CATEGORIES]
    assert len(categorical) == len(KNOWN_CATEGORIES) == 15
    for field in categorical:
        assert field.kind == "select"
        assert set(field.levels) == KNOWN_CATEGORIES[field.name]

    numeric = [field.name for field in FEATURE_FIELDS if field.name not in KNOWN_CATEGORIES]
    assert numeric == ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]


def test_numeric_fields_document_their_bounds():
    fields = {field.name: field for field in FEATURE_FIELDS}
    assert fields["tenure"].minimum == 0
    assert fields["tenure"].hard_maximum == 72
    assert fields["tenure"].integer is True
    assert set(fields["SeniorCitizen"].levels) == {0, 1}
    for name in ("MonthlyCharges", "TotalCharges"):
        assert fields[name].minimum == 0
        assert fields[name].hard_maximum is None, (
            "the widget maximum of a billed amount is a UI convenience, not a "
            "validated bound"
        )


# --------------------------------------------------------------------------- #
# 2. The illustrative row
# --------------------------------------------------------------------------- #


def test_default_row_is_a_fresh_illustrative_row_inside_every_bound():
    first = default_row()
    second = default_row()
    assert first == second and first is not second
    assert set(first) == set(FEATURE_COLUMNS)

    cleaned = validate_row(first)
    assert tuple(cleaned) == FEATURE_COLUMNS
    for field in FEATURE_FIELDS:
        if field.minimum is not None:
            assert field.minimum <= cleaned[field.name] <= field.maximum


def test_default_row_validates_and_scores(artifact):
    result = score(default_row(), artifact)
    assert 0.0 <= result["churn_probability"] <= 1.0
    assert result["churn_prediction"] in (0, 1)


# --------------------------------------------------------------------------- #
# 3. Scoring
# --------------------------------------------------------------------------- #


def test_score_returns_the_documented_shape(artifact):
    result = score(default_row(), artifact)
    assert set(result) == {
        "churn_probability",
        "churn_prediction",
        "threshold",
        "decision",
    }
    probability = result["churn_probability"]
    threshold = result["threshold"]
    predicted = result["churn_prediction"]
    assert isinstance(probability, float) and 0.0 <= probability <= 1.0
    assert isinstance(threshold, float) and 0.0 <= threshold <= 1.0
    assert predicted == int(probability >= threshold)
    assert result["decision"] == ("contact" if predicted == 1 else "no contact")


def test_score_is_deterministic(artifact):
    first = score(default_row(), artifact)
    second = score(default_row(), artifact)
    assert first == second
    assert first["churn_probability"] == second["churn_probability"]


def test_threshold_is_read_from_the_artifact(artifact):
    result = score(default_row(), artifact)
    assert result["threshold"] == float(artifact["threshold"])
    assert result["threshold"] == pytest.approx(PINNED_THRESHOLD, abs=5e-7)
    # ... and it is nowhere in the app's source.
    assert "0.368587" not in APP_SOURCE.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# 4. Input validation
# --------------------------------------------------------------------------- #


def test_missing_column_raises_naming_the_column():
    row = default_row()
    del row["tenure"]
    with pytest.raises(DemoInputError, match="tenure"):
        validate_row(row)


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("tenure", float("nan")),
        ("tenure", -1),
        ("tenure", 73),
        ("tenure", 2.5),
        ("SeniorCitizen", 2),
        ("MonthlyCharges", -10.0),
        ("TotalCharges", float("inf")),
        ("TotalCharges", "not a number"),
        ("InternetService", "Dial-up"),
        ("Contract", "Three year"),
        ("Partner", ""),
    ],
)
def test_invalid_values_raise_with_the_offending_column(column, value):
    row = default_row()
    row[column] = value
    with pytest.raises(DemoInputError) as excinfo:
        validate_row(row)
    assert column in str(excinfo.value)


def test_extra_column_raises_instead_of_being_ignored():
    row = default_row()
    row["junk"] = 1
    with pytest.raises(DemoInputError) as excinfo:
        validate_row(row)
    assert "junk" in str(excinfo.value)


def test_identifier_and_target_columns_are_dropped_with_a_warning():
    row = default_row()
    row["customerID"] = "0000-DEMO"
    row["Churn"] = 1
    with pytest.warns(UserWarning, match="ignored"):
        cleaned = validate_row(row)
    assert tuple(cleaned) == FEATURE_COLUMNS
    assert "customerID" not in cleaned and "Churn" not in cleaned


def test_target_column_never_changes_the_score(artifact):
    baseline = score(default_row(), artifact)["churn_probability"]
    labelled = dict(default_row(), customerID="0000-DEMO", Churn=1)
    with pytest.warns(UserWarning, match="ignored"):
        assert score(labelled, artifact)["churn_probability"] == baseline


def test_categorical_whitespace_is_normalised():
    row = default_row()
    row["Partner"] = "  Yes  "
    assert validate_row(row)["Partner"] == "Yes"


# --------------------------------------------------------------------------- #
# 5. Structural guards on the source
# --------------------------------------------------------------------------- #


def test_streamlit_is_imported_only_inside_a_function_body():
    streamlit_imports = [
        (name, inside) for name, inside in _imports(_module_tree()) if name == "streamlit"
    ]
    assert streamlit_imports == [("streamlit", True)], (
        "app.py must import streamlit exactly once, inside main(), so `import app` "
        f"works in a plain interpreter; got {streamlit_imports}"
    )


def test_module_exposes_no_top_level_streamlit_name():
    assert not hasattr(app, "st")
    assert "st" not in vars(app)


def test_no_split_loader_is_referenced():
    tree = _module_tree()
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    assert not names & FORBIDDEN_SPLIT_LOADERS, (
        f"app.py must never load a split, references "
        f"{sorted(names & FORBIDDEN_SPLIT_LOADERS)}"
    )
    source = APP_SOURCE.read_text(encoding="utf-8")
    for loader in FORBIDDEN_SPLIT_LOADERS:
        assert loader not in source, f"{loader} must not appear in app.py"


def test_module_freezes_no_measured_statistic():
    source = APP_SOURCE.read_text(encoding="utf-8")
    for measured in ("0.368587", "0.674360", "4,507", "1,127", "1,409"):
        assert measured not in source, f"{measured} is a measurement, not a constant"

    for node in _module_tree().body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            targets = [node.target.id]
        else:
            continue
        for name in targets:
            if name.isupper():
                _assert_no_float_literal(node.value, name)


def _assert_no_float_literal(value, name: str) -> None:
    """Fail when an uppercase constant is a bare float (or a container of floats).

    Widget bounds passed as arguments to :class:`app.FeatureField` are documented
    rules of the form, so a call expression is allowed; ``THRESHOLD = 0.368587``
    and ``BOUNDS = (0.1, 0.9)`` are not.
    """
    if isinstance(value, ast.Call):
        return
    if isinstance(value, ast.Constant) and isinstance(value.value, float):
        pytest.fail(f"{name} is a bare float constant; measured values belong in tests")
    if isinstance(value, (ast.Tuple, ast.List, ast.Set)):
        for element in value.elts:
            _assert_no_float_literal(element, name)


# --------------------------------------------------------------------------- #
# 6. Streamlit smoke test (no server)
# --------------------------------------------------------------------------- #


def test_main_is_callable_without_a_running_server():
    pytest.importorskip("streamlit")
    assert callable(app.main)
    main_function = next(
        node
        for node in ast.walk(_module_tree())
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    imported = [
        alias.name
        for node in main_function.body
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    assert imported == ["streamlit"]
    assert _called_names(main_function) >= {
        "set_page_config",
        "form",
        "form_submit_button",
        "metric",
        "columns",
        "_widget",
    }
    widget_function = next(
        node
        for node in ast.walk(_module_tree())
        if isinstance(node, ast.FunctionDef) and node.name == "_widget"
    )
    assert _called_names(widget_function) >= {"selectbox", "slider"}
