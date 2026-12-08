"""Tests for T5.2: the shared presentation helpers in ``src/reporting.py``.

What is checked
---------------
1. **Byte-stability.** :func:`src.reporting.fixed` produces exactly the bytes
   ``f"{float(value):.{decimals}f}"`` produces, so extracting it from four
   modules cannot move a single character of a committed report. The output is
   asserted twice for the same input (no hidden state) and against the literal
   bytes ``b"0.333333"``.
2. **Markdown escaping.** :func:`md_cell` escapes a literal ``|`` and flattens
   newlines, which is what keeps a table row on one line; :func:`md_table`
   emits the header, the ``---`` separator and exactly one line per row.
3. **One object, not four copies.** ``_fixed``/``_md_cell``/``_md_table`` in
   ``src.evaluation``, ``src.importance``, ``src.predict`` and
   ``src.threshold`` are the *same* function objects as
   ``src.reporting.fixed``/``md_cell``/``md_table`` (``is`` identity), and no
   module defines a local copy again. That is the regression test that stops
   the duplication from creeping back -- four copies can drift silently, one
   shared function cannot.
4. **Presentation only.** ``src/reporting.py`` imports nothing but
   ``__future__``, contains no float literal and calls nothing at import time,
   so importing it can never read or measure data.

These are presentation rules, not measurements: the expected strings here are
formatting contract, never a value taken from a report.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

import src.evaluation
import src.final_evaluation
import src.importance
import src.predict
import src.reporting
import src.threshold
from src.reporting import REPORT_DECIMALS, fixed, md_cell, md_table

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

#: The five report writers that must share the presentation helpers. The first
#: four carried byte-identical copies; ``final_evaluation`` imports ``_fixed``
#: from ``evaluation`` and now shares the precision default too, so a change in
#: one place cannot leave another report's prose quoting a stale number.
REPORTING_MODULES = (
    src.evaluation,
    src.final_evaluation,
    src.importance,
    src.predict,
    src.threshold,
)

#: The local names those modules must now import instead of defining.
ALIASES = {"_fixed": "fixed", "_md_cell": "md_cell", "_md_table": "md_table"}

# --------------------------------------------------------------------------- #
# The single default precision
# --------------------------------------------------------------------------- #


def test_report_decimals_is_the_single_documented_default():
    assert REPORT_DECIMALS == 6
    for module in REPORTING_MODULES:
        assert module.REPORT_DECIMALS is REPORT_DECIMALS, module.__name__


# --------------------------------------------------------------------------- #
# fixed()
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "value",
    [0.0, -0.0, 1.0, -1.0, 0.5, 1 / 3, 0.1234565, 1234.5678901, -3.14159265, 1e-9],
)
def test_fixed_matches_the_builtin_formatting(value):
    """Same bytes as ``f"{float(value):.6f}"`` -- the formatting the reports use."""
    assert fixed(value) == f"{float(value):.{REPORT_DECIMALS}f}"


def test_fixed_accepts_numeric_text_and_an_explicit_precision():
    assert fixed("2.5") == "2.500000"
    assert fixed(1.23456, 2) == "1.23"
    assert fixed(2, 0) == "2"


def test_fixed_is_byte_stable_across_calls():
    assert fixed(1 / 3) == fixed(1 / 3) == "0.333333"
    assert fixed(1 / 3).encode("utf-8") == b"0.333333"
    assert fixed(-0.0).encode("utf-8") == b"-0.000000"


# --------------------------------------------------------------------------- #
# md_cell() and md_table()
# --------------------------------------------------------------------------- #


def test_md_cell_escapes_the_pipe_and_flattens_newlines():
    assert md_cell("a|b") == "a\\|b"
    assert md_cell("line one\nline two") == "line one line two"
    assert md_cell("a|b\nc|d") == "a\\|b c\\|d"
    assert md_cell("plain") == "plain"


def test_md_cell_stringifies_non_text_cells():
    assert md_cell(3) == "3"
    assert md_cell(fixed(0.5)) == "0.500000"


def test_md_table_emits_the_header_the_separator_and_one_line_per_row():
    text = md_table(["model", "score"], [["a|b", fixed(0.5)], ["c", "1"]])
    assert text.split("\n") == [
        "| model | score |",
        "| --- | --- |",
        "| a\\|b | 0.500000 |",
        "| c | 1 |",
    ]


def test_md_table_with_no_rows_is_just_header_and_separator():
    assert md_table(["only"], []) == "| only |\n| --- |"


def test_md_table_separator_has_one_cell_per_header():
    text = md_table(["a", "b", "c"], [["1", "2", "3"]])
    separator = text.split("\n")[1]
    assert separator == "| --- | --- | --- |"


# --------------------------------------------------------------------------- #
# One shared object per helper (the anti-duplication guard)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "module", REPORTING_MODULES, ids=lambda module: module.__name__
)
def test_each_module_imports_the_very_same_helper_objects(module):
    """Every helper a module exposes must be the shared object, not a copy.

    ``final_evaluation`` re-uses ``evaluation``'s import and has no table-cell
    escape of its own, so the check is presence-based; the companion test below
    proves no module defines a local replacement, and this one proves the name
    that *is* exposed resolves to ``src.reporting``.
    """
    exposed = {alias for alias in ALIASES if hasattr(module, alias)}
    assert exposed, f"{module.__name__} exposes none of the shared helpers"
    for alias in exposed:
        assert getattr(module, alias) is getattr(src.reporting, ALIASES[alias]), alias


@pytest.mark.parametrize(
    "module", REPORTING_MODULES, ids=lambda module: module.__name__
)
def test_no_module_defines_a_local_copy_again(module):
    """A re-added ``def _fixed(...)`` would shadow the import and drift silently."""
    source = pathlib.Path(module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    defined = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert not defined & set(ALIASES), f"{module.__name__} redefines a helper"


def test_final_evaluation_keeps_its_own_banner_helper():
    """``_banner`` has a different signature and text per module: not shared."""
    assert hasattr(src.final_evaluation, "_banner")
    assert hasattr(src.evaluation, "_banner")
    assert src.final_evaluation._banner is not src.evaluation._banner


# --------------------------------------------------------------------------- #
# src/reporting.py is presentation only
# --------------------------------------------------------------------------- #


def _reporting_tree() -> ast.Module:
    source = (PROJECT_ROOT / "src" / "reporting.py").read_text(encoding="utf-8")
    return ast.parse(source)


def test_reporting_module_imports_nothing_but_future_annotations():
    tree = _reporting_tree()
    imported = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert len(imported) == 1
    node = imported[0]
    assert isinstance(node, ast.ImportFrom) and node.module == "__future__"


def test_reporting_module_contains_no_float_literal_and_no_import_time_call():
    """No measured constant and nothing evaluated at import beyond definitions."""
    tree = _reporting_tree()
    floats = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, float)
    ]
    assert floats == []

    evaluated = [
        node
        for node in tree.body
        if not isinstance(
            node,
            (
                ast.Expr,  # the docstring
                ast.ImportFrom,
                ast.AnnAssign,  # REPORT_DECIMALS: int = 6
                ast.FunctionDef,
            ),
        )
    ]
    assert evaluated == []
