"""Shared presentation helpers for the written reports (T5.2).

This module is **presentation only**. It formats strings that a report writer
has already decided on: it reads no dataset, fits nothing, computes no
statistic and stores no measured value, so importing it can never fail because
of a data measurement and nothing here can influence a metric, a threshold or a
model choice.

Why the output must be byte-stable
----------------------------------
The committed reports under ``reports/`` are the project's evidence and are
compared by SHA-256: two renders of the same evidence have to produce the same
bytes, so a changed hash is treated as a regression. That is why these helpers
are frozen here instead of being re-implemented per module -- a second copy can
drift by one character (a different rounding call, an unescaped ``|``, a stray
``\\n``) and silently change a report. :data:`REPORT_DECIMALS` is the single
default precision the four report writers share.

No frozen statistics
--------------------
The only constant is an integer formatting precision, which is a presentation
rule rather than a measurement. No import-time assertion here compares a float
literal, and no report value is embedded in this file.
"""

from __future__ import annotations

#: Decimals used by every written report, so a re-render is byte-identical.
REPORT_DECIMALS: int = 6


def fixed(value: object, decimals: int = REPORT_DECIMALS) -> str:
    """Format a number with a fixed number of decimals (byte-stable output)."""
    return f"{float(value):.{decimals}f}"


def md_cell(text: object) -> str:
    """Escape a table cell: a literal ``|`` would end the markdown cell."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a GitHub markdown table from pre-formatted cells."""
    lines = ["| " + " | ".join(md_cell(cell) for cell in headers) + " |"]
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        lines.append("| " + " | ".join(md_cell(cell) for cell in row) + " |")
    return "\n".join(lines)
