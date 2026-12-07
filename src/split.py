"""Reproducible stratified train/validation/test split (T1.1).

The raw CSV is treated as read-only. This module only *reads* it and writes the
resulting row indices to ``data/processed/split_indices.csv`` so that every later
phase reuses exactly the same split instead of re-splitting the data.

Split design
------------
The task default is an 80/20 train/test split. Because later phases also need a
validation set for model selection, the 20% validation share is carved out of the
training portion only::

    full data --80/20--> train_full + test        (test stays untouched)
    train_full --80/20--> train + validation

which yields roughly 64% / 16% / 20% for train / validation / test. Carving the
validation set from the training portion (rather than from the whole dataset)
keeps the test holdout at the requested 20%.

Both splits are stratified on the ``Churn`` target and use ``random_state=42``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TARGET = "Churn"
ID_COLUMN = "customerID"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
INDICES_PATH = PROJECT_ROOT / "data" / "processed" / "split_indices.csv"

TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20  # share of train_full, not of the whole dataset
SPLIT_NAMES = ("train", "validation", "test")


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Read the immutable raw CSV. The file is never written to."""
    return pd.read_csv(path)


def make_split_indices(
    frame: pd.DataFrame,
    test_size: float = TEST_SIZE,
    validation_size: float = VALIDATION_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Create stratified train/validation/test row indices.

    Returns a frame with columns ``row_index`` (positional index into ``frame``),
    ``customerID`` and ``split``, sorted by ``row_index``.
    """
    if TARGET not in frame.columns:
        raise KeyError(f"target column {TARGET!r} not found in frame")
    if ID_COLUMN not in frame.columns:
        raise KeyError(f"id column {ID_COLUMN!r} not found in frame")

    labels = frame[TARGET].to_numpy()
    positions = np.arange(len(frame))

    train_val_pos, test_pos = train_test_split(
        positions,
        test_size=test_size,
        stratify=labels,
        random_state=random_state,
    )
    train_pos, val_pos = train_test_split(
        train_val_pos,
        test_size=validation_size,
        stratify=labels[train_val_pos],
        random_state=random_state,
    )

    parts = []
    for name, pos in (("train", train_pos), ("validation", val_pos), ("test", test_pos)):
        parts.append(
            pd.DataFrame(
                {
                    "row_index": np.sort(pos),
                    "customerID": frame[ID_COLUMN].to_numpy()[np.sort(pos)],
                    "split": name,
                }
            )
        )

    indices = pd.concat(parts, ignore_index=True)
    return indices.sort_values("row_index").reset_index(drop=True)


def save_split_indices(indices: pd.DataFrame, path: Path = INDICES_PATH) -> Path:
    """Persist split indices as CSV (row_index, customerID, split)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    indices.to_csv(path, index=False)
    return path


def load_split_indices(path: Path = INDICES_PATH) -> pd.DataFrame:
    """Load previously saved split indices."""
    return pd.read_csv(path)


def load_or_create_split_indices(
    frame: pd.DataFrame, path: Path = INDICES_PATH
) -> pd.DataFrame:
    """Return the shared split, regenerating it deterministically only if absent.

    This is the entry point later phases should use instead of calling
    ``train_test_split`` again, so every task works on one and the same split.
    """
    if path.exists():
        indices = load_split_indices(path)
    else:
        indices = make_split_indices(frame)
        save_split_indices(indices, path)
    verify_split_indices(frame, indices)
    return indices


def get_splits(
    frame: pd.DataFrame, indices: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return ``(train, validation, test)`` frames for the saved indices."""
    out = {}
    for name in SPLIT_NAMES:
        rows = indices.loc[indices["split"] == name, "row_index"].to_numpy()
        out[name] = frame.iloc[rows].reset_index(drop=True)
    return out["train"], out["validation"], out["test"]


def describe_splits(frame: pd.DataFrame, indices: pd.DataFrame) -> pd.DataFrame:
    """Row counts, shares and target ratios per split (split sanity only)."""
    total = len(frame)
    overall_rate = (frame[TARGET] == "Yes").mean()
    rows = []
    for name in SPLIT_NAMES:
        pos = indices.loc[indices["split"] == name, "row_index"].to_numpy()
        labels = frame[TARGET].to_numpy()[pos]
        rows.append(
            {
                "split": name,
                "n_rows": len(pos),
                "share_of_data": len(pos) / total,
                "churn_yes": int((labels == "Yes").sum()),
                "churn_rate": float((labels == "Yes").mean()),
                "churn_rate_delta_vs_overall": float((labels == "Yes").mean() - overall_rate),
            }
        )
    return pd.DataFrame(rows)


def verify_split_indices(
    frame: pd.DataFrame,
    indices: pd.DataFrame,
    proportion_tolerance: float = 0.01,
    churn_rate_tolerance: float = 0.01,
) -> None:
    """Raise ``AssertionError`` if the persisted split is inconsistent.

    Checks: schema, unique/valid indices, pairwise disjointness, full coverage,
    approximate proportions and stratified target ratios.
    """
    assert list(indices.columns) == ["row_index", "customerID", "split"], (
        f"unexpected columns: {list(indices.columns)}"
    )
    assert set(indices["split"]) == set(SPLIT_NAMES), "missing or unknown split labels"
    assert not indices["row_index"].duplicated().any(), "duplicate row_index found"

    pos = indices["row_index"].to_numpy()
    assert pos.min() >= 0 and pos.max() < len(frame), "row_index out of range"
    assert len(pos) == len(frame), f"expected {len(frame)} rows, got {len(pos)}"
    assert len(set(pos.tolist())) == len(frame), "split rows do not cover the dataset exactly once"

    # customerID must match the row it points at.
    expected_ids = frame[ID_COLUMN].to_numpy()[pos]
    assert np.array_equal(indices["customerID"].to_numpy(), expected_ids), (
        "customerID does not match row_index"
    )

    # Pairwise disjointness (explicit overlap check).
    by_split = {
        name: set(indices.loc[indices["split"] == name, "row_index"].tolist())
        for name in SPLIT_NAMES
    }
    for i, first in enumerate(SPLIT_NAMES):
        for second in SPLIT_NAMES[i + 1 :]:
            overlap = by_split[first] & by_split[second]
            assert not overlap, f"{first}/{second} overlap on {len(overlap)} rows"
    assert sum(len(v) for v in by_split.values()) == len(frame), "splits do not cover all rows"

    # Proportions and target ratios.
    summary = describe_splits(frame, indices)
    expected_shares = {
        "train": (1 - TEST_SIZE) * (1 - VALIDATION_SIZE),
        "validation": (1 - TEST_SIZE) * VALIDATION_SIZE,
        "test": TEST_SIZE,
    }
    for row in summary.itertuples(index=False):
        assert abs(row.share_of_data - expected_shares[row.split]) <= proportion_tolerance, (
            f"{row.split} share {row.share_of_data:.4f} deviates from "
            f"{expected_shares[row.split]:.4f}"
        )
        assert abs(row.churn_rate_delta_vs_overall) <= churn_rate_tolerance, (
            f"{row.split} churn rate is not stratified"
        )


def main() -> None:
    frame = load_raw()
    indices = make_split_indices(frame)
    verify_split_indices(frame, indices)
    path = save_split_indices(indices)
    summary = describe_splits(frame, indices)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nsaved {len(indices)} split rows -> {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
