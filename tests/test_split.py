"""Tests for the T1.1 stratified split (src/split.py)."""

from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from src.split import (
    ID_COLUMN,
    INDICES_PATH,
    RAW_PATH,
    SPLIT_NAMES,
    TARGET,
    describe_splits,
    get_splits,
    load_or_create_split_indices,
    load_raw,
    make_split_indices,
    verify_split_indices,
)

RAW_SHA256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return load_raw()


@pytest.fixture(scope="module")
def indices(frame: pd.DataFrame) -> pd.DataFrame:
    return make_split_indices(frame)


def test_split_is_disjoint_and_complete(frame, indices):
    verify_split_indices(frame, indices)


def test_no_train_test_overlap(indices):
    sets = {name: set(indices.loc[indices["split"] == name, "row_index"]) for name in SPLIT_NAMES}
    assert not (sets["train"] & sets["validation"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["validation"] & sets["test"])


def test_split_is_deterministic(frame, indices):
    again = make_split_indices(frame)
    pd.testing.assert_frame_equal(indices, again)


def test_split_proportions_and_stratification(frame, indices):
    summary = describe_splits(frame, indices).set_index("split")
    assert summary.loc["test", "share_of_data"] == pytest.approx(0.20, abs=0.01)
    assert summary.loc["validation", "share_of_data"] == pytest.approx(0.16, abs=0.01)
    assert summary.loc["train", "share_of_data"] == pytest.approx(0.64, abs=0.01)
    assert summary["churn_rate_delta_vs_overall"].abs().max() <= 0.01


def test_splits_reconstruct_frames(frame, indices):
    train, validation, test = get_splits(frame, indices)
    assert len(train) + len(validation) + len(test) == len(frame)
    assert list(train.columns) == list(frame.columns)
    assert set(train[ID_COLUMN]).isdisjoint(test[ID_COLUMN])
    assert train[TARGET].isin(["Yes", "No"]).all()


def test_saved_indices_match_generated(frame, indices):
    if not INDICES_PATH.exists():
        pytest.skip("split indices not generated yet")
    saved = pd.read_csv(INDICES_PATH)
    pd.testing.assert_frame_equal(saved, indices)


def test_load_or_create_reuses_saved_indices(frame, indices):
    reused = load_or_create_split_indices(frame)
    assert INDICES_PATH.exists()
    pd.testing.assert_frame_equal(reused, indices)


def test_raw_data_unchanged():
    digest = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()
    assert digest == RAW_SHA256, "raw dataset was modified"
