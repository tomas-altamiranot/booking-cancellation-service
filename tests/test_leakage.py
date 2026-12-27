"""The invariant the whole project rests on.

Two columns in this dataset give the answer away, and a third group is only
filled in after the booking is already decided. A model trained on any of them
scores beautifully and is worthless: at the moment a real booking is made,
none of those values exist yet.

This is the regression test for the bug that would be hardest to notice,
because nothing crashes — the metrics just quietly get better.
"""
from __future__ import annotations

import pandas as pd
import pytest

from conftest import needs_data
from data import LEAKY_COLUMNS, TARGET, load
from features import POST_BOOKING, prepare


def test_leaky_columns_are_named_not_guessed():
    assert "reservation_status" in LEAKY_COLUMNS
    assert "reservation_status_date" in LEAKY_COLUMNS


def test_load_drops_leaky_columns(raw_frame, monkeypatch):
    monkeypatch.setattr("data.load_raw", lambda: raw_frame)
    out = load()
    for col in LEAKY_COLUMNS:
        assert col not in out.columns, f"{col} survived load()"
    assert TARGET in out.columns, "the target must survive"


def test_prepare_excludes_post_booking_columns(raw_frame, monkeypatch):
    """assigned_room_type is the subtle one.

    A room is only ever reassigned to a guest who turned up, so the column
    carries the outcome backwards in time. It reads as an innocent booking
    detail, which is exactly why it needs a test and not a comment.

    The forbidden names are written out here on purpose. An earlier version of
    this test looped over POST_BOOKING, which meant that deleting a name from
    that list also stopped the test from checking it: the test agreed with the
    code by construction and caught nothing. A test has to state the invariant
    independently of the code it guards, or it is only an echo.
    """
    monkeypatch.setattr("data.load_raw", lambda: raw_frame)
    X, _ = prepare(load())
    for col in ("assigned_room_type", "booking_changes", "days_in_waiting_list"):
        assert col not in X.columns, f"{col} is known only after the outcome"
    # And the source list must still name them, so training stays guarded too.
    for col in ("assigned_room_type", "booking_changes", "days_in_waiting_list"):
        assert col in POST_BOOKING, f"{col} was dropped from POST_BOOKING"


def test_target_is_not_a_feature(raw_frame, monkeypatch):
    monkeypatch.setattr("data.load_raw", lambda: raw_frame)
    X, y = prepare(load())
    assert TARGET not in X.columns
    assert len(X) == len(y)


@needs_data
def test_real_dataset_is_clean():
    df = load()
    for col in LEAKY_COLUMNS:
        assert col not in df.columns
    assert len(df) == 119390, "row count changed — the source moved"
    assert df[TARGET].isin([0, 1]).all()


@needs_data
def test_cancellation_rate_is_what_the_reports_claim():
    """The reports quote 37.04%. If the source shifts, they go stale silently."""
    assert load()[TARGET].mean() == pytest.approx(0.3704, abs=0.0005)
