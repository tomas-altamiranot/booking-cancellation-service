"""Shared fixtures.

The dataset is 16 MB and the model takes minutes to fit, so neither is built
here. Tests that need them skip when they are absent, and say why. Tests that
only need to pin a contract use a small synthetic frame instead, so the suite
stays runnable on a clean checkout.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "hotels.csv"
MODEL = ROOT / "models" / "model.joblib"

needs_data = pytest.mark.skipif(
    not DATA.exists(), reason="dataset absent — run python src/data.py")
needs_model = pytest.mark.skipif(
    not MODEL.exists(), reason="model absent — run python src/train_lgbm.py")


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """A minimal frame carrying every column the pipeline expects, plus the
    ones it is supposed to throw away.

    Built from the module's own column lists rather than hand-typed. A
    hand-typed fixture drifts the moment someone adds a feature, and then the
    test that should have caught it fails for the wrong reason.
    """
    from data import LEAKY_COLUMNS, TARGET
    from features import CATEGORICAL, NUMERIC, POST_BOOKING

    n = 4
    frame = {TARGET: [0, 1, 0, 1]}
    for col in NUMERIC:
        frame[col] = [5, 300, 12, 88]
    for col in CATEGORICAL:
        frame[col] = ["A", "B", "A", "B"]
    # Values the pipeline has to handle rather than crash on.
    frame["hotel"] = ["City Hotel", "Resort Hotel"] * 2
    frame["deposit_type"] = ["No Deposit", "Non Refund"] * 2
    frame["agent"] = [9.0, None, 240.0, None]
    frame["company"] = [None, 40.0, None, None]
    frame["children"] = [0.0, None, 1.0, 0.0]
    # Columns that must not reach the model. Named literally as well as from
    # the source lists: if a column is quietly dropped from those lists, the
    # fixture must still carry it, or the test guarding it stops looking.
    forbidden = set(LEAKY_COLUMNS) | set(POST_BOOKING) | {
        "reservation_status", "reservation_status_date",
        "assigned_room_type", "booking_changes", "days_in_waiting_list"}
    for col in sorted(forbidden):
        frame[col] = ["Check-Out", "Canceled", "Check-Out", "No-Show"][:n]
    return pd.DataFrame(frame)
