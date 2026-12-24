"""Feature definitions and the preprocessing pipeline.

The guiding decision here is *when* the prediction happens: at the moment a
booking is made. Anything the business could not know at that instant is
excluded, even when it would improve the score.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import TARGET

# Known only after the booking exists, so unusable for a prediction made when
# it is created.
#
#   assigned_room_type    assigned at the desk. Bookings whose room was changed
#                         cancel 5.4% of the time against 41.6% for the rest,
#                         because a room is only reassigned to a guest who
#                         turned up. Leakage, subtler than reservation_status
#                         because it is not perfectly separating.
#   booking_changes       accumulates between booking and arrival.
#   days_in_waiting_list  likewise.
POST_BOOKING = ["assigned_room_type", "booking_changes", "days_in_waiting_list"]

NUMERIC = [
    "lead_time",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

CATEGORICAL = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "agent",
    "company",
]


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split the frame into the usable features and the target."""
    X = df.drop(columns=[TARGET] + POST_BOOKING)
    # agent and company are identifiers stored as numbers. Treated as numbers
    # they would imply agent 240 is "more" than agent 120, which is meaningless.
    # A missing company is itself informative: it marks a non-corporate booking.
    for c in ["agent", "company"]:
        X[c] = X[c].astype("object").where(X[c].notna(), "none").astype(str)
    return X[NUMERIC + CATEGORICAL], df[TARGET]


def build_preprocessor(min_frequency: int = 50) -> ColumnTransformer:
    """Impute, scale and encode.

    Categories seen fewer than `min_frequency` times are folded into a single
    bucket. Without that, 178 countries and 300-odd agents produce a very wide
    and very sparse matrix in which rare levels are fitted on a handful of rows.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])
