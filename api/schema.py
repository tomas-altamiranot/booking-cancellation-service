"""Request and response shapes for the prediction service.

Every field here is something the business knows at the moment a booking is
made. Nothing that only exists later can be sent, because nothing that only
exists later went into the model.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MONTHS = Literal["January", "February", "March", "April", "May", "June",
                 "July", "August", "September", "October", "November",
                 "December"]


class Booking(BaseModel):
    """One booking, as it looks the instant it is created."""

    hotel: Literal["City Hotel", "Resort Hotel"]
    lead_time: int = Field(ge=0, le=1000,
                           description="Days between booking and arrival.")
    arrival_date_year: int = Field(ge=2000, le=2100)
    arrival_date_month: MONTHS
    arrival_date_week_number: int = Field(ge=1, le=53)
    arrival_date_day_of_month: int = Field(ge=1, le=31)
    stays_in_weekend_nights: int = Field(ge=0, le=30)
    stays_in_week_nights: int = Field(ge=0, le=60)
    adults: int = Field(ge=0, le=30)
    children: float = Field(default=0, ge=0, le=20)
    babies: int = Field(default=0, ge=0, le=20)
    meal: str = "BB"
    country: str = Field(default="PRT", min_length=2, max_length=4)
    market_segment: str = "Online TA"
    distribution_channel: str = "TA/TO"
    is_repeated_guest: int = Field(default=0, ge=0, le=1)
    previous_cancellations: int = Field(default=0, ge=0)
    previous_bookings_not_canceled: int = Field(default=0, ge=0)
    reserved_room_type: str = "A"
    deposit_type: Literal["No Deposit", "Non Refund", "Refundable"] = "No Deposit"
    agent: str = "none"
    company: str = "none"
    customer_type: Literal["Transient", "Transient-Party", "Contract",
                           "Group"] = "Transient"
    adr: float = Field(default=100.0, description="Average daily rate.")
    required_car_parking_spaces: int = Field(default=0, ge=0, le=10)
    total_of_special_requests: int = Field(default=0, ge=0, le=10)

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "hotel": "City Hotel",
                "lead_time": 300,
                "arrival_date_year": 2017,
                "arrival_date_month": "August",
                "arrival_date_week_number": 32,
                "arrival_date_day_of_month": 10,
                "stays_in_weekend_nights": 2,
                "stays_in_week_nights": 5,
                "adults": 2,
                "market_segment": "Groups",
                "deposit_type": "No Deposit",
                "total_of_special_requests": 0,
                "adr": 95.0,
            }]
        }
    }


class Prediction(BaseModel):
    probability: float = Field(description="Probability the booking is cancelled.")
    will_cancel: bool = Field(description="probability >= threshold.")
    threshold: float = Field(description="Cut-off applied to this request.")
    model_trained_at: str


class Health(BaseModel):
    status: str
    model_loaded: bool
    default_threshold: float | None = None
    trained_at: str | None = None
