"""Contract of the prediction service.

These do not check that the model is accurate — reports/model.md does that.
They check that the service keeps its promises: it rejects what it cannot
score, it applies the threshold it was given, and it says what it is serving.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from conftest import needs_model

HIGH_RISK = {
    "hotel": "City Hotel", "lead_time": 300, "arrival_date_year": 2017,
    "arrival_date_month": "August", "arrival_date_week_number": 32,
    "arrival_date_day_of_month": 10, "stays_in_weekend_nights": 2,
    "stays_in_week_nights": 5, "adults": 2, "market_segment": "Groups",
    "deposit_type": "No Deposit", "total_of_special_requests": 0, "adr": 95.0,
}
LOW_RISK = {**HIGH_RISK, "lead_time": 5, "market_segment": "Direct",
            "distribution_channel": "Direct", "is_repeated_guest": 1,
            "total_of_special_requests": 2, "required_car_parking_spaces": 1}


@pytest.fixture(scope="module")
def client():
    from api.main import app
    with TestClient(app) as c:      # the context manager runs startup
        yield c


@needs_model
def test_health_reports_a_loaded_model(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert 0 < body["default_threshold"] < 1


@needs_model
def test_model_info_exposes_held_out_metrics(client):
    """A score is uninterpretable without the model's record on unseen data."""
    body = client.get("/model-info").json()
    assert "test_metrics" in body and body["test_metrics"]
    assert "hyperparameters" in body


@needs_model
def test_predict_returns_a_probability(client):
    body = client.post("/predict", json=HIGH_RISK).json()
    assert 0.0 <= body["probability"] <= 1.0
    assert isinstance(body["will_cancel"], bool)


@needs_model
def test_risky_booking_scores_above_a_safe_one(client):
    """Not a check on accuracy — a check that the ordering is not inverted.

    Swapping the sign of a probability somewhere is a real and quiet bug: every
    metric in the report still looks plausible if it happens after training.
    """
    risky = client.post("/predict", json=HIGH_RISK).json()["probability"]
    safe = client.post("/predict", json=LOW_RISK).json()["probability"]
    assert risky > safe


@needs_model
@pytest.mark.parametrize("threshold,expected", [(0.01, True), (0.99, False)])
def test_threshold_decides_the_verdict_not_the_model(client, threshold, expected):
    """Same booking, same probability, opposite verdict.

    The cut-off is the business's decision, and this pins that it is honoured
    rather than hard-coded at 0.5.
    """
    body = client.post(f"/predict?threshold={threshold}", json=HIGH_RISK).json()
    assert body["threshold"] == threshold
    assert body["will_cancel"] is expected


@needs_model
@pytest.mark.parametrize("field,bad", [
    ("lead_time", -5),               # cannot book in the past
    ("adults", 999),                 # outside anything the model has seen
    ("arrival_date_month", "Smarch"),
    ("deposit_type", "Maybe"),
    ("arrival_date_week_number", 60),
])
def test_impossible_values_are_rejected(client, field, bad):
    """422, not a prediction.

    A model will happily score nonsense and return a confident number. The
    validation layer is what stops a typo upstream from becoming a decision.
    """
    assert client.post("/predict", json={**HIGH_RISK, field: bad}).status_code == 422


@needs_model
def test_unknown_country_does_not_crash(client):
    """Categories unseen in training must degrade, not explode.

    The encoder was fitted with handle_unknown="infrequent_if_exist" for this.
    """
    body = client.post("/predict", json={**HIGH_RISK, "country": "ZZZ"})
    assert body.status_code == 200
