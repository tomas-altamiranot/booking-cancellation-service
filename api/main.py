"""Prediction service.

    uvicorn api.main:app --reload

The model is loaded once at startup, not per request. Train it first with
`python src/train_lgbm.py`; the service reports unhealthy until it exists.
"""
from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from api.schema import Booking, Health, Prediction  # noqa: E402

MODEL_PATH = ROOT / "models" / "model.joblib"
META_PATH = ROOT / "models" / "metadata.json"

state: dict = {"model": None, "meta": {}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once, at startup.

    Loading per request would pay an 11 MB deserialisation on every call.
    A missing model is not a crash: the service starts and reports it through
    /health, so an orchestrator can see the reason rather than a restart loop.
    """
    if MODEL_PATH.exists():
        state["model"] = joblib.load(MODEL_PATH)
        state["meta"] = json.loads(META_PATH.read_text(encoding="utf-8"))
        print(f"model loaded, default threshold "
              f"{state['meta'].get('default_threshold')}")
    else:
        print(f"no model at {MODEL_PATH} — run python src/train_lgbm.py")
    yield
    state.clear()


app = FastAPI(
    title="Booking Cancellation Service",
    description="Scores a booking for cancellation risk at the moment it is "
                "made. See reports/ for how the model was built and what it "
                "is worth.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=Health)
def health() -> Health:
    if state["model"] is None:
        return Health(status="degraded", model_loaded=False)
    return Health(status="ok", model_loaded=True,
                  default_threshold=state["meta"].get("default_threshold"),
                  trained_at=state["meta"].get("trained_at"))


@app.get("/model-info")
def model_info() -> dict:
    """Hyperparameters and held-out metrics of the model being served.

    A score is not interpretable without knowing what the model scored on a
    set it had never seen.
    """
    if state["model"] is None:
        raise HTTPException(503, "model not loaded")
    return state["meta"]


@app.post("/predict", response_model=Prediction)
def predict(
    booking: Booking,
    threshold: float | None = Query(
        default=None, ge=0.0, le=1.0,
        description="Override the default cut-off. Lower catches more "
                    "cancellations and raises false alarms; higher does the "
                    "opposite. The right value depends on what each mistake "
                    "costs, which is a business decision, not a model one.",
    ),
) -> Prediction:
    if state["model"] is None:
        raise HTTPException(503, "model not loaded — run python src/train_lgbm.py")

    cut = threshold if threshold is not None else state["meta"]["default_threshold"]
    row = pd.DataFrame([booking.model_dump()])
    proba = float(state["model"].predict_proba(row)[0, 1])
    return Prediction(
        # Six places, not four: the model genuinely returns values like
        # 3.7e-05, and rounding those to 0.0 would read as impossible.
        probability=round(proba, 6),
        will_cancel=proba >= cut,
        threshold=cut,
        model_trained_at=state["meta"].get("trained_at", "unknown"),
    )
