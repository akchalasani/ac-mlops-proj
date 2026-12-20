import os
import time
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Response
from fastapi.responses import RedirectResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

# The DVC-trained model, relative to where the API is started (project root or /app in the image).
MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.joblib")
# Set at image build time to the git commit, so each answer says which build produced it.
MODEL_VERSION = os.environ.get("MODEL_VERSION", "dev")
# A customer counts as "flagged" at or above this score (same cut-off as the model card).
FLAG_THRESHOLD = 0.5

model = joblib.load(MODEL_PATH)
app = FastAPI(title="Churn API")

# Prometheus metrics, served at /metrics.
PREDICTIONS = Counter(
    "churn_predictions_total", "Predictions served, by outcome", ["outcome"])
LATENCY = Histogram(
    "churn_prediction_seconds", "Time to compute one prediction",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0))
# The spread of scores: if it moves, the incoming customers (or the model) have changed.
SCORES = Histogram(
    "churn_score", "Churn scores returned",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0))


class Customer(BaseModel):
    """One customer. Limits match the training data; anything else gets a 422 error."""
    model_config = ConfigDict(extra="forbid")  # reject misspelt or unknown fields

    tenure: int = Field(ge=1, le=71, description="Months as a customer")
    charges: float = Field(ge=20, le=140, description="Monthly bill")
    calls: int = Field(ge=0, le=20, description="Support calls made")
    contract: Literal[0, 1, 2] = Field(description="Contract type; higher means a longer commitment")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer):
    start = time.perf_counter()
    row = pd.DataFrame([customer.model_dump()])
    probability = float(model.predict_proba(row)[0][1])
    LATENCY.observe(time.perf_counter() - start)
    SCORES.observe(probability)
    PREDICTIONS.labels("flagged" if probability >= FLAG_THRESHOLD else "not_flagged").inc()
    return {"churn_probability": round(probability, 3), "model_version": MODEL_VERSION}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")
