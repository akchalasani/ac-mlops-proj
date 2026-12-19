import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.responses import RedirectResponse

# The DVC-trained model, relative to where the API is started (project root or /app in the image).
MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.joblib")
# Set at image build time to the git commit, so each answer says which build produced it.
MODEL_VERSION = os.environ.get("MODEL_VERSION", "dev")

model = joblib.load(MODEL_PATH)
app = FastAPI(title="Churn API")

class Customer(BaseModel):
    tenure: int
    charges: float
    calls: int
    contract: int
    
@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(customer: Customer):
    row = pd.DataFrame([customer.model_dump()])
    probability = float(model.predict_proba(row)[0][1])
    return {"churn_probability": round(probability, 3), "model_version": MODEL_VERSION}

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")