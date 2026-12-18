import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel 
from fastapi.responses import RedirectResponse
model = joblib.load("model.joblib")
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
    return {"churn_probability": round(probability, 3), "model_version": "1"}

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")