from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="A production RESTful API for real-time transaction fraud inference using XGBoost.",
    version="1.0.0"
)

# Load production artifacts
model = joblib.load('models/xgboost_fraud_model.joblib')
scaler = joblib.load('models/scaler.joblib')

# Pydantic schema for validation
class TransactionData(BaseModel):
    Time: float = Field(..., description="Number of seconds elapsed between this transaction and the first transaction")
    Amount: float = Field(..., description="Transaction amount")
    # V1 to V28 features
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

@app.get("/")
def root():
    return {"status": "online", "model": "XGBoost Credit Card Fraud Classifier"}

@app.post("/predict")
def predict(data: TransactionData):
    try:
        # Convert inputs to DataFrame for matching column ordering
        raw_data = data.dict()
        input_df = pd.DataFrame([raw_data])
        
        # Scale 'Time' and 'Amount' features
        input_df[['Time', 'Amount']] = scaler.transform(input_df[['Time', 'Amount']])
        
        # Predict probability & final binary label
        proba = float(model.predict_proba(input_df)[0, 1])
        prediction = int(model.predict(input_df)[0])
        
        return {
            "fraud_probability": proba,
            "is_fraud": prediction == 1,
            "recommendation": "Review/Block" if prediction == 1 or proba > 0.5 else "Approve"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
