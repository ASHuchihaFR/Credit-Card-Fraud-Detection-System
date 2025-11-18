# fraud_api.py - FastAPI server for real-time fraud detection

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Optional
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
import uvicorn

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Real-time fraud detection for credit card transactions",
    version="1.0.0"
)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def serve_ui():
    """Serve the main UI"""
    return FileResponse("static/index.html")

@app.get("/api")
async def root_api():
    """API status endpoint"""
    return {
        "status": "online",
        "model_loaded": model is not None,
        "model_name": model_name if model else None,
        "timestamp": datetime.now().isoformat()
    }

# Load model at startup
try:
    model_data = joblib.load('fraud_detection_model.pkl')
    model = model_data['model']
    scaler = model_data['scaler']
    feature_names = model_data['feature_names']
    model_name = model_data['model_name']
    print(f"✅ Model loaded: {model_name}")
except Exception as e:
    print(f"⚠️ Error loading model: {e}")
    model = None

class Transaction(BaseModel):
    time: float
    amount: float
    v1: float = 0.0
    v2: float = 0.0
    v3: float = 0.0
    v4: float = 0.0
    v5: float = 0.0
    v6: float = 0.0
    v7: float = 0.0
    v8: float = 0.0
    v9: float = 0.0
    v10: float = 0.0
    v11: float = 0.0
    v12: float = 0.0
    v13: float = 0.0
    v14: float = 0.0
    v15: float = 0.0
    v16: float = 0.0
    v17: float = 0.0
    v18: float = 0.0
    v19: float = 0.0
    v20: float = 0.0
    v21: float = 0.0
    v22: float = 0.0
    v23: float = 0.0
    v24: float = 0.0
    v25: float = 0.0
    v26: float = 0.0
    v27: float = 0.0
    v28: float = 0.0

@app.get("/api/health")
async def root():
    return {
        "status": "online",
        "model_loaded": model is not None,
        "model_name": model_name if model else None
    }

@app.post("/predict")
async def predict_fraud(transaction: Transaction):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        trans_dict = transaction.dict()
        df = pd.DataFrame([{
            'Time': trans_dict['time'],
            'Amount': trans_dict['amount'],
            **{f'V{i}': trans_dict[f'v{i}'] for i in range(1, 29)}
        }])
        
        # Feature engineering (simplified)
        df['Hour'] = (df['Time'] / 3600) % 24
        df['LogAmount'] = np.log1p(df['Amount'])
        
        for col in feature_names:
            if col not in df.columns:
                df[col] = 0
        
        df = df[feature_names]
        df_scaled = scaler.transform(df)
        
        prediction = model.predict(df_scaled)[0]
        probabilities = model.predict_proba(df_scaled)[0]
        
        fraud_prob = float(probabilities[1])
        risk = "HIGH" if fraud_prob > 0.8 else "MEDIUM" if fraud_prob > 0.5 else "LOW"
        
        return {
            "is_fraud": bool(prediction),
            "fraud_probability": fraud_prob,
            "legitimate_probability": float(probabilities[0]),
            "risk_level": risk,
            "transaction_amount": transaction.amount,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)