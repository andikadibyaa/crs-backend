import os
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib

app = FastAPI(
    title="Credit Risk System (CRS) API",
    description="Backend API for predicting credit default using a Logistic Regression model",
    version="1.0.0"
)

# Enable CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model pipeline
model_path = os.path.join(os.path.dirname(__file__), 'model', 'model.joblib')
model = None

if os.path.exists(model_path):
    try:
        model = joblib.load(model_path)
        print(f"Successfully loaded model from {model_path}")
    except Exception as e:
        print(f"Error loading model from {model_path}: {e}")
else:
    print(f"Warning: Model not found at {model_path}. Run train.py first.")

# Input Pydantic Schema
class PredictionInput(BaseModel):
    jenis_pekerjaan: str = Field(..., description="Jenis pekerjaan debitur", example="Karyawan Swasta")
    pendapatan_per_b: float = Field(..., description="Pendapatan bulanan dalam IDR", example=6000000)
    rasio_utang_pend: float = Field(..., description="Rasio cicilan hutang terhadap pendapatan", example=0.3)
    jumlah_tunggakan: int = Field(..., description="Jumlah tunggakan pembayaran", example=0)
    usia: int = Field(..., description="Usia debitur", example=30)
    skor_kredit_sebe: float = Field(..., description="Skor kredit sebelumnya", example=650)

# Output Schema
class PredictionOutput(BaseModel):
    risk_probability: float = Field(..., description="Probabilitas default (0.0 sampai 1.0)")
    prediction: int = Field(..., description="Hasil prediksi default: 1 (default) atau 0 (non-default)")
    risk_level: str = Field(..., description="Tingkat risiko: 'Low', 'Medium', atau 'High'")

@app.get("/")
def read_root():
    return {
        "status": "online",
        "model_loaded": model is not None,
        "message": "Welcome to the Credit Risk System (CRS) Prediction API"
    }

@app.post("/predict", response_model=PredictionOutput)
def predict(payload: PredictionInput):
    # Hard business rule: minimum income is 2,500,000 IDR
    if payload.pendapatan_per_b < 2500000:
        return PredictionOutput(
            risk_probability=1.0,
            prediction=1,
            risk_level="High"
        )

    global model
    if model is None:
        # Try reloading the model in case it was trained after startup
        if os.path.exists(model_path):
            try:
                model = joblib.load(model_path)
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"Model is not loaded. Error: {e}")
        else:
            raise HTTPException(status_code=500, detail="Model is not loaded. Please train the model first.")

    try:
        # Convert input dictionary into DataFrame
        input_data = pd.DataFrame([{
            'jenis_pekerjaan': payload.jenis_pekerjaan,
            'pendapatan_per_b': payload.pendapatan_per_b,
            'rasio_utang_pend': min(payload.rasio_utang_pend, 2.0),
            'jumlah_tunggakan': payload.jumlah_tunggakan,
            'usia': payload.usia,
            'skor_kredit_sebe': payload.skor_kredit_sebe
        }])

        # Perform prediction
        proba = model.predict_proba(input_data)[0, 1]
        
        # Hard business rule for DTI (Debt-to-Income) ratio
        if payload.rasio_utang_pend > 0.50:
            proba = max(proba, 0.85)
        elif payload.rasio_utang_pend > 0.40:
            proba = max(proba, 0.65)
        
        # Determine risk level based on probability
        # Best threshold is 0.60 based on F1-Score, but we segment it
        if proba < 0.40:
            risk_level = "Low"
            prediction = 0
        elif proba < 0.60:
            risk_level = "Medium"
            prediction = 0
        else:
            risk_level = "High"
            prediction = 1

        return PredictionOutput(
            risk_probability=float(proba),
            prediction=int(prediction),
            risk_level=risk_level
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == '__main__':
    import uvicorn
    uvicorn.run('main:app', host='127.0.0.1', port=8000, reload=True)
