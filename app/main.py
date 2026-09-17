from datetime import date, timedelta
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

app = FastAPI(
    title="Weather Intelligence API", 
    description="Machine Learning API for Climate Comfort Index (CCI) and Weather Hazard Category (WHC) prediction.",
    version="1.0.0",
)

BASE_DIR = Path(__file__).resolve().parent

CCI_MODEL_PATH = BASE_DIR / "models" / "cci_model.joblib"
WHC_MODEL_PATH = BASE_DIR / "models" / "whc_model.joblib"

cci_model = joblib.load(CCI_MODEL_PATH)
whc_model = joblib.load(WHC_MODEL_PATH)

@app.get("/")
def root(): 
    return {
        "project": "Weather Intelligence API",
        "description": "Machine learning services for weather forecasting",
        "version": "1.0.0",
        "github": "https://github.com/hanhay/36120-26SP-AT2-26048241-api.git",
        "endpoints": [
            "/",
            "/health",
            "/predict/index/comfort_climate",
            "/predict/category/weather_hazard",
            "/model-metadata",
        ],
    }

@app.get("/health")
def health(): 
    return {
        "status": "healthy",
        "message": "Weather Intelligence API is running",
    }

@app.get("/model-metadata")
def model_metadata(): 
    return [
        {
            "target": "Climate Comfort Index",
            "prediction_type": "Regression",
            "algorithm": "YOUR MODEL",
            "forecast_horizon": "Next 3 days",
            "features": [
                # put your actual model features here
            ],
            "performance": {
                # e.g.
                # "rmse": 5.21,
                # "mae": 3.87,
                # "r2": 0.82,
            },
        },
        {
            "target": "Weather Hazard Category",
            "prediction_type": "Multiclass Classification",
            "algorithm": "YOUR MODEL",
            "forecast_horizon": "Exactly +7 days",
            "features": [
                # actual WHC features
            ],
            "performance": {
                # "accuracy": 0.81,
                # "f1_macro": 0.73,
            },
        },
    ]

@app.get("/predict/index/comfort_climate")
def predict_comfort_climate(date: date):
    try:
        prediction_dates = [
            date + timedelta(days=1),
            date + timedelta(days=2),
            date + timedelta(days=3),
        ]

        # Replace this with the real features your model expects
        X = pd.DataFrame([
            {"feature_1": 1, "feature_2": 2},
            {"feature_1": 1, "feature_2": 2},
            {"feature_1": 1, "feature_2": 2},
        ])

        predictions = cci_model.predict(X)

        return {
            "input_date": date.isoformat(),
            "predictions": {
                "comfort_climate": {
                    prediction_date.isoformat(): round(float(prediction), 2)
                    for prediction_date, prediction
                    in zip(prediction_dates, predictions)
                }
            },
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

WHC_LABELS = {
    0: "Low Risk",
    1: "Moderate Risk",
    2: "High Risk",
    3: "Extreme Risk",
}


@app.get("/predict/category/weather_hazard")
def predict_weather_hazard(date: date):
    try:
        prediction_date = date + timedelta(days=7)

        # Replace with your real model features
        X = pd.DataFrame([
            {
                "feature_1": 1,
                "feature_2": 2,
            }
        ])

        prediction = int(whc_model.predict(X)[0])

        return {
            "input_date": date.isoformat(),
            "predictions": {
                "weather_hazard": {
                    prediction_date.isoformat(): WHC_LABELS[prediction]
                }
            },
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))