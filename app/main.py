from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path

import httpx
import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Query


# paths
APP_DIR = Path(__file__).resolve().parent
BASE_DIR = APP_DIR.parent

CCI_MODEL_PATH = (
    BASE_DIR
    / "models"
    / "comfort_climate"
    / "final_lgbm_cci.joblib"
)

WHC_MODEL_PATH = (
    BASE_DIR
    / "models"
    / "weather_hazard"
    / "final_lgbm_whc.joblib"
)

# Open-Meteo configuration
LATITUDE = -33.8688
LONGITUDE = 151.2093
TIMEZONE = "Australia/Sydney"

ARCHIVE_URL = (
    "https://archive-api.open-meteo.com/v1/archive"
)

FORECAST_URL = (
    "https://api.open-meteo.com/v1/forecast"
)

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "snowfall",
    "cloud_cover",
    "wind_speed_10m",
    "wind_gusts_10m",
    "wind_direction_10m",
    "pressure_msl",
    "dew_point_2m",
    "apparent_temperature",
]

# model state 
models = {}
@asynccontextmanager
async def lifespan(app: FastAPI):

    if not CCI_MODEL_PATH.exists():
        raise RuntimeError(
            f"CCI model not found: {CCI_MODEL_PATH}"
        )

    if not WHC_MODEL_PATH.exists():
        raise RuntimeError(
            f"WHC model not found: {WHC_MODEL_PATH}"
        )

    models["cci"] = joblib.load(
        CCI_MODEL_PATH
    )

    models["whc"] = joblib.load(
        WHC_MODEL_PATH
    )

    yield

    models.clear()


app = FastAPI(title="Weather Intelligence API", version="1.0.0", lifespan=lifespan)

# weather-fetching function 
async def fetch_weather_window(start_date: date, end_date: date) -> pd.DataFrame:

    today = date.today()

    # historical dates use archive
    # current/recent dates use forecast service
    if end_date < today - timedelta(days=7):
        url = ARCHIVE_URL
    else:
        url = FORECAST_URL

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": TIMEZONE,
    }

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(
                url,
                params=params
            )

            response.raise_for_status()

    # Open-Meteo responded with an HTTP error
    except httpx.HTTPStatusError as exc:

        if 400 <= exc.response.status_code < 500:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Open-Meteo could not provide weather "
                    "data for the requested date."
                )
            ) from exc

        raise HTTPException(
            status_code=502,
            detail=(
                "Open-Meteo returned an upstream server error."
            )
        ) from exc


    # Could not connect to Open-Meteo at all
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=(
                "Unable to connect to Open-Meteo."
            )
        ) from exc


    payload = response.json()

    if "hourly" not in payload:
        raise HTTPException(
            status_code=502,
            detail=(
                "Open-Meteo returned no hourly weather data."
            )
        )

    hourly = pd.DataFrame(payload["hourly"])

    if hourly.empty:
        raise HTTPException(
            status_code=404,
            detail=(
                "No weather observations are available "
                "for the requested date."
            )
        )

    hourly["time"] = pd.to_datetime(hourly["time"])
    hourly["date"] = (hourly["time"].dt.date)

    # circular wind representation
    wind_radians = np.deg2rad(hourly["wind_direction_10m"])
    hourly["wind_dir_sin"] = np.sin(wind_radians)
    hourly["wind_dir_cos"] = np.cos(wind_radians)

    daily = (
        hourly
        .groupby("date")
        .agg({
            "temperature_2m": "mean",
            "relative_humidity_2m": "mean",
            "precipitation": "sum",
            "snowfall": "sum",
            "cloud_cover": "mean",
            "wind_speed_10m": "mean",
            "wind_gusts_10m": "max",
            "pressure_msl": "mean",
            "dew_point_2m": "mean",
            "apparent_temperature": "mean",
            "wind_dir_sin": "mean",
            "wind_dir_cos": "mean",
        })
        .reset_index()
    )

    return daily

# -------------------------------------
# WHC CONFIG
# -------------------------------------
# whc feature construction 
WHC_CLASS_NAMES = {
    0: "Low Risk",
    1: "Moderate Risk",
    2: "High Risk",
    3: "Extreme Risk",
}


def get_month_value(mapping, month):
    """
    Handle artefacts where dictionary month keys may be stored as either int or str.
    """

    if month in mapping:
        return mapping[month]

    if str(month) in mapping:
        return mapping[str(month)]

    raise KeyError(
        f"No monthly reference value for month {month}"
    )

def build_whc_features(
    daily: pd.DataFrame,
    input_date: date,
    artifact: dict,
) -> pd.DataFrame:

    current = daily[
        daily["date"] == input_date
    ]

    two_days_prior = daily[
        daily["date"]
        == input_date - timedelta(days=2)
    ]

    if current.empty:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No weather data available for "
                f"{input_date}."
            ),
        )

    if two_days_prior.empty:
        raise HTTPException(
            status_code=422,
            detail=(
                "Insufficient historical weather data "
                "to calculate pressure_change_48h."
            ),
        )

    current = current.iloc[0]
    prior = two_days_prior.iloc[0]

    month = input_date.month
    day_of_year = input_date.timetuple().tm_yday

    doy_sin = np.sin(2 * np.pi * day_of_year / 365.25)
    doy_cos = np.cos(2 * np.pi * day_of_year / 365.25)

    pressure_change_48h = (current["pressure_msl"] - prior["pressure_msl"])
    temperature_mean = get_month_value(artifact["monthly_temperature_means"], month)
    pressure_mean = get_month_value(artifact["monthly_pressure_means"], month)
    temperature_anomaly = (current["temperature_2m"] - temperature_mean)
    pressure_anomaly = (current["pressure_msl"] - pressure_mean)
    row = {"wind_dir_sin": current["wind_dir_sin"],
            "temperature_2m": current["temperature_2m"],
            "wind_dir_cos": current["wind_dir_cos"],
            "wind_gusts_10m": current["wind_gusts_10m"],
            "pressure_msl": current["pressure_msl"],
            "pressure_change_48h": pressure_change_48h,
            "cloud_cover": current["cloud_cover"],
            "precipitation": current["precipitation"],
            "doy_sin": doy_sin,
            "doy_cos": doy_cos,
            "temperature_2m_anomaly": temperature_anomaly,
            "pressure_msl_anomaly": pressure_anomaly,
    }

    X = pd.DataFrame([row])

    expected_features = artifact["features"]

    missing = [
        feature
        for feature in expected_features
        if feature not in X.columns
    ]

    if missing:
        raise HTTPException(
            status_code=500,
            detail=(
                "Production feature construction "
                f"is missing: {missing}"
            ),
        )

    return X[expected_features]

# whc endpoint 
@app.get("/predict/category/weather_hazard")
async def predict_weather_hazard(
    prediction_date: date = Query(
        ...,
        alias="date",
        description="Input date in YYYY-MM-DD format",
    )
):
    artifact = models["whc"]

    today = date.today()
    if prediction_date > today + timedelta(days=16):
        raise HTTPException(
            status_code=422,
            detail=(
                "Requested date is outside the supported Open-Meteo forecast range."
            )
        )

    # Need input day plus 48h pressure history
    start_date = (prediction_date - timedelta(days=2))
    daily = await fetch_weather_window(start_date=start_date, end_date=prediction_date)

    X = build_whc_features(daily=daily, input_date=prediction_date, artifact=artifact)

    model = artifact["model"]

    predicted_class = int(model.predict(X)[0])
    probabilities = (model.predict_proba(X)[0])

    target_date = (prediction_date + timedelta(days=7))
    today = date.today()

    if prediction_date > today + timedelta(days=16):
        raise HTTPException(
            status_code=422,
            detail=(
                "Requested date is outside the supported "
                "Open-Meteo forecast range."
            )
        )

    return {
        "input_date":
            prediction_date.isoformat(),

        "predictions": {
            "weather_hazard": {
                target_date.isoformat():
                    WHC_CLASS_NAMES[
                        predicted_class
                    ]
            }
        },

        "probabilities": {
            WHC_CLASS_NAMES[int(cls)]:
                round(float(prob), 4)

            for cls, prob in zip(
                model.classes_,
                probabilities,
            )
        },
    }


# -------------------------------------
# CCI CONFIG
# -------------------------------------
# cci endpoint 
def build_cci_features(daily, input_date, artifact):

    current = daily[daily["date"] == input_date]

    if current.empty:
        raise HTTPException(
            status_code=404,
            detail="No weather data for input date.",
        )

    current = current.iloc[0]
    month = input_date.month

    row = {
        "temperature_2m": current["temperature_2m"],
        "relative_humidity_2m": current["relative_humidity_2m"],
        "wind_speed_10m": current["wind_speed_10m"],
        "cloud_cover": current["cloud_cover"],
        "precipitation": current["precipitation"],
        "month": month,
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
        "is_rainy": int(current["precipitation"] > 0),
        "log_precipitation": np.log1p(current["precipitation"]),
    }

    if "monthly_humidity_means" in artifact:

        humidity_mean = get_month_value(
            artifact[
                "monthly_humidity_means"
            ],
            month,
        )

        row["humidity_anomaly"] = (
            current["relative_humidity_2m"]
            - humidity_mean
        )

    X = pd.DataFrame([row])

    expected_features = artifact["features"]

    missing = [
        f for f in expected_features
        if f not in X.columns
    ]

    if missing:
        raise HTTPException(
            status_code=500,
            detail=(
                "CCI feature builder missing "
                f"features: {missing}"
            ),
        )

    return X[expected_features]

@app.get("/predict/index/comfort_climate")
async def predict_comfort_climate(
    prediction_date: date = Query(
        ...,
        alias="date",
        description="Input date in YYYY-MM-DD format",
    )
):
    today = date.today()
    if prediction_date > today + timedelta(days=16):
        raise HTTPException(
            status_code=422,
            detail=(
                "Requested date is outside the supported Open-Meteo forecast range."
            )
        )
    
    artifact = models["cci"]

    daily = await fetch_weather_window(
        start_date=prediction_date,
        end_date=prediction_date,
    )

    X = build_cci_features(
        daily,
        prediction_date,
        artifact,
    )

    cci_models = artifact["models"]

    predictions = {}

    for horizon in [1, 2, 3]:

        if horizon in cci_models:
            model = cci_models[horizon]
        else:
            model = cci_models[str(horizon)]

        value = float(
            model.predict(X)[0]
        )

        # CCI must remain within 0-100
        value = float(
            np.clip(value, 0, 100)
        )

        target_date = (
            prediction_date
            + timedelta(days=horizon)
        )

        predictions[
            target_date.isoformat()
        ] = round(value, 2)
    
    today = date.today()

    return {
        "input_date":
            prediction_date.isoformat(),

        "predictions": {
            "comfort_climate":
                predictions
        },
    }

# model metadata
@app.get("/model-metadata")
def model_metadata():

    cci = models["cci"]
    whc = models["whc"]

    return [
        {
            "target":
                "Climate Comfort Index",

            "prediction_type":
                "Regression",

            "algorithm":
                "LightGBM Regressor",

            "forecast_horizon":
                "Next 3 Days",

            "features":
                cci["features"],

            "feature_importance":
                cci.get(
                    "feature_importance",
                    {}
                ),

            "performance":
                cci.get(
                    "test_metrics",
                    {}
                ),
        },

        {
            "target":
                "Weather Hazard Category",

            "prediction_type":
                "Multiclass Classification",

            "algorithm":
                "LightGBM Classifier",

            "forecast_horizon":
                "Exactly +7 Days",

            "features":
                whc["features"],

            "feature_importance":
                whc.get(
                    "feature_importance",
                    {}
                ),

            "performance":
                whc.get(
                    "test_metrics",
                    {}
                ),
        },
    ]

# root 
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
            "/docs",
        ],
    }

# health
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "message": "Weather Intelligence API is running"}