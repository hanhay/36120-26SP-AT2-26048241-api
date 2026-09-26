# 36120-26SP-AT2-26048241-api

FastAPI deployment repository for UTS 36120 Applied Machine Learning Applications (AMLA), Assessment 2.

The service exposes two machine learning models developed using historical Sydney weather data:

- **Comfort Climate Index (CCI):** predicts climate comfort for the next 1, 2 and 3 days.
- **Weather Hazard Classification (WHC):** predicts the weather hazard category exactly 7 days ahead.

The API retrieves the weather information required by the models, recreates the feature-engineering pipeline used during model development, and returns predictions through REST endpoints.

## API Services

### Comfort Climate Index

The CCI service performs regression and returns predicted comfort scores on a scale from **0 to 100**.

Predictions are produced for:

- 1 day ahead;
- 2 days ahead; and
- 3 days ahead.

Three separately trained LightGBM regressors are used so that each forecasting horizon can learn its own relationship between current weather conditions and future comfort.

### Weather Hazard Classification

The WHC service predicts the weather hazard category exactly **7 days ahead**.

The output classes are:

| Class | Category |
| ----: | -------- |
| `0` | Low      |
| `1` | Moderate |
| `2` | High     |
| `3` | Extreme  |

The production classifier uses LightGBM with class balancing to reduce the effect of the strong class imbalance in the historical dataset.

---

## API Endpoints

| Method  | Endpoint                             | Description                             |
| ------- | ------------------------------------ | --------------------------------------- |
| `GET` | `/`                                | API information                         |
| `GET` | `/health`                          | Service health check                    |
| `GET` | `/model-metadata`                  | Metadata describing the deployed models |
| `GET` | `/predict/index/comfort_climate`   | Predict CCI for the next three days     |
| `GET` | `/predict/category/weather_hazard` | Predict WHC exactly seven days ahead    |

Interactive API documentation is available automatically through FastAPI at:

```text
/docs
```

## Example Usage

### Health Check

```
curl http://127.0.0.1:8000/health
```

### Model Metadata

```
curl http://127.0.0.1:8000/model-metadata
```

### Comfort Climate Prediction

```
curl "http://127.0.0.1:8000/predict/index/comfort_climate?date=YYYY-MM-DD"
```

### Weather Hazard Prediction

```
curl "http://127.0.0.1:8000/predict/category/weather_hazard?date=YYYY-MM-DD"
```

Replace `YYYY-MM-DD` with the required prediction date.

# Model Artifacts

Serialised models are stored within the repository:

```
models/
├── comfort_climate/
│   └── final_lgbm_models.joblib
│
└── weather_hazard/
    └── final_lgbm_whc.joblib
```

The artifacts contain the trained models together with information required to reproduce the transformations used during training.

For example, the CCI artifact includes training-derived humidity reference values, while the WHC pipeline uses training-derived temperature and pressure reference values for anomaly features.

## Data Source

Weather observations are obtained from **Open-Meteo** for Sydney, Australia.

The modelling location is approximately:

```
Latitude:  -33.8688
Longitude: 151.2093
```

The API converts the retrieved observations into the same feature representation used during model development before passing them to the serialized models.

# Local Development

## 1. Clone the repository

```Shell
git clone https://github.com/hanhay/36120-26SP-AT2-26048241-api.git
cd 36120-26SP-AT2-26048241-api
```

## 2. Install dependencies

Using `uv`:

```Shell
uv sync
```

## 3. Run the API

```Shell
uv run uvicorn app.main:app --reload
```

The API will then be available at:

```Shell
http://127.0.0.1:8000
```

Swagger documentation:

```Shell
http://127.0.0.1:8000/docs
```

## Project Structure

```
├── app
│   ├── __init__.py
│   └── main.py
│
├── models
│   ├── comfort_climate
│   │   └── final_lgbm_models.joblib
│   │
│   └── weather_hazard
│       └── final_lgbm_whc.joblib
│
├── README.md
├── pyproject.toml
└── uv.lock
```

# Deployment

The FastAPI application is designed for deployment on Render. Deployment configuration:

```
Build command:
uv sync --frozen

Start command:
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

After deployment, the endpoints can be accessed through the public Render service URL. Deployment URL: <insert Render URL here></insert>
A basic deployment check can be performed using:

```Shell
https://three6120-26sp-at2-26048241-api.onrender.com/health
```

# Model Limitations

The API exposes experimental machine learning models and should not be interpreted as an official meteorological warning service.

The CCI models are most reliable at the shortest forecast horizon, with predictive performance decreasing at `t+2` and `t+3`.

The WHC model has substantially less training information for High and Extreme hazards than for Low and Moderate conditions. As a result, severe-event predictions are considerably less reliable, particularly for the Extreme class.

Predictions should therefore be treated as supplementary decision-support information and should not replace official forecasts, warnings or emergency advice.

## Related Repository

The exploratory analysis, feature engineering, model selection, hyperparameter optimisation and evaluation used to produce the deployed artifacts are contained in the associated experiments repository:

```
36120-26SP-AT2-26048241-experiments
```

# Author

UTS 36120 Advanced Machine Learning Applications - Assignm2

**Ha Anh Nguyen | SID: 26048241**
