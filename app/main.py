import os
from contextlib import asynccontextmanager
import time
import joblib
import pandas as pd
from fastapi import FastAPI, Request, Response
from pydantic import BaseModel, Field
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
THRESHOLD = float(os.getenv("THRESHOLD", "0.5"))

state = {}

REQUESTS = Counter(
    'api_requests_total', 'Total API requests', ['method', 'endpoint', 'status']
)
LATENCY = Histogram(
    'api_request_duration_seconds', 'Request latency in seconds', ['endpoint']
)
PROBABILITY = Histogram(
    'model_default_probability',
    'Distribution of predicted default probability',
    buckets=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
)
PREDICTIONS = Counter(
    'model_predictions_total', 'Predictions by class', ['prediction']
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, not on every request
    state["model"] = joblib.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="Credit Default API", version="0.1.0", lifespan=lifespan)

@app.middleware('http')
async def track_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get('route')
    endpoint = route.path if route else 'unmatched'
    if endpoint != '/metrics':
        LATENCY.labels(endpoint).observe(time.perf_counter() - start)
        REQUESTS.labels(request.method, endpoint, str(response.status_code)).inc()
    return response


@app.get('/metrics')
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

class CreditApplication(BaseModel):
    LIMIT_BAL: float = Field(..., ge=0)
    EDUCATION: int
    MARRIAGE: int
    AGE: int = Field(..., ge=18, le=100)
    PAY_1: int
    PAY_2: int
    PAY_3: int
    PAY_4: int
    PAY_5: int
    PAY_6: int
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float
    PAY_AMT1: float = Field(..., ge=0)
    PAY_AMT2: float = Field(..., ge=0)
    PAY_AMT3: float = Field(..., ge=0)
    PAY_AMT4: float = Field(..., ge=0)
    PAY_AMT5: float = Field(..., ge=0)
    PAY_AMT6: float = Field(..., ge=0)

    model_config = {
        "json_schema_extra": {
            "example": {
                "LIMIT_BAL": 50000, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
                "PAY_1": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
                "BILL_AMT1": 20000, "BILL_AMT2": 19000, "BILL_AMT3": 18000,
                "BILL_AMT4": 17000, "BILL_AMT5": 16000, "BILL_AMT6": 15000,
                "PAY_AMT1": 2000, "PAY_AMT2": 2000, "PAY_AMT3": 2000,
                "PAY_AMT4": 2000, "PAY_AMT5": 2000, "PAY_AMT6": 2000,
            }
        }
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict")
def predict(application: CreditApplication):
    model = state["model"]
    # Build a one-row DataFrame in the exact column order used in training
    row = pd.DataFrame([application.model_dump()])[list(model.feature_names_in_)]
    probability = float(model.predict_proba(row)[0, 1])
    prediction = int(probability >= THRESHOLD)
    PROBABILITY.observe(probability)
    PREDICTIONS.labels(prediction=str(prediction)).inc()
    return {
        'default_probability': round(probability, 4),
        'prediction': prediction,
        'threshold': THRESHOLD,
    }

