import mlflow
import mlflow.sklearn
import numpy as np

from fastapi import FastAPI
from pydantic import BaseModel, Field

# 1. Load the registered model
mlflow.set_tracking_uri("sqlite:///mlflow.db")

model = mlflow.sklearn.load_model(
    "models:/DeliveryTimeModel/1"
)

# 2. Create the API application
app = FastAPI(title="Delivery Time Prediction API")

# 3. Define and validate the input
class DeliveryRequest(BaseModel):
    distance: float = Field(ge=1, le=30)
    packages: int = Field(ge=1, le=10)

# 4. Health endpoint
@app.get("/health")
def health():
    return {"status": "ok"}

# 5. Prediction endpoint
@app.post("/predict")
def predict(request: DeliveryRequest):

    X = np.array([[
        request.distance,
        request.packages
    ]])

    result = model.predict(X)

    return {
        "delivery_time": round(float(result[0]), 2),
        "unit": "minutes",
        "model_version": 1
    }


# Monitoring and instrumentation

import time
from fastapi import Request, Response
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["endpoint", "status"],
)

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["endpoint"],
)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    endpoint = request.url.path

    if endpoint not in ("/health", "/predict"):
        return await call_next(request)

    start = time.perf_counter()
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code
        return response

    finally:
        duration = time.perf_counter() - start

        REQUEST_COUNT.labels(
            endpoint=endpoint,
            status=str(status),
        ).inc()

        REQUEST_LATENCY.labels(
            endpoint=endpoint,
        ).observe(duration)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )
