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
