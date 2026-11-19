import os
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
from fastapi import FastAPI
import pandas as pd
from fastapi import Request

from src.api.schemas import CustomerInput, PredictionResponse

from prometheus_client import make_asgi_app
from src.api.metrics import (PREDICTIONS, PREDICTION_PROBABILITY, 
                             HTTP_REQUESTS, HTTP_REQUEST_DURATION, 
                             INPUT_MONTHLY_CHARGES, INPUT_TENURE, INPUT_CONTRACT)

from time import perf_counter
from fastapi import Request


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5000"
        )
    )

    # Load champion model at application startup
    app.state.model = mlflow.sklearn.load_model(
        "models:/churn-classifier@champion"
    )

    yield

    # Release reference on shutdown
    app.state.model = None


app = FastAPI(
    title="Churn Prediction API",
    version="0.1.0",
    lifespan=lifespan
)

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    path = request.url.path

    if path in ("/metrics", "/metrics/", "/health"):
        return await call_next(request)

    start_time = perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response

    finally:
        duration = perf_counter() - start_time

        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unknown")

        HTTP_REQUESTS.labels(
            method=request.method,
            endpoint=endpoint,
            status_code=str(status_code),
        ).inc()

        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=endpoint,
        ).observe(duration)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": app.state.model is not None
    }

@app.get("/")
def root():
    return {"message": "Churn Prediction API"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerInput, request: Request):
    # Convert validated Pydantic object into a DataFrame
    X = pd.DataFrame([customer.model_dump()])

    INPUT_MONTHLY_CHARGES.observe(
        customer.MonthlyCharges
    )

    INPUT_TENURE.observe(
        customer.tenure
    )

    contract_type = customer.Contract

    if contract_type not in (
        "Month-to-month",
        "One year",
        "Two year",
    ):
        contract_type = "other"

    INPUT_CONTRACT.labels(
        contract_type=contract_type
    ).inc()

    # Use the model loaded at application startup
    model = request.app.state.model

    prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0, 1])

    PREDICTIONS.labels(
        predicted_class=str(int(prediction))
    ).inc()

    PREDICTION_PROBABILITY.observe(
        float(probability)
    )

    return PredictionResponse(
        prediction=prediction,
        probability=probability
    )
