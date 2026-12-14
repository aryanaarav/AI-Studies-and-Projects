import os
import mlflow.pyfunc
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="MLOps Model Inference API", version="1.0.0")

MODEL_URI = os.getenv("MODEL_URI", "")
model = None

if MODEL_URI:
    model = mlflow.pyfunc.load_model(MODEL_URI)


class PredictionRequest(BaseModel):
    features: list[float]


class PredictionResponse(BaseModel):
    prediction: float | int | list
    model_loaded: bool


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    if not request.features:
        raise HTTPException(status_code=400, detail="Features list cannot be empty.")

    if model is not None:
        result = model.predict([request.features]).tolist()
        return PredictionResponse(prediction=result, model_loaded=True)

    # Fallback demo inference if MODEL_URI is not set during local/CI testing
    demo_score = round(sum(request.features) / len(request.features), 4)
    return PredictionResponse(prediction=demo_score, model_loaded=False)
