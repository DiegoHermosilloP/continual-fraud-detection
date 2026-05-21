"""FastAPI server for the continual learning fraud detection system."""

import sys
import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import Pipeline, load_config


# --- Request/Response models ---

class TransactionRequest(BaseModel):
    features: list[float]
    label: int


class PredictRequest(BaseModel):
    features: list[float]


class RollbackRequest(BaseModel):
    version: int


class PredictAndLearnResponse(BaseModel):
    step: int
    prediction: int
    probability: float
    static_prediction: int
    static_probability: float
    drift_detected: bool
    model_version: int
    metrics: dict


class PredictResponse(BaseModel):
    prediction: int
    probability: float
    model_version: int


# --- App setup ---

pipeline: Pipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the pipeline on startup."""
    global pipeline
    config = load_config()
    pipeline = Pipeline(config)
    try:
        pipeline.load()
        print("Loaded existing models from checkpoints.")
    except FileNotFoundError:
        print("No existing models found. Run scripts/train_initial.py first.")
        pipeline.setup()
        # Save static model
        static_path = Path(config["checkpoint"]["dir"]) / "static_model.joblib"
        pipeline.static_model.save(static_path)
        print("Initial training complete.")
    yield


app = FastAPI(
    title="Continual Fraud Detection",
    description="Stateful continual learning API for credit card fraud detection",
    version="1.0.0",
    lifespan=lifespan,
)


# --- Endpoints ---

@app.post("/predict-and-learn", response_model=PredictAndLearnResponse)
def predict_and_learn(req: TransactionRequest):
    """Receive a labeled transaction: predict, evaluate, then learn."""
    if len(req.features) != pipeline.config["data"]["feature_dim"]:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {pipeline.config['data']['feature_dim']} features, got {len(req.features)}",
        )
    if req.label not in (0, 1):
        raise HTTPException(status_code=400, detail="Label must be 0 or 1")

    try:
        result = pipeline.process_transaction(req.features, req.label)
        return PredictAndLearnResponse(**result)
    except Exception as e:
        logger.exception(f"Error at predict-and-learn: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Predict without learning (inference only)."""
    if len(req.features) != pipeline.config["data"]["feature_dim"]:
        raise HTTPException(
            status_code=400,
            detail=f"Expected {pipeline.config['data']['feature_dim']} features, got {len(req.features)}",
        )
    result = pipeline.predict_only(req.features)
    return PredictResponse(**result)


@app.get("/metrics")
def get_metrics(last_n: int = 0):
    """Get metric history and rolling metrics."""
    return pipeline.get_metrics(last_n)


@app.get("/model/info")
def model_info():
    """Get model information and checkpoint manifest."""
    return pipeline.get_model_info()


@app.post("/model/rollback")
def rollback(req: RollbackRequest):
    """Rollback the continual model to a specific version."""
    try:
        return pipeline.rollback(req.version)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/health")
def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": pipeline.continual_model is not None,
    }
