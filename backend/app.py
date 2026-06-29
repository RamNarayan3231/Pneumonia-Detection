"""
app.py
------
FastAPI server for Pneumonia Detection inference.

Endpoints:
  POST /predict        - Upload X-ray image → get prediction
  GET  /health         - Health check
  GET  /model-info     - Current model metadata
  POST /predict/batch  - Multiple images at once

Run:
    python app.py
    # or
    uvicorn app:app --reload --host 0.0.0.0 --port 8000
"""

import os
import io
import time
import base64
import logging
from typing import Optional

import torch
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from model_utils import predict_image, load_checkpoint, DEVICE, CLASS_NAMES

# ─────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────
app = FastAPI(
    title="🩺 Pneumonia Detection API",
    description="Detect Pneumonia from Chest X-ray images using CNN (ResNet50 / DenseNet121)",
    version="1.0.0",
)

# Allow all origins for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────
# MODEL LOADING (at startup)
# ─────────────────────────────────────────
MODEL_ARCH = os.getenv("MODEL_ARCH", "resnet50")   # change to densenet121 if needed
model      = None
load_error = None
load_time  = None

@app.on_event("startup")
async def load_model():
    global model, load_error, load_time
    start = time.time()
    try:
        model = load_checkpoint(MODEL_ARCH)
        model.eval()
        load_time = time.time() - start
        logger.info(f"✅ Model '{MODEL_ARCH}' loaded in {load_time:.2f}s on {DEVICE}")
    except FileNotFoundError as e:
        load_error = str(e)
        logger.warning(f"⚠️  Model not found: {e}")
        logger.warning("   The API will return mock predictions until a model is trained.")


# ─────────────────────────────────────────
# RESPONSE SCHEMAS
# ─────────────────────────────────────────
class PredictionResponse(BaseModel):
    prediction:    str
    confidence:    float
    probabilities: dict
    model_used:    str
    inference_ms:  float
    severity:      Optional[str] = None   # "Low" / "Medium" / "High"
    recommendation: Optional[str] = None


class HealthResponse(BaseModel):
    status:      str
    model_loaded: bool
    model_arch:  str
    device:      str
    load_time_s: Optional[float]


# ─────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────
ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/bmp", "image/tiff"}
MAX_SIZE_MB   = 10

def validate_upload(file: UploadFile):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(400, f"Unsupported file type '{file.content_type}'. Use JPEG or PNG.")

def get_severity(confidence: float, prediction: str) -> tuple[str, str]:
    """Map confidence → severity level and clinical recommendation."""
    if prediction == "NORMAL":
        return "Low", "No signs of pneumonia detected. Maintain routine follow-up."
    if confidence >= 0.90:
        return "High",   "High confidence pneumonia detected. Immediate clinical evaluation recommended."
    if confidence >= 0.75:
        return "Medium", "Moderate confidence. Clinical correlation with patient symptoms advised."
    return "Low",    "Low confidence finding. Repeat imaging or clinical review recommended."

def mock_prediction() -> dict:
    """Returns a mock result when no model is loaded (for demo/dev)."""
    import random
    pred = random.choice(["NORMAL", "PNEUMONIA"])
    conf = random.uniform(0.70, 0.98)
    probs = {"NORMAL": 1 - conf, "PNEUMONIA": conf} if pred == "PNEUMONIA" \
            else {"NORMAL": conf, "PNEUMONIA": 1 - conf}
    return {"prediction": pred, "confidence": conf, "probabilities": probs}


# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status       = "ok",
        model_loaded = model is not None,
        model_arch   = MODEL_ARCH,
        device       = str(DEVICE),
        load_time_s  = round(load_time, 3) if load_time else None,
    )


@app.get("/model-info")
async def model_info():
    if model is None:
        return {"error": load_error, "model_loaded": False}
    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "architecture":      MODEL_ARCH,
        "total_parameters":  f"{total_params:,}",
        "trainable_parameters": f"{trainable:,}",
        "device":            str(DEVICE),
        "classes":           CLASS_NAMES,
        "input_size":        "224×224 RGB",
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    """
    Upload a chest X-ray image (JPEG/PNG) and get pneumonia detection results.
    """
    validate_upload(file)

    # Read bytes
    contents = await file.read()
    if len(contents) > MAX_SIZE_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large (max {MAX_SIZE_MB}MB)")

    # Open image
    try:
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(400, "Cannot open image. File may be corrupted.")

    # Run inference (or mock)
    t0 = time.perf_counter()
    if model is not None:
        result = predict_image(image, model)
    else:
        logger.warning("No model loaded — returning mock prediction")
        result = mock_prediction()
    inference_ms = (time.perf_counter() - t0) * 1000

    severity, recommendation = get_severity(result["confidence"], result["prediction"])

    return PredictionResponse(
        prediction      = result["prediction"],
        confidence      = round(result["confidence"], 4),
        probabilities   = {k: round(v, 4) for k, v in result["probabilities"].items()},
        model_used      = MODEL_ARCH,
        inference_ms    = round(inference_ms, 2),
        severity        = severity,
        recommendation  = recommendation,
    )


@app.post("/predict/batch")
async def predict_batch(files: list[UploadFile] = File(...)):
    """Predict on multiple X-ray images at once (max 10)."""
    if len(files) > 10:
        raise HTTPException(400, "Maximum 10 images per batch request.")

    results = []
    for file in files:
        try:
            validate_upload(file)
            contents = await file.read()
            image = Image.open(io.BytesIO(contents))
            t0 = time.perf_counter()
            result = predict_image(image, model) if model else mock_prediction()
            ms = (time.perf_counter() - t0) * 1000
            severity, rec = get_severity(result["confidence"], result["prediction"])
            results.append({
                "filename":       file.filename,
                "prediction":     result["prediction"],
                "confidence":     round(result["confidence"], 4),
                "probabilities":  {k: round(v, 4) for k, v in result["probabilities"].items()},
                "severity":       severity,
                "inference_ms":   round(ms, 2),
            })
        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})

    return {"results": results, "count": len(results)}


# ─────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
