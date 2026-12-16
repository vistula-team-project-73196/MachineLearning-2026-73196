"""Lab 10: the inference service.

    uvicorn service:app --host 127.0.0.1 --port 8000      (from lab10/src)

The ONNX model is loaded once, when the app starts (lifespan), and shared by all requests.
POST /predict takes {"image": 28x28 normalised floats} and returns 10 class probabilities;
GET /health says whether the model is loaded. A request that does not match the input schema
gets 400 with a message that says what is wrong. Every answered /predict is logged as one JSON
line (logs/requests.jsonl by default, LOG_PATH overrides it).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from preprocess import CLASSES, InputError, check_image, denormalize, input_hash, softmax

LAB = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MODEL_PATH", LAB / "model" / "model.onnx"))
LOG_PATH = Path(os.environ.get("LOG_PATH", LAB / "logs" / "requests.jsonl"))
THREADS = int(os.environ.get("ORT_THREADS", "1"))


class PredictRequest(BaseModel):
    image: list[list[float]]


class RequestLog:
    """Appends one JSON line per request; a lock keeps lines whole when requests overlap."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, record: dict) -> None:
        line = json.dumps(record) + "\n"
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line)


@asynccontextmanager
async def lifespan(app: FastAPI):
    started = time.perf_counter()
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    app.state.session = ort.InferenceSession(str(MODEL_PATH), options, providers=["CPUExecutionProvider"])
    app.state.input_name = app.state.session.get_inputs()[0].name
    app.state.model_sha256 = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:16]
    app.state.load_ms = 1000 * (time.perf_counter() - started)
    app.state.loads = getattr(app.state, "loads", 0) + 1
    app.state.started = time.time()
    app.state.log = RequestLog(LOG_PATH)
    yield
    app.state.session = None


app = FastAPI(title="Fashion-MNIST classifier (ML Systems Lab 10)", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def bad_body(request: Request, exc: RequestValidationError):
    """FastAPI answers a malformed body with 422 by default; the lab asks for a clear 400."""
    problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:3])
    return JSONResponse(status_code=400, content={
        "detail": 'body must be JSON {"image": [[28 numbers], ... 28 rows]}; ' + problems})


@app.get("/health")
def health():
    session = getattr(app.state, "session", None)
    return {
        "status": "ok" if session is not None else "loading",
        "model": MODEL_PATH.name,
        "model_sha256": getattr(app.state, "model_sha256", None),
        "model_load_ms": round(getattr(app.state, "load_ms", 0.0), 2),
        "uptime_s": round(time.time() - getattr(app.state, "started", time.time()), 1),
    }


@app.post("/predict")
def predict(body: PredictRequest):
    started = time.perf_counter()
    try:
        image = check_image(body.image)
    except InputError as error:
        return JSONResponse(status_code=400, content={"detail": str(error)})
    logits = app.state.session.run(None, {app.state.input_name: image})[0]
    probabilities = softmax(logits)[0]
    class_id = int(probabilities.argmax())
    confidence = float(probabilities[class_id])
    latency_ms = 1000 * (time.perf_counter() - started)
    app.state.log.write({
        "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "input_hash": input_hash(image),
        "prediction": class_id,
        "confidence": round(confidence, 6),
        "latency_ms": round(latency_ms, 4),
        "input_mean": round(float(denormalize(image).mean()), 6),   # what the drift monitor compares
    })
    return {
        "class_id": class_id,
        "class_name": CLASSES[class_id],
        "confidence": confidence,
        "probabilities": [float(p) for p in probabilities],
        "latency_ms": latency_ms,
    }
