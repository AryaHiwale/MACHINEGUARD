"""
MACHINEGUARD - FastAPI Backend
------------------------------
Receives machine sensor payloads via HTTP POST (/predict) or MQTT subscriber
(ESP32 -> MQTT -> FastAPI) and returns predictive maintenance results.

Run from inside backend/:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

from contextlib import asynccontextmanager
import logging
from typing import Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware

from mqtt_client import MqttSubscriber
from predictor import ModelPredictor, PredictionStore, SensorPayload

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

predictor: ModelPredictor | None = None
store = PredictionStore(max_history=200)
mqtt_subscriber: MqttSubscriber | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model once on startup and manage background MQTT subscriber."""
    global predictor, mqtt_subscriber
    predictor = ModelPredictor()
    mqtt_subscriber = MqttSubscriber(predictor=predictor, store=store)
    mqtt_subscriber.start()
    try:
        yield
    finally:
        if mqtt_subscriber is not None:
            mqtt_subscriber.stop()


app = FastAPI(
    title="MACHINEGUARD Predictive Maintenance API",
    description="College prototype FastAPI + MQTT backend for ESP32 sensor predictions.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
@app.get("/health")
def health_check():
    """Return service status, loaded model metadata, and MQTT status."""
    return {
        "status": "ok",
        "prototype_notice": "College prototype - not production-ready",
        "model_name": predictor.model_name if predictor else None,
        "features": predictor.feature_order if predictor else [],
        "classes": predictor.classes if predictor else [],
        "mqtt": mqtt_subscriber.status() if mqtt_subscriber else None,
    }


@app.post("/predict")
def predict_endpoint(payload: SensorPayload):
    """Run ML prediction on an ESP32 sensor JSON payload."""
    assert predictor is not None
    result = predictor.predict(payload, source="http")
    store.add(result)
    return result


@app.get("/latest")
def get_latest_predictions():
    """Get the most recent prediction for each machine_id."""
    return {
        "machines": store.get_latest(),
    }


@app.get("/history")
def get_prediction_history(
    limit: int = Query(default=50, ge=1, le=200),
    machine_id: Optional[str] = Query(default=None),
):
    """Get recent predictions (newest first), optionally filtered by machine_id."""
    items = store.get_history(limit=limit, machine_id=machine_id)
    return {
        "count": len(items),
        "items": items,
    }
