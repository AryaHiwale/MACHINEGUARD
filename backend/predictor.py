"""
MACHINEGUARD - Shared ML Predictor & Payload Schema
---------------------------------------------------
Loads ml/models/model.pkl and ml/models/model_metadata.json so that FastAPI
and the MQTT subscriber use the exact same feature names, feature order, and
fitted preprocessing pipeline as training.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import pandas as pd
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "model.pkl"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "ml" / "models" / "model_metadata.json"


class SensorPayload(BaseModel):
    """Expected JSON payload sent by ESP32 via MQTT or HTTP POST."""

    machine_id: str = Field(..., examples=["M001"])
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        examples=["2026-12-10T13:55:00Z"],
    )
    vibration_rms: float = Field(..., ge=0, examples=[1.82])
    temperature_motor: float = Field(..., examples=[42.5])
    current: float = Field(..., ge=0, examples=[1.35])
    rpm: float = Field(..., ge=0, examples=[1450])


class ModelPredictor:
    """Loads the trained ML model once and performs thread-safe predictions."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        metadata_path: Path = DEFAULT_METADATA_PATH,
    ) -> None:
        if not model_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Model or metadata missing. Expected:\n  {model_path}\n  {metadata_path}\n"
                "Run 'python train.py' inside ml/ first."
            )

        self.model = joblib.load(model_path)
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata: dict[str, Any] = json.load(f)

        self.feature_order: list[str] = self.metadata["features"]
        self.classes: list[str] = self.metadata["classes"]
        self.model_name: str = self.metadata["model_name"]

    def predict(self, payload: SensorPayload, source: str = "http") -> dict[str, Any]:
        """Predict Normal vs Failure using the exact training feature order."""
        payload_dict = payload.model_dump()
        row = [[payload_dict[col] for col in self.feature_order]]
        input_df = pd.DataFrame(row, columns=self.feature_order)

        pred_idx = int(self.model.predict(input_df)[0])
        pred_label = (
            self.classes[pred_idx]
            if 0 <= pred_idx < len(self.classes)
            else str(pred_idx)
        )

        probabilities = None
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(input_df)[0]
            probabilities = {
                self.classes[i]: round(float(probs[i]), 4)
                for i in range(len(self.classes))
            }

        return {
            "machine_id": payload.machine_id,
            "timestamp": payload.timestamp,
            "received_at": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "sensors": {
                "vibration_rms": payload.vibration_rms,
                "temperature_motor": payload.temperature_motor,
                "current": payload.current,
                "rpm": payload.rpm,
            },
            "prediction": pred_label,
            "prediction_index": pred_idx,
            "probabilities": probabilities,
            "model_name": self.model_name,
        }


class PredictionStore:
    """Simple in-memory store for recent predictions and latest status per machine."""

    def __init__(self, max_history: int = 200) -> None:
        self._lock = Lock()
        self._max_history = max_history
        self._history: list[dict[str, Any]] = []
        self._latest_by_machine: dict[str, dict[str, Any]] = {}

    def add(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._latest_by_machine[record["machine_id"]] = record
            self._history.append(record)
            if len(self._history) > self._max_history:
                self._history = self._history[-self._max_history :]

    def get_latest(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return dict(self._latest_by_machine)

    def get_history(
        self, limit: int = 50, machine_id: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._history)
        if machine_id:
            items = [item for item in items if item["machine_id"] == machine_id]
        return list(reversed(items[-limit:]))
