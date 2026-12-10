"""
MACHINEGUARD - Prediction Script
--------------------------------
Loads the trained model (ml/models/model.pkl) and metadata
(ml/models/model_metadata.json) to predict whether sensor readings
from the ESP32 hardware look Normal or indicate Failure.

Example usage (from inside ml/):
    python predict.py --vibration_rms 1.82 --temperature_motor 42.5 --current 1.35 --rpm 1450
"""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
METADATA_PATH = BASE_DIR / "models" / "model_metadata.json"


def load_model_and_metadata():
    """Load the saved sklearn Pipeline and its metadata JSON."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Trained model or metadata not found. Run 'python train.py' first."
        )

    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def predict_machine(
    vibration_rms: float,
    temperature_motor: float,
    current: float,
    rpm: float,
) -> dict:
    """
    Run inference on a single ESP32 sensor reading using the exact feature
    names and order stored in model_metadata.json.
    """
    model, metadata = load_model_and_metadata()
    feature_order = metadata["features"]
    classes = metadata["classes"]

    payload = {
        "vibration_rms": float(vibration_rms),
        "temperature_motor": float(temperature_motor),
        "current": float(current),
        "rpm": float(rpm),
    }

    # Build a 1-row DataFrame with the exact column order used during training
    input_df = pd.DataFrame([[payload[col] for col in feature_order]], columns=feature_order)

    pred_index = int(model.predict(input_df)[0])
    pred_label = classes[pred_index] if 0 <= pred_index < len(classes) else str(pred_index)

    result = {
        "prediction_index": pred_index,
        "prediction": pred_label,
        "probabilities": None,
    }

    # Only include probabilities if the trained model supports predict_proba
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(input_df)[0]
        result["probabilities"] = {
            classes[i]: float(probs[i]) for i in range(len(classes))
        }

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict machine status from ESP32 sensor readings."
    )
    parser.add_argument("--vibration_rms", type=float, default=1.82, help="Vibration RMS")
    parser.add_argument("--temperature_motor", type=float, default=42.5, help="Motor temperature (C)")
    parser.add_argument("--current", type=float, default=1.35, help="Motor current (A)")
    parser.add_argument("--rpm", type=float, default=1450, help="Motor speed (RPM)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = predict_machine(
        vibration_rms=args.vibration_rms,
        temperature_motor=args.temperature_motor,
        current=args.current,
        rpm=args.rpm,
    )

    print("Machine Prediction")
    print("------------------")
    print(f"Vibration: {args.vibration_rms}")
    print(f"Temperature: {args.temperature_motor}")
    print(f"Current: {args.current}")
    print(f"RPM: {args.rpm}")
    print()
    print(f"Prediction: {result['prediction']}")

    if result["probabilities"] is not None:
        prob_str = ", ".join(
            f"{label}: {prob:.4f}" for label, prob in result["probabilities"].items()
        )
        print(f"Probabilities: {prob_str}")


if __name__ == "__main__":
    main()
