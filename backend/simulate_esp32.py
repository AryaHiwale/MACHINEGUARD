"""
MACHINEGUARD - ESP32 Payload Simulator
--------------------------------------
Send test sensor payloads to either the FastAPI HTTP endpoint or an MQTT broker.

Examples (from inside backend/):
    python simulate_esp32.py --mode http
    python simulate_esp32.py --mode mqtt --broker localhost --topic machineguard/telemetry
"""

import argparse
from datetime import datetime, timezone
import json

import paho.mqtt.publish as publish
import requests


SAMPLE_PAYLOADS = [
    {
        "label": "Normal sample",
        "payload": {
            "machine_id": "M001",
            "vibration_rms": 1.82,
            "temperature_motor": 42.5,
            "current": 1.35,
            "rpm": 1450,
        },
    },
    {
        "label": "High stress / Failure-like sample",
        "payload": {
            "machine_id": "M001",
            "vibration_rms": 6.4,
            "temperature_motor": 86.0,
            "current": 24.5,
            "rpm": 950,
        },
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate ESP32 telemetry payloads.")
    parser.add_argument("--mode", choices=["http", "mqtt"], default="http")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--broker", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--topic", default="machineguard/telemetry")
    args = parser.parse_args()

    for sample in SAMPLE_PAYLOADS:
        payload = {
            **sample["payload"],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        print(f"\nSending [{sample['label']}]: {payload}")

        if args.mode == "http":
            resp = requests.post(args.url, json=payload, timeout=5)
            resp.raise_for_status()
            print("Response:", json.dumps(resp.json(), indent=2))
        else:
            publish.single(
                args.topic,
                payload=json.dumps(payload),
                hostname=args.broker,
                port=args.port,
            )
            print(f"Published to mqtt://{args.broker}:{args.port}/{args.topic}")


if __name__ == "__main__":
    main()
