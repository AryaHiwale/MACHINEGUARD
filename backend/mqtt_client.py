"""
MACHINEGUARD - MQTT Subscriber
------------------------------
Connects to an MQTT broker in the background, subscribes to ESP32 telemetry
messages, runs ML prediction via ModelPredictor, and stores results in
PredictionStore.
"""

import json
import logging
import os

import paho.mqtt.client as mqtt
from pydantic import ValidationError

from predictor import ModelPredictor, PredictionStore, SensorPayload

logger = logging.getLogger("machineguard.mqtt")


class MqttSubscriber:
    """Background MQTT subscriber for ESP32 -> MQTT -> FastAPI telemetry."""

    def __init__(
        self,
        predictor: ModelPredictor,
        store: PredictionStore,
        broker: str | None = None,
        port: int | None = None,
        topic: str | None = None,
    ) -> None:
        self.predictor = predictor
        self.store = store
        self.broker = broker or os.getenv("MQTT_BROKER", "localhost")
        self.port = port or int(os.getenv("MQTT_PORT", "1883"))
        self.topic = topic or os.getenv("MQTT_TOPIC", "machineguard/telemetry")
        self.enabled = os.getenv("MQTT_ENABLED", "true").lower() in {"1", "true", "yes"}
        self.connected = False
        self.last_error: str | None = None

        self.client = mqtt.Client(callback_api_version=mqtt.CallbackAPIVersion.VERSION2)
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, reason_code, properties=None) -> None:
        if reason_code == 0:
            self.connected = True
            self.last_error = None
            client.subscribe(self.topic)
            logger.info("Connected to MQTT broker %s:%s, subscribed to '%s'", self.broker, self.port, self.topic)
        else:
            self.connected = False
            self.last_error = f"Connection failed with reason code: {reason_code}"
            logger.warning(self.last_error)

    def _on_disconnect(self, client, userdata, disconnect_flags, reason_code, properties=None) -> None:
        self.connected = False
        logger.info("Disconnected from MQTT broker (reason=%s)", reason_code)

    def _on_message(self, client, userdata, msg) -> None:
        try:
            raw_text = msg.payload.decode("utf-8")
            data = json.loads(raw_text)
            payload = SensorPayload(**data)
            result = self.predictor.predict(payload, source="mqtt")
            self.store.add(result)
            logger.info(
                "MQTT prediction for %s -> %s",
                result["machine_id"],
                result["prediction"],
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as err:
            logger.warning("Ignoring invalid JSON on topic '%s': %s", msg.topic, err)
        except ValidationError as err:
            logger.warning("Ignoring invalid sensor payload on topic '%s': %s", msg.topic, err)
        except Exception as err:
            logger.exception("Unexpected error processing MQTT message: %s", err)

    def start(self) -> None:
        """Start the MQTT network loop in a background thread without blocking FastAPI."""
        if not self.enabled:
            logger.info("MQTT subscriber disabled via MQTT_ENABLED=false")
            return
        try:
            # connect_async avoids blocking or crashing FastAPI startup if broker is offline
            self.client.connect_async(self.broker, self.port, keepalive=60)
            self.client.loop_start()
        except Exception as err:
            self.connected = False
            self.last_error = str(err)
            logger.warning("Could not start MQTT client (%s). HTTP /predict remains available.", err)

    def stop(self) -> None:
        if not self.enabled:
            return
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass

    def status(self) -> dict:
        return {
            "enabled": self.enabled,
            "connected": self.connected,
            "broker": self.broker,
            "port": self.port,
            "topic": self.topic,
            "last_error": self.last_error,
        }
