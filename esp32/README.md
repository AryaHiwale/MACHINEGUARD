# MACHINEGUARD – ESP32 Firmware Setup (College Prototype)

`machineguard_esp32.ino` connects an ESP32 to Wi-Fi and publishes sensor telemetry every 3 seconds over MQTT to `machineguard/telemetry` in the exact JSON format expected by `backend/mqtt_client.py`:

```json
{
  "machine_id": "M001",
  "timestamp": "2026-12-10T14:10:00Z",
  "vibration_rms": 1.82,
  "temperature_motor": 42.5,
  "current": 1.35,
  "rpm": 1450
}
```

## 1. Arduino IDE Setup
1. Install **ESP32 by Espressif Systems** in Boards Manager.
2. In **Library Manager**, install:
   - **PubSubClient** (by Nick O'Leary)
   - **ArduinoJson** (by Benoit Blanchon, v7.x)

## 2. Configure Before Uploading
In `machineguard_esp32.ino`, update:
- `WIFI_SSID` and `WIFI_PASSWORD`
- `MQTT_BROKER` (set to your PC's local IP address running Mosquitto, or a test MQTT broker)
- `MACHINE_ID` (e.g., `"M001"`)

## 3. Suggested Prototype Pins (ESP32 ADC1)
- `GPIO 34` → Vibration sensor analog output
- `GPIO 35` → Motor temperature sensor analog output (example uses LM35; if using DS18B20, replace `readMotorTemperatureC()`)
- `GPIO 32` → Current sensor analog output (example uses ACS712-05B)
- `GPIO 27` → Hall-effect / IR tachometer digital pulse pin (with `INPUT_PULLUP`)

> **Testing tip:** `USE_HARDWARE_SENSORS` defaults to `false` so you can verify **ESP32 → MQTT → FastAPI → Streamlit Dashboard** first, then switch it to `true` once your physical sensors are wired and calibrated.
