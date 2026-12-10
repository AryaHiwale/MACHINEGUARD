/*
 * MACHINEGUARD - ESP32 MQTT Telemetry Sketch (College Prototype)
 * --------------------------------------------------------------
 * Connects an ESP32 to Wi-Fi and publishes machine sensor readings as JSON
 * to an MQTT broker for the FastAPI predictive maintenance backend:
 *
 *   ESP32 -> MQTT Broker (topic: machineguard/telemetry) -> FastAPI -> ML Model
 *
 * Payload format:
 *   {
 *     "machine_id": "M001",
 *     "timestamp": "2026-12-10T14:10:00Z",
 *     "vibration_rms": 1.82,
 *     "temperature_motor": 42.5,
 *     "current": 1.35,
 *     "rpm": 1450
 *   }
 *
 * Required Arduino Libraries (install via Library Manager):
 *   1. PubSubClient (by Nick O'Leary)
 *   2. ArduinoJson (by Benoit Blanchon, v7.x)
 */

#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <time.h>

// ---------------------------------------------------------------------------
// 1. User Configuration (Update these for your network & broker)
// ---------------------------------------------------------------------------
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// IP address of the laptop/PC running Mosquitto + FastAPI (or a public test broker)
const char* MQTT_BROKER   = "192.168.1.100";
const int   MQTT_PORT     = 1883;
const char* MQTT_TOPIC    = "machineguard/telemetry";
const char* MACHINE_ID    = "M001";

// Set to true once your physical sensors are wired and calibrated.
// Keep false to test the ESP32 -> MQTT -> FastAPI -> Dashboard pipeline first.
#define USE_HARDWARE_SENSORS false

// Publish interval in milliseconds
const unsigned long PUBLISH_INTERVAL_MS = 3000;

// ---------------------------------------------------------------------------
// 2. ESP32 Sensor Pins (ADC1 pins recommended so Wi-Fi does not interfere)
// ---------------------------------------------------------------------------
const int PIN_VIBRATION = 34;  // Analog vibration / piezo / accelerometer axis
const int PIN_TEMP      = 35;  // Analog temp sensor (e.g., LM35; replace if using DS18B20)
const int PIN_CURRENT   = 32;  // Analog current sensor (e.g., ACS712 / SCT-013)
const int PIN_RPM_HALL  = 27;  // Digital Hall-effect / IR tachometer pulse pin

// Number of magnets/slots per revolution for RPM calculation
const int PULSES_PER_REV = 1;

// ---------------------------------------------------------------------------
// 3. Globals
// ---------------------------------------------------------------------------
WiFiClient espClient;
PubSubClient mqttClient(espClient);

volatile unsigned long rpmPulseCount = 0;
unsigned long lastPublishTime = 0;
unsigned long lastRpmSampleTime = 0;

void IRAM_ATTR onRpmPulse() {
  rpmPulseCount++;
}

// ---------------------------------------------------------------------------
// 4. Wi-Fi, NTP Time, and MQTT Helpers
// ---------------------------------------------------------------------------
void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;

  Serial.print("Connecting to Wi-Fi: ");
  Serial.println(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.print("\nWi-Fi connected! ESP32 IP: ");
  Serial.println(WiFi.localIP());
}

void syncTimeNTP() {
  configTime(0, 0, "pool.ntp.org", "time.nist.gov");
  Serial.print("Syncing NTP time");
  struct tm timeinfo;
  for (int i = 0; i < 10 && !getLocalTime(&timeinfo); i++) {
    Serial.print(".");
    delay(300);
  }
  Serial.println();
}

String getIsoTimestamp() {
  struct tm timeinfo;
  if (getLocalTime(&timeinfo)) {
    char buf[25];
    strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &timeinfo);
    return String(buf);
  }
  // Fallback if NTP is not reachable on an offline lab router
  return "uptime-" + String(millis() / 1000) + "s";
}

void connectMQTT() {
  while (!mqttClient.connected()) {
    Serial.print("Connecting to MQTT broker ");
    Serial.print(MQTT_BROKER);
    Serial.print(":");
    Serial.println(MQTT_PORT);

    String clientId = "MACHINEGUARD-" + String(MACHINE_ID) + "-" + String(random(1000, 9999));
    if (mqttClient.connect(clientId.c_str())) {
      Serial.println("MQTT connected!");
    } else {
      Serial.print("MQTT failed, rc=");
      Serial.print(mqttClient.state());
      Serial.println(" — retrying in 3 seconds...");
      delay(3000);
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Sensor Reading Functions (Calibrate formulas for your specific modules)
// ---------------------------------------------------------------------------
float readVibrationRms() {
  const int samples = 100;
  double sumSq = 0.0;
  double mean = 0.0;
  int readings[samples];

  for (int i = 0; i < samples; i++) {
    readings[i] = analogRead(PIN_VIBRATION);
    mean += readings[i];
    delayMicroseconds(200);
  }
  mean /= samples;

  for (int i = 0; i < samples; i++) {
    double centered = (readings[i] - mean) * (3.3 / 4095.0);
    sumSq += centered * centered;
  }
  double voltageRms = sqrt(sumSq / samples);

  // Prototype scaling factor: calibrate against your accelerometer/piezo datasheet
  return (float)(voltageRms * 10.0);
}

float readMotorTemperatureC() {
  int raw = analogRead(PIN_TEMP);
  float voltageMv = (raw / 4095.0) * 3300.0;
  // Example for LM35 (10 mV per °C). Replace with DS18B20 or NTC formula if used.
  return voltageMv / 10.0;
}

float readCurrentAmps() {
  const int samples = 100;
  double sumSq = 0.0;
  double mean = 0.0;
  int readings[samples];

  for (int i = 0; i < samples; i++) {
    readings[i] = analogRead(PIN_CURRENT);
    mean += readings[i];
    delayMicroseconds(200);
  }
  mean /= samples;

  // Example RMS current estimate (0.185 V/A for ACS712-05B; adjust for your module)
  const float sensitivityVPerA = 0.185;
  for (int i = 0; i < samples; i++) {
    double vDiff = (readings[i] - mean) * (3.3 / 4095.0);
    sumSq += vDiff * vDiff;
  }
  double vRms = sqrt(sumSq / samples);
  return (float)(vRms / sensitivityVPerA);
}

float readRpm(unsigned long elapsedMs) {
  noInterrupts();
  unsigned long pulses = rpmPulseCount;
  rpmPulseCount = 0;
  interrupts();

  if (elapsedMs == 0) return 0.0;
  float minutes = elapsedMs / 60000.0;
  return (pulses / (float)PULSES_PER_REV) / minutes;
}

// ---------------------------------------------------------------------------
// 6. Setup & Main Loop
// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(PIN_RPM_HALL, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(PIN_RPM_HALL), onRpmPulse, FALLING);

  connectWiFi();
  syncTimeNTP();

  mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
  connectMQTT();

  lastRpmSampleTime = millis();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) {
    connectWiFi();
  }
  if (!mqttClient.connected()) {
    connectMQTT();
  }
  mqttClient.loop();

  unsigned long now = millis();
  if (now - lastPublishTime >= PUBLISH_INTERVAL_MS) {
    unsigned long elapsedRpmMs = now - lastRpmSampleTime;
    lastPublishTime = now;
    lastRpmSampleTime = now;

    float vibrationRms;
    float tempMotor;
    float currentAmps;
    float rpm;

#if USE_HARDWARE_SENSORS
    vibrationRms = readVibrationRms();
    tempMotor    = readMotorTemperatureC();
    currentAmps  = readCurrentAmps();
    rpm          = readRpm(elapsedRpmMs);
#else
    // Simulated healthy baseline values for pipeline testing before wiring sensors
    vibrationRms = 1.65 + (random(-20, 21) / 100.0);
    tempMotor    = 43.0 + (random(-15, 16) / 10.0);
    currentAmps  = 4.20 + (random(-25, 26) / 100.0);
    rpm          = 1450.0 + random(-15, 16);
#endif

    JsonDocument doc;
    doc["machine_id"]        = MACHINE_ID;
    doc["timestamp"]         = getIsoTimestamp();
    doc["vibration_rms"]     = round(vibrationRms * 100.0) / 100.0;
    doc["temperature_motor"] = round(tempMotor * 100.0) / 100.0;
    doc["current"]           = round(currentAmps * 100.0) / 100.0;
    doc["rpm"]               = round(rpm * 10.0) / 10.0;

    char payloadBuffer[256];
    serializeJson(doc, payloadBuffer, sizeof(payloadBuffer));

    bool ok = mqttClient.publish(MQTT_TOPIC, payloadBuffer);
    Serial.print(ok ? "[PUBLISHED] " : "[FAILED] ");
    Serial.println(payloadBuffer);
  }
}
