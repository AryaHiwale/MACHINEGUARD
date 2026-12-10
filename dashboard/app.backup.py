"""
MACHINEGUARD - Streamlit Monitoring Dashboard
---------------------------------------------
College prototype dashboard that talks to the FastAPI backend (/health, /latest,
/history, /predict) to display live ESP32/MQTT machine predictions and let you
test sensor values interactively during demos.

Run from inside dashboard/:
    streamlit run app.py
"""

import time

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


st.set_page_config(
    page_title="MACHINEGUARD Dashboard",
    page_icon="⚙️",
    layout="wide",
)

st.title("⚙️ MACHINEGUARD – Predictive Maintenance Dashboard")
st.caption("College Prototype (ESP32 → MQTT → FastAPI → ML) — Not production-ready")

# ---------------------------------------------------------------------------
# Sidebar Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Backend Connection")
    api_url = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000").rstrip("/")
    auto_refresh = st.checkbox("Auto-refresh every 3s", value=False)
    history_limit = st.slider("History rows to fetch", min_value=10, max_value=200, value=50, step=10)
    if st.button("Refresh Now", width="stretch"):
        st.rerun()

# ---------------------------------------------------------------------------
# Check Backend Health
# ---------------------------------------------------------------------------
try:
    health_resp = requests.get(f"{api_url}/health", timeout=3)
    health_resp.raise_for_status()
    health_data = health_resp.json()
except requests.RequestException as err:
    st.error(
        f"Could not connect to FastAPI backend at `{api_url}`.\n\n"
        "Start the backend first from `backend/`:\n"
        "```powershell\nuvicorn main:app --reload --host 0.0.0.0 --port 8000\n```"
    )
    st.caption(f"Details: {err}")
    st.stop()

mqtt_info = health_data.get("mqtt") or {}
col_h1, col_h2, col_h3, col_h4 = st.columns(4)
col_h1.metric("Backend Status", health_data.get("status", "unknown").upper())
col_h2.metric("Active ML Model", health_data.get("model_name") or "N/A")
col_h3.metric(
    "MQTT Subscriber",
    "Connected" if mqtt_info.get("connected") else "Disconnected",
)
col_h4.metric("MQTT Topic", mqtt_info.get("topic") or "N/A")

# ---------------------------------------------------------------------------
# Manual Sensor Prediction Tester (Useful for Live Demo / Viva)
# ---------------------------------------------------------------------------
with st.expander("🧪 Manual Sensor Test (Send Payload to POST /predict)", expanded=False):
    with st.form("manual_predict_form"):
        c1, c2, c3, c4, c5 = st.columns(5)
        test_machine_id = c1.text_input("Machine ID", value="M001")
        test_vibration = c2.number_input("Vibration RMS", min_value=0.0, max_value=20.0, value=1.82, step=0.05)
        test_temp = c3.number_input("Motor Temp (°C)", min_value=-20.0, max_value=150.0, value=42.5, step=0.5)
        test_current = c4.number_input("Current (A)", min_value=0.0, max_value=100.0, value=1.35, step=0.1)
        test_rpm = c5.number_input("RPM", min_value=0.0, max_value=10000.0, value=1450.0, step=10.0)
        submitted = st.form_submit_button("Run Prediction")

    if submitted:
        payload = {
            "machine_id": test_machine_id,
            "vibration_rms": test_vibration,
            "temperature_motor": test_temp,
            "current": test_current,
            "rpm": test_rpm,
        }
        try:
            pred_resp = requests.post(f"{api_url}/predict", json=payload, timeout=5)
            pred_resp.raise_for_status()
            pred_result = pred_resp.json()
            label = pred_result["prediction"]
            probs = pred_result.get("probabilities")
            prob_text = (
                " | ".join(f"{k}: {v:.2%}" for k, v in probs.items())
                if probs
                else "Probabilities unavailable"
            )
            if label == "Failure":
                st.error(f"**Prediction for {test_machine_id}: {label}** ({prob_text})")
            else:
                st.success(f"**Prediction for {test_machine_id}: {label}** ({prob_text})")
        except requests.RequestException as err:
            st.error(f"Prediction request failed: {err}")

# ---------------------------------------------------------------------------
# Latest Machine Status Cards
# ---------------------------------------------------------------------------
st.subheader("Live Machine Status")
latest_resp = requests.get(f"{api_url}/latest", timeout=3)
latest_resp.raise_for_status()
machines = latest_resp.json().get("machines", {})

if not machines:
    st.info(
        "No telemetry received yet. Send data via MQTT, run `backend/simulate_esp32.py --mode http`, "
        "or use the Manual Sensor Test above."
    )
else:
    machine_ids = sorted(machines.keys())
    cols = st.columns(min(len(machine_ids), 4))
    for idx, mid in enumerate(machine_ids):
        rec = machines[mid]
        sensors = rec["sensors"]
        probs = rec.get("probabilities") or {}
        fail_prob = probs.get("Failure")
        pred_label = rec["prediction"]
        badge = "🔴 Failure" if pred_label == "Failure" else "🟢 Normal"

        with cols[idx % len(cols)]:
            with st.container(border=True):
                st.markdown(f"### {mid} — {badge}")
                if fail_prob is not None:
                    st.caption(f"Failure probability: {fail_prob:.2%} | Source: {rec.get('source', 'http')}")
                st.write(
                    f"- **Vibration RMS:** `{sensors['vibration_rms']}`\n"
                    f"- **Motor Temp:** `{sensors['temperature_motor']} °C`\n"
                    f"- **Current:** `{sensors['current']} A`\n"
                    f"- **RPM:** `{sensors['rpm']}`"
                )
                st.caption(f"Timestamp: {rec.get('timestamp', '')}")

# ---------------------------------------------------------------------------
# History & Sensor Trends
# ---------------------------------------------------------------------------
st.subheader("Recent Predictions & Sensor Trends")
hist_resp = requests.get(f"{api_url}/history", params={"limit": history_limit}, timeout=3)
hist_resp.raise_for_status()
items = hist_resp.json().get("items", [])

if items:
    rows = []
    for item in items:
        s = item["sensors"]
        probs = item.get("probabilities") or {}
        rows.append(
            {
                "received_at": item.get("received_at"),
                "timestamp": item.get("timestamp"),
                "machine_id": item.get("machine_id"),
                "source": item.get("source"),
                "vibration_rms": s["vibration_rms"],
                "temperature_motor": s["temperature_motor"],
                "current": s["current"],
                "rpm": s["rpm"],
                "prediction": item["prediction"],
                "failure_prob": probs.get("Failure"),
            }
        )

    df_hist = pd.DataFrame(rows)
    selected_machine = st.selectbox(
        "Filter by Machine ID",
        options=["All"] + sorted(df_hist["machine_id"].unique().tolist()),
    )
    if selected_machine != "All":
        df_view = df_hist[df_hist["machine_id"] == selected_machine].copy()
    else:
        df_view = df_hist.copy()

    # Plot oldest -> newest for trend charts
    df_chart = df_view.iloc[::-1].reset_index(drop=True)
    df_chart["sample_index"] = df_chart.index + 1

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        fig_vib = px.line(
            df_chart,
            x="sample_index",
            y=["vibration_rms", "current"],
            title="Vibration RMS & Current Trend",
            markers=True,
        )
        st.plotly_chart(fig_vib, width="stretch")
    with chart_col2:
        fig_temp = px.line(
            df_chart,
            x="sample_index",
            y="temperature_motor",
            color="machine_id",
            title="Motor Temperature (°C) Trend",
            markers=True,
        )
        st.plotly_chart(fig_temp, width="stretch")

    st.dataframe(df_view, width="stretch", hide_index=True)

if auto_refresh:
    time.sleep(3)
    st.rerun()
