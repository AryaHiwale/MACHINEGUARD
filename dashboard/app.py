"""
MACHINEGUARD - Industrial AI Predictive Maintenance Dashboard
-------------------------------------------------------------
Modern dark-mode Streamlit monitoring UI connected to the FastAPI backend
(/health, /latest, /history, /predict). Preserves all existing endpoints,
controls, and live 3-second auto-refresh without altering backend or ML logic.

Run from inside dashboard/:
    streamlit run app.py
"""

from datetime import datetime
import html
import time

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


st.set_page_config(
    page_title="MACHINEGUARD | AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Dark Industrial Navy / Cyan Styling
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    /* Main app canvas */
    .stApp {
        background: radial-gradient(circle at 12% 10%, #0d1b35 0%, #070c18 45%, #04070f 100%);
        color: #e2e8f0;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #080e1c 0%, #060a14 100%);
        border-right: 1px solid rgba(34, 211, 238, 0.16);
    }

    /* Header banner */
    .mg-header {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(12, 27, 51, 0.92) 100%);
        border: 1px solid rgba(34, 211, 238, 0.28);
        border-radius: 16px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 32px rgba(6, 182, 212, 0.10), inset 0 1px 0 rgba(255, 255, 255, 0.04);
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }
    .mg-brand {
        display: flex;
        align-items: center;
        gap: 0.95rem;
    }
    .mg-logo-box {
        width: 52px;
        height: 52px;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(34, 211, 238, 0.18), rgba(59, 130, 246, 0.24));
        border: 1px solid rgba(34, 211, 238, 0.45);
        box-shadow: 0 0 18px rgba(34, 211, 238, 0.25);
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .mg-title {
        font-size: 1.6rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        color: #f8fafc;
        margin: 0;
        line-height: 1.15;
    }
    .mg-subtitle {
        font-size: 0.92rem;
        color: #38bdf8;
        margin: 0.18rem 0 0 0;
        font-weight: 500;
    }
    .mg-status-stack {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.6rem;
    }
    .mg-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.38rem 0.78rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.24);
        color: #cbd5e1;
        transition: all 0.2s ease;
    }
    .mg-pill-online {
        border-color: rgba(16, 185, 129, 0.45);
        color: #6ee7b7;
        background: rgba(16, 185, 129, 0.10);
    }
    .mg-pill-cyan {
        border-color: rgba(34, 211, 238, 0.45);
        color: #67e8f9;
        background: rgba(34, 211, 238, 0.10);
    }
    .mg-pill-warn {
        border-color: rgba(245, 158, 11, 0.45);
        color: #fcd34d;
        background: rgba(245, 158, 11, 0.10);
    }

    /* Section labels */
    .mg-section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #f1f5f9;
        letter-spacing: 0.03em;
        margin: 1.1rem 0 0.65rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        border-left: 3px solid #22d3ee;
        padding-left: 0.65rem;
    }

    /* Overview KPI Cards */
    .mg-kpi-card {
        background: linear-gradient(160deg, rgba(15, 23, 42, 0.92), rgba(10, 17, 32, 0.96));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 6px 22px rgba(2, 6, 23, 0.55);
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        height: 100%;
    }
    .mg-kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(34, 211, 238, 0.55);
        box-shadow: 0 10px 26px rgba(6, 182, 212, 0.16);
    }
    .mg-kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.45rem;
    }
    .mg-kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        font-weight: 600;
    }
    .mg-kpi-icon {
        font-size: 1.15rem;
    }
    .mg-kpi-value {
        font-size: 1.75rem;
        font-weight: 800;
        color: #f8fafc;
        font-variant-numeric: tabular-nums;
        line-height: 1.15;
    }
    .mg-kpi-foot {
        margin-top: 0.35rem;
        font-size: 0.76rem;
        font-weight: 600;
    }

    /* Sensor header cards */
    .mg-sensor-card {
        background: linear-gradient(160deg, rgba(15, 23, 42, 0.90), rgba(9, 15, 28, 0.96));
        border: 1px solid rgba(59, 130, 246, 0.24);
        border-radius: 14px 14px 0 0;
        border-bottom: none;
        padding: 0.9rem 1.1rem 0.45rem 1.1rem;
        box-shadow: 0 4px 18px rgba(2, 6, 23, 0.4);
    }
    .mg-sensor-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
    }
    .mg-sensor-name {
        font-size: 0.88rem;
        font-weight: 700;
        color: #cbd5e1;
        letter-spacing: 0.03em;
    }
    .mg-sensor-val {
        font-size: 1.45rem;
        font-weight: 800;
        color: #22d3ee;
        font-variant-numeric: tabular-nums;
    }
    .mg-sensor-stats {
        margin-top: 0.25rem;
        font-size: 0.76rem;
        color: #94a3b8;
        font-variant-numeric: tabular-nums;
    }

    /* AI Prediction Spotlight Panel */
    .mg-ai-panel {
        background: linear-gradient(145deg, rgba(15, 23, 42, 0.95), rgba(11, 22, 43, 0.96));
        border: 1px solid rgba(34, 211, 238, 0.32);
        border-radius: 16px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 10px 28px rgba(6, 182, 212, 0.12);
    }
    .mg-ai-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.85rem;
        margin-top: 0.9rem;
    }
    .mg-ai-cell {
        background: rgba(7, 12, 24, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
    }
    .mg-ai-cell-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94a3b8;
        margin-bottom: 0.25rem;
    }
    .mg-ai-cell-value {
        font-size: 1.12rem;
        font-weight: 700;
        color: #f8fafc;
        font-variant-numeric: tabular-nums;
    }

    /* Alert items */
    .mg-alert-card {
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.55rem;
        border: 1px solid;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.6rem;
    }
    .mg-alert-critical {
        background: rgba(239, 68, 68, 0.10);
        border-color: rgba(239, 68, 68, 0.45);
    }
    .mg-alert-warning {
        background: rgba(245, 158, 11, 0.10);
        border-color: rgba(245, 158, 11, 0.45);
    }

    /* Streamlit native widget refinements */
    div[data-testid="stExpander"] {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 14px;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(56, 189, 248, 0.18);
        border-radius: 12px;
        overflow: hidden;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper Functions (Derived strictly from live FastAPI responses)
# ---------------------------------------------------------------------------
def classify_machine_status(record: dict) -> tuple[str, str, str]:
    """
    Classify a machine's latest status using real prediction & failure probability.
    Returns (status_bucket, risk_label, hex_color).
    """
    pred = record.get("prediction", "Normal")
    probs = record.get("probabilities") or {}
    fail_prob = probs.get("Failure")

    if pred == "Failure" or (fail_prob is not None and fail_prob >= 0.50):
        return "Critical", "High Risk", "#ef4444"
    if fail_prob is not None and fail_prob >= 0.25:
        return "Warning", "Moderate Risk", "#f59e0b"
    return "Healthy", "Low Risk", "#10b981"


def render_kpi_card(label: str, value: str, footer: str, icon: str, accent: str) -> str:
    """Return HTML markup for an industrial KPI card."""
    return (
        f'<div class="mg-kpi-card" style="border-top: 3px solid {accent};">'
        f'  <div class="mg-kpi-top">'
        f'    <span class="mg-kpi-label">{html.escape(label)}</span>'
        f'    <span class="mg-kpi-icon">{icon}</span>'
        f'  </div>'
        f'  <div class="mg-kpi-value" style="color: {accent};">{html.escape(value)}</div>'
        f'  <div class="mg-kpi-foot" style="color: #94a3b8;">{html.escape(footer)}</div>'
        f'</div>'
    )


def build_sensor_chart(
    df_chart: pd.DataFrame,
    y_col: str,
    y_label: str,
    line_color: str,
    multi_machine: bool,
):
    """Create a dark-themed Plotly chart with readable axes, legend, and labels."""
    if multi_machine:
        fig = px.line(
            df_chart,
            x="sample_index",
            y=y_col,
            color="machine_id",
            markers=True,
            labels={"sample_index": "Sample # (Oldest → Newest)", y_col: y_label, "machine_id": "Machine"},
        )
        fig.update_traces(line=dict(width=2.5), marker=dict(size=6))
    else:
        fig = px.area(
            df_chart,
            x="sample_index",
            y=y_col,
            markers=True,
            labels={"sample_index": "Sample # (Oldest → Newest)", y_col: y_label},
        )
        fig.update_traces(
            line=dict(color=line_color, width=2.8),
            marker=dict(size=6, color=line_color),
        )

    fig.update_layout(
        height=255,
        margin=dict(l=14, r=14, t=14, b=14),
        paper_bgcolor="rgba(11, 18, 34, 0.92)",
        plot_bgcolor="rgba(7, 12, 24, 0.65)",
        font=dict(color="#cbd5e1", size=12),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.12)",
            zeroline=False,
            tickfont=dict(color="#94a3b8"),
        ),
        yaxis=dict(
            title=y_label,
            gridcolor="rgba(148, 163, 184, 0.12)",
            zeroline=False,
            tickfont=dict(color="#94a3b8"),
        ),
    )
    return fig


def render_sensor_panel(
    column,
    df_chart: pd.DataFrame,
    title: str,
    y_col: str,
    unit: str,
    accent_color: str,
    multi_machine: bool,
) -> None:
    """Render a dedicated sensor card header + Plotly trend chart."""
    with column:
        if df_chart.empty:
            latest_str = "—"
            stats_str = "Waiting for live sensor telemetry..."
        else:
            series = pd.to_numeric(df_chart[y_col], errors="coerce").dropna()
            latest_val = series.iloc[-1] if not series.empty else None
            latest_str = f"{latest_val:.2f} {unit}" if latest_val is not None else "—"
            stats_str = (
                f"Min: {series.min():.2f} {unit}  |  "
                f"Avg: {series.mean():.2f} {unit}  |  "
                f"Max: {series.max():.2f} {unit}"
                if not series.empty
                else "No numeric readings"
            )

        st.markdown(
            f'<div class="mg-sensor-card" style="border-top: 2px solid {accent_color};">'
            f'  <div class="mg-sensor-row">'
            f'    <span class="mg-sensor-name">{html.escape(title)}</span>'
            f'    <span class="mg-sensor-val" style="color: {accent_color};">{html.escape(latest_str)}</span>'
            f'  </div>'
            f'  <div class="mg-sensor-stats">{html.escape(stats_str)}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if not df_chart.empty:
            fig = build_sensor_chart(
                df_chart=df_chart,
                y_col=y_col,
                y_label=f"{title} ({unit})",
                line_color=accent_color,
                multi_machine=multi_machine,
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.info(f"No {title} history available yet.")


# ---------------------------------------------------------------------------
# Sidebar Controls (All original controls preserved)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Control Center")
    st.caption("Configure backend connection and refresh cadence.")
    api_url = st.text_input("FastAPI Base URL", value="http://127.0.0.1:8000").rstrip("/")
    auto_refresh = st.checkbox("Auto-refresh every 3s", value=False)
    history_limit = st.slider(
        "History rows to fetch", min_value=10, max_value=200, value=50, step=10
    )
    if st.button("Refresh Now", width="stretch"):
        st.rerun()

    st.divider()
    st.caption("College Prototype • ESP32 → MQTT/HTTP → FastAPI → XGBoost")


# ---------------------------------------------------------------------------
# Fetch Backend Health, Latest Machines, and History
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

try:
    latest_resp = requests.get(f"{api_url}/latest", timeout=3)
    latest_resp.raise_for_status()
    machines = latest_resp.json().get("machines", {})

    hist_resp = requests.get(f"{api_url}/history", params={"limit": history_limit}, timeout=3)
    hist_resp.raise_for_status()
    items = hist_resp.json().get("items", [])
except requests.RequestException as err:
    st.error(f"Error fetching telemetry from `{api_url}`: {err}")
    st.stop()

last_updated_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
mqtt_info = health_data.get("mqtt") or {}
mqtt_connected = bool(mqtt_info.get("connected"))
active_model_name = health_data.get("model_name") or "N/A"
backend_status = str(health_data.get("status", "unknown")).upper()

# ---------------------------------------------------------------------------
# 2. Dashboard Header
# ---------------------------------------------------------------------------
logo_svg = (
    '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<path d="M12 2L4 5.5V11.5C4 16.5 7.4 21 12 22.5C16.6 21 20 16.5 20 11.5V5.5L12 2Z" '
    'stroke="#22d3ee" stroke-width="1.8" stroke-linejoin="round"/>'
    '<circle cx="12" cy="11.5" r="3" stroke="#38bdf8" stroke-width="1.8"/>'
    '<path d="M12 6.8V8.2M12 14.8V16.2M7.3 11.5H8.7M15.3 11.5H16.7" '
    'stroke="#22d3ee" stroke-width="1.6" stroke-linecap="round"/>'
    '</svg>'
)
mqtt_pill_class = "mg-pill-online" if mqtt_connected else "mg-pill-warn"
mqtt_pill_text = "MQTT: Connected" if mqtt_connected else "MQTT: Disconnected (HTTP Ready)"

st.markdown(
    f'<div class="mg-header">'
    f'  <div class="mg-brand">'
    f'    <div class="mg-logo-box">{logo_svg}</div>'
    f'    <div>'
    f'      <div class="mg-title">MACHINEGUARD</div>'
    f'      <div class="mg-subtitle">AI-Powered Predictive Maintenance System</div>'
    f'    </div>'
    f'  </div>'
    f'  <div class="mg-status-stack">'
    f'    <span class="mg-pill mg-pill-online">● FastAPI: {html.escape(backend_status)}</span>'
    f'    <span class="mg-pill mg-pill-cyan">🧠 Model: {html.escape(str(active_model_name))}</span>'
    f'    <span class="mg-pill {mqtt_pill_class}">📡 {html.escape(mqtt_pill_text)}</span>'
    f'    <span class="mg-pill">🕒 Updated: {html.escape(last_updated_str)}</span>'
    f'  </div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 3. Overview Cards (Strictly calculated from real /latest machine records)
# ---------------------------------------------------------------------------
total_machines = len(machines)
healthy_count = 0
warning_count = 0
critical_count = 0

for rec in machines.values():
    bucket, _, _ = classify_machine_status(rec)
    if bucket == "Healthy":
        healthy_count += 1
    elif bucket == "Warning":
        warning_count += 1
    else:
        critical_count += 1

overall_health = (
    f"{(healthy_count / total_machines) * 100:.1f}%"
    if total_machines > 0
    else "N/A"
)

st.markdown('<div class="mg-section-title">Fleet Health Overview</div>', unsafe_allow_html=True)
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(
        render_kpi_card(
            "Total Machines",
            str(total_machines),
            "Active telemetry nodes",
            "🏭",
            "#38bdf8",
        ),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        render_kpi_card(
            "Healthy Machines",
            str(healthy_count),
            "Normal operating state",
            "✅",
            "#10b981",
        ),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        render_kpi_card(
            "Warning Machines",
            str(warning_count),
            "Elevated failure prob (25–49%)",
            "⚠️",
            "#f59e0b",
        ),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        render_kpi_card(
            "Critical Machines",
            str(critical_count),
            "Predicted Failure / >=50% prob",
            "🚨",
            "#ef4444",
        ),
        unsafe_allow_html=True,
    )
with k5:
    st.markdown(
        render_kpi_card(
            "Overall Machine Health",
            overall_health,
            "Share of healthy fleet" if total_machines > 0 else "Awaiting telemetry",
            "💠",
            "#22d3ee",
        ),
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# 5. AI Prediction Section + Preserved Manual Sensor Test
# ---------------------------------------------------------------------------
st.markdown('<div class="mg-section-title">AI Failure Prediction & Diagnostics</div>', unsafe_allow_html=True)

ai_col, test_col = st.columns([1.35, 1.0], gap="large")

with ai_col:
    if not machines:
        st.info(
            "No machine telemetry received yet. Send data via MQTT, run "
            "`python simulate_esp32.py --mode http`, or use the Manual Sensor Test panel."
        )
    else:
        machine_ids = sorted(machines.keys())
        focus_machine = st.selectbox(
            "Inspect Machine Prediction",
            options=machine_ids,
            key="ai_focus_machine",
        )
        rec = machines[focus_machine]
        sensors = rec["sensors"]
        probs = rec.get("probabilities") or {}
        fail_prob = probs.get("Failure")
        pred_label = rec.get("prediction", "Unknown")
        _, risk_label, risk_color = classify_machine_status(rec)

        fail_prob_str = f"{fail_prob:.2%}" if fail_prob is not None else "Unavailable"
        pred_color = "#ef4444" if pred_label == "Failure" else "#10b981"

        st.markdown(
            f'<div class="mg-ai-panel">'
            f'  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">'
            f'    <div>'
            f'      <span style="color:#94a3b8; font-size:0.8rem; text-transform:uppercase; letter-spacing:0.06em;">Target Asset</span><br/>'
            f'      <span style="font-size:1.35rem; font-weight:800; color:#f8fafc;">{html.escape(focus_machine)}</span>'
            f'      <span style="color:#64748b; font-size:0.82rem; margin-left:0.5rem;">Source: {html.escape(str(rec.get("source", "http")).upper())}</span>'
            f'    </div>'
            f'    <div style="display:flex; gap:0.5rem; align-items:center;">'
            f'      <span style="padding:0.35rem 0.85rem; border-radius:999px; font-weight:700; font-size:0.86rem; '
            f'        background:rgba(15,23,42,0.9); border:1px solid {pred_color}; color:{pred_color};">'
            f'        Prediction: {html.escape(str(pred_label))}'
            f'      </span>'
            f'      <span style="padding:0.35rem 0.85rem; border-radius:999px; font-weight:700; font-size:0.82rem; '
            f'        background:rgba(15,23,42,0.9); border:1px solid {risk_color}; color:{risk_color};">'
            f'        {html.escape(risk_label)}'
            f'      </span>'
            f'    </div>'
            f'  </div>'
            f'  <div class="mg-ai-grid">'
            f'    <div class="mg-ai-cell">'
            f'      <div class="mg-ai-cell-label">Failure Probability</div>'
            f'      <div class="mg-ai-cell-value" style="color:{risk_color};">{html.escape(fail_prob_str)}</div>'
            f'    </div>'
            f'    <div class="mg-ai-cell">'
            f'      <div class="mg-ai-cell-label">Active ML Model</div>'
            f'      <div class="mg-ai-cell-value" style="color:#38bdf8;">{html.escape(str(rec.get("model_name", active_model_name)))}</div>'
            f'    </div>'
            f'    <div class="mg-ai-cell">'
            f'      <div class="mg-ai-cell-label">Vibration RMS</div>'
            f'      <div class="mg-ai-cell-value">{sensors["vibration_rms"]} mm/s</div>'
            f'    </div>'
            f'    <div class="mg-ai-cell">'
            f'      <div class="mg-ai-cell-label">Motor Temp</div>'
            f'      <div class="mg-ai-cell-value">{sensors["temperature_motor"]} °C</div>'
            f'    </div>'
            f'    <div class="mg-ai-cell">'
            f'      <div class="mg-ai-cell-label">Current</div>'
            f'      <div class="mg-ai-cell-value">{sensors["current"]} A</div>'
            f'    </div>'
            f'    <div class="mg-ai-cell">'
            f'      <div class="mg-ai-cell-label">RPM</div>'
            f'      <div class="mg-ai-cell-value">{sensors["rpm"]}</div>'
            f'    </div>'
            f'  </div>'
            f'  <div style="margin-top:0.75rem; font-size:0.78rem; color:#64748b;">'
            f'    Telemetry Timestamp: {html.escape(str(rec.get("timestamp", "")))}'
            f'  </div>'
            f'</div>',
            unsafe_allow_html=True,
        )

with test_col:
    with st.expander("🧪 Manual Sensor Test (Send Payload to POST /predict)", expanded=True):
        with st.form("manual_predict_form"):
            c1, c2 = st.columns(2)
            test_machine_id = c1.text_input("Machine ID", value="M001")
            test_vibration = c2.number_input(
                "Vibration RMS", min_value=0.0, max_value=20.0, value=1.82, step=0.05
            )
            c3, c4, c5 = st.columns(3)
            test_temp = c3.number_input(
                "Motor Temp (°C)", min_value=-20.0, max_value=150.0, value=42.5, step=0.5
            )
            test_current = c4.number_input(
                "Current (A)", min_value=0.0, max_value=100.0, value=1.35, step=0.1
            )
            test_rpm = c5.number_input(
                "RPM", min_value=0.0, max_value=10000.0, value=1450.0, step=10.0
            )
            submitted = st.form_submit_button("Run Prediction", width="stretch")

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
# Prepare History DataFrame (Real records from GET /history)
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# 4. Live Sensor Monitoring (4 Separate Cards & Charts)
# ---------------------------------------------------------------------------
st.markdown('<div class="mg-section-title">Live Sensor Monitoring</div>', unsafe_allow_html=True)

if not df_hist.empty:
    selected_machine = st.selectbox(
        "Filter by Machine ID",
        options=["All"] + sorted(df_hist["machine_id"].unique().tolist()),
        key="history_machine_filter",
    )
    if selected_machine != "All":
        df_view = df_hist[df_hist["machine_id"] == selected_machine].copy()
    else:
        df_view = df_hist.copy()

    df_chart = df_view.iloc[::-1].reset_index(drop=True)
    df_chart["sample_index"] = df_chart.index + 1
    multi_machine = selected_machine == "All" and df_chart["machine_id"].nunique() > 1
else:
    df_view = pd.DataFrame()
    df_chart = pd.DataFrame()
    multi_machine = False

row1_col1, row1_col2 = st.columns(2, gap="medium")
render_sensor_panel(
    row1_col1, df_chart, "Vibration RMS", "vibration_rms", "mm/s", "#22d3ee", multi_machine
)
render_sensor_panel(
    row1_col2, df_chart, "Motor Temperature", "temperature_motor", "°C", "#38bdf8", multi_machine
)

row2_col1, row2_col2 = st.columns(2, gap="medium")
render_sensor_panel(
    row2_col1, df_chart, "Current", "current", "A", "#3b82f6", multi_machine
)
render_sensor_panel(
    row2_col2, df_chart, "RPM", "rpm", "RPM", "#818cf8", multi_machine
)

# ---------------------------------------------------------------------------
# 6. Machine Monitoring Table (Derived from GET /latest)
# ---------------------------------------------------------------------------
st.markdown('<div class="mg-section-title">Machine Monitoring Table</div>', unsafe_allow_html=True)

if not machines:
    st.info("No machines currently registered in `/latest`.")
else:
    monitoring_rows = []
    for mid in sorted(machines.keys()):
        rec = machines[mid]
        s = rec["sensors"]
        probs = rec.get("probabilities") or {}
        fail_prob = probs.get("Failure")
        monitoring_rows.append(
            {
                "Machine ID": mid,
                "Temperature": s["temperature_motor"],
                "Vibration": s["vibration_rms"],
                "Current": s["current"],
                "RPM": s["rpm"],
                "Prediction": rec["prediction"],
                "Failure Probability": round(fail_prob * 100, 2) if fail_prob is not None else None,
                "Timestamp": rec.get("timestamp", ""),
            }
        )
    df_monitor = pd.DataFrame(monitoring_rows)
    st.dataframe(
        df_monitor,
        width="stretch",
        hide_index=True,
        column_config={
            "Temperature": st.column_config.NumberColumn("Temperature (°C)", format="%.2f"),
            "Vibration": st.column_config.NumberColumn("Vibration (mm/s)", format="%.2f"),
            "Current": st.column_config.NumberColumn("Current (A)", format="%.2f"),
            "RPM": st.column_config.NumberColumn("RPM", format="%.1f"),
            "Failure Probability": st.column_config.ProgressColumn(
                "Failure Probability (%)",
                min_value=0,
                max_value=100,
                format="%.2f%%",
            ),
        },
    )

# ---------------------------------------------------------------------------
# 7. Alerts and Historical Records
# ---------------------------------------------------------------------------
st.markdown('<div class="mg-section-title">Alerts & Historical Prediction Records</div>', unsafe_allow_html=True)

tab_alerts, tab_history = st.tabs(["🚨 Recent Alerts", "📜 Historical Readings & Predictions"])

with tab_alerts:
    if df_view.empty:
        st.info("No alert history available yet.")
    else:
        alert_mask = (df_view["prediction"] == "Failure") | (
            df_view["failure_prob"].fillna(0.0) >= 0.25
        )
        df_alerts = df_view[alert_mask]
        if df_alerts.empty:
            st.success("No warnings or failure alerts detected in the current history window.")
        else:
            for _, alert_row in df_alerts.head(15).iterrows():
                is_crit = alert_row["prediction"] == "Failure" or (
                    pd.notna(alert_row["failure_prob"]) and alert_row["failure_prob"] >= 0.50
                )
                css_cls = "mg-alert-critical" if is_crit else "mg-alert-warning"
                sev_text = "CRITICAL FAILURE" if is_crit else "WARNING"
                sev_color = "#f87171" if is_crit else "#fbbf24"
                fp = (
                    f"{alert_row['failure_prob']:.2%}"
                    if pd.notna(alert_row["failure_prob"])
                    else "N/A"
                )
                st.markdown(
                    f'<div class="mg-alert-card {css_cls}">'
                    f'  <div>'
                    f'    <strong style="color:{sev_color};">[{sev_text}]</strong> '
                    f'    <strong style="color:#f8fafc;">{html.escape(str(alert_row["machine_id"]))}</strong> — '
                    f'    Prediction: <strong>{html.escape(str(alert_row["prediction"]))}</strong> '
                    f'    (Failure Prob: {html.escape(fp)})<br/>'
                    f'    <span style="font-size:0.8rem; color:#cbd5e1;">'
                    f'      Vib: {alert_row["vibration_rms"]} mm/s | '
                    f'      Temp: {alert_row["temperature_motor"]} °C | '
                    f'      Current: {alert_row["current"]} A | '
                    f'      RPM: {alert_row["rpm"]}'
                    f'    </span>'
                    f'  </div>'
                    f'  <span style="font-size:0.78rem; color:#94a3b8;">{html.escape(str(alert_row["timestamp"]))}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

with tab_history:
    if df_view.empty:
        st.info("No historical records received yet.")
    else:
        st.dataframe(df_view, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Preserved 3-second Auto-Refresh
# ---------------------------------------------------------------------------
if auto_refresh:
    time.sleep(3)
    st.rerun()
