import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib
import plotly.graph_objs as go
from streamlit_autorefresh import st_autorefresh
from sklearn.ensemble import IsolationForest

# -------------------------------
# Auto Refresh
# -------------------------------
st_autorefresh(interval=2000, key="refresh")

# -------------------------------
# Dark Theme
# -------------------------------
st.set_page_config(page_title="AI Predictive Maintenance", layout="wide")


st.title("🔧 AI Predictive Maintenance Dashboard (LSTM)")

# -------------------------------
# Load Model
# -------------------------------
model = load_model("lstm_rul_model.keras", compile=False)
scaler = joblib.load("scaler.pkl")

FEATURES = scaler.n_features_in_
SEQ_LEN = 30

# -------------------------------
# Session State
# -------------------------------
if "sequence" not in st.session_state:
    st.session_state.sequence = []

if "sensor_history" not in st.session_state:
    st.session_state.sensor_history = []

if "rul_history" not in st.session_state:
    st.session_state.rul_history = []

if "anomaly_model" not in st.session_state:
    st.session_state.anomaly_model = IsolationForest(contamination=0.05)

# -------------------------------
# Sensor Selector
# -------------------------------
sensor_index = st.selectbox("📌 Select Sensor", list(range(FEATURES)))

# -------------------------------
# Simulate Data
# -------------------------------
new_data = np.random.normal(50, 10, FEATURES)
scaled = scaler.transform([new_data])[0]

st.session_state.sequence.append(scaled)
st.session_state.sensor_history.append(new_data)

# Maintain size
if len(st.session_state.sequence) > SEQ_LEN:
    st.session_state.sequence.pop(0)

if len(st.session_state.sensor_history) > 100:
    st.session_state.sensor_history.pop(0)

# -------------------------------
# Prediction
# -------------------------------
prediction = None

if len(st.session_state.sequence) == SEQ_LEN:
    seq_input = np.array(st.session_state.sequence).reshape(1, SEQ_LEN, FEATURES)
    prediction = model.predict(seq_input)[0][0]
    st.session_state.rul_history.append(prediction)

    if len(st.session_state.rul_history) > 100:
        st.session_state.rul_history.pop(0)

# -------------------------------
# DataFrame
# -------------------------------
df = pd.DataFrame(st.session_state.sensor_history)

# -------------------------------
# Anomaly Detection
# -------------------------------
if len(df) > 20:
    st.session_state.anomaly_model.fit(df)
    anomalies = st.session_state.anomaly_model.predict(df)
else:
    anomalies = [1] * len(df)

# -------------------------------
# Layout
# -------------------------------
col1, col2 = st.columns(2)

# 📉 RUL Graph
with col1:
    st.subheader("📉 RUL Trend")
    if len(st.session_state.rul_history) > 0:
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=st.session_state.rul_history, mode='lines+markers'))
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

# 📊 Sensor Graph + Anomaly
with col2:
    st.subheader(f"📊 Sensor {sensor_index}")

    if len(df) > 0:
        fig2 = go.Figure()

        normal_x = [i for i in range(len(df)) if anomalies[i] == 1]
        normal_y = [df[sensor_index][i] for i in normal_x]

        anomaly_x = [i for i in range(len(df)) if anomalies[i] == -1]
        anomaly_y = [df[sensor_index][i] for i in anomaly_x]

        fig2.add_trace(go.Scatter(x=normal_x, y=normal_y, mode='lines+markers', name='Normal'))
        fig2.add_trace(go.Scatter(x=anomaly_x, y=anomaly_y, mode='markers', name='Anomaly'))

        fig2.update_layout(template="plotly_dark")
        st.plotly_chart(fig2, use_container_width=True)

# -------------------------------
# Status
# -------------------------------
st.subheader("📊 System Status")

if prediction is not None:
    st.metric("RUL", f"{prediction:.2f}")

    if prediction < 30:
        st.error("🚨 Critical Failure")
    elif prediction < 60:
        st.warning("⚠️ Maintenance Soon")
    else:
        st.success("✅ Healthy")

else:
    st.info(f"Collecting data... ({len(st.session_state.sequence)}/{SEQ_LEN})")

# -------------------------------
# Data Table
# -------------------------------
st.subheader("📋 Live Data")
st.dataframe(df.tail(10))