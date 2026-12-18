import os
import json
from datetime import datetime

import hopsworks
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME")

st.set_page_config(page_title="AgentWeather — Islamabad", page_icon="🌤️", layout="wide")

st.title("🌤️ AgentWeather — Islamabad 24h Forecast")
st.caption("Serverless MLOps + LangGraph Agents + Hopsworks Feature Store")


@st.cache_data(ttl=300)
def load_feature_store_data():
    project = hopsworks.login(
        api_key_value=HOPSWORKS_API_KEY,
        project=HOPSWORKS_PROJECT_NAME,
        host="eu-west.cloud.hopsworks.ai",
        port=443,
    )
    fs = project.get_feature_store()

    fg_feat = fs.get_feature_group(name="agentweather_features", version=1)
    feat_df = fg_feat.read().sort_values("timestamp")

    try:
        fg_fc = fs.get_feature_group(name="agentweather_forecasts", version=1)
        fc_df = fg_fc.read()
    except Exception:
        fc_df = pd.DataFrame()

    try:
        fg_logs = fs.get_feature_group(name="agentweather_agent_logs", version=1)
        logs_df = fg_logs.read()
    except Exception:
        logs_df = pd.DataFrame()

    try:
        fg_fail = fs.get_feature_group(name="agentweather_failure_logs", version=1)
        fail_df = fg_fail.read()
    except Exception:
        fail_df = pd.DataFrame()

    try:
        fg_drift = fs.get_feature_group(name="agentweather_drift_logs", version=1)
        drift_df = fg_drift.read()
    except Exception:
        drift_df = pd.DataFrame()

    return feat_df, fc_df, logs_df, fail_df, drift_df


with st.spinner("Loading live data from Hopsworks..."):
    feat_df, fc_df, logs_df, fail_df, drift_df = load_feature_store_data()

# Load latest agent run json (if running locally)
latest_run = {}
if os.path.exists("latest_agent_run.json"):
    with open("latest_agent_run.json") as f:
        latest_run = json.load(f)

if feat_df.empty:
    st.error("No feature data found.")
    st.stop()

latest_ts = feat_df["timestamp"].max()
st.markdown(f"**Last data timestamp:** `{latest_ts}`")

# 1. Headline 24h forecast cards
st.subheader("📊 24h Forecast Summary")
forecasts = latest_run.get("forecasts", {})

col1, col2, col3, col4, col5, col6 = st.columns(6)

with col1:
    st.metric("🌡️ Temp (°C)", f"{forecasts.get('temperature_2m', feat_df['temperature_2m'].iloc[-1]):.1f}")
with col2:
    st.metric("💧 Humidity (%)", f"{forecasts.get('relative_humidity_2m', feat_df['relative_humidity_2m'].iloc[-1]):.0f}")
with col3:
    st.metric("🌧️ Rain Prob (%)", f"{forecasts.get('precipitation_probability', feat_df['precipitation_probability'].iloc[-1]):.0f}")
with col4:
    st.metric("☀️ UV Index", f"{forecasts.get('uv_index', feat_df['uv_index'].iloc[-1]):.1f}")
with col5:
    st.metric("💨 Wind (km/h)", f"{forecasts.get('wind_speed_10m', feat_df['wind_speed_10m'].iloc[-1]):.1f}")
with col6:
    st.metric("😷 AQI", f"{forecasts.get('us_aqi', feat_df['us_aqi'].iloc[-1]):.0f}")

# 2. News-style Weather Report
st.subheader("📰 Weather Report")
report_text = latest_run.get("weather_report", "Run agent_layer.py to generate the latest report.")
st.info(report_text)

# 3. Agent Activity Panel
st.subheader("🤖 Agent Activity")

tab1, tab2, tab3, tab4 = st.tabs(["🚨 Alerts", "📈 EDA & SHAP", "🌊 Drift Events", "❌ Failed Calls"])

with tab1:
    alerts = latest_run.get("alerts", [])
    if alerts:
        for a in alerts:
            st.warning(f"**{a['level']}** — {a['metric']} = {a['value']}")
            st.write(f"- General public: {a['general_public']}")
            st.write(f"- Sensitive groups: {a['sensitive_groups']}")
            st.write(f"- Outdoor workers: {a['outdoor_workers']}")
    else:
        st.success("No active alerts.")

with tab2:
    st.write("EDA Summary Plots")
    if os.path.exists("reports"):
        for fname in sorted(os.listdir("reports")):
            if fname.endswith(".png"):
                st.image(os.path.join("reports", fname), caption=fname)

with tab3:
    if not drift_df.empty:
        st.dataframe(drift_df.sort_values("timestamp", ascending=False).head(20))
    else:
        st.info("No drift events recorded yet.")

with tab4:
    if not fail_df.empty:
        st.dataframe(fail_df.sort_values("timestamp", ascending=False).head(20))
    else:
        st.success("No failed LLM calls recorded.")

# 4. Recent Forecast Ledger
st.subheader("🗂️ Forecast Ledger (latest rows)")
if not fc_df.empty:
    st.dataframe(fc_df.sort_values("timestamp", ascending=False).head(30))
else:
    st.info("No forecast ledger data yet.")

st.markdown("---")
st.caption(f"Data from Hopsworks Feature Store · City: Islamabad · Updated: {datetime.utcnow()} UTC")