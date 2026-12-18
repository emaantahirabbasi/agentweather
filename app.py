import os
import json
from datetime import datetime, timezone

import hopsworks
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# Debug: see if secrets loaded
try:
    HOPSWORKS_API_KEY = st.secrets["HOPSWORKS_API_KEY"]
    HOPSWORKS_PROJECT_NAME = st.secrets["HOPSWORKS_PROJECT_NAME"]
except Exception:
    HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
    HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME", "aw_forecast26")

if not HOPSWORKS_API_KEY:
    st.error("⚠️ HOPSWORKS_API_KEY not found. Go to Streamlit Cloud → Manage app → Settings → Secrets and add it.")
    st.stop()

st.set_page_config(page_title="AgentWeather — Islamabad", page_icon="🌤️", layout="wide")
st.title("🌤️ AgentWeather — Islamabad 24h Forecast")
st.caption("Serverless MLOps + LangGraph Agents + Hopsworks Feature Store")

@st.cache_data(ttl=300)
def load_feature_store_data():
    try:
        project = hopsworks.login(
            api_key_value=HOPSWORKS_API_KEY,
            project=HOPSWORKS_PROJECT_NAME,
            host="eu-west.cloud.hopsworks.ai",
            port=443,
        )
    except Exception as e:
        st.error(f"Hopsworks login failed: {e}")
        st.stop()

    fs = project.get_feature_store()
    ...