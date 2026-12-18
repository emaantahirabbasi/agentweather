import os
import json
from datetime import datetime, timezone

import hopsworks
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY") or st.secrets.get("HOPSWORKS_API_KEY", None)
HOPSWORKS_PROJECT_NAME = (
    os.getenv("HOPSWORKS_PROJECT_NAME")
    or st.secrets.get("HOPSWORKS_PROJECT_NAME", "aw_forecast26")
)

if not HOPSWORKS_API_KEY:
    st.error("HOPSWORKS_API_KEY is missing. Add it in Streamlit Cloud → Settings → Secrets.")
    st.stop()

st.set_page_config(page_title="AgentWeather — Islamabad", page_icon="🌤️", layout="wide")