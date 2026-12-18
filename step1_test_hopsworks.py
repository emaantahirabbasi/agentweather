import os
from datetime import datetime

import hopsworks
import pandas as pd
from dotenv import load_dotenv

# Load API key and project name from .env
load_dotenv()

HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME")

if not HOPSWORKS_API_KEY:
    raise ValueError("HOPSWORKS_API_KEY is missing from .env")

# Login to Hopsworks (eu-west serverless cluster)
project = hopsworks.login(
    api_key_value=HOPSWORKS_API_KEY,
    project=HOPSWORKS_PROJECT_NAME,
    host="eu-west.cloud.hopsworks.ai",
    port=443,
)
fs = project.get_feature_store()
print(f"Connected to project: {project.name}")

# Build a minimal test DataFrame
test_df = pd.DataFrame({
    "observation_id": ["test_001"],
    "city": ["Karachi"],
    "timestamp": [datetime.utcnow()],
    "temperature_2m": [22.5],
    "relative_humidity_2m": [65.0],
})

# Create (or fetch) the Feature Group
fg = fs.get_or_create_feature_group(
    name="agentweather_raw_observations",
    version=1,
    primary_key=["observation_id"],
    event_time="timestamp",
    online_enabled=True,
    description="Raw hourly weather observations for AgentWeather",
)

# Write the DataFrame
fg.insert(test_df)
print("Write successful — check the Hopsworks UI to confirm the feature group exists.")