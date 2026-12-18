import os
from datetime import datetime, timezone

import hopsworks
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME")

# Islamabad coordinates
LAT = 33.6844
LON = 73.0479
CITY = "Islamabad"

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_PARAMS = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": "temperature_2m,relative_humidity_2m,precipitation,precipitation_probability,wind_speed_10m,wind_direction_10m,uv_index",
    "timezone": "GMT",  # UTC for Hopsworks event_time compatibility
    "past_days": 2,
    "forecast_days": 2,
}

AIR_PARAMS = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": "us_aqi,pm2_5,pm10,ozone,nitrogen_dioxide",
    "timezone": "GMT",  # UTC
    "past_days": 2,
    "forecast_days": 2,
}


def fetch_open_meteo(url, params):
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    return pd.DataFrame(resp.json()["hourly"])


def build_merged_df():
    weather_df = fetch_open_meteo(WEATHER_URL, WEATHER_PARAMS)
    air_df = fetch_open_meteo(AIR_URL, AIR_PARAMS)

    # Align on timestamp (UTC)
    weather_df["time"] = pd.to_datetime(weather_df["time"], utc=True)
    air_df["time"] = pd.to_datetime(air_df["time"], utc=True)

    df = pd.merge(weather_df, air_df, on="time", how="outer").sort_values("time")

    # Rename and add key fields
    df = df.rename(columns={"time": "timestamp"})
    df["city"] = CITY
    df["observation_id"] = CITY.lower() + "_" + df["timestamp"].dt.strftime("%Y%m%d%H")

    # Impute missing values: forward-fill then backward-fill
    numeric_cols = [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "precipitation_probability",
        "wind_speed_10m",
        "wind_direction_10m",
        "uv_index",
        "us_aqi",
        "pm2_5",
        "pm10",
        "ozone",
        "nitrogen_dioxide",
    ]
    df[numeric_cols] = df[numeric_cols].ffill().bfill()

    return df


def main():
    project = hopsworks.login(
        api_key_value=HOPSWORKS_API_KEY,
        project=HOPSWORKS_PROJECT_NAME,
        host="eu-west.cloud.hopsworks.ai",
        port=443,
    )
    fs = project.get_feature_store()

    df = build_merged_df()
    print(f"Fetched {len(df)} hourly rows for {CITY}")

    # Drop any old DELTA feature group reference; use HUDI format
    fg = fs.get_or_create_feature_group(
        name="agentweather_raw_obs_hudi",
        version=1,
        primary_key=["observation_id"],
        event_time="timestamp",
        online_enabled=True,
        time_travel_format="HUDI",
        description="Raw hourly weather and air quality observations for AgentWeather",
    )

    fg.insert(df)
    print("Ingestion write successful.")
    print(df[["timestamp", "temperature_2m", "relative_humidity_2m", "us_aqi"]].tail(3))


if __name__ == "__main__":
    main()