import os
from datetime import datetime, timedelta, timezone

import hopsworks
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME")

LAT = 33.6844
LON = 73.0479
CITY = "Islamabad"

# Endpoints
WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# 1 year backfill
END_DATE = datetime.now(timezone.utc).date()
START_DATE = END_DATE - timedelta(days=365)

# 1. Archive weather (no uv_index or precipitation_probability in archive)
WEATHER_ARCHIVE_PARAMS = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m",
    "timezone": "GMT",
    "start_date": str(START_DATE),
    "end_date": str(END_DATE),
}

# 2. Recent weather forecast (for precipitation_probability & uv_index, up to 92 past days)
WEATHER_RECENT_PARAMS = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": "precipitation_probability,uv_index",
    "timezone": "GMT",
    "past_days": 92,
    "forecast_days": 2,
}

# 3. Air quality (supports historical start_date/end_date)
AIR_PARAMS = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": "us_aqi,pm2_5,pm10,ozone,nitrogen_dioxide",
    "timezone": "GMT",
    "start_date": str(START_DATE),
    "end_date": str(END_DATE),
}

METRICS = [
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


def fetch_open_meteo(url, params):
    print(f"Fetching {url} ...")
    resp = requests.get(url, params=params, timeout=60)
    if resp.status_code != 200:
        print("API Error:", resp.status_code, resp.text)
    resp.raise_for_status()
    return pd.DataFrame(resp.json()["hourly"])


def build_raw_df():
    weather_archive_df = fetch_open_meteo(WEATHER_ARCHIVE_URL, WEATHER_ARCHIVE_PARAMS)
    weather_recent_df = fetch_open_meteo(WEATHER_FORECAST_URL, WEATHER_RECENT_PARAMS)
    air_df = fetch_open_meteo(AIR_URL, AIR_PARAMS)

    weather_archive_df["time"] = pd.to_datetime(weather_archive_df["time"], utc=True)
    weather_recent_df["time"] = pd.to_datetime(weather_recent_df["time"], utc=True)
    air_df["time"] = pd.to_datetime(air_df["time"], utc=True)

    # Merge archive weather + recent UV/precip_prob + air quality
    df = pd.merge(weather_archive_df, weather_recent_df, on="time", how="outer")
    df = pd.merge(df, air_df, on="time", how="outer").sort_values("time")

    df = df.rename(columns={"time": "timestamp"})
    df["city"] = CITY
    df["observation_id"] = CITY.lower() + "_" + df["timestamp"].dt.strftime("%Y%m%d%H")

    # Impute missing values for recent-only columns
    precip_fallback = pd.Series(
        np.where(df["precipitation"] > 0.5, 70.0, 10.0),
        index=df.index,
    )
    df["precipitation_probability"] = df["precipitation_probability"].fillna(precip_fallback)

    uv_fallback = pd.Series(
        np.where((df["timestamp"].dt.hour >= 8) & (df["timestamp"].dt.hour <= 16), 4.0, 0.0),
        index=df.index,
    )
    df["uv_index"] = df["uv_index"].fillna(uv_fallback)

    # Forward-fill, then backward-fill any remaining gaps
    df[METRICS] = df[METRICS].ffill().bfill()
    return df


def build_features(df):
    feat = df.copy()
    feat = feat.sort_values("timestamp").reset_index(drop=True)

    # Time-based features
    feat["hour"] = feat["timestamp"].dt.hour
    feat["day"] = feat["timestamp"].dt.day
    feat["month"] = feat["timestamp"].dt.month
    feat["dayofweek"] = feat["timestamp"].dt.dayofweek

    # Derived features: rolling averages and rate-of-change
    for m in METRICS:
        feat[f"{m}_roll_3h"] = feat[m].rolling(3, min_periods=1).mean()
        feat[f"{m}_roll_6h"] = feat[m].rolling(6, min_periods=1).mean()
        feat[f"{m}_roll_24h"] = feat[m].rolling(24, min_periods=1).mean()
        feat[f"{m}_diff_1h"] = feat[m].diff(1)

    # 24h-ahead targets (shift -24 so row at t contains value at t+24)
    for m in METRICS:
        feat[f"target_{m}"] = feat[m].shift(-24)

    # Newest 24 rows have NaN targets -> forecast-only rows
    return feat


def cast_schema_types(df):
    """
    Match existing Hopsworks Feature Group schema:
    BIGINT columns must be int64, all other numeric columns float64.
    """
    bigint_cols = [
        "relative_humidity_2m",
        "precipitation_probability",
        "wind_direction_10m",
        "us_aqi",
    ]
    for col in bigint_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0).round().astype("int64")

    # Also ensure derived rolling/target versions of those columns that might be expected as float stay float
    float_cols = [c for c in df.columns if c not in bigint_cols]
    for col in float_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("float64")

    return df


def main():
    project = hopsworks.login(
        api_key_value=HOPSWORKS_API_KEY,
        project=HOPSWORKS_PROJECT_NAME,
        host="eu-west.cloud.hopsworks.ai",
        port=443,
    )
    fs = project.get_feature_store()

    print("Backfilling 1 year of raw data ...")
    raw_df = build_raw_df()
    print(f"Raw rows: {len(raw_df)}")

    raw_df = cast_schema_types(raw_df)

    # Store raw observations
    raw_fg = fs.get_or_create_feature_group(
        name="agentweather_raw_obs_hudi",
        version=1,
        primary_key=["observation_id"],
        event_time="timestamp",
        online_enabled=True,
        time_travel_format="HUDI",
        description="Raw hourly weather and air quality observations for AgentWeather",
    )
    raw_fg.insert(raw_df)
    print("Raw backfill written.")

    print("Engineering features and 24h targets ...")
    feat_df = build_features(raw_df)
    feat_df["feature_id"] = feat_df["observation_id"]
    feat_df = cast_schema_types(feat_df)
    print(f"Feature rows: {len(feat_df)}")

    feat_fg = fs.get_or_create_feature_group(
        name="agentweather_features",
        version=1,
        primary_key=["feature_id"],
        event_time="timestamp",
        online_enabled=True,
        time_travel_format="HUDI",
        description="Engineered features and 24h-ahead targets for AgentWeather",
    )
    feat_fg.insert(feat_df)
    print("Feature store write successful.")
    print(feat_df[["timestamp", "temperature_2m", "us_aqi", "target_temperature_2m", "target_us_aqi"]].tail(5))


if __name__ == "__main__":
    main()