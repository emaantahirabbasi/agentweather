import os
import json
import joblib
from datetime import datetime, timezone

import hopsworks
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from dotenv import load_dotenv

load_dotenv()

HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME")

METRICS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "precipitation_probability",
    "wind_speed_10m",
    "wind_direction_10m",
    "uv_index",
    "us_aqi",
]

REPORT_DIR = "reports"
os.makedirs(REPORT_DIR, exist_ok=True)

EXCLUDE_COLS = {
    "timestamp", "city", "observation_id", "feature_id",
    "target_temperature_2m", "target_relative_humidity_2m",
    "target_precipitation", "target_precipitation_probability",
    "target_wind_speed_10m", "target_wind_direction_10m",
    "target_uv_index", "target_us_aqi", "target_pm2_5",
    "target_pm10", "target_ozone", "target_nitrogen_dioxide",
}


def get_feature_columns(df):
    return [
        c for c in df.columns
        if c not in EXCLUDE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]


def run_eda(df):
    summary = {}
    for m in METRICS:
        if m not in df.columns:
            continue
        s = df[m]
        summary[m] = {
            "mean": float(s.mean()),
            "std": float(s.std()),
            "min": float(s.min()),
            "max": float(s.max()),
            "missing": int(s.isna().sum()),
        }
        # Plot time series + rolling mean
        plt.figure(figsize=(10, 3))
        plt.plot(df["timestamp"], s, label=m, alpha=0.6)
        plt.plot(df["timestamp"], s.rolling(24).mean(), label="24h rolling mean", linewidth=2)
        plt.title(f"EDA: {m} over time (Islamabad)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{REPORT_DIR}/eda_{m}.png")
        plt.close()

    with open(f"{REPORT_DIR}/eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("EDA plots saved to reports/")
    return summary


def run_shap(df, feature_cols, metric="temperature_2m"):
    """Compute SHAP values for the Random Forest model on the latest rows."""
    target_col = f"target_{metric}"
    if target_col not in df.columns:
        return

    clean = df.dropna(subset=[target_col] + feature_cols).copy()
    if len(clean) < 50:
        return

    X = clean[feature_cols].values[-500:]  # last 500 rows
    rf = joblib.load("agentweather_temperature_2m_best.pkl") if os.path.exists("agentweather_temperature_2m_best.pkl") else None

    # If best model wasn't RF, train a quick RF just for explanation
    if rf is None or not hasattr(rf, "feature_importances_"):
        from sklearn.ensemble import RandomForestRegressor
        rf = RandomForestRegressor(n_estimators=80, max_depth=10, random_state=42)
        rf.fit(clean[feature_cols].values[:-100], clean[target_col].values[:-100])

    explainer = shap.Explainer(rf, X)
    shap_values = explainer(X)

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X, feature_names=feature_cols, show=False)
    plt.tight_layout()
    plt.savefig(f"{REPORT_DIR}/shap_summary_{metric}.png")
    plt.close()
    print(f"SHAP summary saved to {REPORT_DIR}/shap_summary_{metric}.png")


def generate_forecast(df, feature_cols):
    """Use newest 24 rows with NaN targets to forecast 24h ahead."""
    latest = df.sort_values("timestamp").tail(24).copy()
    latest["feature_id"] = latest["observation_id"]
    print(f"Generating forecasts for {len(latest)} rows (latest 24h)...")

    predictions = []
    for metric in METRICS:
        model_path = f"agentweather_{metric}_best.pkl"
        if not os.path.exists(model_path):
            print(f"  No model for {metric}, skipping.")
            continue
        model = joblib.load(model_path)
        X_pred = latest[feature_cols].values
        preds = model.predict(X_pred)
        for ts, p in zip(latest["timestamp"], preds):
            predictions.append({
                "timestamp": ts,
                "metric": metric,
                "forecast": float(p),
                "forecast_id": f"{metric}_{ts.strftime('%Y%m%d%H')}",
            })
        print(f"  Forecasted {metric}: mean={np.mean(preds):.2f}")

    return pd.DataFrame(predictions)


def main():
    project = hopsworks.login(
        api_key_value=HOPSWORKS_API_KEY,
        project=HOPSWORKS_PROJECT_NAME,
        host="eu-west.cloud.hopsworks.ai",
        port=443,
    )
    fs = project.get_feature_store()

    feat_fg = fs.get_feature_group(name="agentweather_features", version=1)
    df = feat_fg.read()
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"Loaded {len(df)} rows.")

    feature_cols = get_feature_columns(df)

    # 1. EDA
    run_eda(df)

    # 2. SHAP explainability for temperature (and you can loop for others)
    run_shap(df, feature_cols, metric="temperature_2m")

    # 3. Forecast using newest 24 rows
    forecast_df = generate_forecast(df, feature_cols)

    # 4. Save to Hopsworks Forecast Ledger Feature Group
    fg = fs.get_or_create_feature_group(
        name="agentweather_forecasts",
        version=1,
        primary_key=["forecast_id"],
        event_time="timestamp",
        online_enabled=True,
        time_travel_format="HUDI",
        description="24h-ahead forecasts (Forecast Ledger) for AgentWeather",
    )
    fg.insert(forecast_df)
    print("Forecast Ledger written to Hopsworks.")
    print(forecast_df.head(10))


if __name__ == "__main__":
    main()