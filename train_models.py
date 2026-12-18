import os
import json
from datetime import datetime, timezone

import hopsworks
import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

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

# Features we will use to predict (exclude targets, ids, timestamps)
EXCLUDE_COLS = {
    "timestamp", "city", "observation_id", "feature_id",
    "target_temperature_2m", "target_relative_humidity_2m",
    "target_precipitation", "target_precipitation_probability",
    "target_wind_speed_10m", "target_wind_direction_10m",
    "target_uv_index", "target_us_aqi", "target_pm2_5",
    "target_pm10", "target_ozone", "target_nitrogen_dioxide",
}


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate(y_true, y_pred):
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def get_feature_columns(df):
    cols = []
    for c in df.columns:
        if c in EXCLUDE_COLS:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def main():
    project = hopsworks.login(
        api_key_value=HOPSWORKS_API_KEY,
        project=HOPSWORKS_PROJECT_NAME,
        host="eu-west.cloud.hopsworks.ai",
        port=443,
    )
    fs = project.get_feature_store()
    mr = project.get_model_registry()

    feat_fg = fs.get_feature_group(name="agentweather_features", version=1)
    df = feat_fg.read()
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"Loaded {len(df)} rows from Feature Store.")

    # Drop rows where target of the metric being trained is NaN; do per-metric time-based split
    # Time-based split: 80% train, 10% val, 10% test (no shuffle)
    n = len(df)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    feature_cols = get_feature_columns(df)
    print(f"Using {len(feature_cols)} feature columns.")

    results = {}

    for metric in METRICS:
        target_col = f"target_{metric}"
        if target_col not in df.columns:
            print(f"Skipping {metric}: no target column")
            continue

        # Clean subsets for this metric
        tr = train_df.dropna(subset=[target_col] + feature_cols).copy()
        va = val_df.dropna(subset=[target_col] + feature_cols).copy()
        te = test_df.dropna(subset=[target_col] + feature_cols).copy()

        if len(tr) < 100 or len(va) < 10 or len(te) < 10:
            print(f"Skipping {metric}: not enough data ({len(tr)}/{len(va)}/{len(te)})")
            continue

        X_tr, y_tr = tr[feature_cols].values, tr[target_col].values
        X_va, y_va = va[feature_cols].values, va[target_col].values
        X_te, y_te = te[feature_cols].values, te[target_col].values

        # 1. Naive baseline: value from 24h ago (current value of metric at timestamp)
        naive_va = va[metric].values
        naive_te = te[metric].values
        naive_scores = {
            "val": evaluate(y_va, naive_va),
            "test": evaluate(y_te, naive_te),
        }

        # 2. Ridge
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        ridge.fit(X_tr, y_tr)
        ridge_va_pred = ridge.predict(X_va)
        ridge_te_pred = ridge.predict(X_te)
        ridge_scores = {
            "val": evaluate(y_va, ridge_va_pred),
            "test": evaluate(y_te, ridge_te_pred),
        }

        # 3. Random Forest
        rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        rf_va_pred = rf.predict(X_va)
        rf_te_pred = rf.predict(X_te)
        rf_scores = {
            "val": evaluate(y_va, rf_va_pred),
            "test": evaluate(y_te, rf_te_pred),
        }

        # 4. HistGradientBoosting (boosting family)
        hgb = HistGradientBoostingRegressor(max_iter=150, random_state=42)
        hgb.fit(X_tr, y_tr)
        hgb_va_pred = hgb.predict(X_va)
        hgb_te_pred = hgb.predict(X_te)
        hgb_scores = {
            "val": evaluate(y_va, hgb_va_pred),
            "test": evaluate(y_te, hgb_te_pred),
        }

        models = {
            "naive": (None, naive_scores),
            "ridge": (ridge, ridge_scores),
            "random_forest": (rf, rf_scores),
            "hist_gb": (hgb, hgb_scores),
        }

        # Pick best by validation RMSE (excluding naive? or including? Let's compare against naive too)
        best_name = min(models.keys(), key=lambda k: models[k][1]["val"]["rmse"])
        best_model = models[best_name][0]
        best_scores = models[best_name][1]

        print(f"\n=== Metric: {metric} ===")
        for name, (_, sc) in models.items():
            print(f"  {name:15s} | val RMSE={sc['val']['rmse']:.4f} MAE={sc['val']['mae']:.4f} R2={sc['val']['r2']:.4f} | test RMSE={sc['test']['rmse']:.4f}")

        results[metric] = {
            "best_model": best_name,
            "scores": {k: v[1] for k, v in models.items()},
        }

        # Register best model only if it beats naive on validation
        if best_name != "naive" and best_model is not None:
            model_name = f"agentweather_{metric}_best"
            joblib.dump(best_model, f"{model_name}.pkl")

            # Save model in Hopsworks Model Registry
            model_meta = mr.python.create_model(
                name=model_name,
                metrics={
                    "val_rmse": best_scores["val"]["rmse"],
                    "val_mae": best_scores["val"]["mae"],
                    "test_rmse": best_scores["test"]["rmse"],
                    "test_mae": best_scores["test"]["mae"],
                },
                description=f"Best model ({best_name}) for {metric} in AgentWeather",
            )
            model_meta.save(f"{model_name}.pkl")
            print(f"  -> Registered {model_name} ({best_name}) in Model Registry")
        else:
            print(f"  -> Naive baseline won for {metric}; no model registered.")

    # Save local summary json for dashboard/report
    with open("training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nTraining complete. Summary saved to training_results.json")


if __name__ == "__main__":
    main()