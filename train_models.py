import os
import json
import warnings

import hopsworks
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from dotenv import load_dotenv
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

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

EXCLUDE_COLS = {
    "timestamp", "city", "observation_id", "feature_id",
    "target_temperature_2m", "target_relative_humidity_2m",
    "target_precipitation", "target_precipitation_probability",
    "target_wind_speed_10m", "target_wind_direction_10m",
    "target_uv_index", "target_us_aqi", "target_pm2_5",
    "target_pm10", "target_ozone", "target_nitrogen_dioxide",
}


class SmallLSTM(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, 16, batch_first=True)
        self.fc = nn.Linear(16, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class LSTMWrapper:
    def __init__(self, model, scaler):
        self.model = model
        self.scaler = scaler

    def predict(self, X):
        Xs = self.scaler.transform(X)
        Xt = torch.tensor(Xs, dtype=torch.float32).unsqueeze(1)
        with torch.no_grad():
            return self.model(Xt).numpy()


def train_lstm(X_tr, y_tr, X_va, y_va, epochs=8):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)

    X_tr_t = torch.tensor(X_tr_s, dtype=torch.float32).unsqueeze(1)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)
    X_va_t = torch.tensor(X_va_s, dtype=torch.float32).unsqueeze(1)

    model = SmallLSTM(X_tr.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(X_tr_t)
        loss = loss_fn(pred, y_tr_t)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        va_pred = model(X_va_t).numpy()

    return LSTMWrapper(model, scaler), va_pred


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def evaluate(y_true, y_pred):
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def get_feature_columns(df):
    return [
        c for c in df.columns
        if c not in EXCLUDE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]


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
    df = feat_fg.read().sort_values("timestamp").reset_index(drop=True)
    print(f"Loaded {len(df)} rows from Feature Store.")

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
            continue

        tr = train_df.dropna(subset=[target_col] + feature_cols).copy()
        va = val_df.dropna(subset=[target_col] + feature_cols).copy()
        te = test_df.dropna(subset=[target_col] + feature_cols).copy()

        if len(tr) < 100 or len(va) < 10 or len(te) < 10:
            print(f"Skipping {metric}: not enough data")
            continue

        X_tr, y_tr = tr[feature_cols].values, tr[target_col].values
        X_va, y_va = va[feature_cols].values, va[target_col].values
        X_te, y_te = te[feature_cols].values, te[target_col].values

        # 1. Naive baseline
        naive_va = va[metric].values
        naive_te = te[metric].values
        naive_scores = {
            "val": evaluate(y_va, naive_va),
            "test": evaluate(y_te, naive_te),
        }

        # 2. Ridge
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        ridge.fit(X_tr, y_tr)
        ridge_scores = {
            "val": evaluate(y_va, ridge.predict(X_va)),
            "test": evaluate(y_te, ridge.predict(X_te)),
        }

        # 3. Random Forest
        rf = RandomForestRegressor(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        rf_scores = {
            "val": evaluate(y_va, rf.predict(X_va)),
            "test": evaluate(y_te, rf.predict(X_te)),
        }

        # 4. HistGradientBoosting
        hgb = HistGradientBoostingRegressor(max_iter=150, random_state=42)
        hgb.fit(X_tr, y_tr)
        hgb_scores = {
            "val": evaluate(y_va, hgb.predict(X_va)),
            "test": evaluate(y_te, hgb.predict(X_te)),
        }

        # 5. SARIMAX (statistical family)
        try:
            sar_series = pd.concat([tr[metric], va[metric]]).reset_index(drop=True)
            sar = SARIMAX(
                sar_series.iloc[:len(tr)],
                order=(1, 0, 0),
                seasonal_order=(0, 0, 0, 24),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            sar_fit = sar.fit(disp=False)
            n_va = len(va)
            n_te = len(te)
            forecast_all = sar_fit.forecast(steps=n_va + n_te).values
            sar_va_pred = forecast_all[:n_va]
            sar_te_pred = forecast_all[n_va:n_va + n_te]
            sar_scores = {
                "val": evaluate(y_va, sar_va_pred),
                "test": evaluate(y_te, sar_te_pred),
            }
        except Exception as e:
            print(f"SARIMAX failed for {metric}: {e}")
            sar_scores = {
                "val": {"rmse": float("inf"), "mae": float("inf"), "r2": -999},
                "test": {"rmse": float("inf"), "mae": float("inf"), "r2": -999},
            }

        # 6. LSTM (deep learning family)
        try:
            lstm_model, lstm_va_pred = train_lstm(X_tr, y_tr, X_va, y_va)
            lstm_te_pred = lstm_model.predict(X_te)
            lstm_scores = {
                "val": evaluate(y_va, lstm_va_pred),
                "test": evaluate(y_te, lstm_te_pred),
            }
        except Exception as e:
            print(f"LSTM failed for {metric}: {e}")
            lstm_model = None
            lstm_scores = {
                "val": {"rmse": float("inf"), "mae": float("inf"), "r2": -999},
                "test": {"rmse": float("inf"), "mae": float("inf"), "r2": -999},
            }

        models = {
            "naive": (None, naive_scores),
            "ridge": (ridge, ridge_scores),
            "random_forest": (rf, rf_scores),
            "hist_gb": (hgb, hgb_scores),
            "sarimax": (None, sar_scores),
            "lstm": (lstm_model, lstm_scores),
        }

        best_name = min(models.keys(), key=lambda k: models[k][1]["val"]["rmse"])
        best_model = models[best_name][0]
        best_scores = models[best_name][1]

        print(f"\n=== Metric: {metric} ===")
        for name, (_, sc) in models.items():
            print(
                f"  {name:15s} | val RMSE={sc['val']['rmse']:.4f} "
                f"| test RMSE={sc['test']['rmse']:.4f} | test R2={sc['test']['r2']:.4f}"
            )

        results[metric] = {
            "best_model": best_name,
            "scores": {k: v[1] for k, v in models.items()},
        }

        if best_name not in ("naive", "sarimax") and best_model is not None:
            model_name = f"agentweather_{metric}_best"
            joblib.dump(best_model, f"{model_name}.pkl")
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
            print(f"  -> {best_name} won for {metric}; no model registered.")

    with open("training_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nTraining complete. Summary saved to training_results.json")


if __name__ == "__main__":
    main()