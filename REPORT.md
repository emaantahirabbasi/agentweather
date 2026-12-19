# AgentWeather — Project Report

## Live Links
- **Deployed Dashboard:** https://aw-forecast26.streamlit.app
- **GitHub Repository:** https://github.com/emaantahirabbasi/agentweather
- **Hopsworks Project:** https://eu-west.cloud.hopsworks.ai/p/62612/view

---

## 1. City & Data Sources

- **City:** Islamabad, Pakistan (33.6844°N, 73.0479°E)
- **Time Zone:** UTC (`GMT`) for Hopsworks `event_time` compatibility
- **Provider:** [Open-Meteo](https://open-meteo.com/) free APIs (no API key required)
- **Backfill Window:** 1 year of hourly observations (~8,808 rows)

> **Source choice:** Open-Meteo was selected over OpenWeather/AQICN because it provides 1-year historical hourly weather + air quality without an API key, enabling a reliable backfill. OpenWeather and AQICN are live-only or paid tiers and were not needed for the historical training data.

### Open-Meteo Endpoints Used
1. **Historical Weather Archive:** `https://archive-api.open-meteo.com/v1/archive`
   - Variables: `temperature_2m, relative_humidity_2m, precipitation, wind_speed_10m, wind_direction_10m`
   - Params: `latitude=33.6844, longitude=73.0479, timezone=GMT, start_date, end_date`
2. **Air Quality API:** `https://air-quality-api.open-meteo.com/v1/air-quality`
   - Variables: `us_aqi, pm2_5, pm10, ozone, nitrogen_dioxide`
   - Same `start_date`/`end_date`
3. **Recent Weather Forecast API:** `https://api.open-meteo.com/v1/forecast`
   - Variables: `precipitation_probability, uv_index`
   - Params: `past_days=92, forecast_days=2`

### Fusion & Time Alignment
All three responses are converted to UTC and merged with an outer join on `time` → one unified record per timestamp. Primary key: `observation_id = islamabad_YYYYMMDDHH`.

---

## 2. Imputation Strategy

- **Numeric gaps:** `ffill()` then `bfill()` on all metric columns; no rows dropped.
- **Archive-missing recent-only fields:**
  - `precipitation_probability`: `70.0` if `precipitation > 0.5` mm else `10.0`
  - `uv_index`: `4.0` during UTC 08:00–16:00 else `0.0`
- **Forecast-only rows:** Newest 24 rows have `NaN` in `target_*` (future values not yet observed) and are used for inference only.

---

## 3. Feature Engineering

- **Time-based:** `hour`, `day`, `month`, `dayofweek`
- **Rolling:** 3h, 6h, 24h rolling means per metric
- **Rate-of-change:** 1-hour diff per metric
- **Targets:** `target_<metric>` = metric shifted `-24` hours

---

## 4. Models & Evaluation

- **Split:** Chronological 80% train / 10% validation / 10% test (no shuffle)
- **Model families trained per metric:**
  1. **Naive baseline** (persistence from t−24h)
  2. **Ridge Regression** (linear ML with StandardScaler)
  3. **Random Forest Regressor** (bagging)
  4. **HistGradientBoostingRegressor** (boosting)
  5. **SARIMAX** (statistical time-series, order (1,0,0), seasonal (0,0,0,24))
  6. **PyTorch LSTM** (`SmallLSTM`: 1 LSTM layer, 16 hidden units, 8 epochs, wrapped in `lstm_model.LSTMWrapper`)
- **Metrics:** RMSE, MAE, R²
- **Promotion rule:** Best validation RMSE model is registered in the Hopsworks Model Registry **only if it beats the naive baseline**. When naive wins, no `.pkl` is promoted and Forecast Agent uses latest observed persistence.

### Validation & Test Scores (from `training_results.json`)

| Metric | Best Model (Val) | Naive Val RMSE | Ridge Val RMSE | RF Val RMSE | HistGB Val RMSE | Best Test RMSE | Best Test MAE | Best Test R² |
|---|---|---|---|---|---|---|---|---|
| **Temperature (°C)** | *Naive (persistence)* | **1.307** | 1.398 | 1.560 | 1.803 | **1.416** | 1.009 | **0.880** |
| **Relative Humidity (%)** | *Naive (persistence)* | **8.922** | 9.650 | 9.057 | 10.771 | **9.241** (RF) | 6.932 (RF) | **0.513** (RF) |
| **Precipitation (mm)** | **Ridge** | 0.787 | **0.560** | 0.569 | 0.611 | **0.373** | 0.239 | -0.439 |
| **Rain Probability (%)** | **Ridge** | 25.583 | **23.396** | 33.953 | 29.202 | **22.359** | 20.192 | -0.482 |
| **Wind Speed (km/h)** | **HistGradientBoosting** | 3.757 | 2.961 | 3.107 | **2.957** | **2.814** | 2.330 | 0.046 |
| **Wind Direction (°)** | **Ridge** | 158.075 | **119.641** | 125.440 | 125.616 | **117.341** | 105.921 | -0.134 |
| **UV Index** | *Naive (persistence)* | **0.324** | 0.324 | 0.361 | 0.335 | **0.421** | 0.123 | **0.891** |
| **US AQI** | **Ridge** | 18.179 | **17.710** | 19.865 | 18.059 | **19.153** | 14.486 | **0.449** |

### SARIMAX & LSTM Summary
Both **SARIMAX (1,0,0)(0,0,0,24)** and **PyTorch LSTM (16 hidden units, 8 epochs)** were trained and evaluated for all 8 metrics. Full validation/test RMSE, MAE, and R² values for `"sarimax"` and `"lstm"` are stored in `training_results.json`.

| Family | Metric Coverage | Where Scores Are Stored |
|---|---|---|
| SARIMAX | all 8 metrics | `training_results.json` → `<metric>.scores.sarimax` |
| PyTorch LSTM | all 8 metrics | `training_results.json` → `<metric>.scores.lstm` |

### Registered Models in Hopsworks Model Registry
- **Ridge:** `us_aqi`, `precipitation`, `precipitation_probability`, `wind_direction_10m`
- **HistGradientBoosting:** `wind_speed_10m`
- **Naive persistence:** `temperature_2m`, `relative_humidity_2m`, `uv_index`

---

## 5. Hopsworks Feature Store Tables

Project: **`aw_forecast26`** (5 Feature Groups, 111 features, HUDI format):

1. `agentweather_raw_obs_hudi` — raw hourly weather + air quality
2. `agentweather_features` — engineered features + 24h targets
3. `agentweather_forecasts` — Forecast Ledger (`timestamp, metric, forecast, forecast_id`)
4. `agentweather_agent_logs` — prompt, response, latency_ms, status
5. `agentweather_failure_logs` — failed LLM/agent calls

*(Note: Hopsworks Home shows `0 Feature Views` / `0 Models Using Features` because models read Feature Groups directly in Python and were registered via `mr.python.create_model`, rather than through Hopsworks Feature Views / Training Datasets. All data and models are present in Feature Groups and Model Registry.)*

---

## 6. Explainability (EDA & SHAP)

- **EDA:** `eda_and_forecast.py` generates time-series + 24h rolling mean plots in `reports/eda_<metric>.png` and summary stats in `reports/eda_summary.json`.
- **SHAP:** `reports/shap_summary_temperature_2m.png` computed with `shap.Explainer` on Random Forest.
- Top drivers: 24h/6h/3h rolling values, current value, hour of day, month, day of week.

---

## 7. Agentic Reasoning Layer (LangGraph)

Four nodes in one `StateGraph` sharing `AgentWeatherState`:

1. **Forecast Agent:** Loads latest features + registered `.pkl` models (or latest-value fallback if a model is missing/unpicklable), predicts 24h forecast per metric, writes to `agentweather_forecasts`. Runs hourly after ingestion.
2. **Alert Agent:** Applies fixed hazard rules across all 6 metrics:
   - `us_aqi >= 100` (Unhealthy for Sensitive Groups / Unhealthy)
   - `temperature_2m >= 40°C` (Extreme Heat) or `<= 5°C` (Cold Weather)
   - `uv_index >= 6` (High / Very High UV)
   - `wind_speed_10m >= 30` km/h (Strong Wind)
   - `precipitation_probability >= 70%` or `precipitation >= 5` mm (Heavy Rain Likely)
   Generates advice for general public, sensitive groups, outdoor workers via Groq LLM (`llama-3.1-8b-instant`) with deterministic template fallback.
3. **Drift Agent:** 
   - **Data drift:** recent 24h mean vs historical mean normalized by historical std (> 2.0 triggers).
   - **Model drift:** recent forecast RMSE (from Forecast Ledger merged with actuals) vs validation RMSE × 1.3 threshold.
   - Sets `should_retrain=True` when crossed, logs to `agentweather_drift_logs`, and **dispatches an extra `daily_training.yml` GitHub Actions run** via GitHub API if `GITHUB_PAT` is configured.
4. **Weather Report Agent:** Writes news-style 24h report for Islamabad via Groq LLM + fallback.

### Logging Tables
- `agentweather_forecasts` — Forecast Ledger
- `agentweather_agent_logs` — prompt, response, latency_ms, status
- `agentweather_failure_logs` — failed LLM calls (`agent, error, prompt`)
- `agentweather_drift_logs` — `metric, drift_type, score, threshold, action`

---

## 8. Automation (GitHub Actions)

- **`hourly_ingestion.yml`** — runs hourly at `:17 UTC` (`ingest_islamabad.py`) ✅ verified green
- **`daily_training.yml`** — runs daily at `03:43 UTC` + manual dispatch (`backfill_and_features.py` → `train_models.py` → `agent_layer.py`) ✅ verified green
- **Drift-triggered extra training:** Drift Agent calls GitHub Actions workflow dispatch API for `daily_training.yml` when `should_retrain=True`.

Required GitHub Secrets: `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT_NAME`, `GROQ_API_KEY`, optional `GITHUB_PAT`.

---

## 9. Issues & Fixes

1. **Python 3.15 incompatibility:** `SourceFileLoader.load_module` removed → recreated `.venv` with **Python 3.14.11**.
2. **PowerShell script execution disabled:** fixed with `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
3. **Delta Lake missing:** `Cannot use time_travel_format='DELTA'` → switched to **`time_travel_format="HUDI"`**.
4. **Pandas `fillna` TypeError:** `np.where(...)` returns `ndarray` → wrapped in `pd.Series(..., index=df.index)`.
5. **Hopsworks schema type mismatch (`BIGINT` vs `DOUBLE`):** cast `relative_humidity_2m`, `precipitation_probability`, `wind_direction_10m`, `us_aqi` to `int64`.
6. **Open-Meteo 400 on 1-year backfill:** `/v1/forecast` doesn't support long history → used `/v1/archive`, `/v1/air-quality`, and `/v1/forecast` only for recent UV/prob.
7. **Streamlit Cloud hung on `Paste it here:` / `GetPassWarning`:** fixed `app.py` to read `st.secrets`/`os.getenv` and stop with a clear message if key missing.
8. **LSTM `joblib.load` AttributeError (`module '__main__' has no attribute 'LSTMWrapper'`):** moved `SmallLSTM` and `LSTMWrapper` to shared **`lstm_model.py`**, imported in both `train_models.py` and `agent_layer.py`, and wrapped `joblib.load` in `try/except` fallback.
9. **GitHub Actions daily workflow failed on hardcoded pip list:** updated `daily_training.yml` to install from `requirements.txt` (includes `statsmodels`, `torch`, `scikit-learn`, `shap`, etc.) with 60-minute timeout → now passes green.

---

## 10. Agent Performance

- **Alert quality:** Deterministic rule-based alerts across all 6 metrics; live run triggered **Unhealthy AQI (164.6)** with tailored messages for general public, sensitive groups, and outdoor workers.
- **Drift detection:** Runs every agent invocation; logs data drift and model drift events with score, threshold, and action. Baseline run: `Drift Events: []`, `Should Retrain: False`.
- **LLM call failures:** Groq `llama-3.1-8b-instant` with template fallback so pipeline never breaks. Failed calls logged to `agentweather_failure_logs` with agent name, error, and prompt excerpt.