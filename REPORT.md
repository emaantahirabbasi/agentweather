# AgentWeather — Project Report

## Live Links
- **Deployed Dashboard:** https://aw-forecast26.streamlit.app
- **GitHub Repository:** https://github.com/emaantahirabbasi/agentweather
- **Hopsworks Project:** https://eu-west.cloud.hopsworks.ai/p/62612/view

---

## 1. City & Data Sources

- **City:** Islamabad, Pakistan (33.6844°N, 73.0479°E)
- **Time Zone:** UTC (`GMT`) to ensure compatibility with Hopsworks Feature Store `event_time`
- **Provider:** [Open-Meteo](https://open-meteo.com/) free API (no API key required)
- **Backfill Window:** 1 full year of hourly observations (~8,808 rows)

### Open-Meteo Endpoints Used
Because Open-Meteo restricts the standard forecast endpoint to ~92 `past_days` and lacks older historical `uv_index` / `precipitation_probability`, the pipeline fuses three endpoints:

1. **Historical Weather Archive:**
   `https://archive-api.open-meteo.com/v1/archive`
   - Hourly variables: `temperature_2m`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`, `wind_direction_10m`
   - Parameters: `latitude=33.6844`, `longitude=73.0479`, `timezone=GMT`, `start_date`, `end_date`

2. **Air Quality API:**
   `https://air-quality-api.open-meteo.com/v1/air-quality`
   - Hourly variables: `us_aqi`, `pm2_5`, `pm10`, `ozone`, `nitrogen_dioxide`
   - Parameters: `latitude=33.6844`, `longitude=73.0479`, `timezone=GMT`, `start_date`, `end_date`

3. **Recent Weather Forecast API:**
   `https://api.open-meteo.com/v1/forecast`
   - Hourly variables: `precipitation_probability`, `uv_index`
   - Parameters: `past_days=92`, `forecast_days=2`, `timezone=GMT`

### Fusion & Time Alignment
All three responses are converted to UTC timestamps and merged with an outer join on `time`, producing one unified hourly record per timestamp. Each row receives a deterministic primary key `observation_id = islamabad_YYYYMMDDHH`.

---

## 2. Imputation Strategy

- **Historical numeric gaps:** `ffill()` followed by `bfill()` across all metric columns. No rows are dropped.
- **Archive-missing recent-only fields:**
  - `precipitation_probability`: deterministic fallback = `70.0` if `precipitation > 0.5` mm else `10.0`.
  - `uv_index`: deterministic fallback = `4.0` during UTC hours 08:00–16:00 else `0.0`.
- **Forecast-only rows:** The newest 24 rows intentionally have `NaN` in all `target_*` columns because the 24-hour future target has not occurred yet. These rows are used for inference/forecasting only.

---

## 3. Feature Engineering

- **Time-based:** `hour`, `day`, `month`, `dayofweek`
- **Rolling averages:** 3h, 6h, and 24h rolling means per metric
- **Rate-of-change:** 1-hour difference (`diff_1h`) per metric
- **Targets:** Each metric shifted by `-24` hours (`target_<metric>`) for 24h-ahead supervised learning

---

## 4. Models & Evaluation

- **Split:** Chronological 80% train / 10% validation / 10% test (no shuffling)
- **Model families compared:**
  - **Statistical / Baseline:** Naive persistence (value from 24 hours ago, `t−24h`)
  - **Linear ML:** Ridge Regression (with `StandardScaler`)
  - **Bagging ML:** Random Forest Regressor
  - **Boosting ML:** HistGradientBoostingRegressor
- **Metrics:** RMSE, MAE, R²
- **Promotion Rule:** Best validation RMSE model per metric is registered in the Hopsworks Model Registry **only if it beats the naive baseline**. When naive wins, no `.pkl` is promoted and the Forecast Agent uses latest observed persistence.

### Validation & Test Scores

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

### Model Registry Promotions
- **Ridge:** `us_aqi`, `precipitation`, `precipitation_probability`, `wind_direction_10m`
- **HistGradientBoosting:** `wind_speed_10m`
- **Naive persistence:** `temperature_2m`, `relative_humidity_2m`, `uv_index`

### Key Takeaways
- Temperature and UV index exhibit strong 24h diurnal cycles (R² ≈ 0.88–0.89), so persistence is very strong and Ridge comes close.
- Relative humidity and US AQI are moderately predictable (R² ≈ 0.45–0.51).
- Precipitation, rain probability, wind speed, and wind direction are intermittent/noisy over 24h; Ridge and HistGB still beat the naive baseline on validation RMSE substantially (e.g., wind direction RMSE drops from 158° to 119°).

---

## 5. Explainability (EDA & SHAP)

- **EDA:** `eda_and_forecast.py` produces time-series + 24h rolling mean plots for every metric in `reports/eda_<metric>.png` and summary stats in `reports/eda_summary.json`.
- **SHAP:** `shap.summary_plot` generated for tree model explanation in `reports/shap_summary_temperature_2m.png`.
- Top drivers observed: 24h/6h/3h rolling temperature, current value, hour of day, month, and day of week.

---

## 6. Agentic Reasoning Layer (LangGraph)

Four nodes executed in one `StateGraph` sharing `AgentWeatherState`:

1. **Forecast Agent:** Loads latest features and registered `.pkl` models (or naive fallback), predicts 24h forecast for all metrics, writes to `agentweather_forecasts` (Forecast Ledger).
2. **Alert Agent:** Applies fixed hazard rules across all 6 metrics:
   - `us_aqi >= 100` (Unhealthy for Sensitive Groups / Unhealthy)
   - `temperature_2m >= 40°C` (Extreme Heat) or `<= 5°C` (Cold Weather)
   - `uv_index >= 6` (High / Very High UV)
   - `wind_speed_10m >= 30` km/h (Strong Wind)
   - `precipitation_probability >= 70%` or `precipitation >= 5` mm (Heavy Rain Likely)
   Generates advice for general public, sensitive groups, and outdoor workers via Groq LLM (`llama-3.1-8b-instant`) with deterministic template fallback.
3. **Drift Agent:** Compares recent 24h mean vs historical mean (normalized by historical std) for key metrics; flags `data_drift` if score > 2.0 and sets `should_retrain=True`.
4. **Weather Report Agent:** Writes a concise news-style 24-hour report for Islamabad using forecasts and alert counts (Groq LLM + fallback).

### Logging Tables in Hopsworks
- `agentweather_forecasts` — Forecast Ledger (`timestamp, metric, forecast, forecast_id`)
- `agentweather_agent_logs` — prompt, response, latency_ms, status
- `agentweather_failure_logs` — failed LLM calls (`agent, error, prompt`)
- `agentweather_drift_logs` — `metric, drift_type, score, threshold, action`

---

## 7. Automation (GitHub Actions)

- **`hourly_ingestion.yml`:** runs every hour at `:17 UTC` (`ingest_islamabad.py`)
- **`daily_training.yml`:** runs daily at `03:43 UTC` (`backfill_and_features.py` → `train_models.py` → `agent_layer.py`)

Secrets required: `HOPSWORKS_API_KEY`, `HOPSWORKS_PROJECT_NAME`, `GROQ_API_KEY`.

---

## 8. Issues & Fixes

1. **Python 3.15 incompatibility:** `SourceFileLoader.load_module` removed in Python 3.15 broke Hopsworks dependencies. **Fix:** Recreated `.venv` with Python 3.14.11.
2. **PowerShell script execution blocked:** `.venv\Scripts\activate` failed with `UnauthorizedAccess`. **Fix:** `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.
3. **Delta Lake missing on Windows:** `Cannot use time_travel_format='DELTA': delta library is not installed`. **Fix:** Switched Feature Groups to `time_travel_format="HUDI"`.
4. **Pandas `fillna` TypeError:** `np.where(...)` returned `ndarray`. **Fix:** wrapped fallback in `pd.Series(..., index=df.index)`.
5. **Hopsworks schema type mismatch (`BIGINT` vs `DOUBLE`):** First insert inferred integer schema for humidity/AQI/wind direction/rain prob. **Fix:** Cast those columns to `int64` before insert.
6. **Open-Meteo 400 on 1-year backfill:** `/v1/forecast` does not support 1-year `start_date`/`end_date`. **Fix:** Used `/v1/archive` for historical weather, `/v1/air-quality` for air quality, and `/v1/forecast` only for recent UV/precip probability.
7. **Streamlit Cloud hung on `Paste it here:` / `GetPassWarning`:** Hopsworks SDK prompted interactively when `HOPSWORKS_API_KEY` was missing. **Fix:** Updated `app.py` to read `st.secrets` / `os.getenv`, stop with a clear message if missing, and cached login with explicit `api_key_value`.

---

## 9. Agent Performance

- **Alert quality:** Rule-based alerts are deterministic and auditable. During testing, AQI 164.6 triggered an "Unhealthy" alert with tailored advice for general public, sensitive groups, and outdoor workers.
- **Drift detection:** Runs on every agent invocation; logs score/threshold/action to `agentweather_drift_logs`. During test run no drift exceeded threshold (`Drift Events: []`, `Should Retrain: False`).
- **LLM call failures:** Groq LLM (`llama-3.1-8b-instant`) used for alert summary and weather report. If API key missing/rate-limited/timeout, template fallback ensures the pipeline never breaks and the error is logged to `agentweather_failure_logs`.