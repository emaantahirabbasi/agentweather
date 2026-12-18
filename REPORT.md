## 4. Models & Evaluation

- **Time-based split:** 80% train / 10% validation / 10% test (chronological, no shuffle).
- **Model families compared:** 
  - **Statistical / Baseline:** Naive baseline (value from 24 hours ago / t−24h)
  - **Statistical / Linear ML:** Ridge Regression (with StandardScaler)
  - **Classical ML (Bagging):** Random Forest Regressor
  - **Classical ML (Boosting):** HistGradientBoostingRegressor
- **Metrics:** RMSE, MAE, R².
- **Promotion logic:** Best validation RMSE model per metric is registered in Hopsworks Model Registry **only if it beats the naive baseline**. If naive wins on validation, no `.pkl` is promoted and the Forecast Agent falls back to persistence (current/latest reading).

### Validation & Test Scores per Metric

| Metric | Best Model (Val) | Naive Val RMSE | Ridge Val RMSE | RF Val RMSE | HistGB Val RMSE | Best Test RMSE | Best Test MAE | Best Test R² |
|---|---|---|---|---|---|---|---|---|
| **Temperature (°C)** | *Naive (persistence)* | **1.307** | 1.398 | 1.560 | 1.803 | **1.416** | 1.009 | **0.880** |
| **Relative Humidity (%)** | *Naive (persistence)* | **8.922** | 9.650 | 9.057 | 10.771 | **9.241** (RF) / 10.743 (Naive) | 6.932 (RF) | 0.513 (RF) |
| **Precipitation (mm)** | **Ridge** | 0.787 | **0.560** | 0.569 | 0.611 | **0.373** | 0.239 | -0.439 |
| **Rain Probability (%)** | **Ridge** | 25.583 | **23.396** | 33.953 | 29.202 | **22.359** | 20.192 | -0.482 |
| **Wind Speed (km/h)** | **HistGradientBoosting** | 3.757 | 2.961 | 3.107 | **2.957** | 2.814 (HistGB) / 2.793 (RF) | 2.330 | 0.046 |
| **Wind Direction (°)** | **Ridge** | 158.075 | **119.641** | 125.440 | 125.616 | 117.341 (Ridge) / 111.970 (HistGB) | 95.938 | -0.033 |
| **UV Index** | *Naive (persistence)* | **0.324** | 0.324 | 0.361 | 0.335 | **0.421** | 0.123 | **0.891** |
| **US AQI** | **Ridge** | 18.179 | **17.710** | 19.865 | 18.059 | **19.153** | 14.486 | **0.449** |

**Key takeaways:**
- **Strong predictability (R² > 0.85):** Temperature and UV index have strong 24-hour diurnal cycles, so persistence (naive) and Ridge are very strong.
- **Moderate predictability (R² 0.23–0.51):** Relative humidity (RF best on test: R²=0.513) and US AQI (Ridge best: R²=0.449).
- **Hard / noisy metrics (R² near 0 or negative):** Precipitation, rain probability, wind speed, and wind direction are intermittent or highly volatile over 24h, making R² negative/low on test sets. Ridge and HistGB still beat the naive baseline on validation RMSE significantly (e.g., wind direction RMSE dropped from 158° to 119°; rain prob from 25.6% to 23.4%).
- **Registered models in Model Registry:** Ridge for `us_aqi`, `precipitation`, `precipitation_probability`, `wind_direction_10m`; HistGB for `wind_speed_10m`; Naive persistence for `temperature_2m`, `relative_humidity_2m`, `uv_index`.