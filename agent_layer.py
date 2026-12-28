import os
import json
import time
from datetime import datetime, timezone
from typing import TypedDict, List, Dict, Any

import hopsworks
import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from sklearn.metrics import mean_squared_error

from lstm_model import SmallLSTM, LSTMWrapper

load_dotenv()

HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY")
HOPSWORKS_PROJECT_NAME = os.getenv("HOPSWORKS_PROJECT_NAME")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

CITY = "Islamabad"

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


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def check_alerts(forecasts: Dict[str, float]) -> List[Dict[str, Any]]:
    alerts = []

    if forecasts.get("us_aqi", 0) >= 100:
        alerts.append({
            "metric": "us_aqi",
            "value": round(forecasts["us_aqi"], 1),
            "level": "Unhealthy for Sensitive Groups" if forecasts["us_aqi"] < 150 else "Unhealthy",
            "general_public": "Limit prolonged outdoor exertion.",
            "sensitive_groups": "Reduce outdoor activity; keep windows closed.",
            "outdoor_workers": "Wear N95 masks and take frequent breaks indoors.",
        })

    temp = forecasts.get("temperature_2m", 20)
    if temp >= 40:
        alerts.append({
            "metric": "temperature_2m",
            "value": round(temp, 1),
            "level": "Extreme Heat",
            "general_public": "Stay hydrated and avoid midday sun.",
            "sensitive_groups": "Remain in cool indoor spaces.",
            "outdoor_workers": "Take frequent breaks in shade; watch for heatstroke.",
        })
    elif temp <= 5:
        alerts.append({
            "metric": "temperature_2m",
            "value": round(temp, 1),
            "level": "Cold Weather",
            "general_public": "Wear warm layers and limit exposure.",
            "sensitive_groups": "Stay indoors and keep warm.",
            "outdoor_workers": "Use insulated clothing and gloves.",
        })

    if forecasts.get("uv_index", 0) >= 6:
        alerts.append({
            "metric": "uv_index",
            "value": round(forecasts["uv_index"], 1),
            "level": "High UV" if forecasts["uv_index"] < 8 else "Very High UV",
            "general_public": "Use sunscreen and sunglasses.",
            "sensitive_groups": "Minimize sun exposure between 10am and 4pm.",
            "outdoor_workers": "Cover skin, use SPF 30+ and hats.",
        })

    if forecasts.get("wind_speed_10m", 0) >= 30:
        alerts.append({
            "metric": "wind_speed_10m",
            "value": round(forecasts["wind_speed_10m"], 1),
            "level": "Strong Wind",
            "general_public": "Secure loose objects outdoors.",
            "sensitive_groups": "Avoid open areas during high gusts.",
            "outdoor_workers": "Postpone non-essential outdoor work.",
        })

    if forecasts.get("precipitation_probability", 0) >= 70 or forecasts.get("precipitation", 0) >= 5:
        alerts.append({
            "metric": "precipitation_probability",
            "value": round(forecasts.get("precipitation_probability", 0), 1),
            "level": "Heavy Rain Likely",
            "general_public": "Carry rain gear and allow extra commute time.",
            "sensitive_groups": "Stay indoors if possible.",
            "outdoor_workers": "Use waterproof gear; watch for flooding.",
        })

    return alerts


def call_llm_with_fallback(agent_name, prompt, fallback_text):
    t0 = time.time()
    status = "success"
    response_text = ""
    failure = None

    try:
        if not GROQ_API_KEY:
            raise RuntimeError("No GROQ_API_KEY set in .env")
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        resp = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
            temperature=0.4,
        )
        response_text = resp.choices[0].message.content.strip()
    except Exception as e:
        status = "failed"
        response_text = fallback_text
        failure = {
            "timestamp": datetime.now(timezone.utc),
            "failure_id": f"{agent_name}_{int(time.time()*1000)}",
            "agent": agent_name,
            "error": str(e)[:100],
            "prompt": prompt[:100],
        }
        print(f"[{agent_name}] LLM failed ({e}); using template fallback.")

    latency = time.time() - t0
    log_row = {
        "timestamp": datetime.now(timezone.utc),
        "log_id": f"{agent_name}_{int(time.time()*1000)}",
        "agent": agent_name,
        "prompt": prompt[:100],
        "response": response_text[:100],
        "latency_ms": int(latency * 1000),
        "status": status,
    }
    return response_text, log_row, failure


class AgentWeatherState(TypedDict, total=False):
    forecasts: Dict[str, float]
    alerts: List[Dict[str, Any]]
    alerts_summary: str
    weather_report: str
    drift_events: List[Dict[str, Any]]
    agent_logs: List[Dict[str, Any]]
    failure_logs: List[Dict[str, Any]]
    should_retrain: bool


def forecast_agent_node(state: AgentWeatherState) -> AgentWeatherState:
    print("Running Forecast Agent...")
    project = hopsworks.login(
        api_key_value=HOPSWORKS_API_KEY,
        project=HOPSWORKS_PROJECT_NAME,
        host="eu-west.cloud.hopsworks.ai",
        port=443,
    )
    fs = project.get_feature_store()
    feat_fg = fs.get_feature_group(name="agentweather_features", version=1)
    df = feat_fg.read().sort_values("timestamp").reset_index(drop=True)
    latest = df.tail(24).copy()

    feature_cols = [
        c for c in df.columns
        if c not in EXCLUDE_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]

    forecasts = {}
    ledger_rows = []

    for metric in METRICS:
        model_path = f"agentweather_{metric}_best.pkl"
        preds = None
        if os.path.exists(model_path):
            try:
                model = joblib.load(model_path)
                preds = model.predict(latest[feature_cols].values)
            except Exception as e:
                print(f"Could not load {model_path} ({e}); falling back to latest value.")
        if preds is not None:
            forecasts[metric] = float(np.mean(preds))
            for ts, p in zip(latest["timestamp"], preds):
                ledger_rows.append({
                    "timestamp": ts,
                    "metric": metric,
                    "forecast": float(p),
                    "forecast_id": f"{metric}_{ts.strftime('%Y%m%d%H')}",
                })
        else:
            forecasts[metric] = float(latest[metric].mean())

    ledger_df = pd.DataFrame(ledger_rows)
    if not ledger_df.empty:
        try:
            fg_fc = fs.get_or_create_feature_group(
                name="agentweather_forecasts",
                version=1,
                primary_key=["forecast_id"],
                event_time="timestamp",
                online_enabled=True,
                time_travel_format="HUDI",
                description="24h-ahead forecasts (Forecast Ledger) for AgentWeather",
            )
            fg_fc.insert(ledger_df)
            print(f"Wrote {len(ledger_df)} rows to Forecast Ledger.")
        except Exception as e:
            print("Forecast Ledger insert warning:", e)

    state["forecasts"] = forecasts
    print("Forecasts (24h mean):", {k: round(v, 2) for k, v in forecasts.items()})
    return state


def alert_agent_node(state: AgentWeatherState) -> AgentWeatherState:
    print("Running Alert Agent...")
    alerts = check_alerts(state["forecasts"])
    state["alerts"] = alerts
    state.setdefault("agent_logs", [])
    state.setdefault("failure_logs", [])

    if alerts:
        prompt = (
            f"Write a concise public weather safety alert for {CITY} based on these hazards: "
            f"{json.dumps(alerts)}. Include advice for general public, sensitive groups, and outdoor workers."
        )
        fallback = "; ".join([f"{a['level']} ({a['metric']}={a['value']})" for a in alerts])
        response, log_row, failure = call_llm_with_fallback("alert_agent", prompt, fallback)
        state["agent_logs"].append(log_row)
        if failure:
            state["failure_logs"].append(failure)
        state["alerts_summary"] = response
    else:
        state["alerts_summary"] = "No active hazards for the next 24 hours."

    print(f"Alerts triggered: {len(alerts)}")
    return state


def drift_agent_node(state: AgentWeatherState) -> AgentWeatherState:
    print("Running Drift Agent...")
    state.setdefault("drift_events", [])

    try:
        project = hopsworks.login(
            api_key_value=HOPSWORKS_API_KEY,
            project=HOPSWORKS_PROJECT_NAME,
            host="eu-west.cloud.hopsworks.ai",
            port=443,
        )
        fs = project.get_feature_store()
        feat_fg = fs.get_feature_group(name="agentweather_features", version=1)
        df = feat_fg.read().sort_values("timestamp")

        # 1. Data drift
        for col in ["temperature_2m", "us_aqi", "relative_humidity_2m"]:
            if col not in df.columns:
                continue
            recent_mean = float(df[col].tail(24).mean())
            hist_mean = float(df[col].iloc[:-24].mean())
            hist_std = float(df[col].iloc[:-24].std()) or 1.0
            score = abs(recent_mean - hist_mean) / hist_std
            if score > 2.0:
                state["drift_events"].append({
                    "metric": col,
                    "drift_type": "data_drift",
                    "score": round(score, 3),
                    "threshold": 2.0,
                    "action": "flagged_for_retraining",
                })
                state["should_retrain"] = True

        # 2. Model drift
        if os.path.exists("training_results.json"):
            with open("training_results.json") as f:
                tr_results = json.load(f)

            for metric in ["temperature_2m", "us_aqi", "relative_humidity_2m"]:
                if metric not in tr_results:
                    continue
                best_name = tr_results[metric]["best_model"]
                val_rmse = tr_results[metric]["scores"][best_name]["val"]["rmse"]
                if not np.isfinite(val_rmse) or val_rmse == 0:
                    continue

                try:
                    fc_fg = fs.get_feature_group(name="agentweather_forecasts", version=1)
                    fc_df = fc_fg.read()
                    fc_metric = fc_df[fc_df["metric"] == metric].sort_values("timestamp").tail(24)
                    if len(fc_metric) == 0:
                        continue

                    merged = pd.merge(
                        fc_metric[["timestamp", "forecast"]],
                        df[["timestamp", metric]],
                        on="timestamp",
                        how="inner",
                    )
                    if len(merged) < 5:
                        continue
                    recent_rmse = rmse(merged[metric].values, merged["forecast"].values)
                    threshold = val_rmse * 1.3
                    if recent_rmse > threshold:
                        state["drift_events"].append({
                            "metric": metric,
                            "drift_type": "model_drift",
                            "score": round(float(recent_rmse), 3),
                            "threshold": round(float(threshold), 3),
                            "action": "triggered_retraining",
                        })
                        state["should_retrain"] = True
                except Exception as e:
                    print(f"Model drift check skipped for {metric}: {e}")
    except Exception as e:
        print("Drift check warning:", e)

    # 3. Trigger extra training run via GitHub Actions dispatch if drift crossed threshold
    if state.get("should_retrain"):
        github_token = os.getenv("GITHUB_PAT")
        repo = os.getenv("GITHUB_REPO", "emaantahirabbasi/agentweather")
        if github_token:
            try:
                url = f"https://api.github.com/repos/{repo}/actions/workflows/daily_training.yml/dispatches"
                headers = {
                    "Authorization": f"Bearer {github_token}",
                    "Accept": "application/vnd.github+json",
                }
                resp = requests.post(
                    url,
                    headers=headers,
                    json={"ref": "main"},
                    timeout=15,
                )
                print(f"Drift-triggered training dispatch status: {resp.status_code}")
            except Exception as e:
                print("Could not trigger GitHub training dispatch:", e)
        else:
            print("GITHUB_PAT not set; skipping automatic GitHub training dispatch.")

    print(f"Drift events detected: {len(state['drift_events'])}")
    return state


def weather_report_agent_node(state: AgentWeatherState) -> AgentWeatherState:
    print("Running Weather Report Agent...")
    f = state["forecasts"]
    prompt = (
        f"Write a short news-style 24-hour weather report for {CITY}. "
        f"Temperature: {f.get('temperature_2m', 0):.1f}°C, "
        f"Humidity: {f.get('relative_humidity_2m', 0):.0f}%, "
        f"AQI: {f.get('us_aqi', 0):.0f}, "
        f"Rain probability: {f.get('precipitation_probability', 0):.0f}%, "
        f"UV index: {f.get('uv_index', 0):.1f}, "
        f"Wind: {f.get('wind_speed_10m', 0):.1f} km/h. "
        f"Active alerts: {len(state.get('alerts', []))}. Keep it professional and concise."
    )
    fallback = (
        f"{CITY} 24h outlook: {f.get('temperature_2m', 0):.1f}°C, "
        f"humidity {f.get('relative_humidity_2m', 0):.0f}%, "
        f"AQI {f.get('us_aqi', 0):.0f}, "
        f"rain chance {f.get('precipitation_probability', 0):.0f}%, "
        f"UV {f.get('uv_index', 0):.1f}."
    )
    response, log_row, failure = call_llm_with_fallback("weather_report_agent", prompt, fallback)
    state["weather_report"] = response
    state.setdefault("agent_logs", []).append(log_row)
    if failure:
        state.setdefault("failure_logs", []).append(failure)
    print("Weather report generated.")
    return state


def build_graph():
    g = StateGraph(AgentWeatherState)
    g.add_node("forecast", forecast_agent_node)
    g.add_node("alert", alert_agent_node)
    g.add_node("drift", drift_agent_node)
    g.add_node("report", weather_report_agent_node)

    g.set_entry_point("forecast")
    g.add_edge("forecast", "alert")
    g.add_edge("alert", "drift")
    g.add_edge("drift", "report")
    g.add_edge("report", END)
    return g.compile()


def main():
    graph = build_graph()
    initial_state: AgentWeatherState = {
        "forecasts": {},
        "alerts": [],
        "weather_report": "",
        "drift_events": [],
        "agent_logs": [],
        "failure_logs": [],
        "should_retrain": False,
    }

    final_state = graph.invoke(initial_state)

    project = hopsworks.login(
        api_key_value=HOPSWORKS_API_KEY,
        project=HOPSWORKS_PROJECT_NAME,
        host="eu-west.cloud.hopsworks.ai",
        port=443,
    )
    fs = project.get_feature_store()

    if final_state.get("agent_logs"):
        logs_df = pd.DataFrame(final_state["agent_logs"])
        fg_logs = fs.get_or_create_feature_group(
            name="agentweather_agent_logs",
            version=1,
            primary_key=["log_id"],
            event_time="timestamp",
            online_enabled=True,
            time_travel_format="HUDI",
            description="Agent call log: prompt, response, latency, status",
        )
        fg_logs.insert(logs_df)
        print(f"Wrote {len(logs_df)} rows to agentweather_agent_logs.")

    if final_state.get("failure_logs"):
        fail_df = pd.DataFrame(final_state["failure_logs"])
        fg_fail = fs.get_or_create_feature_group(
            name="agentweather_failure_logs",
            version=1,
            primary_key=["failure_id"],
            event_time="timestamp",
            online_enabled=True,
            time_travel_format="HUDI",
            description="Failed LLM/agent calls",
        )
        fg_fail.insert(fail_df)
        print(f"Wrote {len(fail_df)} rows to agentweather_failure_logs.")

    if final_state.get("drift_events"):
        drift_rows = []
        for i, ev in enumerate(final_state["drift_events"]):
            drift_rows.append({
                "timestamp": datetime.now(timezone.utc),
                "drift_id": f"drift_{int(time.time()*1000)}_{i}",
                **ev,
            })
        drift_df = pd.DataFrame(drift_rows)
        fg_drift = fs.get_or_create_feature_group(
            name="agentweather_drift_logs",
            version=1,
            primary_key=["drift_id"],
            event_time="timestamp",
            online_enabled=True,
            time_travel_format="HUDI",
            description="Drift events log",
        )
        fg_drift.insert(drift_df)
        print(f"Wrote {len(drift_df)} rows to agentweather_drift_logs.")

    with open("latest_agent_run.json", "w") as f:
        json.dump(final_state, f, indent=2, default=str)

    print("\n=== AGENT LAYER RUN COMPLETE ===")
    print("Forecasts:", json.dumps(final_state["forecasts"], indent=2))
    print("\nAlerts:", json.dumps(final_state["alerts"], indent=2))
    print("\nWeather Report:\n", final_state["weather_report"])
    print("\nDrift Events:", final_state["drift_events"])
    print("\nShould Retrain:", final_state["should_retrain"])


if __name__ == "__main__":
    main()