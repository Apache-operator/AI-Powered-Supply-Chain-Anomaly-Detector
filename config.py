"""
Configuration for the Supply Chain Anomaly Detection System.

All secrets are read from environment variables (or a local .env file loaded
via python-dotenv) — never hardcode real credentials here. Copy `.env.example`
to `.env` and fill in real values locally; `.env` should stay out of version
control.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


def _require(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes")


# ---------------------------------------------------------------------------
# SAP connectivity (SAP ERP / S4HANA via RFC or OData)
# ---------------------------------------------------------------------------
SAP_CONFIG = {
    "host": os.getenv("SAP_HOST", "sap.internal.example.com"),
    "sysnr": os.getenv("SAP_SYSNR", "00"),
    "client": os.getenv("SAP_CLIENT", "100"),
    "user": os.getenv("SAP_USER", ""),
    "password": os.getenv("SAP_PASSWORD", ""),  # set via env / secrets manager only
    "saprouter": os.getenv("SAP_SAPROUTER", ""),
    "language": os.getenv("SAP_LANG", "EN"),
    # OData / API Hub alternative to direct RFC
    "odata_base_url": os.getenv("SAP_ODATA_BASE_URL", "https://sap.internal.example.com/sap/opu/odata"),
    "use_odata": _bool("SAP_USE_ODATA", False),
    "timeout_seconds": int(os.getenv("SAP_TIMEOUT_SECONDS", "30")),
    "pool_size": int(os.getenv("SAP_POOL_SIZE", "5")),
}

# ---------------------------------------------------------------------------
# External API keys (loaded lazily so import-time doesn't require every key)
# ---------------------------------------------------------------------------
API_KEYS = {
    "weather": os.getenv("WEATHER_API_KEY", ""),          # e.g. NOAA / OpenWeatherMap / WeatherAPI.com
    "logistics_tracking": os.getenv("LOGISTICS_API_KEY", ""),  # e.g. Project44, FourKites
    "geopolitical_risk": os.getenv("GEORISK_API_KEY", ""),     # e.g. Dataminr, Everstream
    "commodity_prices": os.getenv("COMMODITY_API_KEY", ""),
    "news": os.getenv("NEWS_API_KEY", ""),                # e.g. NewsAPI.org
    "anthropic": os.getenv("ANTHROPIC_API_KEY", ""),      # Claude API (root cause analysis)
    "slack_webhook": os.getenv("SLACK_WEBHOOK_URL", ""),
    "email_smtp_password": os.getenv("SMTP_PASSWORD", ""),
}

# Base URLs for external API clients (weather_client.py, shipping_client.py,
# news_client.py). Override via env if your org uses a different vendor.
EXTERNAL_APIS = {
    "weather_base_url": os.getenv("WEATHER_API_BASE_URL", "https://api.weatherapi.com/v1"),
    "shipping_base_url": os.getenv("SHIPPING_API_BASE_URL", "https://api.shippingprovider.example.com/v1"),
    "news_base_url": os.getenv("NEWS_API_BASE_URL", "https://newsapi.org/v2"),
}

# ---------------------------------------------------------------------------
# Model artifacts
# ---------------------------------------------------------------------------
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models"))

MODEL_PATHS = {
    "isolation_forest": MODEL_DIR / "isolation_forest_v3.joblib",
    "autoencoder": MODEL_DIR / "autoencoder_lstm_v2.h5",
    "lead_time_forecaster": MODEL_DIR / "prophet_lead_time.pkl",
    "risk_classifier": MODEL_DIR / "xgb_disruption_classifier.json",
    "feature_scaler": MODEL_DIR / "standard_scaler.pkl",
    "feature_encoder": MODEL_DIR / "onehot_encoder.pkl",
}

MODEL_VERSION = os.getenv("MODEL_VERSION", "3.0.0")
RETRAIN_INTERVAL_DAYS = int(os.getenv("RETRAIN_INTERVAL_DAYS", "30"))

# ---------------------------------------------------------------------------
# Disruption scoring thresholds
# ---------------------------------------------------------------------------
# Anomaly score is expected in [0, 1]; disruption risk score is a weighted
# composite also normalized to [0, 1].
THRESHOLDS = {
    "anomaly_score": {
        "low": 0.30,
        "medium": 0.55,
        "high": 0.75,
        "critical": 0.90,
    },
    "disruption_risk_score": {
        "low": 0.25,
        "medium": 0.50,
        "high": 0.70,
        "critical": 0.85,
    },
    # Standard deviations from rolling mean before a supplier lead-time
    # or order-quantity value is flagged as a statistical outlier.
    "z_score_outlier": 3.0,
    # Minimum consecutive anomalous data points before triggering an alert
    # (reduces noise from single-point sensor/data glitches).
    "min_consecutive_anomalies": 2,
    # Days a shipment can exceed the promised delivery date before it counts
    # as a delay event feeding into the disruption score.
    "delay_tolerance_days": 2,
    # Inventory coverage (days of supply) below this triggers a stockout-risk flag.
    "min_days_of_supply": 5,
}

# Business assumptions used to translate the model's confusion matrix into an
# ROI estimate for the /dashboard endpoint. Calibrate these to your own cost
# data — they are placeholders, not measured figures.
DASHBOARD_ASSUMPTIONS = {
    "avg_disruption_cost_avoided_usd": float(os.getenv("AVG_DISRUPTION_COST_AVOIDED_USD", "15000")),
    "avg_false_alarm_cost_usd": float(os.getenv("AVG_FALSE_ALARM_COST_USD", "300")),
}

ALERTING = {
    "enabled": _bool("ALERTING_ENABLED", True),
    "notify_threshold": THRESHOLDS["disruption_risk_score"]["high"],
    "channels": os.getenv("ALERT_CHANNELS", "email,slack").split(","),
    "recipients": [r.strip() for r in os.getenv("ALERT_RECIPIENTS", "").split(",") if r.strip()],
}

# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
LOG_DIR = Path(os.getenv("LOG_DIR", BASE_DIR / "logs"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

PIPELINE = {
    "batch_size": int(os.getenv("BATCH_SIZE", "512")),
    "lookback_window_days": int(os.getenv("LOOKBACK_WINDOW_DAYS", "90")),
    "refresh_interval_minutes": int(os.getenv("REFRESH_INTERVAL_MINUTES", "60")),
}

for _dir in (MODEL_DIR, DATA_DIR, LOG_DIR):
    _dir.mkdir(parents=True, exist_ok=True)
