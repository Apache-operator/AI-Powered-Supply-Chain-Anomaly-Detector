"""
WeatherAPI client: fetches a 5-day forecast and calculates a weather-driven
disruption risk score per day.

Written against the WeatherAPI.com forecast.json response shape
(location / forecast.forecastday[].day). If your org uses a different
weather vendor, adjust `_parse_forecast_response` and `get_forecast`
accordingly — the rest of the class (risk scoring, logging) is vendor-agnostic.
"""

from __future__ import annotations

import pandas as pd
import requests
from loguru import logger

from config import API_KEYS, EXTERNAL_APIS, LOG_DIR, THRESHOLDS

logger.add(
    LOG_DIR / "weather_client.log",
    rotation="10 MB",
    retention="14 days",
    level="INFO",
)


class WeatherAPIError(Exception):
    """Raised when a call to the weather API fails."""


class WeatherAPI:
    # Normalization caps used to scale raw metrics into a 0-1 range before weighting.
    RISK_CAPS = {
        "precip_mm": 50.0,
        "wind_kph": 80.0,
    }
    RISK_WEIGHTS = {
        "precip": 0.35,
        "wind": 0.25,
        "rain_chance": 0.20,
        "snow_chance": 0.20,
    }

    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: int = 15):
        self.api_key = api_key or API_KEYS["weather"]
        if not self.api_key:
            raise WeatherAPIError("Missing weather API key. Set WEATHER_API_KEY in your .env file.")

        self.base_url = (base_url or EXTERNAL_APIS["weather_base_url"]).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _parse_forecast_response(self, payload: dict, location: str) -> pd.DataFrame:
        forecast_days = payload.get("forecast", {}).get("forecastday", [])
        rows = []
        for entry in forecast_days:
            day = entry.get("day", {})
            rows.append(
                {
                    "location": location,
                    "date": entry.get("date"),
                    "max_temp_c": day.get("maxtemp_c"),
                    "min_temp_c": day.get("mintemp_c"),
                    "precip_mm": day.get("totalprecip_mm"),
                    "max_wind_kph": day.get("maxwind_kph"),
                    "chance_of_rain": day.get("daily_chance_of_rain"),
                    "chance_of_snow": day.get("daily_chance_of_snow"),
                    "condition": day.get("condition", {}).get("text"),
                }
            )
        df = pd.DataFrame(rows)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        return df

    def get_forecast(self, location: str, days: int = 5) -> pd.DataFrame:
        params = {"key": self.api_key, "q": location, "days": days, "aqi": "no", "alerts": "no"}

        try:
            response = self.session.get(f"{self.base_url}/forecast.json", params=params, timeout=self.timeout)
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            logger.error(f"Weather forecast request failed for '{location}': {exc}")
            raise WeatherAPIError(f"Failed to fetch forecast for '{location}': {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            logger.error(f"Invalid JSON in weather response for '{location}': {exc}")
            raise WeatherAPIError(f"Invalid JSON response for '{location}'") from exc

        df = self._parse_forecast_response(payload, location)
        if df.empty:
            logger.warning(f"No forecast data returned for '{location}'")
        else:
            logger.info(f"Fetched {len(df)}-day forecast for '{location}'")
        return df

    def calculate_risk_score(self, forecast_df: pd.DataFrame) -> pd.DataFrame:
        if forecast_df.empty:
            return forecast_df

        df = forecast_df.copy()
        precip_norm = (df["precip_mm"].fillna(0) / self.RISK_CAPS["precip_mm"]).clip(0, 1)
        wind_norm = (df["max_wind_kph"].fillna(0) / self.RISK_CAPS["wind_kph"]).clip(0, 1)
        rain_norm = (df["chance_of_rain"].fillna(0) / 100).clip(0, 1)
        snow_norm = (df["chance_of_snow"].fillna(0) / 100).clip(0, 1)

        df["risk_score"] = (
            precip_norm * self.RISK_WEIGHTS["precip"]
            + wind_norm * self.RISK_WEIGHTS["wind"]
            + rain_norm * self.RISK_WEIGHTS["rain_chance"]
            + snow_norm * self.RISK_WEIGHTS["snow_chance"]
        ).clip(0, 1)

        tiers = THRESHOLDS["disruption_risk_score"]
        df["risk_level"] = pd.cut(
            df["risk_score"],
            bins=[-0.01, tiers["low"], tiers["medium"], tiers["high"], 1.0],
            labels=["low", "medium", "high", "critical"],
        )

        logger.info(f"Calculated weather risk scores (max={df['risk_score'].max():.2f})")
        return df

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "WeatherAPI":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


if __name__ == "__main__":
    with WeatherAPI() as client:
        forecast = client.get_forecast("Shanghai", days=5)
        scored = client.calculate_risk_score(forecast)
        logger.info(f"\n{scored}")
