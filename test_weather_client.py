import pandas as pd
import pytest
import requests

from config import THRESHOLDS
from weather_client import WeatherAPI, WeatherAPIError
from testing_utils import FakeResponse


def make_client(**overrides):
    kwargs = dict(api_key="test-key", base_url="https://weather.test/v1", timeout=5)
    kwargs.update(overrides)
    return WeatherAPI(**kwargs)


SAMPLE_PAYLOAD = {
    "forecast": {
        "forecastday": [
            {
                "date": "2026-08-10",
                "day": {
                    "maxtemp_c": 30,
                    "mintemp_c": 20,
                    "totalprecip_mm": 5,
                    "maxwind_kph": 15,
                    "daily_chance_of_rain": 20,
                    "daily_chance_of_snow": 0,
                    "condition": {"text": "Partly cloudy"},
                },
            },
            {
                "date": "2026-08-11",
                "day": {
                    "maxtemp_c": 28,
                    "mintemp_c": 19,
                    "totalprecip_mm": 45,
                    "maxwind_kph": 70,
                    "daily_chance_of_rain": 90,
                    "daily_chance_of_snow": 0,
                    "condition": {"text": "Heavy rain"},
                },
            },
        ]
    }
}


def test_missing_api_key_raises():
    with pytest.raises(WeatherAPIError):
        WeatherAPI(api_key="", base_url="https://weather.test/v1")


def test_get_forecast_parses_response(monkeypatch):
    client = make_client()
    monkeypatch.setattr(client.session, "get", lambda *a, **k: FakeResponse(SAMPLE_PAYLOAD))

    df = client.get_forecast("Shanghai", days=5)

    assert len(df) == 2
    assert list(df["location"].unique()) == ["Shanghai"]
    assert df.loc[0, "precip_mm"] == 5
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_get_forecast_raises_on_request_exception(monkeypatch):
    client = make_client()

    def fake_get(*a, **k):
        raise requests.exceptions.Timeout("slow")

    monkeypatch.setattr(client.session, "get", fake_get)

    with pytest.raises(WeatherAPIError):
        client.get_forecast("Shanghai")


def test_get_forecast_raises_on_bad_json(monkeypatch):
    client = make_client()

    class BadJson(FakeResponse):
        def json(self):
            raise ValueError("bad json")

    monkeypatch.setattr(client.session, "get", lambda *a, **k: BadJson({}))

    with pytest.raises(WeatherAPIError):
        client.get_forecast("Shanghai")


def test_get_forecast_returns_empty_df_when_no_forecast_days(monkeypatch):
    client = make_client()
    monkeypatch.setattr(client.session, "get", lambda *a, **k: FakeResponse({"forecast": {"forecastday": []}}))

    df = client.get_forecast("Nowhere")

    assert df.empty


def test_calculate_risk_score_matches_expected_weighted_value():
    client = make_client()
    df = pd.DataFrame(
        {
            "precip_mm": [45.0],
            "max_wind_kph": [70.0],
            "chance_of_rain": [90],
            "chance_of_snow": [0],
        }
    )

    scored = client.calculate_risk_score(df)

    precip_norm = 45.0 / 50.0
    wind_norm = 70.0 / 80.0
    rain_norm = 0.90
    expected = precip_norm * 0.35 + wind_norm * 0.25 + rain_norm * 0.20 + 0 * 0.20

    assert scored.loc[0, "risk_score"] == pytest.approx(expected)
    assert scored.loc[0, "risk_level"] in ("low", "medium", "high", "critical")


def test_calculate_risk_score_buckets_by_threshold_tiers():
    client = make_client()
    tiers = THRESHOLDS["disruption_risk_score"]
    df = pd.DataFrame({"precip_mm": [0.0], "max_wind_kph": [0.0], "chance_of_rain": [0], "chance_of_snow": [0]})

    scored = client.calculate_risk_score(df)

    assert scored.loc[0, "risk_score"] == 0.0
    assert scored.loc[0, "risk_level"] == "low"
    assert 0.0 <= tiers["low"]


def test_calculate_risk_score_handles_empty_dataframe():
    client = make_client()
    result = client.calculate_risk_score(pd.DataFrame())
    assert result.empty


def test_calculate_risk_score_fills_missing_values_as_zero_risk():
    client = make_client()
    df = pd.DataFrame({"precip_mm": [None], "max_wind_kph": [None], "chance_of_rain": [None], "chance_of_snow": [None]})

    scored = client.calculate_risk_score(df)

    assert scored.loc[0, "risk_score"] == 0.0
