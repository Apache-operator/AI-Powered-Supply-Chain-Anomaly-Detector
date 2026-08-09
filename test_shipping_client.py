import pandas as pd
import pytest
import requests

from shipping_client import ShippingAPI, ShippingAPIError
from testing_utils import FakeResponse


def make_client(**overrides):
    kwargs = dict(api_key="test-key", base_url="https://shipping.test/v1", timeout=5)
    kwargs.update(overrides)
    return ShippingAPI(**kwargs)


def test_missing_api_key_raises():
    with pytest.raises(ShippingAPIError):
        ShippingAPI(api_key="", base_url="https://shipping.test/v1")


def test_get_raises_shipping_error_on_request_exception(monkeypatch):
    client = make_client()

    def fake_get(*a, **k):
        raise requests.exceptions.ConnectionError("down")

    monkeypatch.setattr(client.session, "get", fake_get)

    with pytest.raises(ShippingAPIError):
        client._get("ports/CNSHA/congestion")


def test_get_raises_shipping_error_on_bad_json(monkeypatch):
    client = make_client()

    class BadJson(FakeResponse):
        def json(self):
            raise ValueError("bad")

    monkeypatch.setattr(client.session, "get", lambda *a, **k: BadJson({}))

    with pytest.raises(ShippingAPIError):
        client._get("ports/CNSHA/congestion")


def test_get_port_congestion_returns_dataframe(monkeypatch):
    client = make_client()
    payload = {
        "port_name": "Shanghai",
        "congestion_level": "high",
        "avg_wait_time_hours": 36,
        "vessels_waiting": 12,
        "as_of": "2026-08-09T00:00:00Z",
    }
    monkeypatch.setattr(client, "_get", lambda path: payload)

    df = client.get_port_congestion(["CNSHA"])

    assert len(df) == 1
    assert df.loc[0, "port_code"] == "CNSHA"
    assert df.loc[0, "congestion_level"] == "high"
    assert pd.api.types.is_datetime64_any_dtype(df["as_of"])


def test_get_port_congestion_skips_failing_ports(monkeypatch):
    client = make_client()

    def fake_get(path):
        if "USLAX" in path:
            raise ShippingAPIError("service unavailable")
        return {"port_name": "Rotterdam", "congestion_level": "low", "avg_wait_time_hours": 2, "vessels_waiting": 1, "as_of": "2026-08-09T00:00:00Z"}

    monkeypatch.setattr(client, "_get", fake_get)

    df = client.get_port_congestion(["USLAX", "NLRTM"])

    assert len(df) == 1
    assert df.loc[0, "port_code"] == "NLRTM"


def test_get_port_congestion_returns_empty_df_when_all_fail(monkeypatch):
    client = make_client()
    monkeypatch.setattr(client, "_get", lambda path: (_ for _ in ()).throw(ShippingAPIError("boom")))

    df = client.get_port_congestion(["CNSHA", "USLAX"])

    assert df.empty


def test_get_carrier_otp_returns_dataframe(monkeypatch):
    client = make_client()
    payload = {"otp_percentage": 92.5, "on_time_shipments": 185, "total_shipments": 200, "as_of": "2026-08-09T00:00:00Z"}
    monkeypatch.setattr(client, "_get", lambda path: payload)

    df = client.get_carrier_otp(["maersk"], period="last_30_days")

    assert len(df) == 1
    assert df.loc[0, "carrier"] == "maersk"
    assert df.loc[0, "otp_percentage"] == 92.5
    assert df.loc[0, "period"] == "last_30_days"


def test_get_carrier_otp_skips_failing_carriers(monkeypatch):
    client = make_client()

    def fake_get(path):
        if "msc" in path:
            raise ShippingAPIError("timeout")
        return {"otp_percentage": 80.0, "on_time_shipments": 80, "total_shipments": 100, "as_of": "2026-08-09T00:00:00Z"}

    monkeypatch.setattr(client, "_get", fake_get)

    df = client.get_carrier_otp(["maersk", "msc"])

    assert len(df) == 1
    assert df.loc[0, "carrier"] == "maersk"
