import pandas as pd
import pytest
import requests

from sap_client import SAPClient, SAPClientError
from testing_utils import FakeResponse


def make_client(**overrides):
    kwargs = dict(base_url="https://sap.test/odata", user="testuser", password="testpass", timeout=5)
    kwargs.update(overrides)
    return SAPClient(**kwargs)


def test_missing_credentials_raises():
    with pytest.raises(SAPClientError):
        SAPClient(base_url="https://sap.test/odata", user="", password="")


def test_get_entity_set_follows_pagination(monkeypatch):
    client = make_client()
    pages = [
        FakeResponse({"d": {"results": [{"a": 1}], "__next": "https://sap.test/odata/A_Test?skip=1"}}),
        FakeResponse({"d": {"results": [{"a": 2}]}}),
    ]
    calls = {"n": 0}

    def fake_get(url, params=None, timeout=None, verify=None):
        resp = pages[calls["n"]]
        calls["n"] += 1
        return resp

    monkeypatch.setattr(client.session, "get", fake_get)
    records = client._get_entity_set("A_Test", "SomeField ge datetime'2024-01-01T00:00:00'")

    assert records == [{"a": 1}, {"a": 2}]
    assert calls["n"] == 2


def test_get_entity_set_raises_on_request_exception(monkeypatch):
    client = make_client()

    def fake_get(*args, **kwargs):
        raise requests.exceptions.ConnectionError("network down")

    monkeypatch.setattr(client.session, "get", fake_get)

    with pytest.raises(SAPClientError):
        client._get_entity_set("A_Test", "filter")


def test_get_entity_set_raises_on_invalid_json(monkeypatch):
    client = make_client()

    class BadJsonResponse(FakeResponse):
        def json(self):
            raise ValueError("not json")

    monkeypatch.setattr(client.session, "get", lambda *a, **k: BadJsonResponse({}))

    with pytest.raises(SAPClientError):
        client._get_entity_set("A_Test", "filter")


def test_parse_sap_dates_handles_epoch_and_iso_formats():
    series = pd.Series(["/Date(1690868400000)/", "2024-01-01T00:00:00", None])
    parsed = SAPClient._parse_sap_dates(series)

    assert parsed.iloc[0] == pd.Timestamp(1690868400000, unit="ms", tz="UTC")
    assert parsed.iloc[1].year == 2024
    assert pd.isna(parsed.iloc[2])


def test_clean_dataframe_drops_all_null_columns_and_duplicates():
    client = make_client()
    df = pd.DataFrame({"a": [1, 1], "b": [None, None]})

    cleaned = client._clean_dataframe(df, date_columns=[])

    assert list(cleaned.columns) == ["a"]
    assert len(cleaned) == 1


def test_fetch_returns_empty_dataframe_when_entity_set_fails(monkeypatch):
    client = make_client()
    monkeypatch.setattr(
        client, "_get_entity_set", lambda *a, **k: (_ for _ in ()).throw(SAPClientError("boom"))
    )

    df = client.get_purchase_orders(days=90)

    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_fetch_returns_empty_dataframe_when_no_records(monkeypatch):
    client = make_client()
    monkeypatch.setattr(client, "_get_entity_set", lambda *a, **k: [])

    df = client.get_goods_receipts(days=90)

    assert df.empty


def test_get_purchase_orders_returns_cleaned_dataframe(monkeypatch):
    client = make_client()
    sample = [{"PurchaseOrder": "PO1", "CreationDate": "/Date(1690868400000)/", "__metadata": {"uri": "x"}}]
    monkeypatch.setattr(client, "_get_entity_set", lambda *a, **k: sample)

    df = client.get_purchase_orders(days=90)

    assert not df.empty
    assert "__metadata" not in df.columns
    assert pd.api.types.is_datetime64_any_dtype(df["CreationDate"])


def test_date_filter_uses_v2_datetime_literal():
    client = make_client()
    expr = client._date_filter("CreationDate", 90)

    assert expr.startswith("CreationDate ge datetime'")
