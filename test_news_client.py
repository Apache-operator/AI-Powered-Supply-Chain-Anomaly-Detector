import pandas as pd
import pytest
import requests

from news_client import NewsAPI, NewsAPIError
from testing_utils import FakeResponse


def make_client(**overrides):
    kwargs = dict(api_key="test-key", base_url="https://news.test/v2", timeout=5)
    kwargs.update(overrides)
    return NewsAPI(**kwargs)


SAMPLE_PAYLOAD = {
    "articles": [
        {
            "source": {"name": "Reuters"},
            "title": "Foxconn plant hit by fire, production halted",
            "description": "A fire broke out overnight.",
            "url": "https://example.com/1",
            "publishedAt": "2026-08-01T10:00:00Z",
        },
        {
            "source": {"name": "Bloomberg"},
            "title": "Foxconn opens new campus",
            "description": "Expansion continues as planned.",
            "url": "https://example.com/2",
            "publishedAt": "2026-08-02T10:00:00Z",
        },
    ]
}


def test_missing_api_key_raises():
    with pytest.raises(NewsAPIError):
        NewsAPI(api_key="", base_url="https://news.test/v2")


def test_search_supplier_news_parses_articles(monkeypatch):
    client = make_client()
    monkeypatch.setattr(client.session, "get", lambda *a, **k: FakeResponse(SAMPLE_PAYLOAD))

    df = client.search_supplier_news("Foxconn", days=30)

    assert len(df) == 2
    assert set(df["supplier"]) == {"Foxconn"}
    assert pd.api.types.is_datetime64_any_dtype(df["published_at"])


def test_search_supplier_news_raises_on_request_exception(monkeypatch):
    client = make_client()

    def fake_get(*a, **k):
        raise requests.exceptions.ConnectionError("down")

    monkeypatch.setattr(client.session, "get", fake_get)

    with pytest.raises(NewsAPIError):
        client.search_supplier_news("Foxconn")


def test_search_supplier_news_raises_on_bad_json(monkeypatch):
    client = make_client()

    class BadJson(FakeResponse):
        def json(self):
            raise ValueError("bad json")

    monkeypatch.setattr(client.session, "get", lambda *a, **k: BadJson({}))

    with pytest.raises(NewsAPIError):
        client.search_supplier_news("Foxconn")


def test_search_supplier_news_returns_empty_df_when_no_articles(monkeypatch):
    client = make_client()
    monkeypatch.setattr(client.session, "get", lambda *a, **k: FakeResponse({"articles": []}))

    df = client.search_supplier_news("Foxconn")

    assert df.empty


def test_detect_negative_signals_flags_matching_keywords():
    client = make_client()
    df = pd.DataFrame(
        {
            "title": ["Foxconn plant hit by fire, production halted", "Foxconn opens new campus"],
            "description": ["A fire broke out overnight.", "Expansion continues as planned."],
        }
    )

    flagged = client.detect_negative_signals(df)

    assert flagged.loc[0, "is_negative"] is True or bool(flagged.loc[0, "is_negative"]) is True
    assert "fire" in flagged.loc[0, "matched_keywords"]
    assert bool(flagged.loc[1, "is_negative"]) is False
    assert flagged.loc[1, "matched_keywords"] == []


def test_detect_negative_signals_handles_empty_dataframe():
    client = make_client()
    result = client.detect_negative_signals(pd.DataFrame())
    assert result.empty


def test_detect_negative_signals_handles_missing_description():
    client = make_client()
    df = pd.DataFrame({"title": ["Supplier files for bankruptcy"], "description": [None]})

    flagged = client.detect_negative_signals(df)

    assert bool(flagged.loc[0, "is_negative"]) is True
    assert "bankruptcy" in flagged.loc[0, "matched_keywords"]
