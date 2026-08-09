"""
NewsAPI client: searches recent news about a supplier and flags articles
containing negative/risk signals (bankruptcy, strikes, recalls, etc.).

Written against the NewsAPI.org /v2/everything response shape
(articles[].source/title/description/url/publishedAt).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
from loguru import logger

from config import API_KEYS, EXTERNAL_APIS, LOG_DIR

logger.add(
    LOG_DIR / "news_client.log",
    rotation="10 MB",
    retention="14 days",
    level="INFO",
)


class NewsAPIError(Exception):
    """Raised when a call to the news API fails."""


class NewsAPI:
    NEGATIVE_KEYWORDS = [
        "bankruptcy", "bankrupt", "insolvency", "insolvent", "layoffs", "lawsuit",
        "recall", "shutdown", "shut down", "strike", "walkout", "fire", "explosion",
        "investigation", "fraud", "scandal", "breach", "hack", "cyberattack",
        "sanction", "embargo", "tariff", "shortage", "delay", "disruption",
        "closure", "default", "downgrade", "penalty", "fine", "violation",
        "contamination", "safety issue",
    ]

    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: int = 15):
        self.api_key = api_key or API_KEYS["news"]
        if not self.api_key:
            raise NewsAPIError("Missing news API key. Set NEWS_API_KEY in your .env file.")

        self.base_url = (base_url or EXTERNAL_APIS["news_base_url"]).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def search_supplier_news(self, supplier_name: str, days: int = 30) -> pd.DataFrame:
        from_date = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        params = {
            "q": supplier_name,
            "from": from_date,
            "sortBy": "publishedAt",
            "language": "en",
            "apiKey": self.api_key,
        }

        try:
            response = self.session.get(f"{self.base_url}/everything", params=params, timeout=self.timeout)
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            logger.error(f"News search failed for '{supplier_name}': {exc}")
            raise NewsAPIError(f"Failed to fetch news for '{supplier_name}': {exc}") from exc

        try:
            payload = response.json()
        except ValueError as exc:
            logger.error(f"Invalid JSON in news response for '{supplier_name}': {exc}")
            raise NewsAPIError(f"Invalid JSON response for '{supplier_name}'") from exc

        articles = payload.get("articles", [])
        rows = [
            {
                "supplier": supplier_name,
                "source": article.get("source", {}).get("name"),
                "title": article.get("title"),
                "description": article.get("description"),
                "url": article.get("url"),
                "published_at": article.get("publishedAt"),
            }
            for article in articles
        ]

        df = pd.DataFrame(rows)
        if df.empty:
            logger.warning(f"No news articles found for '{supplier_name}' in the last {days} days")
        else:
            df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
            logger.info(f"Fetched {len(df)} articles for '{supplier_name}'")
        return df

    def detect_negative_signals(self, articles_df: pd.DataFrame) -> pd.DataFrame:
        if articles_df.empty:
            return articles_df

        df = articles_df.copy()
        text = (df["title"].fillna("") + " " + df["description"].fillna("")).str.lower()

        def matched_keywords(t: str) -> list[str]:
            return [kw for kw in self.NEGATIVE_KEYWORDS if kw in t]

        df["matched_keywords"] = text.apply(matched_keywords)
        df["is_negative"] = df["matched_keywords"].apply(len) > 0

        negative_count = int(df["is_negative"].sum())
        logger.info(f"Detected {negative_count}/{len(df)} negative-signal articles")
        return df

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "NewsAPI":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


if __name__ == "__main__":
    with NewsAPI() as client:
        articles = client.search_supplier_news("Foxconn", days=30)
        flagged = client.detect_negative_signals(articles)
        logger.info(f"\n{flagged}")
