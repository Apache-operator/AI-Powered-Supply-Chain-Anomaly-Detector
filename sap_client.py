"""
SAPClient: fetches purchase orders, goods receipts, and supplier metrics
from an SAP S/4HANA OData service and returns clean pandas DataFrames.

Entity set and date-field names below follow the naming convention of SAP's
standard API Business Hub services (API_PURCHASEORDER_PROCESS_SRV,
API_MATERIAL_DOCUMENT_SRV). Actual availability and exact field names depend
on what is activated/exposed in your SAP system — adjust ENTITY_CONFIG to
match your Gateway/OData catalog if names differ.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
import requests
from loguru import logger
from requests.auth import HTTPBasicAuth

from config import LOG_DIR, SAP_CONFIG

logger.add(
    LOG_DIR / "sap_client.log",
    rotation="10 MB",
    retention="14 days",
    level="INFO",
)


class SAPClientError(Exception):
    """Raised when a call to the SAP OData service fails."""


class SAPClient:
    ENTITY_CONFIG = {
        "purchase_orders": {"entity_set": "A_PurchaseOrder", "date_field": "CreationDate"},
        "goods_receipts": {"entity_set": "A_MaterialDocumentHeader", "date_field": "PostingDate"},
        "supplier_metrics": {"entity_set": "A_SupplierEvaluation", "date_field": "EvaluationDate"},
    }

    def __init__(
        self,
        base_url: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        timeout: Optional[int] = None,
        verify_ssl: bool = True,
    ):
        self.base_url = (base_url or SAP_CONFIG["odata_base_url"]).rstrip("/")
        user = user or SAP_CONFIG["user"]
        password = password or SAP_CONFIG["password"]
        if not user or not password:
            raise SAPClientError(
                "SAP credentials missing. Set SAP_USER and SAP_PASSWORD in your .env file."
            )

        self.timeout = timeout or SAP_CONFIG["timeout_seconds"]
        self.verify_ssl = verify_ssl

        self.session = requests.Session()
        self.session.auth = HTTPBasicAuth(user, password)
        self.session.headers.update({"Accept": "application/json"})

    def _date_filter(self, field: str, days: int) -> str:
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)
        return f"{field} ge datetime'{cutoff.strftime('%Y-%m-%dT%H:%M:%S')}'"

    def _get_entity_set(self, entity_set: str, filter_expr: str) -> list[dict]:
        url = f"{self.base_url}/{entity_set}"
        params = {"$filter": filter_expr, "$format": "json"}
        records: list[dict] = []

        while url:
            try:
                response = self.session.get(
                    url,
                    params=params,
                    timeout=self.timeout,
                    verify=self.verify_ssl,
                )
                response.raise_for_status()
            except requests.exceptions.RequestException as exc:
                logger.error(f"Request to SAP entity set '{entity_set}' failed: {exc}")
                raise SAPClientError(f"Failed to fetch '{entity_set}' from SAP: {exc}") from exc

            try:
                payload = response.json()
            except ValueError as exc:
                logger.error(f"Invalid JSON returned for entity set '{entity_set}': {exc}")
                raise SAPClientError(f"Invalid JSON response for '{entity_set}'") from exc

            body = payload.get("d", payload)
            results = body.get("results", body if isinstance(body, list) else [])
            records.extend(results)

            url = body.get("__next")
            params = None  # next-link URL already carries the query params

        return records

    @staticmethod
    def _parse_sap_dates(series: pd.Series) -> pd.Series:
        def parse_one(value):
            if isinstance(value, str) and value.startswith("/Date("):
                millis = int(value.replace("/Date(", "").replace(")/", "").split("+")[0].split("-")[0])
                return pd.Timestamp(millis, unit="ms", tz="UTC")
            return pd.to_datetime(value, errors="coerce", utc=True)

        return series.apply(parse_one)

    def _clean_dataframe(self, df: pd.DataFrame, date_columns: list[str]) -> pd.DataFrame:
        df = df.copy()
        for col in date_columns:
            if col in df.columns:
                df[col] = self._parse_sap_dates(df[col])
        df = df.dropna(axis=1, how="all")
        df = df.drop_duplicates()
        df = df.reset_index(drop=True)
        return df

    def _fetch(self, name: str, days: int) -> pd.DataFrame:
        cfg = self.ENTITY_CONFIG[name]
        entity_set = cfg["entity_set"]
        date_field = cfg["date_field"]

        try:
            filter_expr = self._date_filter(date_field, days)
            records = self._get_entity_set(entity_set, filter_expr)
        except SAPClientError as exc:
            logger.error(f"Could not retrieve '{name}': {exc}")
            return pd.DataFrame()

        if not records:
            logger.warning(f"No records returned for '{name}' in the last {days} days")
            return pd.DataFrame()

        df = pd.DataFrame(records)
        df = df.drop(columns=["__metadata"], errors="ignore")
        df = self._clean_dataframe(df, date_columns=[date_field])
        logger.info(f"Fetched {len(df)} rows for '{name}'")
        return df

    def get_purchase_orders(self, days: int = 90) -> pd.DataFrame:
        return self._fetch("purchase_orders", days)

    def get_goods_receipts(self, days: int = 90) -> pd.DataFrame:
        return self._fetch("goods_receipts", days)

    def get_supplier_metrics(self, days: int = 90) -> pd.DataFrame:
        return self._fetch("supplier_metrics", days)

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "SAPClient":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


if __name__ == "__main__":
    with SAPClient() as client:
        pos = client.get_purchase_orders(days=90)
        grs = client.get_goods_receipts(days=90)
        suppliers = client.get_supplier_metrics(days=90)

        logger.info(f"Purchase orders: {pos.shape}")
        logger.info(f"Goods receipts: {grs.shape}")
        logger.info(f"Supplier metrics: {suppliers.shape}")
