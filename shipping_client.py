"""
ShippingAPI client: fetches port congestion and carrier on-time-performance
(OTP) data for use as supply-chain disruption signals.

Written against a generic REST vendor shape (per-resource GET with a Bearer
token, e.g. Project44 / FourKites / MarineTraffic style APIs). Exact endpoint
paths and field names vary by vendor — adjust `_get_port_congestion` /
`_get_carrier_otp` to match whichever provider you integrate.
"""

from __future__ import annotations

import pandas as pd
import requests
from loguru import logger

from config import API_KEYS, EXTERNAL_APIS, LOG_DIR

logger.add(
    LOG_DIR / "shipping_client.log",
    rotation="10 MB",
    retention="14 days",
    level="INFO",
)


class ShippingAPIError(Exception):
    """Raised when a call to the shipping API fails."""


class ShippingAPI:
    def __init__(self, api_key: str | None = None, base_url: str | None = None, timeout: int = 15):
        self.api_key = api_key or API_KEYS["logistics_tracking"]
        if not self.api_key:
            raise ShippingAPIError("Missing shipping API key. Set LOGISTICS_API_KEY in your .env file.")

        self.base_url = (base_url or EXTERNAL_APIS["shipping_base_url"]).rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {self.api_key}", "Accept": "application/json"})

    def _get(self, path: str) -> dict:
        try:
            response = self.session.get(f"{self.base_url}/{path}", timeout=self.timeout)
            response.raise_for_status()
        except requests.exceptions.RequestException as exc:
            raise ShippingAPIError(f"Request to '{path}' failed: {exc}") from exc

        try:
            return response.json()
        except ValueError as exc:
            raise ShippingAPIError(f"Invalid JSON response from '{path}'") from exc

    def get_port_congestion(self, port_codes: list[str]) -> pd.DataFrame:
        rows = []
        for code in port_codes:
            try:
                data = self._get(f"ports/{code}/congestion")
            except ShippingAPIError as exc:
                logger.warning(f"Skipping port '{code}': {exc}")
                continue

            rows.append(
                {
                    "port_code": code,
                    "port_name": data.get("port_name"),
                    "congestion_level": data.get("congestion_level"),
                    "avg_wait_time_hours": data.get("avg_wait_time_hours"),
                    "vessels_waiting": data.get("vessels_waiting"),
                    "as_of": data.get("as_of"),
                }
            )

        df = pd.DataFrame(rows)
        if df.empty:
            logger.warning(f"No port congestion data retrieved for {port_codes}")
        else:
            df["as_of"] = pd.to_datetime(df["as_of"], errors="coerce", utc=True)
            logger.info(f"Fetched congestion data for {len(df)}/{len(port_codes)} ports")
        return df

    def get_carrier_otp(self, carriers: list[str], period: str = "last_30_days") -> pd.DataFrame:
        rows = []
        for carrier in carriers:
            try:
                data = self._get(f"carriers/{carrier}/otp?period={period}")
            except ShippingAPIError as exc:
                logger.warning(f"Skipping carrier '{carrier}': {exc}")
                continue

            rows.append(
                {
                    "carrier": carrier,
                    "otp_percentage": data.get("otp_percentage"),
                    "on_time_shipments": data.get("on_time_shipments"),
                    "total_shipments": data.get("total_shipments"),
                    "period": period,
                    "as_of": data.get("as_of"),
                }
            )

        df = pd.DataFrame(rows)
        if df.empty:
            logger.warning(f"No carrier OTP data retrieved for {carriers}")
        else:
            df["as_of"] = pd.to_datetime(df["as_of"], errors="coerce", utc=True)
            logger.info(f"Fetched OTP data for {len(df)}/{len(carriers)} carriers")
        return df

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "ShippingAPI":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


if __name__ == "__main__":
    with ShippingAPI() as client:
        congestion = client.get_port_congestion(["CNSHA", "USLAX", "NLRTM"])
        otp = client.get_carrier_otp(["maersk", "msc", "cosco"])
        logger.info(f"Congestion:\n{congestion}")
        logger.info(f"OTP:\n{otp}")
