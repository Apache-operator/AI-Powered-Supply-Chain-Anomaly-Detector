"""
FeatureEngineer: turns raw PO/GR data, supplier KPIs, weather, and port
congestion into a single ML-ready feature DataFrame.

Column names across SAP, weather, and shipping sources vary by system
configuration, so every join/aggregation key is resolved from a configurable
candidate list (see DEFAULT_COLUMN_CANDIDATES) rather than hardcoded — pass
`column_candidates` to the constructor to point at whatever your fetched
DataFrames actually contain. Any step whose required columns are missing is
skipped with a logged warning rather than raising, so the pipeline always
returns a usable (if partial) feature set.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
from loguru import logger

from config import LOG_DIR, THRESHOLDS

logger.add(
    LOG_DIR / "feature_engineer.log",
    rotation="10 MB",
    retention="14 days",
    level="INFO",
)

DEFAULT_COLUMN_CANDIDATES = {
    "po_key": ["PurchaseOrder", "PurchaseOrderNumber", "EBELN"],
    "supplier_id": ["Supplier", "SupplierID", "VendorID", "LIFNR"],
    "po_date": ["CreationDate", "PurchaseOrderDate"],
    "expected_delivery_date": ["DeliveryDate", "ScheduleLineDeliveryDate"],
    "gr_key": ["PurchaseOrder", "PurchaseOrderNumber", "EBELN"],
    "receipt_date": ["PostingDate", "DocumentDate"],
}

# KPI name -> (weight, higher_is_better, scale). Values are expected on a
# 0-100 scale (e.g. percentages); adjust `scale` if your metrics differ.
HEALTH_KPI_WEIGHTS = {
    "on_time_delivery_rate": {"weight": 0.35, "higher_is_better": True, "scale": 100},
    "quality_score": {"weight": 0.30, "higher_is_better": True, "scale": 100},
    "price_variance_pct": {"weight": 0.15, "higher_is_better": False, "scale": 100},
    "responsiveness_score": {"weight": 0.20, "higher_is_better": True, "scale": 100},
}

CONGESTION_LEVEL_SCORES = {"low": 0.2, "medium": 0.5, "high": 0.75, "critical": 1.0}
CONGESTION_WAIT_HOURS_CAP = 120.0


class FeatureEngineer:
    def __init__(self, column_candidates: Optional[dict] = None):
        self.column_candidates = {**DEFAULT_COLUMN_CANDIDATES, **(column_candidates or {})}

    @staticmethod
    def _resolve_column(df: pd.DataFrame, candidates: list[str]) -> Optional[str]:
        for name in candidates:
            if name in df.columns:
                return name
        return None

    # ------------------------------------------------------------------
    # 1. Merge PO + GR, calculate delays
    # ------------------------------------------------------------------
    def merge_po_gr(self, po_df: pd.DataFrame, gr_df: pd.DataFrame) -> pd.DataFrame:
        if po_df is None or po_df.empty:
            logger.error("Purchase order DataFrame is empty; cannot build features")
            return pd.DataFrame()

        cand = self.column_candidates
        po = po_df.copy()

        po_key = self._resolve_column(po, cand["po_key"])
        supplier_col = self._resolve_column(po, cand["supplier_id"])
        po_date_col = self._resolve_column(po, cand["po_date"])
        expected_col = self._resolve_column(po, cand["expected_delivery_date"])

        if supplier_col is None:
            logger.warning(f"No supplier id column found among {cand['supplier_id']}; supplier-level features unavailable")
        if po_date_col is None:
            logger.warning(f"No PO date column found among {cand['po_date']}; seasonality/lag features unavailable")

        po["po_id"] = po[po_key] if po_key else pd.NA
        po["supplier_id"] = po[supplier_col] if supplier_col else pd.NA
        po["po_date"] = pd.to_datetime(po[po_date_col], errors="coerce") if po_date_col else pd.NaT
        po["expected_delivery_date"] = (
            pd.to_datetime(po[expected_col], errors="coerce") if expected_col else po["po_date"]
        )

        if gr_df is None or gr_df.empty or po_key is None:
            logger.warning("Goods receipt data unavailable or PO key missing; delay_days set to NaN")
            po["receipt_date"] = pd.NaT
            po["delay_days"] = pd.NA
            po["is_delayed"] = pd.NA
            return po

        gr = gr_df.copy()
        gr_key = self._resolve_column(gr, cand["gr_key"])
        receipt_col = self._resolve_column(gr, cand["receipt_date"])

        if gr_key is None or receipt_col is None:
            logger.warning("Goods receipt key/date column not found; delay_days set to NaN")
            po["receipt_date"] = pd.NaT
            po["delay_days"] = pd.NA
            po["is_delayed"] = pd.NA
            return po

        gr["receipt_date"] = pd.to_datetime(gr[receipt_col], errors="coerce")
        # Multiple goods receipts can exist per PO (partial deliveries); use
        # the earliest one as the point the delay clock stops.
        gr_earliest = gr.groupby(gr_key, as_index=False)["receipt_date"].min()

        merged = po.merge(gr_earliest, left_on=po_key, right_on=gr_key, how="left", suffixes=("", "_gr"))
        merged["delay_days"] = (merged["receipt_date"] - merged["expected_delivery_date"]).dt.days
        merged["is_delayed"] = merged["delay_days"] > THRESHOLDS["delay_tolerance_days"]

        open_pos = int(merged["receipt_date"].isna().sum())
        if open_pos:
            logger.info(f"{open_pos} purchase orders have no matching goods receipt yet (still open)")

        if merged["delay_days"].notna().any():
            logger.info(f"Merged PO/GR: {len(merged)} rows, avg delay {merged['delay_days'].mean():.2f} days")
        else:
            logger.warning("Merged PO/GR but no delay values could be computed (missing dates)")

        return merged

    # ------------------------------------------------------------------
    # 2. Lag / rolling-average features
    # ------------------------------------------------------------------
    def add_lag_features(
        self,
        df: pd.DataFrame,
        value_col: str = "delay_days",
        date_col: str = "po_date",
        group_col: str = "supplier_id",
        windows: tuple[int, ...] = (3, 7, 14),
    ) -> pd.DataFrame:
        if df.empty:
            return df

        if value_col not in df.columns or df[value_col].isna().all():
            logger.warning(f"'{value_col}' unavailable; skipping lag features")
            for w in windows:
                df[f"{value_col}_roll_{w}d"] = pd.NA
            return df

        if date_col not in df.columns or df[date_col].isna().all():
            logger.warning(f"'{date_col}' unavailable; skipping lag features")
            for w in windows:
                df[f"{value_col}_roll_{w}d"] = pd.NA
            return df

        df = df.copy()
        df["_dt"] = pd.to_datetime(df[date_col], errors="coerce")
        for w in windows:
            df[f"{value_col}_roll_{w}d"] = pd.NA

        has_group = group_col in df.columns and df[group_col].notna().any()
        if not has_group:
            logger.warning(f"'{group_col}' unavailable; computing rolling averages across all rows, not per-supplier")

        # Roll per group using an explicit index-label join rather than
        # groupby().apply() — apply() drops the grouping column (pandas 3.0)
        # and reorders rows group-by-group, which would silently misalign
        # values back onto the original frame.
        groups = df.groupby(group_col).groups if has_group else {"_all": df.index}
        for _, row_labels in groups.items():
            sub = df.loc[row_labels].dropna(subset=["_dt"]).sort_values("_dt")
            if sub.empty:
                continue
            for w in windows:
                rolled = sub.rolling(f"{w}D", on="_dt", min_periods=1)[value_col].mean()
                df.loc[sub.index, f"{value_col}_roll_{w}d"] = rolled.values

        df = df.drop(columns=["_dt"]).reset_index(drop=True)
        logger.info(f"Added rolling average features for windows {windows}")
        return df

    # ------------------------------------------------------------------
    # 3. Seasonality features
    # ------------------------------------------------------------------
    def add_seasonality_features(self, df: pd.DataFrame, date_col: str = "po_date") -> pd.DataFrame:
        if df.empty:
            return df
        if date_col not in df.columns:
            logger.warning(f"Date column '{date_col}' not found; skipping seasonality features")
            return df

        df = df.copy()
        dt = pd.to_datetime(df[date_col], errors="coerce")
        df["month"] = dt.dt.month
        df["quarter"] = dt.dt.quarter
        df["day_of_week"] = dt.dt.dayofweek
        df["is_weekend"] = df["day_of_week"].isin([5, 6])

        n_missing = int(dt.isna().sum())
        if n_missing:
            logger.warning(f"{n_missing} rows have invalid/missing '{date_col}'; seasonality features are NaN there")
        return df

    # ------------------------------------------------------------------
    # 4. Supplier health score (weighted KPIs)
    # ------------------------------------------------------------------
    def calculate_supplier_health_score(
        self, supplier_df: pd.DataFrame, supplier_id_col: Optional[str] = None
    ) -> pd.DataFrame:
        if supplier_df is None or supplier_df.empty:
            logger.warning("Supplier metrics DataFrame is empty; cannot calculate health score")
            return pd.DataFrame(columns=["supplier_id", "supplier_health_score"])

        id_col = supplier_id_col or self._resolve_column(supplier_df, self.column_candidates["supplier_id"])
        if id_col is None:
            logger.error("No supplier id column found in supplier metrics; cannot calculate health score")
            return pd.DataFrame(columns=["supplier_id", "supplier_health_score"])

        present = [k for k in HEALTH_KPI_WEIGHTS if k in supplier_df.columns]
        missing = [k for k in HEALTH_KPI_WEIGHTS if k not in present]
        if missing:
            logger.warning(f"Supplier KPI columns missing, excluding from health score: {missing}")
        if not present:
            logger.error("No known supplier KPI columns found; defaulting health score to neutral 0.5")
            out = supplier_df[[id_col]].rename(columns={id_col: "supplier_id"}).copy()
            out["supplier_health_score"] = 0.5
            return out

        total_weight = sum(HEALTH_KPI_WEIGHTS[k]["weight"] for k in present)
        score = pd.Series(0.0, index=supplier_df.index)

        for kpi in present:
            cfg = HEALTH_KPI_WEIGHTS[kpi]
            col = supplier_df[kpi]
            n_missing = int(col.isna().sum())
            if n_missing:
                logger.info(f"Imputing {n_missing} missing '{kpi}' values with column median")
            filled = col.fillna(col.median())
            normalized = (filled / cfg["scale"]).clip(0, 1)
            if not cfg["higher_is_better"]:
                normalized = 1 - normalized
            score += normalized * (cfg["weight"] / total_weight)

        out = supplier_df[[id_col]].rename(columns={id_col: "supplier_id"}).copy()
        out["supplier_health_score"] = score.clip(0, 1)
        logger.info(f"Calculated supplier health scores using KPIs: {present}")
        return out

    # ------------------------------------------------------------------
    # 5. Weather + port congestion risk
    # ------------------------------------------------------------------
    @staticmethod
    def _congestion_risk_score(congestion_df: pd.DataFrame) -> pd.Series:
        if "avg_wait_time_hours" in congestion_df.columns:
            return (congestion_df["avg_wait_time_hours"].fillna(0) / CONGESTION_WAIT_HOURS_CAP).clip(0, 1)
        if "congestion_level" in congestion_df.columns:
            return congestion_df["congestion_level"].str.lower().map(CONGESTION_LEVEL_SCORES).fillna(0.5)
        logger.warning("Congestion data has neither 'avg_wait_time_hours' nor 'congestion_level'; risk set to NaN")
        return pd.Series(pd.NA, index=congestion_df.index)

    def merge_external_risk(
        self,
        df: pd.DataFrame,
        date_col: str = "po_date",
        weather_df: Optional[pd.DataFrame] = None,
        congestion_df: Optional[pd.DataFrame] = None,
        supplier_location_map: Optional[dict] = None,
        supplier_port_map: Optional[dict] = None,
        supplier_id_col: str = "supplier_id",
    ) -> pd.DataFrame:
        if df.empty:
            return df

        df = df.copy()
        df["_join_date"] = pd.to_datetime(df[date_col], errors="coerce").dt.date

        # --- weather risk ---
        if weather_df is not None and not weather_df.empty and "risk_score" in weather_df.columns:
            weather = weather_df.copy()
            weather["_join_date"] = pd.to_datetime(weather["date"], errors="coerce").dt.date

            if supplier_location_map and supplier_id_col in df.columns:
                df["_location"] = df[supplier_id_col].map(supplier_location_map)
                lookup = weather.groupby(["location", "_join_date"], as_index=False)["risk_score"].mean()
                df = df.merge(
                    lookup.rename(columns={"location": "_location", "risk_score": "weather_risk_score"}),
                    on=["_location", "_join_date"],
                    how="left",
                )
                df = df.drop(columns=["_location"])
            else:
                logger.warning("No supplier_location_map provided; applying a global daily-average weather risk")
                daily_avg = weather.groupby("_join_date", as_index=False)["risk_score"].mean()
                df = df.merge(
                    daily_avg.rename(columns={"risk_score": "weather_risk_score"}), on="_join_date", how="left"
                )

            df["weather_risk_score"] = df["weather_risk_score"].fillna(0.0)
        else:
            logger.warning("No weather data provided; weather_risk_score defaulted to 0.0")
            df["weather_risk_score"] = 0.0

        # --- port congestion risk ---
        if congestion_df is not None and not congestion_df.empty:
            congestion = congestion_df.copy()
            congestion["congestion_risk_score"] = self._congestion_risk_score(congestion)
            congestion["_join_date"] = pd.to_datetime(congestion["as_of"], errors="coerce").dt.date

            if supplier_port_map and supplier_id_col in df.columns:
                df["_port"] = df[supplier_id_col].map(supplier_port_map)
                lookup = congestion.groupby(["port_code", "_join_date"], as_index=False)["congestion_risk_score"].mean()
                df = df.merge(
                    lookup.rename(columns={"port_code": "_port"}),
                    on=["_port", "_join_date"],
                    how="left",
                )
                df = df.drop(columns=["_port"])
            else:
                logger.warning("No supplier_port_map provided; applying a global daily-average congestion risk")
                daily_avg = congestion.groupby("_join_date", as_index=False)["congestion_risk_score"].mean()
                df = df.merge(daily_avg, on="_join_date", how="left")

            df["congestion_risk_score"] = df["congestion_risk_score"].fillna(0.0)
        else:
            logger.warning("No port congestion data provided; congestion_risk_score defaulted to 0.0")
            df["congestion_risk_score"] = 0.0

        return df.drop(columns=["_join_date"])

    # ------------------------------------------------------------------
    # 6. Orchestrator
    # ------------------------------------------------------------------
    def build_features(
        self,
        po_df: pd.DataFrame,
        gr_df: pd.DataFrame,
        supplier_metrics_df: Optional[pd.DataFrame] = None,
        weather_df: Optional[pd.DataFrame] = None,
        congestion_df: Optional[pd.DataFrame] = None,
        supplier_location_map: Optional[dict] = None,
        supplier_port_map: Optional[dict] = None,
    ) -> pd.DataFrame:
        logger.info("Starting feature engineering pipeline")

        features = self.merge_po_gr(po_df, gr_df)
        if features.empty:
            logger.error("Feature engineering aborted: no usable purchase order data")
            return features

        features = self.add_seasonality_features(features, date_col="po_date")
        features = self.add_lag_features(features, value_col="delay_days", date_col="po_date", group_col="supplier_id")

        if supplier_metrics_df is not None and not supplier_metrics_df.empty:
            health = self.calculate_supplier_health_score(supplier_metrics_df)
            features = features.merge(health, on="supplier_id", how="left")
            if features["supplier_health_score"].notna().any():
                features["supplier_health_score"] = features["supplier_health_score"].fillna(
                    features["supplier_health_score"].median()
                )
            else:
                features["supplier_health_score"] = 0.5
        else:
            logger.warning("No supplier metrics provided; supplier_health_score defaulted to neutral 0.5")
            features["supplier_health_score"] = 0.5

        features = self.merge_external_risk(
            features,
            date_col="po_date",
            weather_df=weather_df,
            congestion_df=congestion_df,
            supplier_location_map=supplier_location_map,
            supplier_port_map=supplier_port_map,
        )

        features = features.dropna(axis=1, how="all").drop_duplicates().reset_index(drop=True)
        logger.info(f"Feature engineering complete: {features.shape[0]} rows x {features.shape[1]} columns")
        return features

    @staticmethod
    def get_feature_columns(features: pd.DataFrame) -> list[str]:
        """Numeric columns suitable to feed directly into an ML model (excludes ids/dates)."""
        exclude_prefixes = ("po_id", "po_date", "expected_delivery_date", "receipt_date", "supplier_id")
        return [
            col
            for col in features.select_dtypes(include=["number", "bool"]).columns
            if not col.startswith(exclude_prefixes)
        ]


if __name__ == "__main__":
    engineer = FeatureEngineer()

    po_df = pd.DataFrame(
        {
            "PurchaseOrder": ["PO1", "PO2", "PO3"],
            "Supplier": ["SUP-A", "SUP-A", "SUP-B"],
            "CreationDate": pd.to_datetime(["2026-05-01", "2026-05-10", "2026-06-01"]),
            "DeliveryDate": pd.to_datetime(["2026-05-08", "2026-05-17", "2026-06-08"]),
        }
    )
    gr_df = pd.DataFrame(
        {
            "PurchaseOrder": ["PO1", "PO2"],
            "PostingDate": pd.to_datetime(["2026-05-09", "2026-05-16"]),
        }
    )
    supplier_metrics_df = pd.DataFrame(
        {
            "Supplier": ["SUP-A", "SUP-B"],
            "on_time_delivery_rate": [88.0, 71.5],
            "quality_score": [95.0, 80.0],
        }
    )

    result = engineer.build_features(po_df, gr_df, supplier_metrics_df=supplier_metrics_df)
    logger.info(f"\n{result}")
