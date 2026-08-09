"""
FastAPI routes exposing the supply chain anomaly detection pipeline:

- POST /predict      delay probability + risk level for a single PO
- GET  /anomalies     current high-risk POs, scored from the latest SAP data
- POST /root-cause    Claude-generated root cause + mitigation strategies
- GET  /dashboard     model performance metrics (accuracy, ROI, false alarm rate)

Run with: uvicorn api:app --reload
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from config import DASHBOARD_ASSUMPTIONS, LOG_DIR, MODEL_VERSION, PIPELINE, THRESHOLDS
from delay_predictor import DelayPredictor
from feature_engineer import FeatureEngineer
from root_cause_analyzer import RootCauseAnalyzer, RootCauseAnalyzerError

logger.add(
    LOG_DIR / "api.log",
    rotation="10 MB",
    retention="14 days",
    level="INFO",
)


def classify_risk(score: float) -> str:
    """Bucket a 0-1 probability into the same low/medium/high/critical tiers
    used elsewhere in the project (config.THRESHOLDS['disruption_risk_score'])."""
    tiers = THRESHOLDS["disruption_risk_score"]
    if score <= tiers["low"]:
        return "low"
    if score <= tiers["medium"]:
        return "medium"
    if score <= tiers["high"]:
        return "high"
    return "critical"


class RiskLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


# ---------------------------------------------------------------------------
# Pydantic schemas
# ---------------------------------------------------------------------------

class PredictRequest(BaseModel):
    po_id: str = Field(..., description="Purchase order identifier")
    features: dict[str, float] = Field(
        ...,
        description=(
            "Feature name -> value, matching the trained model's feature "
            "columns (see FeatureEngineer.get_feature_columns)."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "po_id": "PO-1001",
                "features": {
                    "delay_days_roll_7d": 4.5,
                    "month": 8,
                    "quarter": 3,
                    "day_of_week": 2,
                    "is_weekend": 0,
                    "supplier_health_score": 0.62,
                    "weather_risk_score": 0.30,
                    "congestion_risk_score": 0.50,
                },
            }
        }
    )


class PredictResponse(BaseModel):
    po_id: str
    delay_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel
    model_version: str


class AnomalyItem(BaseModel):
    po_id: str
    supplier_id: Optional[str] = None
    delay_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel


class AnomaliesResponse(BaseModel):
    generated_at: datetime
    count: int
    anomalies: list[AnomalyItem]


class RootCauseRequest(BaseModel):
    po_id: str = Field(..., description="Purchase order identifier")
    signals: dict[str, float] = Field(
        ...,
        description=(
            "Quantitative risk signals, e.g. delay_rate, avg_delay_days, "
            "weather_risk_score, congestion_risk_score, supplier_health_score, "
            "negative_news_signals."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "po_id": "PO-1001",
                "signals": {
                    "delay_rate": 0.42,
                    "avg_delay_days": 6.5,
                    "weather_risk_score": 0.71,
                    "congestion_risk_score": 0.55,
                    "supplier_health_score": 0.38,
                    "negative_news_signals": 2,
                },
            }
        }
    )


class MitigationStrategy(BaseModel):
    action: str
    rationale: str
    expected_impact: str
    timeframe: str


class RootCauseResponse(BaseModel):
    po_id: str
    risk_level: str
    root_cause: str
    contributing_factors: list[str] = Field(default_factory=list)
    mitigation_strategies: list[MitigationStrategy] = Field(default_factory=list)


class DashboardResponse(BaseModel):
    model_version: str
    trained_at: Optional[str]
    n_samples_evaluated: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc: float
    false_alarm_rate: float
    estimated_roi_usd: float
    assumptions: dict


# ---------------------------------------------------------------------------
# Application state (model + feature pipeline + anomalies cache)
# ---------------------------------------------------------------------------

class AppState:
    def __init__(self):
        self.predictor = DelayPredictor()
        try:
            self.predictor.load_model()
            logger.info(f"Loaded delay prediction model from {self.predictor.model_path}")
        except FileNotFoundError:
            logger.warning(
                "No saved model found; /predict, /anomalies, and /dashboard will "
                "return 503 until a model is trained and saved"
            )

        self.feature_engineer = FeatureEngineer()
        self._root_cause_analyzer: Optional[RootCauseAnalyzer] = None
        self.anomalies_cache: pd.DataFrame = pd.DataFrame()
        self.anomalies_refreshed_at: Optional[datetime] = None

    def get_root_cause_analyzer(self) -> RootCauseAnalyzer:
        if self._root_cause_analyzer is None:
            self._root_cause_analyzer = RootCauseAnalyzer()
        return self._root_cause_analyzer

    def maybe_refresh_anomalies(self) -> None:
        stale = self.anomalies_refreshed_at is None or (
            datetime.now(timezone.utc) - self.anomalies_refreshed_at
            > timedelta(minutes=PIPELINE["refresh_interval_minutes"])
        )
        if stale:
            self.refresh_anomalies()

    def refresh_anomalies(self) -> None:
        """Best-effort refresh: fetches current PO/GR/supplier data from SAP,
        scores it, and updates the cache. Never raises — any failure (missing
        SAP credentials, network error, no trained model) is logged and the
        previous cache is left in place."""
        if self.predictor.model is None or not self.predictor.feature_names:
            logger.warning("No trained model available; skipping anomalies refresh")
            return

        try:
            from sap_client import SAPClient

            with SAPClient() as client:
                po_df = client.get_purchase_orders()
                gr_df = client.get_goods_receipts()
                supplier_df = client.get_supplier_metrics()
        except Exception as exc:
            logger.error(f"Could not refresh anomalies from SAP: {exc}")
            return

        features = self.feature_engineer.build_features(po_df, gr_df, supplier_metrics_df=supplier_df)
        if features.empty:
            logger.warning("No PO features available; anomalies cache left unchanged")
            return

        feature_cols = self.predictor.feature_names
        missing = [c for c in feature_cols if c not in features.columns]
        if missing:
            logger.error(f"Cannot score current POs: model expects columns not present in features: {missing}")
            return

        features = features.copy()
        features["delay_probability"] = self.predictor.predict_proba(features[feature_cols])
        features["risk_level"] = features["delay_probability"].apply(classify_risk)

        self.anomalies_cache = features
        self.anomalies_refreshed_at = datetime.now(timezone.utc)
        n_high_risk = int(features["risk_level"].isin(["high", "critical"]).sum())
        logger.info(f"Anomalies cache refreshed: {len(features)} POs scored, {n_high_risk} high-risk")


_state: Optional[AppState] = None


def get_state() -> AppState:
    global _state
    if _state is None:
        _state = AppState()
    return _state


# ---------------------------------------------------------------------------
# App + routes
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Supply Chain Anomaly Detection API",
    description="Predicts PO delay risk, surfaces current anomalies, and explains root causes via Claude.",
    version=MODEL_VERSION,
)


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, state: AppState = Depends(get_state)) -> PredictResponse:
    if state.predictor.model is None:
        raise HTTPException(
            status_code=503,
            detail="No trained model available. Train and save a DelayPredictor model first.",
        )

    features_df = pd.DataFrame([request.features])
    try:
        proba = float(state.predictor.predict_proba(features_df)[0])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return PredictResponse(
        po_id=request.po_id,
        delay_probability=proba,
        risk_level=RiskLevel(classify_risk(proba)),
        model_version=MODEL_VERSION,
    )


@app.get("/anomalies", response_model=AnomaliesResponse)
def get_anomalies(state: AppState = Depends(get_state)) -> AnomaliesResponse:
    state.maybe_refresh_anomalies()

    df = state.anomalies_cache
    generated_at = state.anomalies_refreshed_at or datetime.now(timezone.utc)

    if df.empty:
        return AnomaliesResponse(generated_at=generated_at, count=0, anomalies=[])

    high_risk = df[df["risk_level"].isin(["high", "critical"])]
    items = [
        AnomalyItem(
            po_id=str(row["po_id"]),
            supplier_id=str(row["supplier_id"]) if pd.notna(row.get("supplier_id")) else None,
            delay_probability=float(row["delay_probability"]),
            risk_level=RiskLevel(row["risk_level"]),
        )
        for _, row in high_risk.iterrows()
    ]
    return AnomaliesResponse(generated_at=generated_at, count=len(items), anomalies=items)


@app.post("/root-cause", response_model=RootCauseResponse)
def root_cause(request: RootCauseRequest, state: AppState = Depends(get_state)) -> RootCauseResponse:
    analyzer = state.get_root_cause_analyzer()
    try:
        result = analyzer.analyze_root_cause(request.po_id, request.signals)
    except RootCauseAnalyzerError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    try:
        return RootCauseResponse(**result)
    except ValidationError as exc:
        raise HTTPException(
            status_code=502, detail=f"Claude returned an unexpected response shape: {exc}"
        ) from exc


@app.get("/dashboard", response_model=DashboardResponse)
def dashboard(state: AppState = Depends(get_state)) -> DashboardResponse:
    metrics = state.predictor.last_metrics
    if not metrics:
        raise HTTPException(
            status_code=503,
            detail="No evaluation metrics available yet. Train a model first.",
        )

    estimated_roi = (
        metrics["tp"] * DASHBOARD_ASSUMPTIONS["avg_disruption_cost_avoided_usd"]
        - metrics["fp"] * DASHBOARD_ASSUMPTIONS["avg_false_alarm_cost_usd"]
    )

    return DashboardResponse(
        model_version=MODEL_VERSION,
        trained_at=state.predictor.trained_at,
        n_samples_evaluated=metrics["n_samples"],
        accuracy=metrics["accuracy"],
        precision=metrics["precision"],
        recall=metrics["recall"],
        f1=metrics["f1"],
        auc=metrics["auc"],
        false_alarm_rate=metrics["false_alarm_rate"],
        estimated_roi_usd=estimated_roi,
        assumptions=DASHBOARD_ASSUMPTIONS,
    )
