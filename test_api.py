import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import app, get_state
from config import DASHBOARD_ASSUMPTIONS
from delay_predictor import DelayPredictor

FAST_PARAMS = {"n_estimators": 30, "max_depth": 3, "early_stopping_rounds": 5}


class FakeAppState:
    """Duck-typed stand-in for api.AppState exposing only what /predict and
    /dashboard touch, so tests don't depend on real files, models, or SAP/
    Claude credentials on disk."""

    def __init__(self, predictor: DelayPredictor):
        self.predictor = predictor


@pytest.fixture
def make_dataset():
    def _make(n=200, seed=0):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(
            {
                "delay_days_roll_7d": rng.normal(2, 2, n),
                "supplier_health_score": rng.uniform(0, 1, n),
                "weather_risk_score": rng.uniform(0, 1, n),
                "congestion_risk_score": rng.uniform(0, 1, n),
                "month": rng.integers(1, 13, n),
            }
        )
        risk = (
            0.4 * X["weather_risk_score"]
            + 0.4 * X["congestion_risk_score"]
            - 0.2 * X["supplier_health_score"]
        )
        y = pd.Series((risk + rng.normal(0, 0.05, n) > 0.35).astype(int))
        return X, y

    return _make


@pytest.fixture
def trained_predictor(make_dataset):
    X, y = make_dataset()
    predictor = DelayPredictor(params=FAST_PARAMS)
    predictor.train(X, y)
    return predictor


@pytest.fixture
def api_client(trained_predictor):
    """TestClient wired to a trained (but not persisted-to-disk) predictor."""
    app.dependency_overrides[get_state] = lambda: FakeAppState(trained_predictor)
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _valid_features(predictor: DelayPredictor) -> dict:
    return {name: 0.5 for name in predictor.feature_names}


# ---------------------------------------------------------------------------
# 5a. POST /predict
# ---------------------------------------------------------------------------

def test_predict_returns_valid_response(api_client, trained_predictor):
    response = api_client.post(
        "/predict",
        json={"po_id": "PO-1001", "features": _valid_features(trained_predictor)},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["po_id"] == "PO-1001"
    assert 0.0 <= data["delay_probability"] <= 1.0
    assert data["risk_level"] in {"low", "medium", "high", "critical"}
    assert data["model_version"]


def test_predict_risk_level_is_consistent_with_probability(api_client, trained_predictor):
    from config import THRESHOLDS

    response = api_client.post(
        "/predict",
        json={"po_id": "PO-1002", "features": _valid_features(trained_predictor)},
    )
    data = response.json()

    tiers = THRESHOLDS["disruption_risk_score"]
    proba = data["delay_probability"]
    expected = (
        "low" if proba <= tiers["low"]
        else "medium" if proba <= tiers["medium"]
        else "high" if proba <= tiers["high"]
        else "critical"
    )
    assert data["risk_level"] == expected


def test_predict_missing_feature_columns_returns_422(api_client, trained_predictor):
    incomplete_features = {trained_predictor.feature_names[0]: 0.5}

    response = api_client.post(
        "/predict", json={"po_id": "PO-1003", "features": incomplete_features}
    )

    assert response.status_code == 422
    assert "missing columns" in response.json()["detail"].lower()


def test_predict_returns_503_when_no_model_is_loaded():
    untrained_predictor = DelayPredictor(params=FAST_PARAMS)
    app.dependency_overrides[get_state] = lambda: FakeAppState(untrained_predictor)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/predict", json={"po_id": "PO-1004", "features": {"x": 1.0}}
            )
            assert response.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_predict_rejects_non_numeric_feature_values(api_client):
    response = api_client.post(
        "/predict",
        json={"po_id": "PO-1005", "features": {"delay_days_roll_7d": "not-a-number"}},
    )
    assert response.status_code == 422


def test_predict_requires_po_id_and_features(api_client):
    response = api_client.post("/predict", json={})
    assert response.status_code == 422


def test_predict_extra_unrecognized_features_are_tolerated(api_client, trained_predictor):
    features = _valid_features(trained_predictor)
    features["some_future_signal_not_yet_used_by_the_model"] = 42.0

    response = api_client.post(
        "/predict", json={"po_id": "PO-1006", "features": features}
    )

    assert response.status_code == 200


# ---------------------------------------------------------------------------
# 5b. GET /dashboard
# ---------------------------------------------------------------------------

def test_dashboard_returns_metrics_for_trained_model(api_client, trained_predictor):
    response = api_client.get("/dashboard")

    assert response.status_code == 200
    data = response.json()
    for key in ("accuracy", "precision", "recall", "f1", "auc", "false_alarm_rate"):
        assert 0.0 <= data[key] <= 1.0
    assert data["n_samples_evaluated"] == trained_predictor.last_metrics["n_samples"]
    assert data["model_version"]
    assert data["trained_at"] == trained_predictor.trained_at


def test_dashboard_roi_matches_confusion_matrix_and_assumptions(api_client, trained_predictor):
    response = api_client.get("/dashboard")
    data = response.json()

    metrics = trained_predictor.last_metrics
    expected_roi = (
        metrics["tp"] * DASHBOARD_ASSUMPTIONS["avg_disruption_cost_avoided_usd"]
        - metrics["fp"] * DASHBOARD_ASSUMPTIONS["avg_false_alarm_cost_usd"]
    )

    assert data["estimated_roi_usd"] == pytest.approx(expected_roi)
    assert data["assumptions"] == DASHBOARD_ASSUMPTIONS


def test_dashboard_returns_503_when_no_metrics_available():
    untrained_predictor = DelayPredictor(params=FAST_PARAMS)  # never trained/evaluated
    app.dependency_overrides[get_state] = lambda: FakeAppState(untrained_predictor)
    try:
        with TestClient(app) as client:
            response = client.get("/dashboard")
            assert response.status_code == 503
    finally:
        app.dependency_overrides.clear()
