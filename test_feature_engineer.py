import pandas as pd
import pytest

from feature_engineer import FeatureEngineer
from config import THRESHOLDS


@pytest.fixture
def engineer():
    return FeatureEngineer()


@pytest.fixture
def po_df():
    return pd.DataFrame(
        {
            "PurchaseOrder": ["PO1", "PO2", "PO3", "PO4"],
            "Supplier": ["SUP-A", "SUP-A", "SUP-A", "SUP-B"],
            "CreationDate": pd.to_datetime(["2026-05-01", "2026-05-05", "2026-05-12", "2026-06-01"]),
            "DeliveryDate": pd.to_datetime(["2026-05-08", "2026-05-12", "2026-05-19", "2026-06-08"]),
        }
    )


@pytest.fixture
def gr_df():
    return pd.DataFrame(
        {
            "PurchaseOrder": ["PO1", "PO2", "PO3"],
            "PostingDate": pd.to_datetime(["2026-05-09", "2026-05-20", "2026-05-19"]),
        }
    )


@pytest.fixture
def supplier_metrics_df():
    return pd.DataFrame(
        {
            "Supplier": ["SUP-A", "SUP-B"],
            "on_time_delivery_rate": [88.0, 71.5],
            "quality_score": [95.0, 80.0],
        }
    )


# ---------------------------------------------------------------------------
# merge_po_gr
# ---------------------------------------------------------------------------

def test_merge_po_gr_computes_expected_delay_days(engineer, po_df, gr_df):
    merged = engineer.merge_po_gr(po_df, gr_df)

    delays = dict(zip(merged["PurchaseOrder"], merged["delay_days"]))
    assert delays["PO1"] == 1  # expected 05-08, received 05-09
    assert delays["PO2"] == 8  # expected 05-12, received 05-20
    assert delays["PO3"] == 0  # expected 05-19, received 05-19
    assert pd.isna(delays["PO4"])  # no matching GR yet


def test_merge_po_gr_is_delayed_uses_config_tolerance(engineer, po_df, gr_df):
    merged = engineer.merge_po_gr(po_df, gr_df)
    tolerance = THRESHOLDS["delay_tolerance_days"]

    row = merged[merged["PurchaseOrder"] == "PO2"].iloc[0]
    assert row["is_delayed"] == (row["delay_days"] > tolerance)


def test_merge_po_gr_handles_empty_gr_dataframe(engineer, po_df):
    merged = engineer.merge_po_gr(po_df, pd.DataFrame())

    assert len(merged) == len(po_df)
    assert merged["delay_days"].isna().all()


def test_merge_po_gr_handles_empty_po_dataframe(engineer, gr_df):
    result = engineer.merge_po_gr(pd.DataFrame(), gr_df)
    assert result.empty


def test_merge_po_gr_creates_canonical_po_id_column(engineer, po_df, gr_df):
    merged = engineer.merge_po_gr(po_df, gr_df)
    assert list(merged["po_id"]) == list(po_df["PurchaseOrder"])


def test_merge_po_gr_uses_earliest_receipt_for_partial_deliveries(engineer):
    po = pd.DataFrame(
        {
            "PurchaseOrder": ["PO1"],
            "Supplier": ["SUP-A"],
            "CreationDate": pd.to_datetime(["2026-05-01"]),
            "DeliveryDate": pd.to_datetime(["2026-05-08"]),
        }
    )
    gr = pd.DataFrame(
        {
            "PurchaseOrder": ["PO1", "PO1"],
            "PostingDate": pd.to_datetime(["2026-05-10", "2026-05-09"]),
        }
    )

    merged = engineer.merge_po_gr(po, gr)

    assert merged.loc[0, "delay_days"] == 1  # earliest of the two receipts


# ---------------------------------------------------------------------------
# add_lag_features
# ---------------------------------------------------------------------------

def test_add_lag_features_computes_correct_rolling_averages(engineer, po_df, gr_df):
    merged = engineer.merge_po_gr(po_df, gr_df)
    result = engineer.add_lag_features(merged, value_col="delay_days", date_col="po_date", group_col="supplier_id")

    by_po = result.set_index("PurchaseOrder")
    assert by_po.loc["PO1", "delay_days_roll_3d"] == pytest.approx(1.0)
    assert by_po.loc["PO2", "delay_days_roll_3d"] == pytest.approx(8.0)
    assert by_po.loc["PO2", "delay_days_roll_7d"] == pytest.approx(4.5)  # (1 + 8) / 2, PO1 is 4 days earlier
    assert by_po.loc["PO3", "delay_days_roll_14d"] == pytest.approx(3.0)  # (1 + 8 + 0) / 3


def test_add_lag_features_does_not_mix_suppliers(engineer, po_df, gr_df):
    merged = engineer.merge_po_gr(po_df, gr_df)
    result = engineer.add_lag_features(merged, value_col="delay_days", date_col="po_date", group_col="supplier_id")

    po4 = result[result["PurchaseOrder"] == "PO4"].iloc[0]
    # PO4 belongs to SUP-B with no delay data of its own; SUP-A's values must not leak in.
    assert pd.isna(po4["delay_days_roll_14d"])


def test_add_lag_features_falls_back_to_ungrouped_when_group_col_missing(engineer):
    df = pd.DataFrame(
        {
            "po_date": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "delay_days": [2.0, 4.0],
        }
    )
    result = engineer.add_lag_features(df, value_col="delay_days", date_col="po_date", group_col="supplier_id")

    assert "delay_days_roll_3d" in result.columns
    assert not result["delay_days_roll_3d"].isna().all()


def test_add_lag_features_handles_missing_value_column(engineer):
    df = pd.DataFrame({"po_date": pd.to_datetime(["2026-01-01"]), "supplier_id": ["SUP-A"]})
    result = engineer.add_lag_features(df, value_col="delay_days", date_col="po_date", group_col="supplier_id")

    assert result["delay_days_roll_3d"].isna().all()


# ---------------------------------------------------------------------------
# add_seasonality_features
# ---------------------------------------------------------------------------

def test_add_seasonality_features_computes_expected_calendar_fields(engineer):
    df = pd.DataFrame({"po_date": pd.to_datetime(["2026-08-08"])})  # a Saturday

    result = engineer.add_seasonality_features(df, date_col="po_date")

    assert result.loc[0, "month"] == 8
    assert result.loc[0, "quarter"] == 3
    assert result.loc[0, "day_of_week"] == 5
    assert bool(result.loc[0, "is_weekend"]) is True


def test_add_seasonality_features_skips_when_date_col_missing(engineer):
    df = pd.DataFrame({"other": [1, 2]})
    result = engineer.add_seasonality_features(df, date_col="po_date")
    assert "month" not in result.columns


# ---------------------------------------------------------------------------
# calculate_supplier_health_score
# ---------------------------------------------------------------------------

def test_calculate_supplier_health_score_weighted_average(engineer, supplier_metrics_df):
    result = engineer.calculate_supplier_health_score(supplier_metrics_df)

    # Only on_time_delivery_rate (0.35) and quality_score (0.30) are present,
    # so weights are renormalized to sum to 1 over those two.
    total_weight = 0.35 + 0.30
    sup_a = result[result["supplier_id"] == "SUP-A"].iloc[0]
    expected = (0.88 * 0.35 + 0.95 * 0.30) / total_weight
    assert sup_a["supplier_health_score"] == pytest.approx(expected)


def test_calculate_supplier_health_score_returns_empty_for_empty_input(engineer):
    result = engineer.calculate_supplier_health_score(pd.DataFrame())
    assert result.empty


def test_calculate_supplier_health_score_defaults_neutral_when_no_kpis_found(engineer):
    df = pd.DataFrame({"Supplier": ["SUP-A"], "unrelated_col": [1]})
    result = engineer.calculate_supplier_health_score(df)

    assert result.loc[0, "supplier_health_score"] == 0.5


def test_calculate_supplier_health_score_imputes_missing_kpi_values(engineer):
    df = pd.DataFrame({"Supplier": ["SUP-A", "SUP-B"], "quality_score": [90.0, None]})
    result = engineer.calculate_supplier_health_score(df)

    assert result["supplier_health_score"].notna().all()


# ---------------------------------------------------------------------------
# merge_external_risk
# ---------------------------------------------------------------------------

def test_merge_external_risk_defaults_to_zero_without_data(engineer):
    df = pd.DataFrame({"po_date": pd.to_datetime(["2026-05-01"]), "supplier_id": ["SUP-A"]})

    result = engineer.merge_external_risk(df, date_col="po_date")

    assert result.loc[0, "weather_risk_score"] == 0.0
    assert result.loc[0, "congestion_risk_score"] == 0.0


def test_merge_external_risk_uses_supplier_location_map(engineer):
    df = pd.DataFrame(
        {"po_date": pd.to_datetime(["2026-05-01", "2026-05-01"]), "supplier_id": ["SUP-A", "SUP-B"]}
    )
    weather_df = pd.DataFrame(
        {
            "location": ["Shanghai", "Rotterdam"],
            "date": pd.to_datetime(["2026-05-01", "2026-05-01"]),
            "risk_score": [0.8, 0.1],
        }
    )
    location_map = {"SUP-A": "Shanghai", "SUP-B": "Rotterdam"}

    result = engineer.merge_external_risk(
        df, date_col="po_date", weather_df=weather_df, supplier_location_map=location_map
    )

    by_supplier = result.set_index("supplier_id")["weather_risk_score"]
    assert by_supplier["SUP-A"] == pytest.approx(0.8)
    assert by_supplier["SUP-B"] == pytest.approx(0.1)


def test_merge_external_risk_congestion_from_wait_time(engineer):
    df = pd.DataFrame({"po_date": pd.to_datetime(["2026-05-01"]), "supplier_id": ["SUP-A"]})
    congestion_df = pd.DataFrame(
        {"port_code": ["CNSHA"], "avg_wait_time_hours": [60.0], "as_of": pd.to_datetime(["2026-05-01"])}
    )

    result = engineer.merge_external_risk(df, date_col="po_date", congestion_df=congestion_df)

    assert result.loc[0, "congestion_risk_score"] == pytest.approx(0.5)  # 60 / 120 cap


# ---------------------------------------------------------------------------
# build_features (end-to-end)
# ---------------------------------------------------------------------------

def test_build_features_end_to_end(engineer, po_df, gr_df, supplier_metrics_df):
    result = engineer.build_features(po_df, gr_df, supplier_metrics_df=supplier_metrics_df)

    assert len(result) == len(po_df)
    for col in ("delay_days", "delay_days_roll_3d", "month", "quarter", "supplier_health_score", "weather_risk_score", "congestion_risk_score"):
        assert col in result.columns


def test_build_features_returns_empty_df_when_po_data_missing(engineer, gr_df):
    result = engineer.build_features(pd.DataFrame(), gr_df)
    assert result.empty


def test_get_feature_columns_excludes_identifiers_and_dates(engineer, po_df, gr_df, supplier_metrics_df):
    features = engineer.build_features(po_df, gr_df, supplier_metrics_df=supplier_metrics_df)
    feature_cols = engineer.get_feature_columns(features)

    assert "PurchaseOrder" not in feature_cols
    assert "po_id" not in feature_cols
    assert "supplier_id" not in feature_cols
    assert "po_date" not in feature_cols
    assert "delay_days" in feature_cols
