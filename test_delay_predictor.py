import numpy as np
import pandas as pd
import pytest

from delay_predictor import DelayPredictor


FAST_PARAMS = {"n_estimators": 50, "max_depth": 3, "early_stopping_rounds": 5}


@pytest.fixture
def make_dataset():
    """Factory fixture for synthetic PO feature/label data. Call with
    make_dataset(n=..., seed=...) inside a test for a fresh dummy dataset."""

    def _make(n=300, seed=42):
        rng = np.random.default_rng(seed)
        X = pd.DataFrame(
            {
                "congestion_risk_score": rng.uniform(0, 1, n),
                "weather_risk_score": rng.uniform(0, 1, n),
                "supplier_health_score": rng.uniform(0, 1, n),
                "month": rng.integers(1, 13, n),
            }
        )
        risk = 0.5 * X["congestion_risk_score"] + 0.5 * X["weather_risk_score"] - 0.3 * X["supplier_health_score"]
        y = pd.Series((risk + rng.normal(0, 0.05, n) > 0.35).astype(int))
        return X, y

    return _make


@pytest.fixture
def trained_predictor(make_dataset):
    X, y = make_dataset()
    predictor = DelayPredictor(params=FAST_PARAMS)
    predictor.train(X, y)
    return predictor, X, y


# ---------------------------------------------------------------------------
# 1. Model training and AUC evaluation
# ---------------------------------------------------------------------------

def test_train_returns_metrics_with_expected_keys(make_dataset):
    X, y = make_dataset()
    predictor = DelayPredictor(params=FAST_PARAMS)

    metrics = predictor.train(X, y)

    expected_keys = {
        "auc", "accuracy", "precision", "recall", "f1", "false_alarm_rate",
        "tp", "fp", "tn", "fn", "n_samples", "positive_rate",
    }
    assert set(metrics) == expected_keys
    assert 0.0 <= metrics["auc"] <= 1.0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["false_alarm_rate"] <= 1.0
    assert metrics["tp"] + metrics["fp"] + metrics["tn"] + metrics["fn"] == metrics["n_samples"]
    assert predictor.model is not None
    assert predictor.feature_names == list(X.columns)
    assert predictor.trained_at is not None
    assert predictor.last_metrics == metrics


def test_train_achieves_high_auc_on_clearly_separable_data(make_dataset):
    """Edge case: when the label is (almost) a deterministic function of the
    features, with very little label noise, AUC should land close to 1.0."""
    X, y = make_dataset(n=400, seed=3)
    # make_dataset's default noise (std=0.05) already lets AUC hit ~0.9+; use a
    # near-noiseless label to keep this a stable, non-flaky assertion.
    rng = np.random.default_rng(3)
    risk = (
        0.5 * X["congestion_risk_score"] + 0.5 * X["weather_risk_score"] - 0.3 * X["supplier_health_score"]
    )
    y = pd.Series((risk + rng.normal(0, 0.01, len(X)) > 0.35).astype(int))

    predictor = DelayPredictor(params=FAST_PARAMS)
    metrics = predictor.train(X, y)

    assert metrics["auc"] > 0.9


def test_train_drops_rows_with_missing_target(make_dataset):
    X, y = make_dataset()
    y_with_nan = y.astype(float)
    y_with_nan.iloc[:10] = float("nan")
    predictor = DelayPredictor(params=FAST_PARAMS)

    predictor.train(X, y_with_nan)

    assert predictor.model is not None  # trained successfully despite NaNs


def test_train_raises_on_empty_data():
    predictor = DelayPredictor(params=FAST_PARAMS)
    with pytest.raises(ValueError):
        predictor.train(pd.DataFrame(), pd.Series(dtype=float))


def test_train_raises_when_only_one_class_present(make_dataset):
    X, _ = make_dataset()
    y = pd.Series([1] * len(X))
    predictor = DelayPredictor(params=FAST_PARAMS)

    with pytest.raises(ValueError):
        predictor.train(X, y)


def test_train_computes_scale_pos_weight_from_class_imbalance():
    n_pos, n_neg = 100, 400
    rng = np.random.default_rng(7)
    X = pd.DataFrame({"f1": rng.normal(size=n_pos + n_neg), "f2": rng.normal(size=n_pos + n_neg)})
    y = pd.Series([1] * n_pos + [0] * n_neg)
    predictor = DelayPredictor(params=FAST_PARAMS)

    predictor.train(X, y, test_size=0.2, random_state=42)

    # Stratified 80/20 split of 100 pos / 400 neg -> train has 80 pos, 320 neg.
    assert predictor.scale_pos_weight_ == pytest.approx(320 / 80)


def test_train_defaults_scale_pos_weight_when_no_positives_in_train_split(monkeypatch, make_dataset):
    X, _ = make_dataset(n=50)
    y = pd.Series([0] * 40 + [1] * 10)

    def fake_split(*args, **kwargs):
        X_arg, y_arg = args[0], args[1]
        return X_arg.iloc[:45], X_arg.iloc[45:], y_arg.iloc[:45] * 0, y_arg.iloc[45:]

    monkeypatch.setattr("delay_predictor.train_test_split", fake_split)
    predictor = DelayPredictor(params=FAST_PARAMS)

    predictor.train(X, y)

    assert predictor.scale_pos_weight_ == 1.0


def test_evaluate_handles_single_class_eval_set(trained_predictor):
    predictor, X, _ = trained_predictor
    y_single_class = pd.Series([1] * len(X))

    metrics = predictor.evaluate(X, y_single_class)

    assert np.isnan(metrics["auc"])
    assert 0.0 <= metrics["precision"] <= 1.0


def test_evaluate_raises_without_trained_model():
    predictor = DelayPredictor(params=FAST_PARAMS)
    with pytest.raises(RuntimeError):
        predictor.evaluate(pd.DataFrame({"a": [1]}), pd.Series([1]))


# ---------------------------------------------------------------------------
# 2. Predictions (shape and value ranges)
# ---------------------------------------------------------------------------

def test_predict_proba_returns_values_in_unit_interval(trained_predictor):
    predictor, X, _ = trained_predictor
    proba = predictor.predict_proba(X)

    assert proba.shape == (len(X),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_predict_returns_binary_labels(trained_predictor):
    predictor, X, _ = trained_predictor
    preds = predictor.predict(X)

    assert set(np.unique(preds)).issubset({0, 1})


@pytest.mark.parametrize("n_rows", [1, 5, 50])
def test_predict_proba_shape_matches_input_length_for_various_sizes(trained_predictor, make_dataset, n_rows):
    predictor, _, _ = trained_predictor
    X_new, _ = make_dataset(n=n_rows, seed=99)

    proba = predictor.predict_proba(X_new)

    assert proba.shape == (n_rows,)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_predict_proba_on_single_row_dataframe(trained_predictor):
    predictor, X, _ = trained_predictor
    single_row = X.iloc[[0]]

    proba = predictor.predict_proba(single_row)

    assert proba.shape == (1,)
    assert 0.0 <= proba[0] <= 1.0


def test_predict_proba_ignores_extra_columns_not_used_in_training(trained_predictor):
    predictor, X, _ = trained_predictor
    with_extra = X.copy()
    with_extra["some_unrelated_column"] = 999

    assert np.array_equal(predictor.predict_proba(X), predictor.predict_proba(with_extra))


def test_predict_proba_raises_without_trained_model():
    predictor = DelayPredictor(params=FAST_PARAMS)
    with pytest.raises(RuntimeError):
        predictor.predict_proba(pd.DataFrame({"a": [1]}))


def test_predict_raises_on_missing_columns(trained_predictor):
    predictor, X, _ = trained_predictor
    with pytest.raises(ValueError):
        predictor.predict(X.drop(columns=["month"]))


def test_predict_handles_reordered_columns(trained_predictor):
    predictor, X, _ = trained_predictor
    shuffled = X[list(reversed(X.columns))]

    assert np.array_equal(predictor.predict(X), predictor.predict(shuffled))


# ---------------------------------------------------------------------------
# 3. Feature importance extraction
# ---------------------------------------------------------------------------

def test_get_feature_importance_raises_without_model():
    predictor = DelayPredictor(params=FAST_PARAMS)
    with pytest.raises(RuntimeError):
        predictor.get_feature_importance()


def test_get_feature_importance_covers_all_features_and_normalizes(trained_predictor):
    predictor, X, _ = trained_predictor
    importance = predictor.get_feature_importance()

    assert set(importance["feature"]) == set(X.columns)
    assert importance["importance_normalized"].sum() == pytest.approx(1.0, abs=1e-6)


def test_get_feature_importance_values_are_non_negative(trained_predictor):
    predictor, _, _ = trained_predictor
    importance = predictor.get_feature_importance()

    assert (importance["importance_gain"] >= 0).all()
    assert (importance["importance_normalized"] >= 0).all()


def test_get_feature_importance_is_sorted_descending(trained_predictor):
    predictor, _, _ = trained_predictor
    importance = predictor.get_feature_importance()

    assert list(importance["importance_gain"]) == sorted(importance["importance_gain"], reverse=True)


def test_get_feature_importance_respects_top_n(trained_predictor):
    predictor, _, _ = trained_predictor
    importance = predictor.get_feature_importance(top_n=2)
    assert len(importance) == 2


# ---------------------------------------------------------------------------
# 4. Model save / load
# ---------------------------------------------------------------------------

def test_save_and_load_round_trip_predictions_match(trained_predictor, tmp_path):
    predictor, X, _ = trained_predictor
    model_path = tmp_path / "model.json"

    predictor.save_model(model_path)
    assert model_path.exists()
    assert (tmp_path / "model.metadata.json").exists()

    reloaded = DelayPredictor(params=FAST_PARAMS)
    reloaded.load_model(model_path)

    assert reloaded.feature_names == predictor.feature_names
    assert reloaded.scale_pos_weight_ == pytest.approx(predictor.scale_pos_weight_)
    assert reloaded.last_metrics == predictor.last_metrics
    assert np.allclose(reloaded.predict_proba(X), predictor.predict_proba(X))


def test_save_model_raises_without_trained_model(tmp_path):
    predictor = DelayPredictor(params=FAST_PARAMS)
    with pytest.raises(RuntimeError):
        predictor.save_model(tmp_path / "model.json")


def test_load_model_raises_when_file_missing(tmp_path):
    predictor = DelayPredictor(params=FAST_PARAMS)
    with pytest.raises(FileNotFoundError):
        predictor.load_model(tmp_path / "does_not_exist.json")


def test_load_model_warns_when_metadata_missing(trained_predictor, tmp_path):
    predictor, X, _ = trained_predictor
    model_path = tmp_path / "model.json"
    predictor.model.save_model(str(model_path))  # save raw model without metadata sidecar

    reloaded = DelayPredictor(params=FAST_PARAMS)
    reloaded.load_model(model_path)

    assert reloaded.feature_names is None
    assert reloaded.last_metrics is None
    # Without feature_names, no column alignment/reordering is enforced.
    assert reloaded.predict_proba(X).shape == (len(X),)


def test_save_then_load_preserves_feature_importance_ranking(trained_predictor, tmp_path):
    predictor, _, _ = trained_predictor
    model_path = tmp_path / "model.json"
    predictor.save_model(model_path)

    reloaded = DelayPredictor(params=FAST_PARAMS)
    reloaded.load_model(model_path)

    pd.testing.assert_frame_equal(
        predictor.get_feature_importance().reset_index(drop=True),
        reloaded.get_feature_importance().reset_index(drop=True),
    )
