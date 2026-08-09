"""
DelayPredictor: XGBoost binary classifier predicting whether a purchase
order will be delayed (is_delayed), trained on the feature set produced by
FeatureEngineer.build_features().
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from config import LOG_DIR, MODEL_PATHS, MODEL_VERSION

logger.add(
    LOG_DIR / "delay_predictor.log",
    rotation="10 MB",
    retention="14 days",
    level="INFO",
)

# Typical hyperparameters for tabular logistics/delay-prediction problems:
# shallow-ish trees with regularization to avoid overfitting on a few
# thousand POs, a low learning rate offset by more estimators (with early
# stopping), and row/column subsampling for variance reduction.
DEFAULT_PARAMS = {
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "gamma": 0.1,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "early_stopping_rounds": 20,
    "random_state": 42,
    "n_jobs": -1,
}


class DelayPredictor:
    def __init__(self, params: Optional[dict] = None, model_path: Optional[str] = None):
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.model_path = Path(model_path or MODEL_PATHS["risk_classifier"])
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names: Optional[list[str]] = None
        self.scale_pos_weight_: Optional[float] = None
        self.trained_at: Optional[str] = None
        self.last_metrics: Optional[dict] = None

    def _align_columns(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.feature_names:
            return X
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            raise ValueError(f"Input is missing columns the model was trained on: {missing}")
        return X[self.feature_names]

    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> dict:
        if X.empty or y.empty:
            raise ValueError("Training data is empty")

        valid_mask = y.notna()
        n_dropped = int((~valid_mask).sum())
        if n_dropped:
            logger.warning(f"Dropping {n_dropped} rows with missing target (is_delayed) before training")

        X = X.loc[valid_mask].reset_index(drop=True)
        y = y.loc[valid_mask].astype(int).reset_index(drop=True)

        if y.nunique() < 2:
            raise ValueError("Training data contains only one class; cannot train a binary classifier")

        self.feature_names = list(X.columns)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        pos = int(y_train.sum())
        neg = int(len(y_train) - pos)
        scale_pos_weight = (neg / pos) if pos > 0 else 1.0
        if pos == 0:
            logger.warning("No positive examples in training split; scale_pos_weight defaulted to 1.0")
        logger.info(f"Class balance in training split -> negative: {neg}, positive: {pos}, scale_pos_weight: {scale_pos_weight:.2f}")

        self.scale_pos_weight_ = scale_pos_weight
        self.model = xgb.XGBClassifier(**self.params, scale_pos_weight=scale_pos_weight)
        self.model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

        self.trained_at = datetime.now(timezone.utc).isoformat()
        metrics = self.evaluate(X_test, y_test)
        logger.info(
            f"Training complete: AUC={metrics['auc']:.3f} precision={metrics['precision']:.3f} "
            f"recall={metrics['recall']:.3f} f1={metrics['f1']:.3f} (n_test={metrics['n_samples']})"
        )
        return metrics

    def evaluate(self, X: pd.DataFrame, y: pd.Series, threshold: float = 0.5) -> dict:
        if self.model is None:
            raise RuntimeError("Model has not been trained or loaded")

        X = self._align_columns(X)
        proba = self.model.predict_proba(X)[:, 1]
        preds = (proba >= threshold).astype(int)

        if y.nunique() > 1:
            auc = roc_auc_score(y, proba)
        else:
            logger.warning("Evaluation set contains only one class; AUC is undefined, reporting NaN")
            auc = float("nan")

        tn, fp, fn, tp = confusion_matrix(y, preds, labels=[0, 1]).ravel()
        false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        metrics = {
            "auc": auc,
            "accuracy": accuracy_score(y, preds),
            "precision": precision_score(y, preds, zero_division=0),
            "recall": recall_score(y, preds, zero_division=0),
            "f1": f1_score(y, preds, zero_division=0),
            "false_alarm_rate": false_alarm_rate,
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "n_samples": len(y),
            "positive_rate": float(y.mean()),
        }
        self.last_metrics = metrics
        return metrics

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been trained or loaded")
        X = self._align_columns(X)
        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self, top_n: Optional[int] = None) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model has not been trained or loaded")

        booster = self.model.get_booster()
        gain_scores = booster.get_score(importance_type="gain")
        feature_names = self.feature_names or list(gain_scores.keys())

        rows = []
        for i, name in enumerate(feature_names):
            importance = gain_scores.get(name, gain_scores.get(f"f{i}", 0.0))
            rows.append({"feature": name, "importance_gain": importance})

        df = pd.DataFrame(rows).sort_values("importance_gain", ascending=False).reset_index(drop=True)
        total = df["importance_gain"].sum()
        df["importance_normalized"] = df["importance_gain"] / total if total > 0 else 0.0

        if top_n:
            df = df.head(top_n)
        return df

    def save_model(self, path: Optional[str] = None) -> Path:
        if self.model is None:
            raise RuntimeError("No trained model to save")

        model_path = Path(path or self.model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(model_path))

        metadata = {
            "feature_names": self.feature_names,
            "params": {k: v for k, v in self.params.items()},
            "scale_pos_weight": self.scale_pos_weight_,
            "trained_at": self.trained_at,
            "model_version": MODEL_VERSION,
            "metrics": self.last_metrics,
        }
        metadata_path = model_path.with_name(model_path.stem + ".metadata.json")
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"Saved model to {model_path} (metadata: {metadata_path})")
        return model_path

    def load_model(self, path: Optional[str] = None) -> None:
        model_path = Path(path or self.model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        self.model = xgb.XGBClassifier(**self.params)
        self.model.load_model(str(model_path))

        metadata_path = model_path.with_name(model_path.stem + ".metadata.json")
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)
            self.feature_names = metadata.get("feature_names")
            self.scale_pos_weight_ = metadata.get("scale_pos_weight")
            self.trained_at = metadata.get("trained_at")
            self.last_metrics = metadata.get("metrics")
        else:
            logger.warning(f"No metadata file found at {metadata_path}; feature_names unavailable")

        logger.info(f"Loaded model from {model_path}")


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 500
    X = pd.DataFrame(
        {
            "delay_days_roll_7d": rng.normal(2, 3, n),
            "supplier_health_score": rng.uniform(0, 1, n),
            "weather_risk_score": rng.uniform(0, 1, n),
            "congestion_risk_score": rng.uniform(0, 1, n),
            "month": rng.integers(1, 13, n),
        }
    )
    risk = 0.4 * X["weather_risk_score"] + 0.4 * X["congestion_risk_score"] + 0.2 * (1 - X["supplier_health_score"])
    y = pd.Series((risk + rng.normal(0, 0.1, n) > 0.55).astype(int))

    predictor = DelayPredictor()
    metrics = predictor.train(X, y)
    logger.info(f"Metrics: {metrics}")
    logger.info(f"\n{predictor.get_feature_importance()}")

    predictor.save_model()
    reloaded = DelayPredictor()
    reloaded.load_model()
    logger.info(f"Reloaded model predictions match: {np.allclose(predictor.predict_proba(X), reloaded.predict_proba(X))}")
