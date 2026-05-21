"""Training logic with prequential (test-then-train) evaluation."""

import numpy as np

from src.model import FraudModel
from src.evaluator import MetricsTracker, DriftDetector
from src.checkpoint import CheckpointManager


class Trainer:
    """Manages initial training and incremental updates with evaluation."""

    def __init__(
        self,
        continual_model: FraudModel,
        static_model: FraudModel,
        evaluator: MetricsTracker,
        drift_detector: DriftDetector,
        checkpoint_mgr: CheckpointManager,
        config: dict,
    ):
        self.continual_model = continual_model
        self.static_model = static_model
        self.evaluator = evaluator
        self.drift_detector = drift_detector
        self.checkpoint_mgr = checkpoint_mgr
        self.config = config
        self.save_interval = config["checkpoint"]["save_interval"]
        self.rollback_on_drift = config["checkpoint"]["rollback_on_drift"]
        self.step = 0

    def train_initial(self, X: np.ndarray, y: np.ndarray):
        """Train both models on seed data."""
        self.continual_model.initial_fit(X, y)
        self.static_model.initial_fit(X, y)

        # Save initial checkpoint
        metrics = {"f1": 0.0, "auc_roc": 0.0}
        self.checkpoint_mgr.save(self.continual_model, metrics)

    def incremental_update(self, X: np.ndarray, y_true: int) -> dict:
        """Process a single transaction: predict, evaluate, then learn.

        This is the prequential (test-then-train) protocol:
        1. Predict BEFORE updating (honest OOS evaluation)
        2. Record metrics for both static and continual models
        3. Check for drift
        4. Update only the continual model
        5. Checkpoint if needed
        """
        self.step += 1
        X_2d = X.reshape(1, -1) if X.ndim == 1 else X

        # 1. Predict with both models BEFORE learning
        continual_pred = int(self.continual_model.predict(X_2d)[0])
        continual_proba = float(self.continual_model.predict_proba(X_2d)[0, 1])
        static_pred = int(self.static_model.predict(X_2d)[0])
        static_proba = float(self.static_model.predict_proba(X_2d)[0, 1])

        # 2. Check for drift based on recent F1
        rolling = self.evaluator.get_rolling_metrics()
        current_f1 = rolling.get("f1", 0.0)
        drift_detected = self.drift_detector.update(current_f1, self.step)

        # 3. Record metrics
        metrics = self.evaluator.record(
            step=self.step,
            y_true=y_true,
            y_pred=continual_pred,
            y_proba=continual_proba,
            static_pred=static_pred,
            static_proba=static_proba,
            model_version=self.continual_model.version,
            drift_detected=drift_detected,
        )

        # 4. Handle drift: rollback if configured
        if drift_detected and self.rollback_on_drift:
            best = self.checkpoint_mgr.get_best_recent(n=5)
            if best:
                self.continual_model = self.checkpoint_mgr.rollback(
                    best["version"], self.config
                )
                self.continual_model.version = best["version"]

        # 5. Learn from this sample (continual model only)
        self.continual_model.partial_update(X, y_true)

        # 6. Checkpoint periodically
        if self.step % self.save_interval == 0:
            self.continual_model.version += 1
            self.checkpoint_mgr.save(self.continual_model, metrics)

        return {
            "step": self.step,
            "prediction": continual_pred,
            "probability": continual_proba,
            "static_prediction": static_pred,
            "static_probability": static_proba,
            "metrics": metrics,
            "drift_detected": bool(drift_detected),
            "model_version": self.continual_model.version,
        }
