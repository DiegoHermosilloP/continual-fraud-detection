"""Fraud detection model wrapper with incremental learning support."""

import numpy as np
import joblib
from pathlib import Path
from sklearn.linear_model import SGDClassifier, PassiveAggressiveClassifier
from sklearn.utils.class_weight import compute_class_weight, compute_sample_weight


class FraudModel:
    """Wraps a scikit-learn classifier with partial_fit support."""

    def __init__(self, config: dict):
        model_cfg = config["model"]
        self.model_type = model_cfg["type"]
        self.classes = np.array(model_cfg["classes"])
        self.version = 0
        self.is_fitted = False
        self.update_count = 0

        if self.model_type == "sgd":
            # Remove class_weight — not supported with partial_fit.
            # We compute sample weights manually instead.
            params = {k: v for k, v in model_cfg["sgd_params"].items() if k != "class_weight"}
            self.model = SGDClassifier(**params)
        elif self.model_type == "passive_aggressive":
            params = {k: v for k, v in model_cfg["pa_params"].items() if k != "class_weight"}
            self.model = PassiveAggressiveClassifier(**params)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def _compute_sample_weights(self, y: np.ndarray) -> np.ndarray:
        """Compute balanced sample weights to handle class imbalance."""
        return compute_sample_weight("balanced", y)

    def initial_fit(self, X: np.ndarray, y: np.ndarray):
        """Train on the full seed dataset using partial_fit in batches."""
        batch_size = 1000
        for i in range(0, len(X), batch_size):
            X_batch = X[i : i + batch_size]
            y_batch = y[i : i + batch_size]
            weights = self._compute_sample_weights(y_batch)
            self.model.partial_fit(X_batch, y_batch, classes=self.classes, sample_weight=weights)
        self.is_fitted = True
        self.version = 1

    def partial_update(self, X: np.ndarray, y: np.ndarray):
        """Incrementally update the model with new data."""
        if not self.is_fitted:
            raise RuntimeError("Model must be initially fitted before partial updates")
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if np.isscalar(y):
            y = np.array([y])
        weights = self._compute_sample_weights(y)
        self.model.partial_fit(X, y, sample_weight=weights)
        self.update_count += 1

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities (SGD with log_loss only)."""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        # Fallback for PassiveAggressive: use decision function + sigmoid
        decision = self.model.decision_function(X)
        prob_positive = 1 / (1 + np.exp(-decision))
        return np.column_stack([1 - prob_positive, prob_positive])

    def save(self, path: Path):
        """Save model state to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "model": self.model,
            "model_type": self.model_type,
            "version": self.version,
            "update_count": self.update_count,
            "is_fitted": self.is_fitted,
            "classes": self.classes,
        }
        joblib.dump(state, path)

    @classmethod
    def load(cls, path: Path, config: dict) -> "FraudModel":
        """Load model state from disk."""
        state = joblib.load(path)
        instance = cls.__new__(cls)
        instance.model = state["model"]
        instance.model_type = state["model_type"]
        instance.version = state["version"]
        instance.update_count = state["update_count"]
        instance.is_fitted = state["is_fitted"]
        instance.classes = state["classes"]
        return instance

    def get_info(self) -> dict:
        """Return model metadata."""
        return {
            "type": self.model_type,
            "version": self.version,
            "update_count": self.update_count,
            "is_fitted": self.is_fitted,
        }
