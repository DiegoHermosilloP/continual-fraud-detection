"""Pipeline orchestration — wires all components together."""

import threading
from pathlib import Path

import yaml
import numpy as np

from src.model import FraudModel
from src.trainer import Trainer
from src.data_stream import FraudDataStream
from src.evaluator import MetricsTracker, DriftDetector
from src.checkpoint import CheckpointManager


def load_config(path: str = "config/config.yaml") -> dict:
    """Load YAML configuration."""
    with open(path) as f:
        return yaml.safe_load(f)


class Pipeline:
    """Singleton orchestrator for the continual learning system.

    Thread-safe: all model operations are protected by a lock.
    """

    def __init__(self, config: dict):
        self.config = config
        self.lock = threading.Lock()

        self.evaluator = MetricsTracker(config)
        self.drift_detector = DriftDetector(config)
        self.checkpoint_mgr = CheckpointManager(config)
        self.data_stream = FraudDataStream(config)

        # Models will be initialized by setup() or load()
        self.continual_model: FraudModel | None = None
        self.static_model: FraudModel | None = None
        self.trainer: Trainer | None = None

    def setup(self):
        """Initialize and train models on seed data."""
        self.continual_model = FraudModel(self.config)
        self.static_model = FraudModel(self.config)

        X_seed, y_seed = self.data_stream.generate_seed(
            self.config["data"]["seed_size"]
        )

        self.trainer = Trainer(
            continual_model=self.continual_model,
            static_model=self.static_model,
            evaluator=self.evaluator,
            drift_detector=self.drift_detector,
            checkpoint_mgr=self.checkpoint_mgr,
            config=self.config,
        )
        self.trainer.train_initial(X_seed, y_seed)

    def load(self):
        """Load existing models from checkpoints."""
        self.continual_model = self.checkpoint_mgr.load_current(self.config)

        # Load static model from v1 (the initial training checkpoint)
        static_path = Path(self.config["checkpoint"]["dir"]) / "static_model.joblib"
        if static_path.exists():
            self.static_model = FraudModel.load(static_path, self.config)
        else:
            # If no separate static model, clone from first checkpoint
            self.static_model = self.checkpoint_mgr.load(1, self.config)

        self.trainer = Trainer(
            continual_model=self.continual_model,
            static_model=self.static_model,
            evaluator=self.evaluator,
            drift_detector=self.drift_detector,
            checkpoint_mgr=self.checkpoint_mgr,
            config=self.config,
        )

    def process_transaction(self, features: list[float], label: int) -> dict:
        """Process a single transaction: predict, evaluate, learn."""
        with self.lock:
            X = np.array(features)
            return self.trainer.incremental_update(X, label)

    def predict_only(self, features: list[float]) -> dict:
        """Predict without learning."""
        with self.lock:
            X = np.array(features).reshape(1, -1)
            pred = int(self.continual_model.predict(X)[0])
            proba = float(self.continual_model.predict_proba(X)[0, 1])
            return {
                "prediction": pred,
                "probability": proba,
                "model_version": self.continual_model.version,
            }

    def get_metrics(self, last_n: int = 0) -> dict:
        """Get metric history."""
        history = self.evaluator.get_history(last_n)
        rolling = self.evaluator.get_rolling_metrics()
        return {"history": history, "rolling": rolling}

    def get_model_info(self) -> dict:
        """Get model info and checkpoint manifest."""
        return {
            "continual_model": self.continual_model.get_info() if self.continual_model else None,
            "static_model": self.static_model.get_info() if self.static_model else None,
            "checkpoints": self.checkpoint_mgr.get_manifest(),
            "drift_events": self.drift_detector.drift_events,
        }

    def rollback(self, version: int) -> dict:
        """Rollback continual model to a specific version."""
        with self.lock:
            self.continual_model = self.checkpoint_mgr.rollback(
                version, self.config
            )
            self.trainer.continual_model = self.continual_model
            return {"rolled_back_to": version, "model_info": self.continual_model.get_info()}
