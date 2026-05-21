"""Synthetic fraud data generator with concept drift injection."""

import numpy as np
from typing import Tuple, Optional


class FraudDataStream:
    """Generates synthetic credit card transactions with optional concept drift.

    Produces 30 features mimicking PCA-transformed transaction data.
    Supports three drift modes: sudden, gradual, and recurring.
    """

    def __init__(self, config: dict):
        drift_cfg = config["data"]["drift"]
        self.feature_dim = config["data"]["feature_dim"]
        self.fraud_ratio = config["data"]["fraud_ratio"]
        self.drift_enabled = drift_cfg["enabled"]
        self.drift_type = drift_cfg["type"]
        self.shift_magnitude = drift_cfg["shift_magnitude"]
        self.shift_start = drift_cfg["shift_start_step"]
        self.shift_window = drift_cfg["shift_window"]
        self.affected_features = drift_cfg["affected_features"]

        self.rng = np.random.default_rng(42)

        # Base distribution parameters (class-conditional)
        # Legitimate transactions: centered near 0
        self.legit_means = np.zeros(self.feature_dim)
        self.legit_stds = np.ones(self.feature_dim)

        # Fraudulent transactions: offset in certain features
        self.fraud_means_base = np.zeros(self.feature_dim)
        self.fraud_means_base[self.affected_features] = 2.0
        self.fraud_stds = np.ones(self.feature_dim) * 1.2

        # Shifted fraud distribution (post-drift)
        self.fraud_means_shifted = self.fraud_means_base.copy()
        self.fraud_means_shifted[self.affected_features] = (
            self.fraud_means_base[self.affected_features]
            + self.shift_magnitude * self.fraud_stds[self.affected_features]
        )

    def _drift_factor(self, step: int) -> float:
        """Compute interpolation factor [0, 1] for drift at given step."""
        if not self.drift_enabled or step < self.shift_start:
            return 0.0

        if self.drift_type == "sudden":
            return 1.0

        elif self.drift_type == "gradual":
            progress = (step - self.shift_start) / max(self.shift_window, 1)
            return min(1.0, max(0.0, progress))

        elif self.drift_type == "recurring":
            period = self.shift_window * 2
            phase = (step - self.shift_start) / max(period, 1)
            return (np.sin(2 * np.pi * phase) + 1) / 2

        return 0.0

    def _sample(self, n: int, fraud: bool, step: int) -> np.ndarray:
        """Sample n data points from the appropriate distribution."""
        if fraud:
            factor = self._drift_factor(step)
            means = (
                (1 - factor) * self.fraud_means_base
                + factor * self.fraud_means_shifted
            )
            return self.rng.normal(means, self.fraud_stds, size=(n, self.feature_dim))
        else:
            return self.rng.normal(
                self.legit_means, self.legit_stds, size=(n, self.feature_dim)
            )

    def generate_batch(
        self, n: int, step: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a batch of n transactions at the given step.

        Returns (X, y) where X is (n, feature_dim) and y is (n,) with 0/1 labels.
        """
        n_fraud = max(1, int(n * self.fraud_ratio))
        n_legit = n - n_fraud

        X_legit = self._sample(n_legit, fraud=False, step=step)
        X_fraud = self._sample(n_fraud, fraud=True, step=step)

        X = np.vstack([X_legit, X_fraud])
        y = np.concatenate([np.zeros(n_legit), np.ones(n_fraud)])

        # Shuffle
        idx = self.rng.permutation(len(y))
        return X[idx], y[idx]

    def generate_single(self, step: int) -> Tuple[np.ndarray, int]:
        """Generate a single transaction at the given step.

        Returns (features, label) where features is (feature_dim,) and label is 0 or 1.
        """
        is_fraud = self.rng.random() < self.fraud_ratio
        X = self._sample(1, fraud=is_fraud, step=step)
        y = int(is_fraud)
        return X.flatten(), y

    def generate_seed(self, size: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Generate seed dataset (no drift applied, step=0)."""
        n = size or 50000
        return self.generate_batch(n, step=0)
