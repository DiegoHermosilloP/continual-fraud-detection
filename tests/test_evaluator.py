"""Tests for MetricsTracker and DriftDetector."""

import tempfile

import numpy as np
import pytest

from src.evaluator import MetricsTracker, DriftDetector


@pytest.fixture
def config(tmp_path):
    return {
        "evaluation": {
            "rolling_window": 100,
            "drift_threshold": 0.10,
            "metrics_store": "sqlite",
            "metrics_path": str(tmp_path / "test_metrics.db"),
        }
    }


def test_metrics_tracker_record(config):
    tracker = MetricsTracker(config)
    # Record enough samples to get meaningful metrics
    for i in range(50):
        y_true = 1 if i % 10 == 0 else 0
        y_pred = y_true  # perfect predictions
        tracker.record(
            step=i, y_true=y_true, y_pred=y_pred, y_proba=float(y_pred),
            static_pred=y_pred, static_proba=float(y_pred),
            model_version=1,
        )
    metrics = tracker.get_rolling_metrics()
    assert metrics["f1"] > 0
    assert metrics["window_size"] == 50


def test_metrics_tracker_history(config):
    tracker = MetricsTracker(config)
    for i in range(20):
        tracker.record(
            step=i, y_true=0, y_pred=0, y_proba=0.1,
            static_pred=0, static_proba=0.1, model_version=1,
        )
    history = tracker.get_history()
    assert len(history) == 20


def test_drift_detector_no_drift():
    config = {"evaluation": {"rolling_window": 20, "drift_threshold": 0.10}}
    detector = DriftDetector(config)
    # Feed stable F1 values — no drift should be detected
    for i in range(100):
        result = detector.update(0.9, step=i)
    # Should not have detected drift with stable values
    assert len(detector.drift_events) == 0


def test_drift_detector_detects_drift():
    config = {"evaluation": {"rolling_window": 20, "drift_threshold": 0.10}}
    detector = DriftDetector(config)

    # Feed high F1 values for reference window
    for i in range(10):
        detector.update(0.9, step=i)

    # Feed low F1 values to trigger drift
    detected = False
    for i in range(10, 30):
        if detector.update(0.5, step=i):
            detected = True
            break

    assert detected, "Drift should have been detected"
    assert len(detector.drift_events) > 0
