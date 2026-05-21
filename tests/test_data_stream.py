"""Tests for FraudDataStream."""

import numpy as np
import pytest
from scipy import stats

from src.data_stream import FraudDataStream


@pytest.fixture
def config():
    return {
        "data": {
            "seed_size": 50000,
            "feature_dim": 30,
            "fraud_ratio": 0.01,
            "drift": {
                "enabled": True,
                "type": "gradual",
                "shift_magnitude": 2.0,
                "shift_start_step": 100,
                "shift_window": 200,
                "affected_features": [0, 1, 2, 3],
            },
        }
    }


def test_generate_batch_shape(config):
    stream = FraudDataStream(config)
    X, y = stream.generate_batch(1000, step=0)
    assert X.shape == (1000, 30)
    assert y.shape == (1000,)


def test_generate_batch_labels(config):
    stream = FraudDataStream(config)
    X, y = stream.generate_batch(1000, step=0)
    assert set(np.unique(y)).issubset({0.0, 1.0})
    # Should have some fraud
    assert y.sum() > 0


def test_generate_single(config):
    stream = FraudDataStream(config)
    X, y = stream.generate_single(step=0)
    assert X.shape == (30,)
    assert y in (0, 1)


def test_generate_seed(config):
    stream = FraudDataStream(config)
    X, y = stream.generate_seed(size=5000)
    assert X.shape == (5000, 30)
    assert y.shape == (5000,)


def test_drift_changes_distribution(config):
    """After drift, the affected features should have shifted means."""
    stream = FraudDataStream(config)

    # Pre-drift fraud samples
    pre_samples = []
    for _ in range(500):
        X, y = stream.generate_single(step=0)
        if y == 1:
            pre_samples.append(X)
    # Reset RNG for post-drift
    stream.rng = np.random.default_rng(99)

    # Post-drift fraud samples (well past drift window)
    post_samples = []
    for _ in range(5000):
        X, y = stream.generate_single(step=500)
        if y == 1:
            post_samples.append(X)

    if len(pre_samples) < 5 or len(post_samples) < 5:
        pytest.skip("Not enough fraud samples collected")

    pre = np.array(pre_samples)
    post = np.array(post_samples)

    # KS test on affected feature — distributions should differ
    affected_feat = 0
    ks_stat, p_value = stats.ks_2samp(pre[:, affected_feat], post[:, affected_feat])
    assert p_value < 0.05, f"Drift not detected on feature {affected_feat}: p={p_value}"


def test_no_drift_when_disabled(config):
    config["data"]["drift"]["enabled"] = False
    stream = FraudDataStream(config)
    factor = stream._drift_factor(step=99999)
    assert factor == 0.0
