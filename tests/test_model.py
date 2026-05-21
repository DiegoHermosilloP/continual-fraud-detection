"""Tests for FraudModel."""

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.model import FraudModel


@pytest.fixture
def config():
    return {
        "model": {
            "type": "sgd",
            "sgd_params": {
                "loss": "log_loss",
                "penalty": "l2",
                "alpha": 0.0001,
                "class_weight": "balanced",
                "random_state": 42,
            },
            "pa_params": {"C": 1.0, "class_weight": "balanced", "random_state": 42},
            "classes": [0, 1],
        }
    }


@pytest.fixture
def trained_model(config):
    model = FraudModel(config)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(500, 30))
    y = (X[:, 0] > 0).astype(int)
    model.initial_fit(X, y)
    return model


def test_initial_fit(config):
    model = FraudModel(config)
    assert not model.is_fitted
    X = np.random.default_rng(0).normal(size=(200, 30))
    y = np.zeros(200)
    y[:20] = 1
    model.initial_fit(X, y)
    assert model.is_fitted
    assert model.version == 1


def test_partial_update(trained_model):
    X = np.random.default_rng(1).normal(size=(1, 30))
    y = np.array([1])
    count_before = trained_model.update_count
    trained_model.partial_update(X, y)
    assert trained_model.update_count == count_before + 1


def test_predict(trained_model):
    X = np.random.default_rng(2).normal(size=(5, 30))
    preds = trained_model.predict(X)
    assert preds.shape == (5,)
    assert set(preds).issubset({0, 1})


def test_predict_single_sample(trained_model):
    X = np.random.default_rng(3).normal(size=(30,))
    preds = trained_model.predict(X)
    assert preds.shape == (1,)


def test_predict_proba(trained_model):
    X = np.random.default_rng(4).normal(size=(5, 30))
    proba = trained_model.predict_proba(X)
    assert proba.shape == (5, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=0.01)


def test_save_load_roundtrip(trained_model, config):
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "model.joblib"
        trained_model.save(path)

        loaded = FraudModel.load(path, config)
        assert loaded.version == trained_model.version
        assert loaded.is_fitted
        assert loaded.update_count == trained_model.update_count

        # Predictions should match
        X = np.random.default_rng(5).normal(size=(10, 30))
        np.testing.assert_array_equal(trained_model.predict(X), loaded.predict(X))


def test_partial_update_before_fit_raises(config):
    model = FraudModel(config)
    with pytest.raises(RuntimeError):
        model.partial_update(np.zeros(30), 0)
