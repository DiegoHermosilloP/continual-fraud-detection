"""Metrics tracking and concept drift detection."""

import sqlite3
import time
from collections import deque
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)


class MetricsTracker:
    """Records per-step metrics to SQLite and maintains rolling windows."""

    def __init__(self, config: dict):
        eval_cfg = config["evaluation"]
        self.window_size = eval_cfg["rolling_window"]
        self.db_path = Path(eval_cfg["metrics_path"])
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Rolling buffers for windowed metrics
        self.y_true_buffer = deque(maxlen=self.window_size)
        self.y_pred_buffer = deque(maxlen=self.window_size)
        self.y_proba_buffer = deque(maxlen=self.window_size)

        # Same for static model
        self.static_pred_buffer = deque(maxlen=self.window_size)
        self.static_proba_buffer = deque(maxlen=self.window_size)

        self._init_db()

    def _init_db(self):
        """Create metrics table if it doesn't exist."""
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                step INTEGER PRIMARY KEY,
                timestamp REAL,
                model_version INTEGER,
                accuracy REAL,
                precision_score REAL,
                recall REAL,
                f1 REAL,
                auc_roc REAL,
                static_f1 REAL,
                static_auc_roc REAL,
                drift_detected INTEGER DEFAULT 0
            )
        """)
        conn.commit()
        conn.close()

    def record(
        self,
        step: int,
        y_true: int,
        y_pred: int,
        y_proba: float,
        static_pred: int,
        static_proba: float,
        model_version: int,
        drift_detected: bool = False,
    ) -> dict:
        """Record a single prediction result and return rolling metrics."""
        self.y_true_buffer.append(y_true)
        self.y_pred_buffer.append(y_pred)
        self.y_proba_buffer.append(y_proba)
        self.static_pred_buffer.append(static_pred)
        self.static_proba_buffer.append(static_proba)

        metrics = self._compute_rolling_metrics()
        metrics["step"] = step
        metrics["model_version"] = model_version
        metrics["drift_detected"] = drift_detected

        self._persist(step, model_version, metrics, drift_detected)
        return metrics

    def _compute_rolling_metrics(self) -> dict:
        """Compute metrics over the rolling window."""
        if len(self.y_true_buffer) < 10:
            return {
                "accuracy": 0.0, "precision": 0.0, "recall": 0.0,
                "f1": 0.0, "auc_roc": 0.0, "static_f1": 0.0, "static_auc_roc": 0.0,
            }

        y_true = np.array(self.y_true_buffer)
        y_pred = np.array(self.y_pred_buffer)
        y_proba = np.array(self.y_proba_buffer)
        static_pred = np.array(self.static_pred_buffer)
        static_proba = np.array(self.static_proba_buffer)

        has_both_classes = len(np.unique(y_true)) > 1

        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "auc_roc": roc_auc_score(y_true, y_proba) if has_both_classes else 0.0,
            "static_f1": f1_score(y_true, static_pred, zero_division=0),
            "static_auc_roc": (
                roc_auc_score(y_true, static_proba) if has_both_classes else 0.0
            ),
        }
        return metrics

    def _persist(self, step: int, model_version: int, metrics: dict, drift: bool):
        """Write metrics row to SQLite."""
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.execute(
            """INSERT OR REPLACE INTO metrics
            (step, timestamp, model_version, accuracy, precision_score, recall,
             f1, auc_roc, static_f1, static_auc_roc, drift_detected)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                step,
                time.time(),
                model_version,
                metrics.get("accuracy", 0),
                metrics.get("precision", 0),
                metrics.get("recall", 0),
                metrics.get("f1", 0),
                metrics.get("auc_roc", 0),
                metrics.get("static_f1", 0),
                metrics.get("static_auc_roc", 0),
                int(drift),
            ),
        )
        conn.commit()
        conn.close()

    def get_history(self, last_n: int = 0) -> list[dict]:
        """Read metric history from SQLite."""
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        if last_n > 0:
            rows = conn.execute(
                "SELECT * FROM metrics ORDER BY step DESC LIMIT ?", (last_n,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM metrics ORDER BY step").fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_rolling_metrics(self) -> dict:
        """Return current rolling window metrics."""
        metrics = self._compute_rolling_metrics()
        metrics["window_size"] = len(self.y_true_buffer)
        return metrics


class DriftDetector:
    """Detects concept drift via rolling window F1 comparison."""

    def __init__(self, config: dict):
        eval_cfg = config["evaluation"]
        self.window_size = eval_cfg["rolling_window"] // 2
        self.threshold = eval_cfg["drift_threshold"]

        self._reference = deque(maxlen=self.window_size)
        self._current = deque(maxlen=self.window_size)
        self._in_reference_phase = True
        self._drift_events: list[int] = []

    def update(self, f1: float, step: int) -> bool:
        """Push a new F1 value and check for drift.

        Returns True if drift is detected.
        """
        if self._in_reference_phase:
            self._reference.append(f1)
            if len(self._reference) >= self.window_size:
                self._in_reference_phase = False
            return False

        self._current.append(f1)

        if len(self._current) < self.window_size:
            return False

        ref_mean = np.mean(self._reference)
        cur_mean = np.mean(self._current)

        drift_detected = (ref_mean - cur_mean) > self.threshold

        if drift_detected:
            self._drift_events.append(step)

        # Slide windows: current becomes reference
        self._reference = deque(self._current, maxlen=self.window_size)
        self._current = deque(maxlen=self.window_size)

        return drift_detected

    @property
    def drift_events(self) -> list[int]:
        return list(self._drift_events)
