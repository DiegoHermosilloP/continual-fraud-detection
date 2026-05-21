"""Model checkpointing and version management."""

import json
import time
from pathlib import Path

import joblib

from src.model import FraudModel


class CheckpointManager:
    """Saves, loads, and manages versioned model checkpoints."""

    def __init__(self, config: dict):
        ckpt_cfg = config["checkpoint"]
        self.checkpoint_dir = Path(ckpt_cfg["dir"])
        self.current_dir = Path(ckpt_cfg["current_dir"])
        self.max_kept = ckpt_cfg["max_kept"]
        self.save_interval = ckpt_cfg["save_interval"]

        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.current_dir.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.checkpoint_dir / "manifest.json"
        self._manifest = self._load_manifest()

    def _load_manifest(self) -> list[dict]:
        """Load checkpoint manifest from disk."""
        if self.manifest_path.exists():
            with open(self.manifest_path) as f:
                return json.load(f)
        return []

    def _save_manifest(self):
        """Persist manifest to disk."""
        with open(self.manifest_path, "w") as f:
            json.dump(self._manifest, f, indent=2)

    def save(self, model: FraudModel, metrics: dict) -> Path:
        """Save a model checkpoint and update manifest."""
        version = model.version
        filename = f"model_v{version}.joblib"
        ckpt_path = self.checkpoint_dir / filename

        model.save(ckpt_path)

        # Also save as current
        current_path = self.current_dir / "model.joblib"
        model.save(current_path)

        entry = {
            "version": version,
            "filename": filename,
            "timestamp": time.time(),
            "update_count": model.update_count,
            "f1": metrics.get("f1", 0),
            "auc_roc": metrics.get("auc_roc", 0),
        }
        self._manifest.append(entry)
        self._save_manifest()

        self._prune()
        return ckpt_path

    def load(self, version: int, config: dict) -> FraudModel:
        """Load a specific model version."""
        filename = f"model_v{version}.joblib"
        ckpt_path = self.checkpoint_dir / filename
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint v{version} not found at {ckpt_path}")
        return FraudModel.load(ckpt_path, config)

    def load_current(self, config: dict) -> FraudModel:
        """Load the current (latest) model."""
        current_path = self.current_dir / "model.joblib"
        if not current_path.exists():
            raise FileNotFoundError("No current model found. Run initial training first.")
        return FraudModel.load(current_path, config)

    def rollback(self, to_version: int, config: dict) -> FraudModel:
        """Rollback to a specific version and update current."""
        model = self.load(to_version, config)
        current_path = self.current_dir / "model.joblib"
        model.save(current_path)
        return model

    def get_best_recent(self, n: int = 5) -> dict | None:
        """Get the best checkpoint (by F1) among the last n."""
        if not self._manifest:
            return None
        recent = self._manifest[-n:]
        return max(recent, key=lambda e: e.get("f1", 0))

    def get_manifest(self) -> list[dict]:
        """Return the full checkpoint manifest."""
        return list(self._manifest)

    def _prune(self):
        """Remove old checkpoints beyond max_kept."""
        while len(self._manifest) > self.max_kept:
            oldest = self._manifest.pop(0)
            old_path = self.checkpoint_dir / oldest["filename"]
            if old_path.exists():
                old_path.unlink()
            self._save_manifest()
