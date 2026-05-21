"""One-time initial training script.

Generates seed data, trains both static and continual models,
saves initial checkpoints.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import Pipeline, load_config
from src.model import FraudModel


def main():
    config = load_config()
    print("Loading config...")
    print(f"  Model type: {config['model']['type']}")
    print(f"  Seed size: {config['data']['seed_size']}")
    print(f"  Drift enabled: {config['data']['drift']['enabled']}")

    pipeline = Pipeline(config)
    print("\nGenerating seed data and training models...")
    pipeline.setup()

    # Save static model separately so it can be loaded independently
    static_path = Path(config["checkpoint"]["dir"]) / "static_model.joblib"
    pipeline.static_model.save(static_path)

    print(f"\nInitial training complete!")
    print(f"  Continual model: v{pipeline.continual_model.version}")
    print(f"  Static model saved to: {static_path}")
    print(f"  Current model saved to: {config['checkpoint']['current_dir']}/model.joblib")
    print(f"  Checkpoints dir: {config['checkpoint']['dir']}")


if __name__ == "__main__":
    main()
