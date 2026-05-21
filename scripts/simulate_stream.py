"""Simulate streaming transactions with concept drift.

Sends transactions to the FastAPI /predict-and-learn endpoint.
"""

import sys
import time
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from src.data_stream import FraudDataStream
from src.pipeline import load_config


def main():
    parser = argparse.ArgumentParser(description="Simulate streaming transactions")
    parser.add_argument("--api-url", default="http://localhost:8000", help="API base URL")
    parser.add_argument("--total", type=int, default=15000, help="Total transactions to send")
    parser.add_argument("--tps", type=float, default=50, help="Transactions per second")
    parser.add_argument("--batch", type=int, default=1, help="Batch size per request")
    args = parser.parse_args()

    config = load_config()
    stream = FraudDataStream(config)
    delay = 1.0 / args.tps if args.tps > 0 else 0

    print(f"Streaming {args.total} transactions to {args.api_url}")
    print(f"  TPS: {args.tps}, Drift type: {config['data']['drift']['type']}")
    print(f"  Drift starts at step: {config['data']['drift']['shift_start_step']}")
    print("-" * 60)

    client = httpx.Client(timeout=30.0)
    drift_announced = False

    for step in range(1, args.total + 1):
        features, label = stream.generate_single(step)

        try:
            resp = client.post(
                f"{args.api_url}/predict-and-learn",
                json={"features": features.tolist(), "label": int(label)},
            )
            resp.raise_for_status()
            result = resp.json()

            # Print progress every 100 steps
            if step % 100 == 0:
                m = result["metrics"]
                drift_flag = " ** DRIFT **" if result["drift_detected"] else ""
                print(
                    f"Step {step:>6} | "
                    f"F1: {m.get('f1', 0):.3f} | "
                    f"Static F1: {m.get('static_f1', 0):.3f} | "
                    f"AUC: {m.get('auc_roc', 0):.3f} | "
                    f"v{result['model_version']}"
                    f"{drift_flag}"
                )

            # Announce when drift zone begins
            if not drift_announced and step >= config["data"]["drift"]["shift_start_step"]:
                print(f"\n{'='*60}")
                print(f"  DRIFT ZONE BEGINS at step {step}")
                print(f"{'='*60}\n")
                drift_announced = True

        except httpx.HTTPError as e:
            print(f"Step {step}: HTTP error - {e}")

        if delay > 0:
            time.sleep(delay)

    client.close()
    print(f"\nSimulation complete. {args.total} transactions processed.")


if __name__ == "__main__":
    main()
