# Continual Fraud Detection

A stateful **continual learning** system for credit card fraud detection that adapts in real-time as new transactions arrive. Demonstrates how online learning outperforms static models when concept drift occurs.

## Architecture

```
┌──────────────┐     POST /predict-and-learn     ┌──────────────┐
│  Data Stream │ ──────────────────────────────►  │  FastAPI     │
│  (simulator) │                                  │  Server      │
└──────────────┘                                  └──────┬───────┘
                                                         │
                                          ┌──────────────┼──────────────┐
                                          │              │              │
                                    ┌─────▼─────┐ ┌─────▼─────┐ ┌─────▼─────┐
                                    │  Predict   │ │  Evaluate  │ │  Learn    │
                                    │  (before)  │ │  + Drift   │ │ partial   │
                                    │            │ │  Detection │ │ _fit()    │
                                    └────────────┘ └─────┬──────┘ └───────────┘
                                                         │
                                                  ┌──────▼───────┐
                                                  │  Checkpoint  │
                                                  │  Manager     │
                                                  └──────┬───────┘
                                                         │
┌──────────────┐     GET /metrics                 ┌──────▼───────┐
│  Streamlit   │ ◄──────────────────────────────  │  SQLite      │
│  Dashboard   │                                  │  Metrics DB  │
└──────────────┘                                  └──────────────┘
```

## Key Features

- **Prequential evaluation**: Test-then-train protocol — predictions are made *before* learning, ensuring honest out-of-sample metrics
- **Concept drift simulation**: Three modes — sudden, gradual, recurring
- **Static vs. Continual comparison**: Side-by-side visualization showing how the static model degrades while the continual learner adapts
- **Drift detection**: Rolling-window F1 comparison with automatic model rollback
- **Model versioning**: Checkpoint history with rollback support

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train initial model

```bash
python scripts/train_initial.py
```

### 3. Start the API server

```bash
uvicorn api.server:app --reload
```

### 4. Start the dashboard (new terminal)

```bash
streamlit run dashboard/app.py
```

### 5. Run the simulation (new terminal)

```bash
python scripts/simulate_stream.py --total 15000 --tps 50
```

Watch the dashboard update in real-time as transactions stream in. You'll see:
- Metrics evolving over time
- The static model degrading after drift
- The continual model recovering
- Drift detection events firing

## Configuration

Edit `config/config.yaml` to tune:

- **Model**: SGD or PassiveAggressive classifier parameters
- **Drift**: Type (sudden/gradual/recurring), magnitude, start step
- **Evaluation**: Rolling window size, drift threshold
- **Checkpoints**: Save interval, max kept, rollback behavior

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/predict-and-learn` | POST | Submit labeled transaction → predict, evaluate, learn |
| `/predict` | POST | Inference only (no learning) |
| `/metrics` | GET | Metric history and rolling stats |
| `/model/info` | GET | Model version and checkpoint manifest |
| `/model/rollback` | POST | Revert to a specific model version |
| `/health` | GET | Health check |

## Tech Stack

- **scikit-learn** — SGDClassifier with `partial_fit()` for online learning
- **FastAPI** — REST API for receiving transactions
- **Streamlit + Plotly** — Real-time monitoring dashboard
- **SQLite** — Metrics storage
- **joblib** — Model serialization
