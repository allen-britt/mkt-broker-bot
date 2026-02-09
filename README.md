# mkt-broker-bot (MVP)

Validation-first market monitoring system:
- Ingests daily OHLCV for a ticker universe (v0: yfinance)
- Builds features + regime classification
- Generates TradePlans from 3 strategies
- Ranks candidates with transparent scoring
- Runs a paper simulator (next-day open entry, bracket stop/target)
- Walk-forward validation and artifact output
- Streamlit dashboard for review

## Features

- Daily OHLCV ingestion for S&P 500 via yfinance
- Feature engineering (trend, volatility, technical indicators)
- Strategy setup detection (trend continuation, mean reversion, vol expansion)
- Broker-style triage funnel (Characterize → Score → Tier → Analyze → Pattern Confirm → Escalate)
- Trade plan scoring and ranking with risk controls
- Paper trading simulator with bracket targets/stops
- Walk-forward validation support
- Streamlit dashboard for inspection
- Knowledge graph export for downstream analytics

This is an engineering project for research and learning. Not investment advice.

---

## Quickstart

### 1) Create venv & install
```bash
python -m venv .venv

# Windows:
.venv\Scripts\activate

# macOS/Linux:
source .venv/bin/activate

pip install -U pip
pip install -e .
```

### 2) Run an end-to-end backtest + paper sim

Example: run on a shorter window first (faster):

```bash
python -m src.cli run --start 2022-01-01 --end 2024-12-31
```

### 3) Inspect the knowledge graph artifact

Every pipeline run materialises a ticker-centric knowledge graph you can feed into
graph databases or other analytics surfaces.

- The exporter is invoked automatically at the end of `src.pipeline.run.run_pipeline`
  (@src/pipeline/run.py#720-731) and uses `src.kg.exporter.build_graph_document`
  (@src/kg/exporter.py#49-364).
- The graph is written to `runs/<timestamp>/knowledge_graph.json` alongside the
  other run artifacts.
- `GraphDocument` nodes capture tickers, daily sentiment snapshots, actionability
  states, candlestick pattern events, strategy attempts, and executed trades, each
  wired together with typed edges for temporal and causal context
  (@src/kg/models.py#1-82).
- The JSON structure mirrors the `GraphDocument` dataclass:
  ```json
  {
    "metadata": { ... },
    "nodes": [ { "id": "ticker:SPY", "type": "ticker", ... }, ... ],
    "edges": [ { "source": "ticker:SPY", "target": "sentiment:SPY:2025-01-15", ... }, ... ]
  }
  ```
- Downstream consumers can ingest the file directly (it's UTF-8 JSON). For typed
  usage, reconstruct `GraphDocument` instances by iterating the JSON payload into
  `Node`/`Edge` dataclasses from `src.kg.models`.

For ad-hoc graph regeneration, import the exporter and pass in the latest run
artifacts:

```python
import json
from pathlib import Path

import pandas as pd

from src.kg.exporter import build_graph_document

run_dir = Path("runs/20260205_133148")
graph = build_graph_document(
    run_dir=run_dir,
    metadata=json.loads((run_dir / "run_metadata.json").read_text()),
    metrics=json.loads((run_dir / "metrics.json").read_text()),
    candidates=pd.read_csv(run_dir / "ranked_candidates.csv"),
    actionability=pd.read_csv(run_dir / "actionability_ranking.csv"),
    patterns=pd.read_csv(run_dir / "patterns.csv"),
    attempts=pd.read_csv(run_dir / "strategy_attempts.csv"),
    trades=pd.read_csv(run_dir / "executed_trades.csv"),
)
(run_dir / "knowledge_graph.json").write_text(
    json.dumps(graph.to_dict(), indent=2)
)
```

This keeps the graph export logic reusable for notebooks, orchestration layers, or
alternative storage backends.

## CI / CD

- Continuous integration runs via GitHub Actions (`.github/workflows/ci.yml`) on pushes
  and pull requests targeting `main`/`master`.
- The workflow installs project + dev extras (`pip install -e .[dev]`) and executes
  the pytest suite. Add new regression tests under `tests/` to extend coverage.
- To run locally before pushing:
  ```bash
  python -m pytest
  ```

## License

Released under the [MIT License](LICENSE).
