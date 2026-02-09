"""Universe management for mkt-broker-bot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import pandas as pd


@dataclass
class UniverseConfig:
    name: str
    custom_list_path: str | None = None


DEFAULT_SP500_TICKERS = [
    # truncated list; in production use up-to-date constituents
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "NVDA",
    "TSLA",
    "BRK-B",
    "UNH",
    "XOM",
]


def load_universe(config: UniverseConfig) -> List[str]:
    """Load ticker list based on configuration."""
    if config.custom_list_path:
        path = Path(config.custom_list_path)
        if not path.exists():
            raise FileNotFoundError(f"Custom universe file not found: {path}")
        tickers = (
            pd.read_csv(path)
            .iloc[:, 0]
            .astype(str)
            .str.upper()
            .str.strip()
            .tolist()
        )
    elif config.name.lower() == "sp500":
        tickers = DEFAULT_SP500_TICKERS
    else:
        raise ValueError(f"Unknown universe name: {config.name}")

    if not tickers:
        raise ValueError("Universe returned no tickers")

    return sorted(set(tickers))
