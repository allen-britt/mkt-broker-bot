"""OHLCV ingestion utilities using yfinance."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, Iterable, Optional

import pandas as pd
import yfinance as yf

from .store import StoreManager


def _ticker_cache_path(store: StoreManager, ticker: str) -> str:
    return str(store.data_path("ohlcv", f"{ticker}.parquet"))


def download_ohlcv(
    tickers: Iterable[str],
    start: str,
    end: Optional[str],
    store: StoreManager,
    force_refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Download daily OHLCV for tickers, caching to parquet."""
    results: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        path = store.data_path("ohlcv", f"{ticker}.parquet")
        if path.exists() and not force_refresh:
            df = pd.read_parquet(path)
            results[ticker] = df
            continue

        data = yf.download(
            ticker,
            start=start,
            end=end,
            interval="1d",
            auto_adjust=False,
            progress=False,
            group_by="ticker",
        )
        if data.empty:
            raise ValueError(f"No data returned for {ticker}")

        df = data.sort_index()

        if isinstance(df.columns, pd.MultiIndex):
            unique_first_level = df.columns.get_level_values(0).unique()
            if len(unique_first_level) == 1:
                df = df.droplevel(0, axis=1)
            else:
                df.columns = ["_".join([str(level) for level in col if level]) for col in df.columns]

        df = df.reset_index()

        rename_map = {
            "Date": "date",
            "date": "date",
            "Datetime": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Adj_Close": "adj_close",
            "Volume": "volume",
        }
        df.rename(columns=lambda c: rename_map.get(c, c.lower() if isinstance(c, str) else c), inplace=True)

        if "date" not in df.columns:
            raise KeyError("Missing date column after download")

        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df = df.set_index("date")
        df.to_parquet(path)
        results[ticker] = df
    return results


def load_cached_ohlcv(
    tickers: Iterable[str],
    store: StoreManager,
) -> Dict[str, pd.DataFrame]:
    """Load cached OHLCV data for tickers."""
    data: Dict[str, pd.DataFrame] = {}
    for ticker in tickers:
        path = store.data_path("ohlcv", f"{ticker}.parquet")
        if not path.exists():
            raise FileNotFoundError(f"Missing cached data for {ticker}")
        df = pd.read_parquet(path)
        data[ticker] = df
    return data
