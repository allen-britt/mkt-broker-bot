"""Sentiment ingestion utilities for OSINT-driven bias metrics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import pandas as pd


@dataclass
class SentimentSnapshot:
    ticker: str
    date: pd.Timestamp
    bias: float
    confidence: float
    coverage_count: int
    trend: float

    @property
    def label(self) -> str:
        if self.bias >= 0.25:
            return "bullish"
        if self.bias <= -0.25:
            return "bearish"
        return "neutral"


def load_sentiment_signals(path: Path) -> pd.DataFrame:
    """Load precomputed sentiment signals from CSV/Parquet."""
    if not path.exists():
        raise FileNotFoundError(f"Sentiment data not found at {path}")
    if path.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    if "date" not in df.columns:
        raise ValueError("Sentiment data must contain a 'date' column")
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def get_sentiment_snapshot(
    sentiment_df: pd.DataFrame,
    ticker: str,
    date: pd.Timestamp,
) -> SentimentSnapshot | None:
    """Return the latest sentiment snapshot on/before date for ticker."""

    if sentiment_df.empty:
        return None

    subset = sentiment_df[sentiment_df["ticker"] == ticker]
    if subset.empty:
        return None

    subset = subset[subset["date"] <= date]
    if subset.empty:
        return None

    latest = subset.sort_values("date").iloc[-1]
    return SentimentSnapshot(
        ticker=ticker,
        date=pd.Timestamp(latest["date"]),
        bias=float(latest.get("bias", 0.0)),
        confidence=float(latest.get("confidence", 0.0)),
        coverage_count=int(latest.get("coverage_count", 0)),
        trend=float(latest.get("trend", 0.0)),
    )


def merge_sentiment_features(
    features: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame:
    """Join sentiment metrics onto feature frame by date."""

    if features.empty:
        return features

    if sentiment_df.empty:
        features = features.copy()
        features["sentiment_bias"] = 0.0
        features["sentiment_confidence"] = 0.0
        features["sentiment_trend"] = 0.0
        features["sentiment_coverage"] = 0.0
        features["sentiment_label"] = "neutral"
        return features

    snap_df = sentiment_df[sentiment_df["ticker"] == ticker].copy()
    if snap_df.empty:
        features = features.copy()
        features["sentiment_bias"] = 0.0
        features["sentiment_confidence"] = 0.0
        features["sentiment_trend"] = 0.0
        features["sentiment_coverage"] = 0.0
        features["sentiment_label"] = "neutral"
        return features

    snap_df = snap_df.sort_values("date")
    snap_df = snap_df.rename(columns={"date": "sentiment_date"})
    snap_df = snap_df.drop_duplicates(subset=["sentiment_date"], keep="last")
    snap_df = snap_df.set_index("sentiment_date")

    merged = features.copy()
    merged = merged.join(snap_df, how="left")
    merged = merged.sort_index()

    merged["sentiment_bias"] = merged["bias"].ffill().fillna(0.0)
    merged["sentiment_confidence"] = merged["confidence"].ffill().fillna(0.0)
    merged["sentiment_trend"] = merged["trend"].ffill().fillna(0.0)
    merged["sentiment_coverage"] = merged["coverage_count"].ffill().fillna(0.0)

    merged["sentiment_label"] = pd.cut(
        merged["sentiment_bias"],
        bins=[-float("inf"), -0.25, 0.25, float("inf")],
        labels=["bearish", "neutral", "bullish"],
    ).astype(str)

    merged = merged.drop(columns=["bias", "confidence", "trend", "coverage_count"], errors="ignore")

    return merged
