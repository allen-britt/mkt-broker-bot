"""Candlestick pattern utilities for price action analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd


@dataclass
class CandlestickConfig:
    bullish_weight: float = 1.0
    bearish_weight: float = 1.0
    neutral_weight: float = 0.0


def _body_size(df: pd.DataFrame) -> pd.Series:
    return (df["close"] - df["open"]).abs()


def _upper_shadow(df: pd.DataFrame) -> pd.Series:
    return df["high"] - df[["close", "open"]].max(axis=1)


def _lower_shadow(df: pd.DataFrame) -> pd.Series:
    return df[["close", "open"]].min(axis=1) - df["low"]


def _is_bullish(df: pd.DataFrame) -> pd.Series:
    return df["close"] > df["open"]


def _is_bearish(df: pd.DataFrame) -> pd.Series:
    return df["close"] < df["open"]


def _prior(df: pd.DataFrame) -> pd.DataFrame:
    return df.shift(1)


def _engulfing(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    prev = _prior(df)
    bullish = (
        _is_bullish(df)
        & _is_bearish(prev)
        & (df["close"] >= prev[["close", "open"]].max(axis=1))
        & (df["open"] <= prev[["close", "open"]].min(axis=1))
    )
    bearish = (
        _is_bearish(df)
        & _is_bullish(prev)
        & (df["close"] <= prev[["close", "open"]].min(axis=1))
        & (df["open"] >= prev[["close", "open"]].max(axis=1))
    )
    return bullish, bearish


def _hammer_like(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    body = _body_size(df)
    upper = _upper_shadow(df)
    lower = _lower_shadow(df)
    avg_body = body.rolling(10, min_periods=1).mean()
    small_body = body <= avg_body
    hammer = (_is_bullish(df)) & (lower >= body * 2) & (upper <= body)
    inverted = (_is_bearish(df)) & (upper >= body * 2) & (lower <= body)
    hammer &= small_body
    inverted &= small_body
    return hammer, inverted


def _doji(df: pd.DataFrame) -> pd.Series:
    body = _body_size(df)
    avg_body = body.rolling(10, min_periods=1).mean()
    return body <= avg_body * 0.1


def compute_candlestick_features(
    ohlcv: pd.DataFrame,
    config: CandlestickConfig | None = None,
) -> pd.DataFrame:
    """Compute lightweight candlestick pattern scores.

    Parameters
    ----------
    ohlcv:
        DataFrame containing columns open, high, low, close.
    config:
        Optional configuration for weighting pattern signals.
    """

    if ohlcv.empty:
        return pd.DataFrame(index=ohlcv.index)

    cfg = config or CandlestickConfig()
    df = ohlcv.copy()

    bullish_engulfing, bearish_engulfing = _engulfing(df)
    hammer, shooting_star = _hammer_like(df)
    doji = _doji(df)

    bullish_score = np.zeros(len(df), dtype=float)
    bearish_score = np.zeros(len(df), dtype=float)

    bullish_score = np.where(bullish_engulfing, cfg.bullish_weight * 0.6, bullish_score)
    bullish_score = np.where(hammer, bullish_score + cfg.bullish_weight * 0.4, bullish_score)

    bearish_score = np.where(bearish_engulfing, cfg.bearish_weight * 0.6, bearish_score)
    bearish_score = np.where(shooting_star, bearish_score + cfg.bearish_weight * 0.4, bearish_score)

    bullish_score = np.clip(bullish_score, 0.0, 1.0)
    bearish_score = np.clip(bearish_score, 0.0, 1.0)

    signal = np.full(len(df), "neutral", dtype=object)
    signal = np.where(bullish_score > bearish_score, "bullish_reversal", signal)
    signal = np.where(bearish_score > bullish_score, "bearish_reversal", signal)
    signal = np.where(doji & (bullish_score == bearish_score), "indecision", signal)

    features = pd.DataFrame(
        {
            "pattern_bull_score": bullish_score,
            "pattern_bear_score": bearish_score,
            "pattern_signal": signal,
        },
        index=df.index,
    )
    return features
