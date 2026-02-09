"""Build feature DataFrame for a ticker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import pandas as pd

from . import indicators
from .regime import RegimeConfig, classify_regime


@dataclass
class FeatureFrameConfig:
    short_ma: int = 20
    long_ma: int = 50
    rsi: int = 14
    atr: int = 14
    adx: int = 14
    vol_window: int = 21


def build_feature_frame(
    ohlcv: pd.DataFrame,
    config: FeatureFrameConfig | None = None,
) -> pd.DataFrame:
    cfg = config or FeatureFrameConfig()
    df = ohlcv.copy()

    df["return_1d"] = indicators.returns(df["close"], 1)
    df["return_5d"] = indicators.returns(df["close"], 5)
    df["sma_short"] = indicators.sma(df["close"], cfg.short_ma)
    df["sma_long"] = indicators.sma(df["close"], cfg.long_ma)
    df["sma_diff_pct"] = (df["sma_short"] - df["sma_long"]) / df["sma_long"]
    df["rsi"] = indicators.rsi(df["close"], cfg.rsi)
    df["atr"] = indicators.atr(df, cfg.atr)
    df["atr_pct"] = df["atr"] / df["close"]
    df["adx"] = indicators.adx(df, cfg.adx)
    df["volatility_21d"] = indicators.rolling_vol(df["close"], cfg.vol_window)
    df["volume_avg_20d"] = df["volume"].rolling(20).mean()
    df["gap_pct"] = df["open"].pct_change()

    df["regime"] = classify_regime(
        df,
        RegimeConfig(
            short_window=cfg.short_ma,
            long_window=cfg.long_ma,
            vol_window=cfg.vol_window,
            atr_window=cfg.atr,
        ),
    )

    df.dropna(inplace=True)
    return df
