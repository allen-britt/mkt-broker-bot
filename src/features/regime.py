"""Market regime classification utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from .indicators import atr, rolling_vol, sma

RegimeLabel = Literal[
    "uptrend_low_vol",
    "uptrend_high_vol",
    "range_low_vol",
    "range_high_vol",
    "downtrend_low_vol",
    "downtrend_high_vol",
]


@dataclass
class RegimeConfig:
    short_window: int = 20
    long_window: int = 50
    vol_window: int = 21
    atr_window: int = 14
    vol_thresholds: tuple[float, float] = (0.15, 0.35)


def classify_regime(df: pd.DataFrame, config: RegimeConfig | None = None) -> pd.Series:
    cfg = config or RegimeConfig()
    price = df["close"]
    short_ma = sma(price, cfg.short_window)
    long_ma = sma(price, cfg.long_window)
    trend_score = short_ma - long_ma

    historical_vol = rolling_vol(price, cfg.vol_window)
    atr_pct = atr(df, cfg.atr_window) / price

    low_threshold, high_threshold = cfg.vol_thresholds
    vol_state = pd.cut(
        atr_pct,
        bins=[-float("inf"), low_threshold, high_threshold, float("inf")],
        labels=["low_vol", "med_vol", "high_vol"],
    )

    def _label(row: pd.Series) -> str:
        trend = row["trend"]
        vol = row["vol_state"]
        if trend > 0:
            prefix = "uptrend"
        elif trend < 0:
            prefix = "downtrend"
        else:
            prefix = "range"

        if vol == "high_vol":
            suffix = "high_vol"
        else:
            suffix = "low_vol" if vol == "low_vol" else "high_vol"
        # convert medium vol to high for conservative default
        if vol == "med_vol":
            suffix = "high_vol"
        return f"{prefix}_{suffix}"

    regime = pd.DataFrame(
        {
            "trend": trend_score,
            "vol_state": vol_state,
        }
    )
    labels = regime.apply(_label, axis=1)
    return labels.astype("category")
