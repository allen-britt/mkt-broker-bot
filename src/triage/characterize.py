"""Characterization step for the triage funnel."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from .models import CharacterizationRecord


def characterize_universe(
    features_by_ticker: Dict[str, pd.DataFrame],
    current_date: pd.Timestamp,
) -> List[CharacterizationRecord]:
    """Compute lightweight characterization metrics for each ticker."""

    records: List[CharacterizationRecord] = []
    for ticker, frame in features_by_ticker.items():
        if current_date not in frame.index:
            continue

        slice_df = frame.loc[: current_date]
        latest = slice_df.iloc[-1]

        close = float(latest.get("close", 0.0) or 0.0)
        volume_window = slice_df["volume"].tail(20)
        avg_volume = float(latest.get("volume_avg_20d", volume_window.mean() or 0.0) or 0.0)
        volume_value = float(latest.get("volume", 0.0) or 0.0)

        avg_dollar_volume = avg_volume * close

        volume_stability = 0.0
        if avg_volume > 0 and len(volume_window) > 1:
            std_dev = float(volume_window.std(ddof=0) or 0.0)
            ratio = std_dev / avg_volume if avg_volume else 0.0
            volume_stability = max(0.0, min(1.0, 1.0 / (1.0 + ratio)))

        relative_volume = 0.0
        if avg_volume > 0:
            relative_volume = volume_value / avg_volume

        atr_pct = float(latest.get("atr_pct", 0.0) or 0.0)
        realized_vol = float(latest.get("volatility_21d", 0.0) or 0.0)
        regime = str(latest.get("regime", "unknown"))

        sentiment_bias = float(latest.get("sentiment_bias", 0.0) or 0.0)
        sentiment_confidence = float(latest.get("sentiment_confidence", 0.0) or 0.0)
        sentiment_trend = float(latest.get("sentiment_trend", 0.0) or 0.0)
        sentiment_coverage = float(latest.get("sentiment_coverage", 0.0) or 0.0)
        sentiment_label = str(latest.get("sentiment_label", "neutral"))

        pattern_bull_score = float(latest.get("pattern_bull_score", 0.0) or 0.0)
        pattern_bear_score = float(latest.get("pattern_bear_score", 0.0) or 0.0)
        pattern_signal = str(latest.get("pattern_signal", "neutral"))

        tags: List[str] = []
        if relative_volume >= 1.5:
            tags.append("high_rel_volume")
        if regime:
            tags.append(f"regime:{regime}")

        record = CharacterizationRecord(
            date=current_date.to_pydatetime(),
            ticker=ticker,
            atr_pct=atr_pct,
            realized_vol=realized_vol,
            avg_volume=avg_volume,
            avg_dollar_volume=avg_dollar_volume,
            volume_stability=volume_stability,
            relative_volume=relative_volume,
            event_sensitivity="unknown",
            crowd_participation=relative_volume,
            fundamental_stability="neutral",
            regime=regime,
            tags=tags,
            sentiment_bias=sentiment_bias,
            sentiment_confidence=sentiment_confidence,
            sentiment_trend=sentiment_trend,
            sentiment_coverage=sentiment_coverage,
            sentiment_label=sentiment_label,
            pattern_bull_score=pattern_bull_score,
            pattern_bear_score=pattern_bear_score,
            pattern_signal=pattern_signal,
        )
        records.append(record)

    return records
