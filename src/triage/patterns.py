"""Pattern detection for actionable tickers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import pandas as pd

from .models import PatternMatchRecord


@dataclass
class PatternConfig:
    breakout_threshold: float = 0.02
    pullback_threshold: float = 0.03
    range_threshold: float = 0.015
    pattern_escalate_threshold: float = 0.6


def _breakout_from_compression(latest: pd.Series) -> tuple[float, str]:
    atr_pct = float(latest.get("atr_pct", 0.0) or 0.0)
    sma_diff = float(latest.get("sma_diff_pct", 0.0) or 0.0)
    adx = float(latest.get("adx", 0.0) or 0.0)
    close = float(latest.get("close", 0.0) or 0.0)
    prev_close = float(latest.get("close_prev", close) or close)

    compression = atr_pct < 0.02 and adx < 20
    breakout = close > prev_close * (1 + 0.01) and sma_diff > 0

    if compression and breakout:
        score = min(1.0, 0.5 + (close - prev_close) / prev_close * 5)
        rationale = "Compression resolved upward with fresh breakout."
        return score, rationale
    return 0.0, "No breakout signal."


def _pullback_in_trend(latest: pd.Series) -> tuple[float, str]:
    sma_short = float(latest.get("sma_short", 0.0) or 0.0)
    sma_long = float(latest.get("sma_long", 0.0) or 0.0)
    rsi = float(latest.get("rsi", 50.0) or 50.0)
    close = float(latest.get("close", 0.0) or 0.0)
    atr = float(latest.get("atr", 0.0) or 0.0)
    prior_close = float(latest.get("close_prev", close) or close)

    trend = sma_short > sma_long * 1.01
    pullback = close < sma_short and rsi < 50 and (prior_close - close) > 0

    if trend and pullback and atr > 0:
        depth = (sma_short - close) / atr
        score = min(1.0, 0.4 + depth / 5.0)
        rationale = "Pullback within uptrend offering potential continuation entry."
        return score, rationale
    return 0.0, "No pullback setup."


def _range_bounce(latest: pd.Series) -> tuple[float, str]:
    sma_short = float(latest.get("sma_short", 0.0) or 0.0)
    sma_long = float(latest.get("sma_long", 0.0) or 0.0)
    close = float(latest.get("close", 0.0) or 0.0)
    atr = float(latest.get("atr", 0.0) or 0.0)
    rsi = float(latest.get("rsi", 50.0) or 50.0)

    range_condition = abs(sma_short - sma_long) / max(sma_long, 1e-6) < 0.01
    bounce = rsi < 40 and atr > 0

    if range_condition and bounce:
        score = min(1.0, 0.4 + (40 - rsi) / 20)
        rationale = "Range-bound pullback potentially bouncing from support."
        return score, rationale
    return 0.0, "No range bounce signal."


PATTERN_FUNCTIONS = {
    "breakout_from_compression": _breakout_from_compression,
    "pullback_in_trend": _pullback_in_trend,
    "range_bounce": _range_bounce,
}


def detect_patterns(
    features_by_ticker: Dict[str, pd.DataFrame],
    current_date: pd.Timestamp,
    actionable_tickers: Sequence[str],
    config: PatternConfig | None = None,
) -> List[PatternMatchRecord]:
    cfg = config or PatternConfig()
    records: List[PatternMatchRecord] = []

    for ticker in actionable_tickers:
        frame = features_by_ticker.get(ticker)
        if frame is None or current_date not in frame.index:
            continue

        if "close_prev" not in frame.columns:
            frame = frame.copy()
            frame["close_prev"] = frame["close"].shift(1)

        latest = frame.loc[: current_date].iloc[-1]

        for pattern_name, func in PATTERN_FUNCTIONS.items():
            score, rationale = func(latest)
            if score <= 0:
                continue
            escalate = score >= cfg.pattern_escalate_threshold
            record = PatternMatchRecord(
                date=current_date.to_pydatetime(),
                ticker=ticker,
                pattern_name=pattern_name,
                pattern_score=score,
                rationale=rationale,
                escalate=escalate,
                tier_before="",  # to be set by caller
                tier_after="",  # to be set by caller
            )
            records.append(record)

    return records


def apply_patterns(
    action_records: List["ActionabilityRecord"],
    patterns: List[PatternMatchRecord],
) -> Tuple[set[str], set[str]]:
    from .models import ActionabilityRecord  # local import to avoid cycle

    ticker_to_action = {record.ticker: record for record in action_records}
    scanned: set[str] = set()
    escalated: set[str] = set()

    for pattern_record in patterns:
        action_record = ticker_to_action.get(pattern_record.ticker)
        if action_record is None:
            continue
        scanned.add(pattern_record.ticker)
        pattern_record.tier_before = action_record.final_tier
        new_tier = action_record.final_tier
        regime_ok = action_record.regime_fit_score >= 0.5
        if action_record.final_tier == "watchlist" and pattern_record.escalate and regime_ok:
            new_tier = "actionable"
            if not action_record.escalated:
                escalated.add(action_record.ticker)
            action_record.escalated = True
            action_record.final_tier = new_tier
        pattern_record.tier_after = new_tier

    return scanned, escalated
