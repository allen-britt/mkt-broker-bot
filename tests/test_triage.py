from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from src.triage.models import ActionabilityRecord, CharacterizationRecord, PatternMatchRecord
from src.triage.patterns import apply_patterns, detect_patterns
from src.triage.score import score_actionability
from src.triage.tiers import tier_for_score


def _char_record(
    ticker: str,
    atr_pct: float,
    avg_volume: float,
    avg_dollar_volume: float,
    relative_volume: float = 1.0,
    regime: str = "uptrend",
    sentiment_bias: float = 0.3,
    sentiment_confidence: float = 0.5,
    sentiment_trend: float = 0.1,
    sentiment_coverage: float = 5.0,
    sentiment_label: str = "bullish",
    pattern_bull_score: float = 0.4,
    pattern_bear_score: float = 0.1,
    pattern_signal: str = "bullish_reversal",
) -> CharacterizationRecord:
    return CharacterizationRecord(
        date=datetime(2024, 1, 2),
        ticker=ticker,
        atr_pct=atr_pct,
        realized_vol=atr_pct,
        avg_volume=avg_volume,
        avg_dollar_volume=avg_dollar_volume,
        volume_stability=0.8,
        relative_volume=relative_volume,
        event_sensitivity="unknown",
        crowd_participation=relative_volume,
        fundamental_stability="neutral",
        regime=regime,
        tags=[],
        sentiment_bias=sentiment_bias,
        sentiment_confidence=sentiment_confidence,
        sentiment_trend=sentiment_trend,
        sentiment_coverage=sentiment_coverage,
        sentiment_label=sentiment_label,
        pattern_bull_score=pattern_bull_score,
        pattern_bear_score=pattern_bear_score,
        pattern_signal=pattern_signal,
    )


def test_actionability_scoring_range_and_tiers():
    characterizations = [
        _char_record("AAA", atr_pct=0.02, avg_volume=1_500_000, avg_dollar_volume=150_000_000, relative_volume=1.5),
        _char_record("BBB", atr_pct=0.05, avg_volume=800_000, avg_dollar_volume=40_000_000, relative_volume=1.1),
        _char_record("LOW", atr_pct=0.03, avg_volume=50_000, avg_dollar_volume=400_000, relative_volume=0.4),
    ]

    action_records = score_actionability(
        characterizations,
        enabled_strategies=["trend_continuation", "mean_reversion"],
        market_regime="bull",
        liquidity_min_dollar_volume=1_000_000,
    )

    assert len(action_records) == 3
    for record in action_records:
        assert 1 <= record.actionability_score <= 100
        assert record.final_tier == tier_for_score(record.actionability_score)

    low_record = next(record for record in action_records if record.ticker == "LOW")
    assert low_record.actionability_score <= 40
    assert low_record.final_tier == "ignore"


def test_pattern_only_runs_on_80_plus():
    dates = pd.date_range("2024-01-01", periods=2, freq="D")
    actionable_df = pd.DataFrame(
        {
            "open": [99.0, 102.0],
            "high": [101.0, 104.0],
            "low": [98.0, 101.0],
            "close": [100.0, 103.0],
            "volume": [1_000_000, 1_200_000],
            "atr": [1.0, 1.0],
            "atr_pct": [0.015, 0.015],
            "sma_short": [99.0, 102.5],
            "sma_long": [98.0, 101.5],
            "sma_diff_pct": [0.01, 0.02],
            "adx": [10.0, 12.0],
            "rsi": [55.0, 60.0],
        },
        index=dates,
    )
    other_df = actionable_df.copy()

    features_by_ticker = {"AAA": actionable_df, "CCC": other_df}
    actionable_tickers = ["AAA"]

    patterns = detect_patterns(features_by_ticker, dates[-1], actionable_tickers)

    assert patterns
    assert {record.ticker for record in patterns}.issubset(set(actionable_tickers))


def test_escalation_logic_moves_watchlist_to_actionable():
    base_date = datetime(2024, 1, 2)
    action_records = [
        ActionabilityRecord(
            date=base_date,
            ticker="AAA",
            actionability_score=95,
            tier="actionable",
            final_tier="actionable",
            liquidity_score=0.9,
            volatility_score=0.6,
            crowd_score=0.7,
            regime_fit_score=1.0,
            context_summary="",
            news_summary="",
            escalated=False,
            base_tier="actionable",
        ),
        ActionabilityRecord(
            date=base_date,
            ticker="BBB",
            actionability_score=85,
            tier="watchlist",
            final_tier="watchlist",
            liquidity_score=0.6,
            volatility_score=0.5,
            crowd_score=0.6,
            regime_fit_score=1.0,
            context_summary="",
            news_summary="",
            escalated=False,
            base_tier="watchlist",
        ),
    ]

    patterns = [
        PatternMatchRecord(
            date=base_date,
            ticker="BBB",
            pattern_name="breakout_from_compression",
            pattern_score=0.8,
            rationale="",
            escalate=True,
            tier_before="",
            tier_after="",
        )
    ]

    scanned, escalated = apply_patterns(action_records, patterns)

    assert "BBB" in scanned
    assert "BBB" in escalated

    updated = next(record for record in action_records if record.ticker == "BBB")
    assert updated.final_tier == "actionable"
    assert updated.escalated is True
