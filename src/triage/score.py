"""Actionability scoring for the triage funnel."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, List

import numpy as np
import pandas as pd

from .models import ActionabilityRecord, CharacterizationRecord
from .tiers import tier_for_score


def _percentile_series(values: pd.Series) -> pd.Series:
    if values.empty:
        return values
    ranks = values.rank(pct=True, method="average")
    return ranks.fillna(0.0).clip(0.0, 1.0)


def _volatility_score(percentiles: pd.Series) -> pd.Series:
    # Bell-shaped preference centred around the median
    return (4.0 * percentiles * (1.0 - percentiles)).clip(0.0, 1.0)


def _liquidity_score(percentiles: pd.Series) -> pd.Series:
    return percentiles.clip(0.0, 1.0)


def _crowd_score(percentiles: pd.Series) -> pd.Series:
    return percentiles.clip(0.0, 1.0)


REGIME_TO_STRATEGY = {
    "trend": {"trend_continuation", "vol_expansion"},
    "range": {"mean_reversion"},
    "downtrend": {"mean_reversion", "vol_expansion"},
}


def _regime_fit_score(regime: str, enabled_strategies: Iterable[str]) -> float:
    normalized = regime.lower()
    for key, strategies in REGIME_TO_STRATEGY.items():
        if key in normalized:
            return 1.0 if strategies.intersection(enabled_strategies) else 0.0
    # default: if regime unknown but strategies exist, treat as neutral
    return 0.5


def score_actionability(
    characterizations: List[CharacterizationRecord],
    enabled_strategies: Iterable[str],
    market_regime: str,
    liquidity_min_dollar_volume: float,
) -> List[ActionabilityRecord]:
    if not characterizations:
        return []

    df = pd.DataFrame([record.model_dump() for record in characterizations])
    enabled = set(enabled_strategies)

    vol_values = df["atr_pct"].fillna(0.0).clip(lower=0.0)
    vol_percentiles = _percentile_series(vol_values)
    volatility_score = _volatility_score(vol_percentiles)

    liquidity_values = df["avg_dollar_volume"].fillna(0.0).clip(lower=0.0)
    liquidity_percentiles = _percentile_series(liquidity_values)
    liquidity_score = _liquidity_score(liquidity_percentiles)

    crowd_values = df["crowd_participation"].fillna(0.0).clip(lower=0.0)
    crowd_percentiles = _percentile_series(crowd_values)
    crowd_score = _crowd_score(crowd_percentiles)

    regime_fit = df["regime"].apply(lambda r: _regime_fit_score(str(r or ""), enabled))

    sentiment_bias = df["sentiment_bias"].fillna(0.0).clip(-1.0, 1.0)
    sentiment_conf = df["sentiment_confidence"].fillna(0.0).clip(0.0, 1.0)
    sentiment_trend = df["sentiment_trend"].fillna(0.0)
    sentiment_coverage = df["sentiment_coverage"].fillna(0.0)
    sentiment_label = df["sentiment_label"].fillna("neutral")
    sentiment_signal = sentiment_bias * sentiment_conf

    pattern_bull = df["pattern_bull_score"].fillna(0.0)
    pattern_bear = df["pattern_bear_score"].fillna(0.0)
    pattern_signal = (pattern_bull - pattern_bear).clip(-1.0, 1.0)

    composite = (
        0.25 * liquidity_score
        + 0.20 * volatility_score
        + 0.20 * crowd_score
        + 0.20 * regime_fit
        + 0.10 * sentiment_signal
        + 0.05 * pattern_signal
    )

    actionability_scores = (composite * 100.0).round().clip(lower=1, upper=100).astype(int)

    liquidity_gate = liquidity_values < liquidity_min_dollar_volume
    actionability_scores = actionability_scores.where(~liquidity_gate, other=np.minimum(40, actionability_scores))

    records: List[ActionabilityRecord] = []
    tier_counter = Counter()

    for idx, record in df.iterrows():
        score = int(actionability_scores.iloc[idx])
        tier = tier_for_score(score)
        tier_counter[tier] += 1
        context_summary = (
            f"Market regime: {market_regime}; Ticker regime: {record['regime']}"
        )
        action_record = ActionabilityRecord(
            date=record["date"],
            ticker=record["ticker"],
            actionability_score=score,
            tier=tier,
            final_tier=tier,
            liquidity_score=float(liquidity_score.iloc[idx]),
            volatility_score=float(volatility_score.iloc[idx]),
            crowd_score=float(crowd_score.iloc[idx]),
            regime_fit_score=float(regime_fit.iloc[idx]),
            context_summary=context_summary,
            news_summary="News summary unavailable (stub).",
            escalated=False,
            base_tier=tier,
            sentiment_bias=float(sentiment_bias.iloc[idx]),
            sentiment_confidence=float(sentiment_conf.iloc[idx]),
            sentiment_trend=float(sentiment_trend.iloc[idx]),
            sentiment_coverage=float(sentiment_coverage.iloc[idx]),
            sentiment_label=str(sentiment_label.iloc[idx]),
            pattern_bull_score=float(pattern_bull.iloc[idx]),
            pattern_bear_score=float(pattern_bear.iloc[idx]),
            pattern_signal=str(df["pattern_signal"].fillna("neutral").iloc[idx]),
        )
        records.append(action_record)

    return records
