"""Data models for the triage funnel."""

from __future__ import annotations

from datetime import datetime
from typing import List

from pydantic import BaseModel, Field


class CharacterizationRecord(BaseModel):
    date: datetime
    ticker: str
    atr_pct: float = Field(default=0.0, ge=0.0)
    realized_vol: float = Field(default=0.0, ge=0.0)
    avg_volume: float = Field(default=0.0, ge=0.0)
    avg_dollar_volume: float = Field(default=0.0, ge=0.0)
    volume_stability: float = Field(default=0.0, ge=0.0)
    relative_volume: float = Field(default=0.0)
    event_sensitivity: str = "unknown"
    crowd_participation: float = Field(default=0.0)
    fundamental_stability: str = "neutral"
    regime: str = "unknown"
    tags: List[str] = Field(default_factory=list)
    sentiment_bias: float = 0.0
    sentiment_confidence: float = 0.0
    sentiment_trend: float = 0.0
    sentiment_coverage: float = 0.0
    sentiment_label: str = "neutral"
    pattern_bull_score: float = Field(default=0.0, ge=0.0)
    pattern_bear_score: float = Field(default=0.0, ge=0.0)
    pattern_signal: str = "neutral"


class ActionabilityRecord(BaseModel):
    date: datetime
    ticker: str
    actionability_score: int = Field(ge=1, le=100)
    tier: str
    final_tier: str
    liquidity_score: float = Field(default=0.0)
    volatility_score: float = Field(default=0.0)
    crowd_score: float = Field(default=0.0)
    regime_fit_score: float = Field(default=0.0)
    context_summary: str = ""
    news_summary: str = ""
    escalated: bool = False
    base_tier: str
    sentiment_bias: float = 0.0
    sentiment_confidence: float = 0.0
    sentiment_trend: float = 0.0
    sentiment_coverage: float = 0.0
    sentiment_label: str = "neutral"
    pattern_bull_score: float = 0.0
    pattern_bear_score: float = 0.0
    pattern_signal: str = "neutral"


class PatternMatchRecord(BaseModel):
    date: datetime
    ticker: str
    pattern_name: str
    pattern_score: float = Field(ge=0.0, le=1.0)
    rationale: str
    escalate: bool
    tier_before: str
    tier_after: str
