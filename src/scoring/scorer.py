"""Candidate scoring logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import pandas as pd

from ..strategies.base import TradePlan


@dataclass
class ScoreComponents:
    regime_match: float
    setup_quality: float
    liquidity: float
    volatility_fit: float
    expectancy: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "regime_match": self.regime_match,
            "setup_quality": self.setup_quality,
            "liquidity": self.liquidity,
            "volatility_fit": self.volatility_fit,
            "expectancy": self.expectancy,
        }


@dataclass
class ScoredCandidate:
    plan: TradePlan
    features: pd.Series
    components: ScoreComponents
    total_score: float
    passed_filters: bool
    fail_reason: str | None = None


class Scorer:
    """Blend qualitative filters and quantitative scores."""

    def __init__(self, settings: Dict[str, float | int | Dict[str, float]]) -> None:
        self.settings = settings
        self.min_score_threshold = float(settings.get("min_score_threshold", 0.6))
        self.top_n = int(settings.get("top_n", 20))
        self.min_volume = float(settings.get("liquidity_min_avg_volume", 0))
        bounds = settings.get("volatility_atr_pct_bounds", {"min": 0.0, "max": 1.0})
        self.vol_min = float(bounds.get("min", 0.0))
        self.vol_max = float(bounds.get("max", 1.0))

    def score_candidate(self, plan: TradePlan, features: pd.Series) -> ScoredCandidate:
        regime_match = 1.0 if str(features.get("regime", "")) == plan.regime else 0.0
        setup_quality = float(plan.confidence_proxy or 0.0)
        liquidity_value = float(features.get("volume_avg_20d", 0.0) or 0.0)
        atr_pct = float(features.get("atr_pct", 0.0) or 0.0)

        liquidity_pass = liquidity_value >= self.min_volume if self.min_volume > 0 else True
        if self.vol_min <= self.vol_max:
            volatility_pass = self.vol_min <= atr_pct <= self.vol_max
        else:
            volatility_pass = True

        liquidity_score = 1.0 if liquidity_pass else 0.0
        volatility_score = 1.0 if volatility_pass else 0.0

        expectancy = float(plan.score or 0.0)

        components = ScoreComponents(
            regime_match=regime_match,
            setup_quality=setup_quality,
            liquidity=liquidity_score,
            volatility_fit=volatility_score,
            expectancy=expectancy,
        )

        weights = {
            "regime_match": 0.2,
            "setup_quality": 0.25,
            "liquidity": 0.15,
            "volatility_fit": 0.2,
            "expectancy": 0.2,
        }

        total = sum(components.as_dict()[k] * w for k, w in weights.items())

        passed = all([liquidity_pass, volatility_pass]) and total >= self.min_score_threshold
        fail_reason = None
        if not liquidity_pass:
            fail_reason = "LIQUIDITY"
        elif not volatility_pass:
            fail_reason = "VOLATILITY"
        elif total < self.min_score_threshold:
            fail_reason = "SCORE"

        return ScoredCandidate(
            plan=plan,
            features=features,
            components=components,
            total_score=total,
            passed_filters=passed,
            fail_reason=fail_reason,
        )

    def rank(self, candidates: Iterable[ScoredCandidate]) -> List[ScoredCandidate]:
        filtered = [c for c in candidates if c.passed_filters]
        filtered.sort(key=lambda c: c.total_score, reverse=True)
        return filtered[: self.top_n]
