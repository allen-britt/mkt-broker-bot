"""Strategy interfaces and trade plan schema."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field


class TradePlan(BaseModel):
    ticker: str
    timestamp: datetime
    strategy_name: str
    regime: str
    entry_rule: str
    entry_price: float
    stop_price: float
    target_price: float
    time_stop_days: int
    position_size_shares: float = 0.0
    risk_per_trade_usd: float = 0.0
    score: float = 0.0
    confidence_proxy: float = 0.0
    rationale: str = ""
    data_snapshot_hash: str

    class Config:
        frozen = True


@dataclass
class StrategyContext:
    settings: Dict[str, Any]
    execution: Dict[str, Any]
    risk: Dict[str, Any]
    walk_forward_stats: Dict[str, Dict[str, float]]


class Strategy(ABC):
    name: str
    required_columns: Tuple[str, ...] = ()
    min_bars: int = 0

    def __init__(self, name: Optional[str] = None) -> None:
        self.name = name or self.__class__.__name__.replace("Strategy", "").lower()

    @abstractmethod
    def generate(
        self,
        ticker: str,
        features: pd.DataFrame,
        context: StrategyContext,
    ) -> List[TradePlan]:
        """Return zero or more TradePlan candidates."""

    def _latest_row(self, features: pd.DataFrame) -> pd.Series:
        if features.empty:
            raise ValueError("Features frame is empty")
        return features.iloc[-1]

    def generate_with_reason(
        self,
        ticker: str,
        features: pd.DataFrame,
        context: StrategyContext,
    ) -> Tuple[List[TradePlan], str]:
        plans = self.generate(ticker, features, context)
        return plans, ""


def build_strategies(names: Iterable[str], context: StrategyContext) -> List[Strategy]:
    from .trend_continuation import TrendContinuationStrategy
    from .mean_reversion import MeanReversionStrategy
    from .vol_expansion import VolExpansionStrategy

    registry: Dict[str, Strategy] = {
        "trend_continuation": TrendContinuationStrategy(),
        "mean_reversion": MeanReversionStrategy(),
        "vol_expansion": VolExpansionStrategy(),
    }

    strategies: List[Strategy] = []
    for name in names:
        if name not in registry:
            raise ValueError(f"Unknown strategy: {name}")
        strategies.append(registry[name])
    return strategies
