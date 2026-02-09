"""Volatility expansion breakout strategy."""

from __future__ import annotations

from typing import List

import pandas as pd

from ..utils.hashing import hash_series
from .base import Strategy, StrategyContext, TradePlan


class VolExpansionStrategy(Strategy):
    """Seek breakouts following volatility contraction."""

    required_columns = (
        "close",
        "high",
        "low",
        "atr",
        "atr_pct",
        "volatility_21d",
        "rsi",
        "volume_avg_20d",
        "sma_short",
        "sma_long",
    )
    min_bars = 60

    def generate_with_reason(
        self,
        ticker: str,
        features: pd.DataFrame,
        context: StrategyContext,
    ) -> tuple[List[TradePlan], str]:
        if len(features) < self.min_bars:
            return [], "insufficient_history"
        missing = [col for col in self.required_columns if col not in features.columns]
        if missing:
            return [], "missing_required_columns"

        latest = self._latest_row(features)
        regime = str(latest.get("regime", ""))
        close = float(latest.get("close", 0.0))
        high = float(latest.get("high", 0.0))
        low = float(latest.get("low", 0.0))
        atr = float(latest.get("atr", 0.0))
        atr_pct = float(latest.get("atr_pct", 0.0))
        volatility = float(latest.get("volatility_21d", 0.0))
        rsi_val = float(latest.get("rsi", 50.0))
        volume_avg = float(latest.get("volume_avg_20d", 0.0))

        if any(
            pd.isna(x)
            for x in (close, high, low, atr, atr_pct, volatility, rsi_val, volume_avg)
        ):
            return [], "missing_required_columns"
        if close <= 0 or atr <= 0 or volume_avg <= 0:
            return [], "missing_required_columns"

        contraction = atr_pct < 0.03 and volatility < 0.25
        breakout = close > latest.get("sma_short", close) and close > latest.get("sma_long", close)
        momentum_ok = rsi_val > 52

        if not (contraction and breakout and momentum_ok):
            return [], "trigger_not_met"

        entry_price = close
        stop_price = close - 1.4 * atr
        target_price = close + 2.8 * atr
        if stop_price <= 0 or stop_price >= entry_price or target_price <= entry_price:
            return [], "invalid_stop_or_target"

        expectancy = (
            context.walk_forward_stats
            .get(self.name, {})
            .get(regime, {})
            .get("expectancy", 0.0)
        )

        snapshot_hash = hash_series(latest)
        rationale = (
            "Volatility expansion setup: contraction resolved with breakout above trend, "
            "looking for expansion follow-through."
        )
        confidence_proxy = min(1.0, max(0.0, 0.5 + (0.05 - atr_pct) * 5 + (rsi_val - 50) / 50))

        plan = TradePlan(
            ticker=ticker,
            timestamp=latest.name.to_pydatetime() if hasattr(latest.name, "to_pydatetime") else latest.name,
            strategy_name=self.name,
            regime=regime,
            entry_rule="Vol breakout, enter next open",
            entry_price=entry_price,
            stop_price=stop_price,
            target_price=target_price,
            time_stop_days=int(context.execution.get("time_stop_days_default", 7)),
            confidence_proxy=confidence_proxy,
            rationale=rationale,
            data_snapshot_hash=snapshot_hash,
        )
        if expectancy:
            plan = plan.copy(update={"score": expectancy})
        return [plan], ""

    def generate(
        self,
        ticker: str,
        features: pd.DataFrame,
        context: StrategyContext,
    ) -> List[TradePlan]:
        plans, _ = self.generate_with_reason(ticker, features, context)
        return plans
