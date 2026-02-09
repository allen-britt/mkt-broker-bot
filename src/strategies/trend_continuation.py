"""Trend continuation strategy implementation."""

from __future__ import annotations

from typing import List

import pandas as pd

from ..utils.hashing import hash_series
from .base import Strategy, StrategyContext, TradePlan


class TrendContinuationStrategy(Strategy):
    """Look for strong uptrends with rising momentum."""

    required_columns = (
        "close",
        "atr",
        "rsi",
        "adx",
        "sma_diff_pct",
        "volume_avg_20d",
        "atr_pct",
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
        atr = float(latest.get("atr", 0.0))
        close = float(latest.get("close", 0.0))
        rsi_val = float(latest.get("rsi", 50.0))
        adx_val = float(latest.get("adx", 0.0))
        sma_diff_pct = float(latest.get("sma_diff_pct", 0.0))
        volume_avg = float(latest.get("volume_avg_20d", 0.0))
        atr_pct = float(latest.get("atr_pct", 0.0))
        regime = str(latest.get("regime", ""))

        if any(pd.isna(x) for x in (atr, close, rsi_val, adx_val, volume_avg, atr_pct)):
            return [], "missing_required_columns"
        if close <= 0 or atr <= 0 or volume_avg <= 0:
            return [], "missing_required_columns"

        momentum_ok = sma_diff_pct > 0.01 and rsi_val > 55 and adx_val > 20
        vol_ok = atr_pct < 0.08
        if not (momentum_ok and vol_ok):
            return [], "trigger_not_met"

        entry_price = close
        stop_price = close - 1.5 * atr
        target_price = close + 3.0 * atr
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
            "Momentum continuation: price above long-term trend, momentum strong "
            "(RSI>55, ADX>20)."
        )

        confidence_proxy = min(1.0, max(0.0, 0.5 + sma_diff_pct * 5 + (rsi_val - 50) / 50))

        plan = TradePlan(
            ticker=ticker,
            timestamp=latest.name.to_pydatetime() if hasattr(latest.name, "to_pydatetime") else latest.name,
            strategy_name=self.name,
            regime=regime,
            entry_rule="Close breakout, enter next open",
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
