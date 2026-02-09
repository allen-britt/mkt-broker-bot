"""Mean reversion swing strategy."""

from __future__ import annotations

from typing import List

import pandas as pd

from ..utils.hashing import hash_series
from .base import Strategy, StrategyContext, TradePlan


class MeanReversionStrategy(Strategy):
    """Fade short-term extremes in established ranges."""

    required_columns = (
        "close",
        "atr",
        "rsi",
        "gap_pct",
        "sma_diff_pct",
        "volume_avg_20d",
        "atr_pct",
    )
    min_bars = 40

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
        atr = float(latest.get("atr", 0.0))
        rsi_val = float(latest.get("rsi", 50.0))
        gap_pct = float(latest.get("gap_pct", 0.0))
        sma_diff_pct = float(latest.get("sma_diff_pct", 0.0))
        volume_avg = float(latest.get("volume_avg_20d", 0.0))
        atr_pct = float(latest.get("atr_pct", 0.0))

        if any(pd.isna(x) for x in (close, atr, rsi_val, gap_pct, sma_diff_pct, volume_avg, atr_pct)):
            return [], "missing_required_columns"
        if close <= 0 or atr <= 0 or volume_avg <= 0:
            return [], "missing_required_columns"

        mean_revert_zone = 30 < rsi_val < 45 and abs(gap_pct) < 0.05
        trend_flat = abs(sma_diff_pct) < 0.01
        vol_ok = 0.01 < atr_pct < 0.08

        if not (mean_revert_zone and trend_flat and vol_ok):
            return [], "trigger_not_met"

        entry_price = close
        stop_price = close - 1.2 * atr
        target_price = close + 1.8 * atr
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
            "Mean reversion: RSI recovering from oversold within flat trend; "
            "gap contained, expecting bounce toward mean."
        )
        confidence_proxy = min(1.0, max(0.0, 0.5 + (45 - abs(40 - rsi_val)) / 50))

        plan = TradePlan(
            ticker=ticker,
            timestamp=latest.name.to_pydatetime() if hasattr(latest.name, "to_pydatetime") else latest.name,
            strategy_name=self.name,
            regime=regime,
            entry_rule="Oversold bounce, enter next open",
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
