"""Paper trading simulator for trade plans."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import pandas as pd

from ..strategies.base import TradePlan
from .risk import RiskManager, SizedTrade


@dataclass
class ExecutionResult:
    ticker: str
    strategy_name: str
    regime: str
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    shares: float
    risk_amount: float
    pnl: float
    pnl_pct: float
    max_adverse_excursion: float
    max_favorable_excursion: float
    outcome: str
    rationale: str
    score: float
    confidence_proxy: float
    data_snapshot_hash: str


class PaperSimulator:
    """Simulate execution of trade plans with simple OHLC assumptions."""

    def __init__(self, risk_manager: RiskManager, settings: Dict[str, float | int]) -> None:
        self.risk_manager = risk_manager
        self.settings = settings
        self.results: List[ExecutionResult] = []
        self.audit_log: List[Dict[str, str | float]] = []

    def simulate(
        self,
        trade_plans: Iterable[TradePlan],
        ohlcv_lookup: Dict[str, pd.DataFrame],
        gate_counter: Optional[Counter[str]] = None,
    ) -> List[ExecutionResult]:
        for plan in trade_plans:
            ticker_data = ohlcv_lookup.get(plan.ticker)
            if ticker_data is None or ticker_data.empty:
                continue
            plan_ts = pd.Timestamp(plan.timestamp)
            if plan_ts.tzinfo is not None:
                plan_ts = plan_ts.tz_convert(None)
            plan_ts = plan_ts.normalize()

            # entry on next trading day open
            idx_pos = ticker_data.index.searchsorted(plan_ts, side="right")
            if idx_pos >= len(ticker_data.index):
                if gate_counter is not None:
                    gate_counter["rejected_no_next_day_bar"] += 1
                continue
            entry_date = ticker_data.index[idx_pos]
            entry_row = ticker_data.loc[entry_date]
            next_idx = ticker_data.index.get_loc(entry_date)

            self.risk_manager.reset_lockout_if_passed(entry_date)
            self.risk_manager.new_day(entry_date)

            if not self.risk_manager.can_trade(entry_date):
                if gate_counter is not None:
                    gate_counter["rejected_risk_or_size_zero"] += 1
                self.audit_log.append({
                    "ticker": plan.ticker,
                    "strategy": plan.strategy_name,
                    "reason": "RISK_LOCKOUT",
                    "timestamp": str(entry_date),
                })
                continue

            sized = self.risk_manager.allocate(plan.entry_price, plan.stop_price)
            if sized is None:
                if gate_counter is not None:
                    gate_counter["rejected_risk_or_size_zero"] += 1
                self.audit_log.append({
                    "ticker": plan.ticker,
                    "strategy": plan.strategy_name,
                    "reason": "SIZE_FAIL",
                    "timestamp": str(entry_date),
                })
                continue

            plan = plan.copy(
                update={
                    "position_size_shares": sized.position_size,
                    "risk_per_trade_usd": sized.risk_amount,
                }
            )

            shares = plan.position_size_shares
            risk_amount = plan.risk_per_trade_usd
            entry_price = float(entry_row["open"])
            stop_price = plan.stop_price
            target_price = plan.target_price
            max_holding_days = plan.time_stop_days

            exit_date, exit_price, mae, mfe, outcome = self._evaluate_path(
                ticker_data,
                next_idx,
                stop_price,
                target_price,
                entry_price,
                max_holding_days,
            )

            pnl = (exit_price - entry_price) * shares
            pnl_pct = (exit_price / entry_price) - 1
            self.risk_manager.register_trade_close(exit_date, pnl)

            result = ExecutionResult(
                ticker=plan.ticker,
                strategy_name=plan.strategy_name,
                regime=plan.regime,
                entry_date=entry_date,
                exit_date=exit_date,
                entry_price=entry_price,
                exit_price=exit_price,
                shares=shares,
                risk_amount=risk_amount,
                pnl=pnl,
                pnl_pct=pnl_pct,
                max_adverse_excursion=mae,
                max_favorable_excursion=mfe,
                outcome=outcome,
                rationale=plan.rationale,
                score=plan.score,
                confidence_proxy=plan.confidence_proxy,
                data_snapshot_hash=plan.data_snapshot_hash,
            )
            self.results.append(result)
            if gate_counter is not None:
                gate_counter["executed"] += 1
        return self.results

    def _evaluate_path(
        self,
        data: pd.DataFrame,
        start_idx: int,
        stop: float,
        target: float,
        entry_price: float,
        max_days: int,
    ) -> tuple[pd.Timestamp, float, float, float, str]:
        return evaluate_trade_path(data, start_idx, stop, target, entry_price, max_days)


def evaluate_trade_path(
    data: pd.DataFrame,
    start_idx: int,
    stop: float,
    target: float,
    entry_price: float,
    max_days: int,
) -> tuple[pd.Timestamp, float, float, float, str]:
    outcome = "time_exit"
    mae = 0.0
    mfe = 0.0
    exit_price = entry_price
    for offset in range(max_days):
        idx = start_idx + offset
        if idx >= len(data.index):
            exit_ts = data.index[-1]
            break
        day = data.index[idx]
        row = data.iloc[idx]
        high = float(row["high"])
        low = float(row["low"])

        mae = min(mae, (low - entry_price) / entry_price)
        mfe = max(mfe, (high - entry_price) / entry_price)

        if low <= stop:
            exit_price = stop
            outcome = "stopped"
            exit_ts = day
            break
        if high >= target:
            exit_price = target
            outcome = "target"
            exit_ts = day
            break
        exit_price = float(row["close"])
        exit_ts = day
    else:
        exit_ts = data.index[min(start_idx + max_days - 1, len(data.index) - 1)]
    return exit_ts, exit_price, mae, mfe, outcome
