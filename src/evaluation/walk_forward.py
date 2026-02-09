"""Walk-forward validation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import pandas as pd

from ..strategies.base import Strategy, StrategyContext, TradePlan
from ..execution.paper_sim import evaluate_trade_path


@dataclass
class WalkForwardSettings:
    train_window_days: int
    test_window_days: int
    min_history_days: int
    rebalance_frequency_days: int


@dataclass
class WalkForwardOutcome:
    trades: pd.DataFrame
    stats: Dict[str, Dict[str, Dict[str, float]]]


def _compute_expectancy(trades: pd.DataFrame) -> Dict[str, Dict[str, Dict[str, float]]]:
    stats: Dict[str, Dict[str, Dict[str, float]]] = {}
    if trades.empty:
        return stats
    grouped = trades.groupby(["strategy_name", "regime"])
    for (strategy, regime), group in grouped:
        grp_stats = {
            "expectancy": float(group["pnl_pct"].mean()),
            "std": float(group["pnl_pct"].std(ddof=0) or 0.0),
            "win_rate": float((group["pnl"] > 0).mean()),
            "count": int(len(group)),
        }
        stats.setdefault(strategy, {})[regime] = grp_stats
    return stats


def run_walk_forward(
    features_by_ticker: Dict[str, pd.DataFrame],
    strategies: Iterable[Strategy],
    strategy_context: StrategyContext,
    settings: WalkForwardSettings,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> WalkForwardOutcome:
    """Execute a simple walk-forward analysis to estimate expectancy per strategy/regime."""

    trades_records: List[Dict[str, float | str | pd.Timestamp]] = []

    for ticker, df in features_by_ticker.items():
        if df.empty:
            continue
        df = df.sort_index()
        if start is not None:
            df = df[df.index >= start]
        if end is not None:
            df = df[df.index <= end]
        if len(df) < settings.min_history_days:
            continue

        total_len = len(df)
        train_window = settings.train_window_days
        test_window = settings.test_window_days
        rebalance = settings.rebalance_frequency_days

        anchor = settings.min_history_days
        while anchor < total_len - 1:
            train_start_idx = max(0, anchor - train_window)
            train_end_idx = anchor
            test_end_idx = min(total_len, anchor + test_window)

            for idx in range(train_end_idx, test_end_idx):
                features_slice = df.iloc[: idx + 1]
                current_date = features_slice.index[-1]
                for strategy in strategies:
                    plans = strategy.generate(ticker, features_slice, strategy_context)
                    for plan in plans:
                        if plan.timestamp != current_date:
                            continue
                        entry_idx = idx + 1
                        if entry_idx >= total_len:
                            continue
                        entry_row = df.iloc[entry_idx]
                        entry_price = float(entry_row.get("open", plan.entry_price))
                        stop_price = plan.stop_price
                        target_price = plan.target_price
                        exit_date, exit_price, mae, mfe, outcome = evaluate_trade_path(
                            df,
                            entry_idx,
                            stop_price,
                            target_price,
                            entry_price,
                            plan.time_stop_days,
                        )
                        pnl = exit_price - entry_price
                        pnl_pct = pnl / entry_price if entry_price else 0.0
                        trades_records.append(
                            {
                                "ticker": ticker,
                                "strategy_name": plan.strategy_name,
                                "regime": plan.regime,
                                "entry_date": current_date,
                                "exit_date": exit_date,
                                "entry_price": entry_price,
                                "exit_price": exit_price,
                                "pnl": pnl,
                                "pnl_pct": pnl_pct,
                                "outcome": outcome,
                                "mae": mae,
                                "mfe": mfe,
                            }
                        )
            anchor += max(1, rebalance)

    trades_df = pd.DataFrame(trades_records)
    stats = _compute_expectancy(trades_df)
    return WalkForwardOutcome(trades=trades_df, stats=stats)
