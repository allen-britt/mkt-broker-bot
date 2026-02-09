"""Performance metric utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
import pandas as pd


@dataclass
class TradeSummary:
    count: int
    win_rate: float
    expectancy: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    cagr: float
    max_drawdown: float
    sharpe: float


def equity_curve_from_trades(trades: Iterable[float], starting_equity: float) -> pd.Series:
    equity = starting_equity
    values = []
    for pnl in trades:
        equity += pnl
        values.append(equity)
    return pd.Series(values)


def calculate_trade_summary(results: pd.DataFrame, starting_equity: float) -> TradeSummary:
    if results.empty:
        return TradeSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    pnl = results["pnl"].values
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    total = len(pnl)
    win_rate = len(wins) / total if total else 0.0
    expectancy = pnl.mean() if total else 0.0
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = losses.mean() if len(losses) else 0.0
    profit_factor = (wins.sum() / -losses.sum()) if len(losses) and losses.sum() != 0 else 0.0

    equity = equity_curve_from_trades(pnl, starting_equity)
    returns = equity.pct_change().fillna(0.0)
    cumulative_return = equity.iloc[-1] / starting_equity - 1
    years = max(len(results) / 252, 1e-6)
    cagr = (1 + cumulative_return) ** (1 / years) - 1

    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max
    max_drawdown = drawdown.min()

    sharpe = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() else 0.0

    return TradeSummary(
        count=total,
        win_rate=win_rate,
        expectancy=expectancy,
        avg_win=avg_win,
        avg_loss=avg_loss,
        profit_factor=profit_factor,
        cagr=cagr,
        max_drawdown=max_drawdown,
        sharpe=sharpe,
    )
