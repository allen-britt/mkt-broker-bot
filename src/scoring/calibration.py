"""Score calibration utilities."""

from __future__ import annotations

import pandas as pd


def calibration_table(trades: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Build calibration table of realized win rate by score decile."""
    if trades.empty or "score" not in trades.columns:
        return pd.DataFrame(
            columns=["score_bin", "count", "win_rate", "avg_score", "avg_return"],
        )

    df = trades.copy()
    df = df[df["score"].notna()]
    if df.empty:
        return pd.DataFrame(
            columns=["score_bin", "count", "win_rate", "avg_score", "avg_return"],
        )

    try:
        df["score_bin"] = pd.qcut(df["score"], q=min(bins, df["score"].nunique()), duplicates="drop")
    except ValueError:
        df["score_bin"] = pd.cut(df["score"], bins=bins)

    grouped = df.groupby("score_bin")
    table = grouped.apply(
        lambda g: pd.Series(
            {
                "count": len(g),
                "win_rate": (g["pnl"] > 0).mean() if len(g) else 0.0,
                "avg_score": g["score"].mean(),
                "avg_return": g["pnl_pct"].mean(),
            }
        )
    )
    table.reset_index(inplace=True)
    table.sort_values(by="avg_score", ascending=False, inplace=True)
    table.reset_index(drop=True, inplace=True)
    return table
