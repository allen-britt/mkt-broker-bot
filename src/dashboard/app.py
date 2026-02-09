"""Streamlit dashboard for mkt-broker-bot."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import pandas as pd
import streamlit as st


st.set_page_config(page_title="mkt-broker-bot Dashboard", layout="wide")


def load_run(run_dir: Path) -> Dict[str, pd.DataFrame]:
    artifacts = {}
    files = {
        "candidates": "ranked_candidates.csv",
        "trades": "executed_trades.csv",
        "equity": "equity_curve.csv",
        "metrics": "metrics.json",
        "calibration": "calibration.csv",
        "metadata": "run_metadata.json",
        "gate_breakdown": "gate_breakdown.csv",
        "characterization": "characterization.csv",
        "actionability": "actionability_ranking.csv",
        "patterns": "patterns.csv",
    }
    for key, filename in files.items():
        path = run_dir / filename
        if path.exists() and path.stat().st_size > 0:
            if filename.endswith(".csv"):
                try:
                    artifacts[key] = pd.read_csv(path)
                except pd.errors.EmptyDataError:
                    artifacts[key] = pd.DataFrame()
            elif filename.endswith(".json"):
                artifacts[key] = json.loads(path.read_text())
        else:
            artifacts[key] = pd.DataFrame() if filename.endswith(".csv") else {}
    return artifacts


def select_run(base_dir: Path) -> Path | None:
    runs = sorted(base_dir.glob("*/"))
    if not runs:
        st.warning("No run directories found.")
        return None
    options = {run.name: run for run in runs}
    selected = st.sidebar.selectbox("Select Run", list(options.keys()), index=len(options) - 1)
    return options[selected]


def render_metrics(metrics: Dict[str, float]) -> None:
    st.subheader("Performance Metrics")
    if not metrics:
        st.write("No metrics available.")
        return
    cols = st.columns(3)
    for idx, (key, value) in enumerate(metrics.items()):
        col = cols[idx % 3]
        col.metric(label=key.replace("_", " ").title(), value=f"{value:.4f}")


def render_equity_curve(equity_df: pd.DataFrame) -> None:
    st.subheader("Equity Curve")
    if equity_df.empty or "equity" not in equity_df:
        st.write("No equity data available.")
        return
    st.line_chart(equity_df["equity"])


def render_trades(trades_df: pd.DataFrame) -> None:
    st.subheader("Executed Trades")
    if trades_df.empty:
        st.write("No executed trades.")
        return
    st.dataframe(trades_df)


def render_candidates(candidates_df: pd.DataFrame) -> None:
    st.subheader("Ranked Candidates")
    if candidates_df.empty:
        st.write("No candidates data.")
        return
    preferred_cols = [
        "timestamp",
        "ticker",
        "strategy",
        "score",
        "feature_regime",
        "feature_sentiment_label",
        "feature_sentiment_bias",
        "feature_sentiment_confidence",
        "feature_pattern_signal",
        "feature_pattern_bull_score",
        "feature_pattern_bear_score",
        "component_setup_quality",
        "component_expectancy",
    ]
    view_cols = [col for col in preferred_cols if col in candidates_df.columns]
    if view_cols:
        st.dataframe(candidates_df[view_cols])
    else:
        st.dataframe(candidates_df)


def render_gate_breakdown(gate_df: pd.DataFrame) -> None:
    st.subheader("Gate Breakdown")
    if gate_df.empty:
        st.write("No gate breakdown data available.")
        return
    st.dataframe(gate_df)


def render_actionability(actionability_df: pd.DataFrame) -> None:
    st.subheader("Actionability Overview")
    if actionability_df.empty:
        st.write("No actionability data available.")
        return
    tier_counts = actionability_df["final_tier"].value_counts().rename_axis("tier").reset_index(name="count")
    st.bar_chart(tier_counts.set_index("tier"))
    st.write("Top 20 tickers by actionability score")
    top20 = actionability_df.sort_values(by="actionability_score", ascending=False).head(20)
    top_cols = [
        "ticker",
        "actionability_score",
        "final_tier",
        "sentiment_label",
        "sentiment_bias",
        "sentiment_confidence",
        "pattern_signal",
        "pattern_bull_score",
        "pattern_bear_score",
        "context_summary",
        "escalated",
    ]
    view_cols = [col for col in top_cols if col in top20.columns]
    st.dataframe(top20[view_cols])


def render_sentiment_pattern_overview(actionability_df: pd.DataFrame) -> None:
    st.subheader("Sentiment & Pattern Overview")
    if actionability_df.empty:
        st.write("No sentiment or pattern data available.")
        return

    sentiment_summary = (
        actionability_df.groupby("sentiment_label", dropna=False)
        .agg(
            tickers=("ticker", "nunique"),
            avg_bias=("sentiment_bias", "mean"),
            avg_confidence=("sentiment_confidence", "mean"),
            avg_trend=("sentiment_trend", "mean"),
        )
        .reset_index()
        .rename(columns={"sentiment_label": "sentiment"})
        .sort_values(by="avg_bias", ascending=False)
    )

    pattern_summary = (
        actionability_df.groupby("pattern_signal", dropna=False)
        .agg(
            tickers=("ticker", "nunique"),
            avg_bull_score=("pattern_bull_score", "mean"),
            avg_bear_score=("pattern_bear_score", "mean"),
        )
        .reset_index()
        .rename(columns={"pattern_signal": "pattern"})
        .sort_values(by="avg_bull_score", ascending=False)
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Sentiment Distribution**")
        st.dataframe(sentiment_summary)
    with col2:
        st.markdown("**Pattern Signals**")
        st.dataframe(pattern_summary)


def render_patterns(patterns_df: pd.DataFrame) -> None:
    st.subheader("Pattern Matches (80+ tier)")
    if patterns_df.empty:
        st.write("No patterns detected.")
        return
    st.dataframe(patterns_df)


def main() -> None:
    st.title("mkt-broker-bot Dashboard")
    base_dir_env = os.environ.get("MKT_BROKER_BOT_RUN_DIR")
    base_dir = Path(base_dir_env) if base_dir_env else Path.cwd() / "runs"

    run_dir = select_run(base_dir)
    if not run_dir:
        return

    artifacts = load_run(run_dir)

    st.sidebar.markdown("### Run Metadata")
    metadata = artifacts.get("metadata", {})
    if metadata:
        for key, value in metadata.items():
            st.sidebar.write(f"**{key.replace('_', ' ').title()}**: {value}")

    render_metrics(artifacts.get("metrics", {}))

    col1, col2 = st.columns(2)
    with col1:
        render_equity_curve(artifacts.get("equity", pd.DataFrame()))
    with col2:
        render_trades(artifacts.get("trades", pd.DataFrame()))

    render_candidates(artifacts.get("candidates", pd.DataFrame()))

    actionability_df = artifacts.get("actionability", pd.DataFrame())
    if isinstance(actionability_df, pd.DataFrame):
        render_actionability(actionability_df)
        render_sentiment_pattern_overview(actionability_df)

    patterns_df = artifacts.get("patterns", pd.DataFrame())
    if isinstance(patterns_df, pd.DataFrame):
        render_patterns(patterns_df)

    gate_df = artifacts.get("gate_breakdown", pd.DataFrame())
    if isinstance(gate_df, pd.DataFrame):
        render_gate_breakdown(gate_df)

    st.subheader("Calibration Table")
    calibration_df = artifacts.get("calibration", pd.DataFrame())
    if isinstance(calibration_df, pd.DataFrame) and not calibration_df.empty:
        st.dataframe(calibration_df)
    else:
        st.write("No calibration data available.")


if __name__ == "__main__":
    main()
