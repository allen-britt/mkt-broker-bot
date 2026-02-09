"""Export pipeline artifacts into a ticker-centric knowledge graph."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import pandas as pd

from .models import Edge, EdgeType, GraphDocument, Node, NodeType

if pd.__spec__ is None:  # pragma: no cover - defensive guard for static analyzers
    raise RuntimeError("pandas is required for knowledge graph export")


def _normalize_value(value: Any) -> Any:
    """Convert pandas/numpy values to JSON-serialisable primitives."""
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, (pd.Series, pd.DataFrame)):
        raise TypeError("Nested pandas objects are not supported in node properties")
    try:
        if pd.isna(value):  # type: ignore[arg-type]
            return None
    except TypeError:
        pass
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except Exception:  # pragma: no cover - best effort fallback
            pass
    return value


def _clean_properties(source: Dict[str, Any], keys: Iterable[str]) -> Dict[str, Any]:
    props: Dict[str, Any] = {}
    for key in keys:
        if key in source:
            normalized = _normalize_value(source[key])
            if normalized is not None:
                props[key] = normalized
    return props


def build_graph_document(
    *,
    run_dir: Path,
    metadata: Dict[str, Any],
    metrics: Dict[str, Any],
    candidates: pd.DataFrame,
    actionability: pd.DataFrame,
    patterns: pd.DataFrame,
    attempts: pd.DataFrame,
    trades: pd.DataFrame,
) -> GraphDocument:
    """Create a knowledge graph representation for a completed run."""

    document = GraphDocument(
        metadata={
            **metadata,
            "metrics": metrics,
            "generated_at": datetime.utcnow().isoformat(),
            "run_dir": str(run_dir),
        }
    )

    seen_nodes: set[str] = set()
    seen_edges: set[tuple[str, str, EdgeType, Optional[str]]] = set()

    def add_node(node: Node) -> None:
        if node.id in seen_nodes:
            return
        seen_nodes.add(node.id)
        document.add_node(node)

    def add_edge(edge: Edge) -> None:
        key = (edge.source, edge.target, edge.type, edge.label)
        if key in seen_edges:
            return
        seen_edges.add(key)
        document.add_edge(edge)

    ticker_set: set[str] = set()

    if not actionability.empty and "ticker" in actionability:
        ticker_set.update(actionability["ticker"].dropna().astype(str).unique())
    if not candidates.empty and "ticker" in candidates:
        ticker_set.update(candidates["ticker"].dropna().astype(str).unique())
    if not trades.empty and "ticker" in trades:
        ticker_set.update(trades["ticker"].dropna().astype(str).unique())
    if not patterns.empty and "ticker" in patterns:
        ticker_set.update(patterns["ticker"].dropna().astype(str).unique())
    if not attempts.empty and "ticker" in attempts:
        ticker_set.update(attempts["ticker"].dropna().astype(str).unique())

    if not ticker_set and "tickers" in metadata:
        tickers_meta = metadata.get("tickers", [])
        if isinstance(tickers_meta, list):
            ticker_set.update(str(t) for t in tickers_meta)

    latest_action_map: Dict[str, Dict[str, Any]] = {}
    if not actionability.empty:
        actionability = actionability.copy()
        if "date" in actionability:
            actionability["date"] = pd.to_datetime(actionability["date"], errors="coerce")
            actionability.sort_values(["ticker", "date"], inplace=True)
            latest = actionability.dropna(subset=["ticker", "date"]).groupby("ticker").tail(1)
            for _, row in latest.iterrows():
                latest_action_map[str(row["ticker"])] = row.to_dict()

    ticker_attempts = defaultdict(int)
    if not attempts.empty and "ticker" in attempts:
        for ticker in attempts["ticker"].dropna().astype(str):
            ticker_attempts[ticker] += 1

    ticker_trades = defaultdict(int)
    if not trades.empty and "ticker" in trades:
        for ticker in trades["ticker"].dropna().astype(str):
            ticker_trades[ticker] += 1

    for ticker in sorted(ticker_set):
        latest_props = latest_action_map.get(ticker, {})
        node_props = {
            "latest_final_tier": latest_props.get("final_tier"),
            "latest_actionability_score": _normalize_value(latest_props.get("actionability_score")),
            "latest_sentiment_label": latest_props.get("sentiment_label"),
            "latest_sentiment_bias": _normalize_value(latest_props.get("sentiment_bias")),
            "total_attempts": ticker_attempts.get(ticker, 0),
            "executed_trades": ticker_trades.get(ticker, 0),
        }
        cleaned = {k: v for k, v in node_props.items() if v is not None}
        ticker_node = Node(
            id=f"ticker:{ticker}",
            type=NodeType.TICKER,
            label=ticker,
            properties=cleaned,
        )
        add_node(ticker_node)

    sentiment_nodes: Dict[tuple[str, str], str] = {}
    action_nodes: Dict[tuple[str, str], str] = {}

    if not actionability.empty:
        for _, row in actionability.iterrows():
            ticker = str(row.get("ticker", "")).strip()
            if not ticker:
                continue
            date_value = row.get("date")
            if pd.isna(date_value):
                continue
            date_ts = pd.to_datetime(date_value, errors="coerce")
            if pd.isna(date_ts):
                continue
            date_key = date_ts.normalize().isoformat()

            sentiment_id = f"sentiment:{ticker}:{date_key}"
            sentiment_props = _clean_properties(
                row,
                [
                    "sentiment_label",
                    "sentiment_bias",
                    "sentiment_confidence",
                    "sentiment_trend",
                    "sentiment_coverage",
                ],
            )
            sentiment_props["date"] = date_ts.isoformat()
            add_node(
                Node(
                    id=sentiment_id,
                    type=NodeType.SENTIMENT_SNAPSHOT,
                    label=f"{ticker} sentiment {date_ts.date()}",
                    properties=sentiment_props,
                )
            )
            add_edge(
                Edge(
                    source=f"ticker:{ticker}",
                    target=sentiment_id,
                    type=EdgeType.HAS_SENTIMENT,
                )
            )
            sentiment_nodes[(ticker, date_key)] = sentiment_id

            action_id = f"action:{ticker}:{date_key}"
            action_props = _clean_properties(
                row,
                [
                    "actionability_score",
                    "tier",
                    "final_tier",
                    "liquidity_score",
                    "volatility_score",
                    "crowd_score",
                    "regime_fit_score",
                    "context_summary",
                    "escalated",
                    "base_tier",
                ],
            )
            action_props["date"] = date_ts.isoformat()
            add_node(
                Node(
                    id=action_id,
                    type=NodeType.ACTIONABILITY_SNAPSHOT,
                    label=f"{ticker} actionability {date_ts.date()}",
                    properties=action_props,
                )
            )
            add_edge(
                Edge(
                    source=f"ticker:{ticker}",
                    target=action_id,
                    type=EdgeType.HAS_ACTIONABILITY,
                )
            )
            add_edge(
                Edge(
                    source=action_id,
                    target=sentiment_id,
                    type=EdgeType.PRECEDES,
                    label="context",
                )
            )
            action_nodes[(ticker, date_key)] = action_id

    if not patterns.empty:
        for _, row in patterns.iterrows():
            ticker = str(row.get("ticker", "")).strip()
            if not ticker:
                continue
            date_value = row.get("date")
            date_ts = pd.to_datetime(date_value, errors="coerce")
            if pd.isna(date_ts):
                continue
            date_key = date_ts.normalize().isoformat()
            pattern_name = str(row.get("pattern_name", "unknown"))
            node_id = f"pattern:{ticker}:{pattern_name}:{date_key}"
            pattern_props = _clean_properties(
                row,
                ["pattern_score", "rationale", "escalate", "tier_before", "tier_after"],
            )
            pattern_props["date"] = date_ts.isoformat()
            pattern_props["pattern_name"] = pattern_name
            add_node(
                Node(
                    id=node_id,
                    type=NodeType.PATTERN_EVENT,
                    label=f"{pattern_name} on {ticker} @ {date_ts.date()}",
                    properties=pattern_props,
                )
            )
            add_edge(
                Edge(
                    source=f"ticker:{ticker}",
                    target=node_id,
                    type=EdgeType.HAS_PATTERN,
                )
            )
            if (ticker, date_key) in action_nodes:
                add_edge(
                    Edge(
                        source=node_id,
                        target=action_nodes[(ticker, date_key)],
                        type=EdgeType.PRECEDES,
                        label="pattern_context",
                    )
                )

    if not attempts.empty:
        for _, row in attempts.iterrows():
            ticker = str(row.get("ticker", "")).strip()
            if not ticker:
                continue
            timestamp_value = row.get("timestamp")
            attempt_ts = pd.to_datetime(timestamp_value, errors="coerce")
            if pd.isna(attempt_ts):
                continue
            date_key = attempt_ts.normalize().isoformat()
            strategy = str(row.get("strategy", "unknown"))
            node_id = f"attempt:{ticker}:{strategy}:{attempt_ts.isoformat()}"
            attempt_props = _clean_properties(
                row,
                ["tier", "attempted", "produced_plan", "reason"],
            )
            attempt_props["timestamp"] = attempt_ts.isoformat()
            attempt_props["strategy"] = strategy
            add_node(
                Node(
                    id=node_id,
                    type=NodeType.STRATEGY_ATTEMPT,
                    label=f"{strategy} attempt {ticker} {attempt_ts.date()}",
                    properties=attempt_props,
                )
            )
            add_edge(
                Edge(
                    source=f"ticker:{ticker}",
                    target=node_id,
                    type=EdgeType.ATTEMPTED_STRATEGY,
                )
            )
            if (ticker, date_key) in action_nodes:
                add_edge(
                    Edge(
                        source=action_nodes[(ticker, date_key)],
                        target=node_id,
                        type=EdgeType.PRECEDES,
                        label="attempt_followup",
                    )
                )

    if not trades.empty:
        for _, row in trades.iterrows():
            ticker = str(row.get("ticker", "")).strip()
            if not ticker:
                continue
            entry_date = pd.to_datetime(row.get("entry_date"), errors="coerce")
            if pd.isna(entry_date):
                continue
            node_id = f"trade:{ticker}:{entry_date.isoformat()}"
            trade_props = _clean_properties(
                row,
                [
                    "strategy_name",
                    "regime",
                    "entry_date",
                    "exit_date",
                    "entry_price",
                    "exit_price",
                    "shares",
                    "pnl",
                    "pnl_pct",
                    "outcome",
                    "rationale",
                    "score",
                    "confidence_proxy",
                ],
            )
            trade_props["entry_date"] = entry_date.isoformat()
            add_node(
                Node(
                    id=node_id,
                    type=NodeType.EXECUTED_TRADE,
                    label=f"Trade {ticker} {entry_date.date()}",
                    properties=trade_props,
                )
            )
            add_edge(
                Edge(
                    source=f"ticker:{ticker}",
                    target=node_id,
                    type=EdgeType.EXECUTED_TRADE,
                )
            )

    document.metadata["node_count"] = len(document.nodes)
    document.metadata["edge_count"] = len(document.edges)

    return document
