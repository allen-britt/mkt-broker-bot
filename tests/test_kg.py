import json
from datetime import datetime

import pandas as pd

from src.kg.exporter import build_graph_document
from src.kg import publish_graph_document
from src.kg.models import EdgeType, Node, NodeType, GraphDocument


def test_build_graph_document_creates_expected_structure(tmp_path):
    run_dir = tmp_path

    metadata = {
        "start": datetime(2024, 1, 1).isoformat(),
        "end": datetime(2024, 1, 2).isoformat(),
        "tickers": ["ABC", "XYZ"],
    }
    metrics = {"total_returns": 42.0}

    candidates = pd.DataFrame({"ticker": ["ABC", "XYZ"]})

    actionability = pd.DataFrame(
        [
            {
                "ticker": "ABC",
                "date": "2024-01-02",
                "actionability_score": 88.5,
                "tier": "analyze",
                "final_tier": "actionable",
                "liquidity_score": 72.0,
                "volatility_score": 63.0,
                "crowd_score": 55.0,
                "regime_fit_score": 81.0,
                "context_summary": "Strong follow-through",
                "escalated": True,
                "base_tier": "watchlist",
                "sentiment_label": "bullish",
                "sentiment_bias": 0.6,
                "sentiment_confidence": 0.7,
                "sentiment_trend": 0.2,
                "sentiment_coverage": 8.0,
            },
            {
                "ticker": "XYZ",
                "date": "2024-01-02",
                "actionability_score": 65.0,
                "tier": "analyze",
                "final_tier": "watchlist",
                "liquidity_score": 60.0,
                "volatility_score": 58.0,
                "crowd_score": 50.0,
                "regime_fit_score": 62.0,
                "context_summary": "Neutral setup",
                "escalated": False,
                "base_tier": "watchlist",
                "sentiment_label": "neutral",
                "sentiment_bias": 0.1,
                "sentiment_confidence": 0.4,
                "sentiment_trend": -0.05,
                "sentiment_coverage": 3.0,
            },
        ]
    )

    patterns = pd.DataFrame(
        [
            {
                "ticker": "ABC",
                "date": "2024-01-02",
                "pattern_name": "hammer",
                "pattern_score": 0.75,
                "rationale": "Bullish reversal confirmed",
                "escalate": True,
                "tier_before": "watchlist",
                "tier_after": "actionable",
            }
        ]
    )

    attempts = pd.DataFrame(
        [
            {
                "ticker": "ABC",
                "timestamp": "2024-01-02T14:30:00",
                "strategy": "trend_continuation",
                "tier": "actionable",
                "attempted": True,
                "produced_plan": True,
                "reason": "meets sentiment and pattern criteria",
            }
        ]
    )

    trades = pd.DataFrame(
        [
            {
                "ticker": "ABC",
                "strategy_name": "trend_continuation",
                "regime": "bull",
                "entry_date": "2024-01-03",
                "exit_date": "2024-01-10",
                "entry_price": 100.0,
                "exit_price": 107.0,
                "shares": 10,
                "pnl": 70.0,
                "pnl_pct": 0.07,
                "outcome": "win",
                "rationale": "pattern reinforced by sentiment",
                "score": 88.5,
                "confidence_proxy": 0.65,
            }
        ]
    )

    graph = build_graph_document(
        run_dir=run_dir,
        metadata=metadata,
        metrics=metrics,
        candidates=candidates,
        actionability=actionability,
        patterns=patterns,
        attempts=attempts,
        trades=trades,
    )

    assert len(graph.nodes) == 9
    assert len(graph.edges) == 11
    assert graph.metadata["node_count"] == len(graph.nodes)
    assert graph.metadata["edge_count"] == len(graph.edges)
    assert graph.metadata["run_dir"] == str(run_dir)

    node_types = {node.id: node.type for node in graph.nodes}
    assert node_types["ticker:ABC"] == NodeType.TICKER
    assert node_types["ticker:XYZ"] == NodeType.TICKER
    assert node_types["sentiment:ABC:2024-01-02T00:00:00"] == NodeType.SENTIMENT_SNAPSHOT
    assert node_types["action:ABC:2024-01-02T00:00:00"] == NodeType.ACTIONABILITY_SNAPSHOT
    assert node_types["attempt:ABC:trend_continuation:2024-01-02T14:30:00"] == NodeType.STRATEGY_ATTEMPT

    edge_signatures = {
        (edge.source, edge.target, edge.type) for edge in graph.edges
    }
    assert (
        "ticker:ABC",
        "sentiment:ABC:2024-01-02T00:00:00",
        EdgeType.HAS_SENTIMENT,
    ) in edge_signatures
    assert (
        "action:ABC:2024-01-02T00:00:00",
        "sentiment:ABC:2024-01-02T00:00:00",
        EdgeType.PRECEDES,
    ) in edge_signatures
    assert (
        "pattern:ABC:hammer:2024-01-02T00:00:00",
        "action:ABC:2024-01-02T00:00:00",
        EdgeType.PRECEDES,
    ) in edge_signatures
    assert (
        "ticker:ABC",
        "trade:ABC:2024-01-03T00:00:00",
        EdgeType.EXECUTED_TRADE,
    ) in edge_signatures
    assert (
        "action:ABC:2024-01-02T00:00:00",
        "attempt:ABC:trend_continuation:2024-01-02T14:30:00",
        EdgeType.PRECEDES,
    ) in edge_signatures


def test_publish_graph_document_posts_payload(monkeypatch):
    graph = GraphDocument(metadata={"run_dir": "runs/demo"})
    graph.add_node(Node(id="ticker:ABC", type=NodeType.TICKER, label="ABC"))

    captured: dict[str, object] = {}

    class DummyResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def fake_urlopen(req, timeout):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.headers)
        captured["data"] = req.data
        captured["timeout"] = timeout
        return DummyResponse()

    monkeypatch.setattr("src.kg.publisher.request.urlopen", fake_urlopen)

    publish_graph_document(
        graph,
        url="https://example.com/webhook",
        auth_token="secret-token",
        timeout=7,
    )

    assert captured["url"] == "https://example.com/webhook"
    assert captured["timeout"] == 7
    headers_lower = {k.lower(): v for k, v in captured["headers"].items()}
    assert headers_lower["user-agent"].startswith("mkt-broker-bot")
    assert headers_lower["authorization"] == "Bearer secret-token"
    payload = json.loads(captured["data"].decode("utf-8"))
    assert payload["metadata"]["run_dir"] == "runs/demo"
    assert payload["nodes"][0]["id"] == "ticker:ABC"
