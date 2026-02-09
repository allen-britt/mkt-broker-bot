"""Ticker-centric knowledge graph schema definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class NodeType(str, Enum):
    TICKER = "ticker"
    SENTIMENT_SNAPSHOT = "sentiment_snapshot"
    PATTERN_EVENT = "pattern_event"
    ACTIONABILITY_SNAPSHOT = "actionability_snapshot"
    STRATEGY_ATTEMPT = "strategy_attempt"
    TRADE_PLAN = "trade_plan"
    EXECUTED_TRADE = "executed_trade"


class EdgeType(str, Enum):
    HAS_SENTIMENT = "has_sentiment"
    HAS_PATTERN = "has_pattern"
    HAS_ACTIONABILITY = "has_actionability"
    ATTEMPTED_STRATEGY = "attempted_strategy"
    GENERATED_PLAN = "generated_plan"
    EXECUTED_TRADE = "executed_trade"
    PRECEDES = "precedes"


@dataclass(slots=True)
class Node:
    id: str
    type: NodeType
    label: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Edge:
    source: str
    target: str
    type: EdgeType
    label: Optional[str] = None
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GraphDocument:
    nodes: List[Node] = field(default_factory=list)
    edges: List[Edge] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_node(self, node: Node) -> None:
        self.nodes.append(node)

    def add_edge(self, edge: Edge) -> None:
        self.edges.append(edge)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metadata": self.metadata,
            "nodes": [
                {
                    "id": node.id,
                    "type": node.type.value,
                    "label": node.label,
                    "properties": node.properties,
                }
                for node in self.nodes
            ],
            "edges": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "type": edge.type.value,
                    "label": edge.label,
                    "properties": edge.properties,
                }
                for edge in self.edges
            ],
        }
