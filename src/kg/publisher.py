"""Utilities for publishing knowledge graph artifacts to external sinks."""

from __future__ import annotations

import json
from typing import Mapping
from urllib import error, request

from .models import GraphDocument

USER_AGENT = "mkt-broker-bot/knowledge-graph-publisher"


def publish_graph_document(
    graph: GraphDocument,
    *,
    url: str,
    auth_token: str | None = None,
    timeout: int = 10,
    extra_headers: Mapping[str, str] | None = None,
) -> None:
    """POST the graph document to the configured webhook endpoint.

    Args:
        graph: GraphDocument to serialise and send.
        url: Target webhook URL.
        auth_token: Optional bearer token for Authorization header.
        timeout: Timeout in seconds for the HTTP request.
        extra_headers: Optional additional headers to include.

    Raises:
        RuntimeError: If the request fails or returns an error code.
    """

    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    if extra_headers:
        headers.update(dict(extra_headers))

    payload = json.dumps(graph.to_dict()).encode("utf-8")

    req = request.Request(url=url, data=payload, headers=headers, method="POST")

    try:
        with request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", None)
            if status is None:
                status = getattr(resp, "code", None)
            if status is not None and int(status) >= 400:
                raise RuntimeError(f"knowledge graph publish failed with HTTP {status}")
    except error.HTTPError as exc:  # pragma: no cover - urllib raises HTTPError separately
        raise RuntimeError(
            f"knowledge graph publish failed with HTTP {exc.code}: {exc.reason}"
        ) from exc
    except error.URLError as exc:
        raise RuntimeError(f"knowledge graph publish failed: {exc.reason}") from exc
