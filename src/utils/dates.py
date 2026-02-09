"""Date helpers."""

from __future__ import annotations

from datetime import datetime


def parse_date(date_str: str | None) -> datetime | None:
    if date_str is None:
        return None
    return datetime.fromisoformat(date_str)
