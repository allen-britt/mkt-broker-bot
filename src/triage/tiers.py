"""Tier mapping utilities."""

from __future__ import annotations

ACTIONABLE_MIN = 90
WATCHLIST_MIN = 80
RETURN_LATER_MIN = 60


def tier_for_score(score: int) -> str:
    if score >= ACTIONABLE_MIN:
        return "actionable"
    if score >= WATCHLIST_MIN:
        return "watchlist"
    if score >= RETURN_LATER_MIN:
        return "return_later"
    return "ignore"


def is_high_tier(tier: str) -> bool:
    return tier in {"actionable", "watchlist"}
