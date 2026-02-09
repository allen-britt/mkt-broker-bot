"""Hashing helpers for deterministic snapshots."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import pandas as pd


def hash_mapping(data: Mapping[str, Any]) -> str:
    serializable = {
        key: (float(value) if isinstance(value, (int, float)) else str(value))
        for key, value in data.items()
    }
    payload = json.dumps(serializable, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_series(series: pd.Series) -> str:
    return hash_mapping(series.to_dict())
