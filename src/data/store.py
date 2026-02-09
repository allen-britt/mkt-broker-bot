"""File system storage helpers for deterministic artifact management."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd


class StoreManager:
    """Manage cached data and run artifacts."""

    def __init__(
        self,
        data_dir: str | Path,
        runs_dir: str | Path,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.runs_dir = Path(runs_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def data_path(self, *parts: str) -> Path:
        path = self.data_dir.joinpath(*parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def hash_dict(self, data: Dict[str, Any]) -> str:
        serialized = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()

    def create_run_dir(self, timestamp: datetime | None = None) -> Path:
        ts = (timestamp or datetime.utcnow()).strftime("%Y%m%d_%H%M%S")
        run_dir = self.runs_dir / ts
        run_dir.mkdir(parents=True, exist_ok=False)
        return run_dir

    def latest_run_dir(self) -> Path | None:
        run_dirs = sorted(self.runs_dir.glob("*/"))
        return run_dirs[-1] if run_dirs else None

    def save_dataframe(self, df: pd.DataFrame, path: Path, index: bool = False) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=index)

    def save_json(self, data: Dict[str, Any], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=str))

    def save_markdown(self, content: str, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
