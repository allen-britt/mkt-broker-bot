"""Application context builders."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from ..config import Settings, load_settings
from ..data.store import StoreManager
from ..utils.dates import parse_date


@dataclass
class AppPaths:
    root: Path
    config_path: Path
    data_dir: Path
    runs_dir: Path


@dataclass
class AppContext:
    settings: Settings
    store: StoreManager
    paths: AppPaths


def build_context(config_path: str | Path | None = None) -> AppContext:
    root = Path(__file__).resolve().parents[2]
    cfg_path = Path(config_path) if config_path else root / "src" / "config" / "settings.yaml"
    settings = load_settings(cfg_path)

    data_dir = root / settings.project.data_dir
    runs_dir = root / settings.project.runs_dir
    store = StoreManager(data_dir=data_dir, runs_dir=runs_dir)

    paths = AppPaths(
        root=root,
        config_path=cfg_path,
        data_dir=data_dir,
        runs_dir=runs_dir,
    )

    return AppContext(settings=settings, store=store, paths=paths)
