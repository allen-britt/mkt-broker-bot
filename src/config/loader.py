"""Load settings from YAML into pydantic model."""

from __future__ import annotations

from pathlib import Path
import yaml

from .models import Settings


def load_settings(path: str | Path) -> Settings:
    settings_path = Path(path)
    if not settings_path.exists():
        raise FileNotFoundError(f"Settings file not found: {settings_path}")
    data = yaml.safe_load(settings_path.read_text()) or {}
    return Settings.parse_obj(data)
