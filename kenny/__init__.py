"""Kenny — Multi-provider AI Agent Environment."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_VERSION = "0.1.2"
APP_CONFIG_FILE = Path(__file__).resolve().parent.parent / "kenny_config.json"


def load_app_version() -> str:
    """Read display version from kenny_config.json, falling back to DEFAULT_VERSION."""
    try:
        if APP_CONFIG_FILE.is_file():
            raw = json.loads(APP_CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                ver = str(raw.get("version") or "").strip()
                if ver:
                    return ver
    except (OSError, json.JSONDecodeError):
        return DEFAULT_VERSION
    return DEFAULT_VERSION


__version__ = load_app_version()
