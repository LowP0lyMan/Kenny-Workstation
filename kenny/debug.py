"""Centralized Debug Mode state, ring-buffer log store, and structured diagnostics for Kenny."""

from __future__ import annotations

import logging
import os
import threading
import traceback
from collections import deque
from datetime import datetime, timezone
from typing import Any

_MAX_ENTRIES = 500
_LOCK = threading.Lock()
_ENTRIES: deque[dict[str, Any]] = deque(maxlen=_MAX_ENTRIES)
_NEXT_ID = 1
_DEBUG_OVERRIDE: bool | None = None


def env_debug_enabled() -> bool:
    raw = os.environ.get("DEBUG", "") or os.environ.get("KENNY_DEBUG", "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def set_debug_enabled(enabled: bool) -> None:
    global _DEBUG_OVERRIDE
    _DEBUG_OVERRIDE = bool(enabled)
    level = logging.DEBUG if is_debug_enabled() else logging.INFO
    logging.getLogger("kenny").setLevel(level)


def is_debug_enabled() -> bool:
    if _DEBUG_OVERRIDE is not None:
        return _DEBUG_OVERRIDE
    return env_debug_enabled()


def redact_secret(value: str | None) -> str:
    if not value:
        return "missing"
    s = value.strip()
    if len(s) <= 8:
        return f"configured (len={len(s)})"
    return f"configured ({s[:4]}...{s[-4:]}, len={len(s)})"


def record_debug(
    category: str,
    message: str,
    *,
    level: str = "DEBUG",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append a structured debug event to the in-memory ring buffer."""
    global _NEXT_ID
    entry: dict[str, Any] = {
        "id": 0,
        "ts": datetime.now(timezone.utc).isoformat(),
        "level": level.upper(),
        "category": category,
        "message": message,
        "details": details or {},
    }
    with _LOCK:
        entry["id"] = _NEXT_ID
        _NEXT_ID += 1
        _ENTRIES.append(entry)
    return entry


def get_debug_logs(limit: int = 150, since_id: int = 0) -> list[dict[str, Any]]:
    with _LOCK:
        items = [e for e in _ENTRIES if e["id"] > since_id]
    if limit > 0:
        return items[-limit:]
    return items


def clear_debug_logs() -> int:
    with _LOCK:
        count = len(_ENTRIES)
        _ENTRIES.clear()
        return count


class DebugBufferHandler(logging.Handler):
    """Captures all Python logging records from `kenny.*` into the Debug Mode ring buffer."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            details: dict[str, Any] = {"logger": record.name}
            if record.exc_info:
                details["traceback"] = "".join(traceback.format_exception(*record.exc_info))
            record_debug(
                category=record.name.removeprefix("kenny.") or "system",
                message=self.format(record),
                level=record.levelname,
                details=details,
            )
        except Exception:
            # Avoid recursive logging failure inside logging.Handler
            pass


_HANDLER_INSTALLED = False


def install_debug_logging() -> None:
    """Attach DebugBufferHandler once to the root `kenny` logger."""
    global _HANDLER_INSTALLED
    if _HANDLER_INSTALLED:
        return
    root_kenny = logging.getLogger("kenny")
    handler = DebugBufferHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    root_kenny.addHandler(handler)
    root_kenny.setLevel(logging.DEBUG if is_debug_enabled() else logging.INFO)
    _HANDLER_INSTALLED = True
