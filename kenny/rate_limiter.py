"""Per-(api_key, model_id) async Sliding Window Rate Limiter and RPM configuration for Google API.

Edit MODEL_RPM_LIMITS below to adjust allowed requests-per-minute (RPM) ceilings
for any Google API model in one place. Local models (llama-server / Qwen / local
Gemma) always bypass rate limiting (return None).
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
import hashlib
import inspect
import time
from typing import Any

# Allowed requests per minute (RPM) per Google API model ID.
# Edit values here to tune rate limiting in one place.
MODEL_RPM_LIMITS: dict[str, int | None] = {
    "gemini-3.5-flash-lite": 14,
    "gemini-3.1-flash-lite": 14,
    "gemini-4-hydrogen": 5,
    "gemini-3.8-flash": 5,
    "gemini-3.6-flash": 5,
    "gemma-4-31b-it": 10,
    "gemma-4-26b-a4b-it": 10,
}

# Safe default RPM for any other/unknown Google cloud API model.
DEFAULT_GOOGLE_RPM: int = 5

# Sliding window duration (60s + 0.5s safety margin against Google's minute boundary).
SLIDING_WINDOW_SECONDS: float = 60.5

# 429 / RESOURCE_EXHAUSTED retry & exponential backoff settings.
MAX_RATE_LIMIT_RETRIES: int = 4
RATE_LIMIT_INITIAL_DELAY_S: float = 10.0
RATE_LIMIT_BACKOFF_FACTOR: float = 1.5
RATE_LIMIT_MAX_DELAY_S: float = 65.0

_LOCAL_MODEL_IDS: frozenset[str] = frozenset(
    {"gemma-3-4b", "qwen3.5-4b", "qwen3-8b", "llama-3.2-3b"}
)


def api_key_fingerprint(api_key: str) -> str:
    """Return a short non-reversible SHA-256 fingerprint for an API key."""
    raw = str(api_key or "").strip()
    if not raw:
        return ""
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def normalize_model_id(model_id: str) -> str:
    """Normalize a model ID (strip whitespace and optional 'models/' prefix)."""
    raw = str(model_id or "").strip()
    if raw.lower().startswith("models/"):
        return raw[7:].strip()
    return raw


def format_quota_exceeded_message(model_id: str) -> str:
    """Return the standardized user-facing quota exhaustion notification message."""
    clean_model = str(model_id or "selected model").strip()
    return (
        f"Quota exceeded for {clean_model}. "
        "Please wait for the limit to reset or switch to another model manually."
    )


def get_rpm_limit(model_id: str, *, provider: str = "gemini") -> int | None:
    """Return the configured RPM limit for model_id, or None if rate limiting does not apply."""
    prov = str(provider or "").strip().lower()
    if prov == "local":
        return None

    norm = normalize_model_id(model_id)
    if not norm:
        return DEFAULT_GOOGLE_RPM if prov == "gemini" else None

    base_norm = norm.split(":", 1)[0]
    if base_norm.lower() in _LOCAL_MODEL_IDS or norm.lower().endswith(".gguf"):
        return None

    if norm in MODEL_RPM_LIMITS:
        val = MODEL_RPM_LIMITS[norm]
        return int(val) if val is not None else None

    low = norm.lower()
    for key, val in MODEL_RPM_LIMITS.items():
        if key.lower() == low:
            return int(val) if val is not None else None

    if prov == "gemini":
        return DEFAULT_GOOGLE_RPM
    return None


def is_rate_limit_error(exc: Exception | None, err_details: dict[str, Any] | None = None) -> bool:
    """Return True if an exception or extracted error details represent HTTP 429 / RESOURCE_EXHAUSTED."""
    if err_details:
        if err_details.get("http_status") == 429:
            return True
        status_txt = str(err_details.get("api_status") or "").upper()
        if "RESOURCE_EXHAUSTED" in status_txt:
            return True
        body_txt = str(err_details.get("response_body") or err_details.get("raw_body") or "").lower()
        if "resource_exhausted" in body_txt or '"code": 429' in body_txt or '"code":429' in body_txt:
            return True

    if exc is None:
        return False

    for attr in ("status_code", "code"):
        if getattr(exc, attr, None) == 429:
            return True
    resp = getattr(exc, "response", None)
    if resp is not None and getattr(resp, "status_code", None) == 429:
        return True

    msg = str(exc).lower()
    return (
        "429" in msg
        or "resource_exhausted" in msg
        or "too many requests" in msg
        or "quota exceeded" in msg
        or "rate limit exceeded" in msg
    )


class SlidingWindowRateLimiter:
    """Async per-(api_key, model_id) Sliding Window (60.5s) rate limiter."""

    def __init__(
        self,
        model_id: str,
        max_requests: int,
        *,
        window: float = SLIDING_WINDOW_SECONDS,
        key_id: str = "",
    ) -> None:
        if max_requests <= 0:
            raise ValueError(f"max_requests must be > 0, got {max_requests}")
        if window <= 0:
            raise ValueError(f"window must be > 0, got {window}")
        self.model_id = model_id
        self.key_id = key_id
        self.max_requests = int(max_requests)
        self.rpm = self.max_requests
        self.window = float(window)
        self.timestamps: deque[float] = deque()
        self._cooldown_until: float = 0.0
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def _get_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop is not loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock

    def _prune(self, now: float) -> None:
        cutoff = now - self.window
        while self.timestamps and self.timestamps[0] <= cutoff:
            self.timestamps.popleft()

    def _wait_needed(self, now: float) -> float:
        wait_cd = max(0.0, self._cooldown_until - now)
        self._prune(now)
        wait_win = 0.0
        if len(self.timestamps) >= self.max_requests:
            wait_win = max(0.0, self.window - (now - self.timestamps[0]))
        return max(wait_cd, wait_win)

    def mark_cooldown(self, duration_s: float) -> None:
        """Mark this (api_key, model_id) limiter temporarily exhausted after an upstream 429."""
        if duration_s <= 0:
            return
        until = time.monotonic() + float(duration_s)
        if until > self._cooldown_until:
            self._cooldown_until = until

    def clear_cooldown(self) -> None:
        """Clear any active upstream-429 cooldown (used after an explicit backoff wait)."""
        self._cooldown_until = 0.0

    def next_wait_seconds(self) -> float:
        """Return seconds until the next slot opens without mutating timestamps."""
        return self._wait_needed(time.monotonic())

    async def try_acquire_now(self) -> tuple[bool, float]:
        """Attempt to acquire a slot immediately without sleeping.

        Returns (True, 0.0) if acquired, or (False, wait_seconds) if full or cooling down.
        """
        async with self._get_lock():
            now = time.monotonic()
            wait_for = self._wait_needed(now)
            if wait_for <= 0.0:
                self.timestamps.append(now)
                return True, 0.0
            return False, wait_for

    async def acquire(
        self,
        *,
        on_wait: Callable[[float], Any] | None = None,
    ) -> float:
        """Acquire a request slot inside the 60.5s sliding window.

        Executes immediately (0.0s wait) while len(timestamps) < max_requests and not cooling down.
        When full, sleeps until the oldest timestamp exits the window, invokes
        on_wait(sleep_for) if provided, prunes expired entries, and records now.
        """
        total_waited = 0.0
        async with self._get_lock():
            while True:
                now = time.monotonic()
                sleep_for = self._wait_needed(now)
                if sleep_for <= 0.0:
                    self.timestamps.append(now)
                    return total_waited

                if on_wait is not None:
                    res = on_wait(sleep_for)
                    if inspect.isawaitable(res):
                        await res

                await asyncio.sleep(sleep_for)
                total_waited += sleep_for


# Separate SlidingWindowRateLimiter instance per (api_key_fingerprint, model_id) pair.
# When api_key is omitted, keys remain bare normalized model_id for backwards compatibility.
_limiters: dict[str | tuple[str, str], SlidingWindowRateLimiter] = {}


def get_rate_limiter(
    model_id: str,
    *,
    provider: str = "gemini",
    api_key: str = "",
) -> SlidingWindowRateLimiter | None:
    """Get or create the dedicated SlidingWindowRateLimiter for (api_key, model_id), or None when unlimited."""
    rpm = get_rpm_limit(model_id, provider=provider)
    if rpm is None:
        return None
    norm = normalize_model_id(model_id)
    fp = api_key_fingerprint(api_key)
    cache_key: str | tuple[str, str] = (fp, norm) if fp else norm
    existing = _limiters.get(cache_key)
    if existing is None or existing.max_requests != int(rpm):
        existing = SlidingWindowRateLimiter(norm, int(rpm), key_id=fp)
        _limiters[cache_key] = existing
    return existing


def reset_rate_limiters() -> None:
    """Clear cached per-(api_key, model_id) rate limiter instances (useful in tests)."""
    _limiters.clear()
