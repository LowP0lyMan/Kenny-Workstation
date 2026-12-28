"""Smart API retry and provider fallback planning for Kenny Workstation.

Rules:
1. Only active when `settings.smart_fallback_enabled` is True.
2. On an empty / silent / timeout failure, retry the exact same (provider, model)
   once before switching to fallback candidates.
3. On provider errors (HTTP 429, 500, 503, service_unavailable, DEGRADED, etc.)
   or after a failed retry:
   - Standard providers (e.g., Google Gemini): iterate through the remaining
     available models under that same provider without repeating tried models.
   - Special rule for OpenRouter: NEVER iterate through other
     models in OpenRouter's catalog (prevents unexpected paid models).
     Instead, fall back directly to Google (Gemini) if a Gemini API key is
     configured, and/or to the local model (`llama-server`) if a local GGUF
     model is downloaded.
4. Manual user cancellation (`asyncio.CancelledError`) NEVER triggers retry or
   fallback.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import KennySettings
from .local_models import LocalModelManager
from .providers.base import ProviderError
from .providers.gemini import FREE_GEMINI_MODELS

SILENT_OR_TIMEOUT_MARKERS: tuple[str, ...] = (
    "timed out",
    "timeout",
    "no http headers",
    "no headers",
    "returned no text",
    "empty text",
    "empty output",
    "empty response",
    "empty stream",
    "stream closed without",
    "closed prematurely",
    "connection reset",
    "remotedisconnected",
    "connecterror",
    "readtimeout",
    "connecttimeout",
    "server disconnected",
)

PROVIDER_ERROR_MARKERS: tuple[str, ...] = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "rate limit",
    "resource_exhausted",
    "service_unavailable",
    "service unavailable",
    "degraded",
    "overloaded",
    "temporarily unavailable",
    "bad gateway",
    "internal server error",
    "internal error",
    "unavailable",
    "quota",
)


@dataclass(frozen=True)
class FallbackAttempt:
    provider: str
    model: str
    error: str
    was_retry: bool = False


def is_empty_or_timeout_error(exc: Exception | None, *, empty_output: bool = False) -> bool:
    """Return True when a failure looks like a silent/empty stream or network timeout."""
    if empty_output:
        return True
    if exc is None:
        return False
    msg = str(exc).lower()
    return any(marker in msg for marker in SILENT_OR_TIMEOUT_MARKERS)


def is_fallback_eligible_error(exc: Exception | None, *, empty_output: bool = False) -> bool:
    """Return True when an error is eligible for Smart API Retry / Provider Fallback."""
    if empty_output:
        return True
    if exc is None:
        return False
    if isinstance(exc, ProviderError):
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in SILENT_OR_TIMEOUT_MARKERS) or any(
        marker in msg for marker in PROVIDER_ERROR_MARKERS
    )


def get_installed_local_model_ids(model_manager: LocalModelManager | None) -> list[str]:
    """Return IDs of allowed local GGUF models that are currently downloaded on disk."""
    if model_manager is None:
        return []
    installed: list[str] = []
    try:
        for item in model_manager.list_models():
            if (item.get("any_downloaded") or item.get("downloaded")) and item.get("id"):
                installed.append(str(item["id"]))
    except Exception:
        return []
    return installed


def build_fallback_candidates(
    primary_provider: str,
    primary_model: str,
    settings: KennySettings,
    *,
    gemini_models: list[str] | None = None,
    local_models: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Build the ordered deduplicated list of fallback (provider, model) pairs.

    Strictly guarantees:
    - Primary (provider, model) is never duplicated in the returned list.
    - For `openrouter`, ZERO other OpenRouter catalog models
      are ever added — fallback goes strictly to configured Gemini and/or local.
    """
    primary_prov = str(primary_provider or "").strip().lower()
    primary_mod = str(primary_model or "").strip()
    seen: set[tuple[str, str]] = {(primary_prov, primary_mod)}
    candidates: list[tuple[str, str]] = []

    avail_gemini = (
        list(gemini_models)
        if gemini_models is not None
        else [m.id for m in FREE_GEMINI_MODELS]
    )
    avail_local = list(local_models or [])

    def _add(prov: str, mod: str) -> None:
        key = (prov, mod)
        if mod and key not in seen:
            seen.add(key)
            candidates.append(key)

    if primary_prov == "gemini":
        for gm in avail_gemini:
            _add("gemini", gm)
    elif primary_prov == "openrouter":
        # Special rule: NEVER iterate other models in OpenRouter catalog.
        # Fall back directly to Google Gemini (if configured) and/or Local (if installed).
        if bool((settings.gemini_api_key or "").strip()):
            for gm in avail_gemini:
                _add("gemini", gm)
        for lm in avail_local:
            _add("local", lm)
    elif primary_prov == "local":
        for lm in avail_local:
            _add("local", lm)

    return candidates


def format_fallback_summary_error(attempts: list[FallbackAttempt]) -> str:
    """Build a clear, human-readable summary listing all attempted models and errors."""
    if not attempts:
        return "All fallback attempts failed."
    lines = ["Не вдалося отримати відповідь від жодної з моделей. Перевірені спроби:"]
    for idx, att in enumerate(attempts, start=1):
        retry_tag = " (повтор)" if att.was_retry else ""
        short_err = att.error.strip().splitlines()[0][:220] if att.error else "порожня відповідь"
        lines.append(f"{idx}. {att.provider}/{att.model}{retry_tag}: {short_err}")
    return "\n".join(lines)
