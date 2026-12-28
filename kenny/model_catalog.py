"""Dynamic model discovery, disk caching, non-chat filtering, and Free-only/All filtering.

Fetches live available chat models directly from each cloud provider API and caches
the FULL list on disk inside `.kenny/models_cache.json` (TTL: 18 hours).
The per-provider `Free only` vs. `All models` filter is applied strictly at display
time so toggling it updates model dropdowns immediately without re-fetching.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx

from .config import (
    CLOUD_PROVIDERS,
    MODELS_CACHE_FILE,
    KennySettings,
    ensure_dirs,
    get_effective_gemini_keys,
    normalize_gemini_api_keys,
)
from .models import ModelInfo

logger = logging.getLogger("kenny.model_catalog")

CACHE_TTL_SECONDS = 18 * 3600  # 18 hours (within 12-24h target)
FETCH_TIMEOUT_SECONDS = 15.0
DEFAULT_CLOUD_MAX_TOKENS = 8192


def _coerce_positive_int(val: Any) -> int | None:
    """Parse a positive integer token limit from provider metadata."""
    if isinstance(val, bool) or val is None:
        return None
    try:
        parsed = int(val)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _extract_cloudflare_max_output_tokens(entry: dict[str, Any]) -> int | None:
    """Best-effort extraction of max output tokens from Cloudflare model metadata."""
    for key in ("max_output_tokens", "max_completion_tokens", "max_tokens"):
        val = _coerce_positive_int(entry.get(key))
        if val is not None:
            return val
    props = entry.get("properties")
    if isinstance(props, list):
        for prop in props:
            if not isinstance(prop, dict):
                continue
            pid = str(prop.get("property_id") or prop.get("name") or "").lower()
            if pid in ("max_output_tokens", "max_completion_tokens", "max_tokens"):
                val = _coerce_positive_int(prop.get("value"))
                if val is not None:
                    return val
    elif isinstance(props, dict):
        for key in ("max_output_tokens", "max_completion_tokens", "max_tokens"):
            val = _coerce_positive_int(props.get(key))
            if val is not None:
                return val
    return None

# Providers whose /models endpoint reports explicit pricing or verified free-tier info
PRICING_REPORTED_BY_PROVIDER: dict[str, bool] = {
    "openrouter": True,
    "gemini": True,
    "groq": False,
    "mistral": False,
    "cerebras": False,
    "cloudflare": False,
    "zai": False,
}

# Verified Google AI Studio free-tier model IDs (best-effort reference for Free-only filter)
KNOWN_FREE_GEMINI_IDS: frozenset[str] = frozenset(
    {
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
        "gemma-3-27b-it",
        "gemma-3-12b-it",
        "gemma-3-4b-it",
    }
)

# Minimal fallback lists used ONLY when BOTH the live API request fails AND no cached list exists.
MINIMAL_FALLBACK_MODELS: dict[str, list[dict[str, Any]]] = {
    "gemini": [
        {"id": "gemini-3.5-flash-lite", "name": "Gemini 3.5 Flash-Lite", "provider": "gemini", "context_length": 1_048_576, "supports_vision": True, "metadata": {"is_free": True, "fallback": True}},
        {"id": "gemini-4-hydrogen", "name": "Gemini 4 Hydrogen", "provider": "gemini", "context_length": 1_048_576, "supports_vision": True, "metadata": {"is_free": True, "fallback": True}},
        {"id": "gemini-3.8-flash", "name": "Gemini 3.8 Flash", "provider": "gemini", "context_length": 1_048_576, "supports_vision": True, "metadata": {"is_free": True, "fallback": True}},
        {"id": "gemini-3.6-flash", "name": "Gemini 3.6 Flash", "provider": "gemini", "context_length": 1_048_576, "supports_vision": True, "metadata": {"is_free": True, "fallback": True}},
        {"id": "gemma-4-31b-it", "name": "Gemma 4 31B Instruct", "provider": "gemini", "supports_vision": True, "metadata": {"is_free": True, "fallback": True}},
    ],
    "openrouter": [
        {"id": "openai/gpt-4o-mini", "name": "OpenAI: GPT-4o Mini", "provider": "openrouter", "context_length": 128_000, "supports_vision": True, "metadata": {"is_free": False, "fallback": True}},
        {"id": "meta-llama/llama-3.3-70b-instruct:free", "name": "Meta: Llama 3.3 70B Instruct (free)", "provider": "openrouter", "context_length": 128_000, "supports_vision": False, "metadata": {"is_free": True, "fallback": True}},
        {"id": "google/gemini-2.0-flash-exp:free", "name": "Google: Gemini 2.0 Flash (free)", "provider": "openrouter", "context_length": 1_000_000, "supports_vision": True, "metadata": {"is_free": True, "fallback": True}},
    ],
    "groq": [
        {"id": "llama-3.3-70b-versatile", "name": "Llama 3.3 70B Versatile", "provider": "groq", "context_length": 128_000, "metadata": {"fallback": True}},
        {"id": "llama-3.1-8b-instant", "name": "Llama 3.1 8B Instant", "provider": "groq", "context_length": 128_000, "metadata": {"fallback": True}},
        {"id": "qwen/qwen3-32b", "name": "Qwen3 32B", "provider": "groq", "context_length": 131_072, "metadata": {"fallback": True}},
    ],
    "mistral": [
        {"id": "codestral-latest", "name": "Codestral Latest", "provider": "mistral", "context_length": 256_000, "metadata": {"fallback": True}},
        {"id": "mistral-small-latest", "name": "Mistral Small Latest", "provider": "mistral", "context_length": 128_000, "supports_vision": True, "metadata": {"fallback": True}},
        {"id": "devstral-small-latest", "name": "Devstral Small Latest", "provider": "mistral", "context_length": 128_000, "metadata": {"fallback": True}},
    ],
    "cerebras": [
        {"id": "llama-3.3-70b", "name": "Llama 3.3 70B", "provider": "cerebras", "context_length": 128_000, "metadata": {"fallback": True}},
        {"id": "llama3.1-8b", "name": "Llama 3.1 8B", "provider": "cerebras", "context_length": 128_000, "metadata": {"fallback": True}},
        {"id": "qwen-3-32b", "name": "Qwen3 32B", "provider": "cerebras", "context_length": 128_000, "metadata": {"fallback": True}},
    ],
    "cloudflare": [
        {"id": "@cf/meta/llama-3.3-70b-instruct-fp8-fast", "name": "Llama 3.3 70B Instruct (FP8 Fast)", "provider": "cloudflare", "context_length": 128_000, "metadata": {"fallback": True}},
        {"id": "@cf/meta/llama-3.1-8b-instruct", "name": "Llama 3.1 8B Instruct", "provider": "cloudflare", "context_length": 128_000, "metadata": {"fallback": True}},
        {"id": "@cf/qwen/qwen2.5-coder-32b-instruct", "name": "Qwen2.5 Coder 32B", "provider": "cloudflare", "context_length": 32_768, "metadata": {"fallback": True}},
    ],
    "zai": [
        {"id": "glm-4.7-flash", "name": "GLM-4.7 Flash", "provider": "zai", "context_length": 200_000, "metadata": {"is_free": True, "fallback": True}},
        {"id": "glm-4.5-flash", "name": "GLM-4.5 Flash", "provider": "zai", "context_length": 128_000, "metadata": {"is_free": True, "fallback": True}},
        {"id": "glm-4.5-air", "name": "GLM-4.5 Air", "provider": "zai", "context_length": 128_000, "metadata": {"is_free": False, "fallback": True}},
    ],
}

# Filter out non-chat models (embeddings, audio/whisper, TTS, image/video gen, moderation, rerank)
_NON_CHAT_RE = re.compile(
    r"("
    r"embed|embedding|text-embedding|bge-|e5-|gte-|snowflake-arctic-embed|"
    r"whisper|distil-whisper|transcrib|speech-to-text|\bstt\b|\basr\b|deepgram|nova-\d|"
    r"\btts\b|text-to-speech|kokoro|orpheus|playai-tts|lyria|audio-gen|"
    r"imagen|dall-e|stable-diffusion|sdxl|flux|midjourney|recraft|ideogram|text-to-image|image-gen|"
    r"video-gen|sora|\bveo\b|runway|kling|pika|nano-banana|genie-|"
    r"moderation|omni-moderation|llama-guard|prompt-guard|guard-|safeguard|"
    r"rerank|classifier|\baqa\b|voxtral-mini-transcribe|music"
    r")",
    re.IGNORECASE,
)

_NON_CHAT_TASKS: frozenset[str] = frozenset(
    {
        "text embeddings",
        "text-embeddings",
        "feature extraction",
        "automatic speech recognition",
        "text-to-image",
        "image-to-text",
        "image classification",
        "object detection",
        "text-to-speech",
        "translation",
        "summarization",
    }
)


def has_provider_credentials(provider: str, settings: KennySettings) -> bool:
    """Return True if valid credentials are configured for the given cloud provider."""
    prov = str(provider or "").strip().lower()
    if prov == "gemini":
        return bool(
            (settings.gemini_api_key or "").strip()
            or normalize_gemini_api_keys(settings.gemini_api_keys)
        )
    if prov == "openrouter":
        return bool((settings.openrouter_api_key or "").strip())
    if prov == "groq":
        return bool((settings.groq_api_key or "").strip())
    if prov == "mistral":
        return bool((settings.mistral_api_key or "").strip())
    if prov == "cerebras":
        return bool((settings.cerebras_api_key or "").strip())
    if prov == "zai":
        return bool((settings.zai_api_key or "").strip())
    if prov == "cloudflare":
        return bool(
            (settings.cloudflare_account_id or "").strip()
            and (settings.cloudflare_api_token or "").strip()
        )
    return True


def is_non_chat_model(model_id: str, name: str = "", task: str = "") -> bool:
    """Return True if a model appears to be non-chat (embedding, whisper/STT, TTS, image/video, moderation)."""
    if task:
        task_low = task.strip().lower()
        if task_low in _NON_CHAT_TASKS:
            return True
    combined = f"{model_id} {name}"
    return bool(_NON_CHAT_RE.search(combined))


def _is_zero_price(val: Any) -> bool:
    if val is None or val == "":
        return False
    try:
        return float(str(val).strip()) == 0.0
    except (ValueError, TypeError):
        return False


def is_model_free(provider: str, model: dict[str, Any]) -> bool:
    """Evaluate whether a cached model qualifies as free under the provider's rules."""
    mid = str(model.get("id") or "").strip()
    mid_low = mid.lower()
    meta = model.get("metadata") if isinstance(model.get("metadata"), dict) else {}

    if mid_low.endswith(":free"):
        return True

    if provider == "openrouter":
        pricing = meta.get("pricing") if isinstance(meta.get("pricing"), dict) else {}
        if pricing:
            return _is_zero_price(pricing.get("prompt")) and _is_zero_price(pricing.get("completion"))
        return bool(meta.get("is_free", False))

    if provider == "gemini":
        if meta.get("is_free") is True:
            return True
        if mid in KNOWN_FREE_GEMINI_IDS or mid_low in KNOWN_FREE_GEMINI_IDS:
            return True
        # Best-effort for newly released Google flash/gemma models on AI Studio
        if "flash" in mid_low or mid_low.startswith("gemma-"):
            return True
        return False

    if provider == "zai":
        if meta.get("is_free") is True:
            return True
        return mid_low.endswith("-flash") or "flash" in mid_low

    # Best-effort check when provider endpoint doesn't expose pricing metadata
    pricing = meta.get("pricing") if isinstance(meta.get("pricing"), dict) else {}
    if pricing and ("prompt" in pricing or "completion" in pricing):
        return _is_zero_price(pricing.get("prompt")) and _is_zero_price(pricing.get("completion"))
    if meta.get("is_free") is True:
        return True
    return bool(re.search(r"(:free|-free\b|-flash\b|\binstant\b)", mid_low))


def apply_free_filter(provider: str, models: list[dict[str, Any]], *, free_only: bool) -> list[dict[str, Any]]:
    """Filter cached full model list at display time according to provider's Free-only setting."""
    if not free_only:
        return list(models)
    return [m for m in models if is_model_free(provider, m)]


def _load_cache_file(cache_path: Path) -> dict[str, Any]:
    if not cache_path.is_file():
        return {}
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("[Catalog] Failed to read %s: %s", cache_path, exc)
        return {}


def _save_cache_file(cache_path: Path, data: dict[str, Any]) -> None:
    try:
        ensure_dirs()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError as exc:
        logger.warning("[Catalog] Failed to write %s: %s", cache_path, exc)


def _supports_vision_guess(model_id: str, in_modalities: Any = None, modality: str = "") -> bool:
    if isinstance(in_modalities, list) and "image" in in_modalities:
        return True
    if modality and "image" in modality.lower():
        return True
    low = model_id.lower()
    return any(tok in low for tok in ("vision", "-vl", "vl-", "pixtral", "gpt-4o", "claude-3", "claude-4", "gemini", "scout", "maverick"))


async def _fetch_openrouter(client: httpx.AsyncClient, settings: KennySettings) -> list[dict[str, Any]]:
    headers = {"Accept": "application/json"}
    if settings.openrouter_api_key:
        headers["Authorization"] = f"Bearer {settings.openrouter_api_key}"
    resp = await client.get("https://openrouter.ai/api/v1/models", headers=headers)
    resp.raise_for_status()
    payload = resp.json()
    items: list[dict[str, Any]] = []
    for entry in payload.get("data", []) if isinstance(payload, dict) else []:
        if not isinstance(entry, dict):
            continue
        mid = str(entry.get("id") or "").strip()
        name = str(entry.get("name") or mid).strip()
        if not mid or is_non_chat_model(mid, name):
            continue
        pricing = entry.get("pricing") if isinstance(entry.get("pricing"), dict) else {}
        is_free = mid.lower().endswith(":free") or (
            _is_zero_price(pricing.get("prompt")) and _is_zero_price(pricing.get("completion"))
        )
        arch = entry.get("architecture") if isinstance(entry.get("architecture"), dict) else {}
        top_prov = entry.get("top_provider") if isinstance(entry.get("top_provider"), dict) else {}
        max_out = (
            _coerce_positive_int(top_prov.get("max_completion_tokens"))
            or _coerce_positive_int(entry.get("max_completion_tokens"))
            or _coerce_positive_int(entry.get("max_output_tokens"))
        )
        meta: dict[str, Any] = {"pricing": pricing, "is_free": is_free}
        if max_out is not None:
            meta["max_output_tokens"] = max_out
        items.append(
            {
                "id": mid,
                "name": name,
                "provider": "openrouter",
                "description": str(entry.get("description") or "")[:180],
                "context_length": entry.get("context_length"),
                "supports_vision": _supports_vision_guess(
                    mid, arch.get("input_modalities"), str(arch.get("modality") or "")
                ),
                "metadata": meta,
            }
        )
    return items


async def _fetch_gemini(client: httpx.AsyncClient, settings: KennySettings) -> list[dict[str, Any]]:
    keys = get_effective_gemini_keys(settings)
    if not keys:
        return []
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={keys[0]}"
    resp = await client.get(url, headers={"Accept": "application/json"})
    resp.raise_for_status()
    payload = resp.json()
    items: list[dict[str, Any]] = []
    for entry in payload.get("models", []) if isinstance(payload, dict) else []:
        if not isinstance(entry, dict):
            continue
        methods = entry.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        raw_name = str(entry.get("name") or "").strip()
        mid = raw_name.removeprefix("models/").strip()
        disp = str(entry.get("displayName") or mid).strip()
        if not mid or is_non_chat_model(mid, disp):
            continue
        is_free = (mid in KNOWN_FREE_GEMINI_IDS) or ("flash" in mid.lower()) or mid.lower().startswith("gemma-")
        max_out = _coerce_positive_int(entry.get("outputTokenLimit"))
        meta = {"is_free": is_free, "free_tier": is_free}
        if max_out is not None:
            meta["max_output_tokens"] = max_out
        items.append(
            {
                "id": mid,
                "name": disp,
                "provider": "gemini",
                "description": str(entry.get("description") or "")[:180],
                "context_length": entry.get("inputTokenLimit"),
                "supports_vision": True,
                "metadata": meta,
            }
        )
    return items


async def _fetch_openai_models(
    client: httpx.AsyncClient,
    *,
    provider_id: str,
    url: str,
    api_key: str,
) -> list[dict[str, Any]]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resp = await client.get(url, headers=headers)
    resp.raise_for_status()
    content_type = str(resp.headers.get("content-type") or "").lower()
    if "json" not in content_type and not resp.text.lstrip().startswith(("{", "[")):
        raise ValueError(
            f"Endpoint {url} returned non-JSON ({content_type or 'unknown'}): {resp.text.strip()[:80]!r}"
        )
    payload = resp.json()

    raw_items: list[Any] = []
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        if isinstance(payload.get("data"), list):
            raw_items = payload["data"]
        elif isinstance(payload.get("models"), list):
            raw_items = payload["models"]
        elif isinstance(payload.get("result"), list):
            raw_items = payload["result"]

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw_items:
        if isinstance(entry, str):
            mid = entry.strip()
            name = mid
            ctx = None
            desc = ""
            pricing: dict[str, Any] = {}
            max_out = None
        elif isinstance(entry, dict):
            mid = str(entry.get("id") or entry.get("name") or entry.get("model") or "").strip()
            name = str(entry.get("friendly_name") or entry.get("display_name") or entry.get("name") or mid).strip()
            ctx = entry.get("context_window") or entry.get("context_length") or entry.get("max_context_length")
            desc = str(entry.get("description") or entry.get("summary") or "")[:180]
            pricing = entry.get("pricing") if isinstance(entry.get("pricing"), dict) else {}
            max_out = (
                _coerce_positive_int(entry.get("max_completion_tokens"))
                or _coerce_positive_int(entry.get("max_output_tokens"))
                or _coerce_positive_int(entry.get("max_tokens"))
            )
        else:
            continue
        if not mid or mid in seen or is_non_chat_model(mid, name):
            continue
        seen.add(mid)
        meta: dict[str, Any] = {}
        if pricing:
            meta["pricing"] = pricing
        if max_out is not None:
            meta["max_output_tokens"] = max_out
        if provider_id == "zai":
            meta["is_free"] = "flash" in mid.lower() or ":free" in mid.lower()
        items.append(
            {
                "id": mid,
                "name": name,
                "provider": provider_id,
                "description": desc,
                "context_length": int(ctx) if isinstance(ctx, int) else None,
                "supports_vision": _supports_vision_guess(mid),
                "metadata": meta,
            }
        )
    return items


async def _fetch_cloudflare(client: httpx.AsyncClient, settings: KennySettings) -> list[dict[str, Any]]:
    acct = (settings.cloudflare_account_id or "").strip()
    token = (settings.cloudflare_api_token or "").strip()
    if not acct or not token:
        return []
    url = f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/models/search"
    headers = {"Accept": "application/json", "Authorization": f"Bearer {token}"}
    resp = await client.get(url, headers=headers)
    resp.raise_for_status()
    content_type = str(resp.headers.get("content-type") or "").lower()
    if "json" not in content_type and not resp.text.lstrip().startswith(("{", "[")):
        raise ValueError(
            f"Endpoint {url} returned non-JSON ({content_type or 'unknown'}): {resp.text.strip()[:80]!r}"
        )
    payload = resp.json()
    raw_items = payload.get("result", []) if isinstance(payload, dict) else []
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw_items if isinstance(raw_items, list) else []:
        if not isinstance(entry, dict):
            continue
        mid = str(entry.get("name") or entry.get("id") or "").strip()
        if not mid or mid in seen:
            continue
        task_obj = entry.get("task")
        task_name = str(task_obj.get("name") if isinstance(task_obj, dict) else task_obj or "").strip()
        mid_low = mid.lower()
        # Keep ONLY standard Text Generation chat/instruct models
        if task_name.lower() != "text generation":
            continue
        # Exclude Cloudflare proprietary structured-extraction models (clairic/clef) & guard/phone models
        if mid_low.startswith("@cf/cloudflare/") or "clairic" in mid_low or "/clef" in mid_low or "phonellm" in mid_low:
            continue
        if is_non_chat_model(mid, "", task_name):
            continue
        seen.add(mid)
        short_name = mid.split("/")[-1] if "/" in mid else mid
        meta: dict[str, Any] = {"task": task_name}
        max_out = _extract_cloudflare_max_output_tokens(entry)
        if max_out is not None:
            meta["max_output_tokens"] = max_out
        items.append(
            {
                "id": mid,
                "name": short_name,
                "provider": "cloudflare",
                "description": str(entry.get("description") or task_name)[:180],
                "supports_vision": _supports_vision_guess(mid),
                "metadata": meta,
            }
        )
    return items


async def _fetch_live_models_for_provider(provider: str, settings: KennySettings) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=FETCH_TIMEOUT_SECONDS) as client:
        if provider == "openrouter":
            return await _fetch_openrouter(client, settings)
        if provider == "gemini":
            return await _fetch_gemini(client, settings)
        if provider == "groq":
            if not settings.groq_api_key:
                return []
            return await _fetch_openai_models(
                client,
                provider_id="groq",
                url="https://api.groq.com/openai/v1/models",
                api_key=settings.groq_api_key,
            )
        if provider == "mistral":
            if not settings.mistral_api_key:
                return []
            return await _fetch_openai_models(
                client,
                provider_id="mistral",
                url="https://api.mistral.ai/v1/models",
                api_key=settings.mistral_api_key,
            )
        if provider == "cerebras":
            if not settings.cerebras_api_key:
                return []
            return await _fetch_openai_models(
                client,
                provider_id="cerebras",
                url="https://api.cerebras.ai/v1/models",
                api_key=settings.cerebras_api_key,
            )
        if provider == "zai":
            if not settings.zai_api_key:
                return []
            return await _fetch_openai_models(
                client,
                provider_id="zai",
                url="https://api.z.ai/api/paas/v4/models",
                api_key=settings.zai_api_key,
            )
        if provider == "cloudflare":
            return await _fetch_cloudflare(client, settings)
    return []


class ModelCatalogManager:
    """Manages dynamic model discovery with disk caching (models_cache.json) and display-time filtering."""

    def __init__(self, cache_path: Path | None = None, ttl_seconds: float = CACHE_TTL_SECONDS) -> None:
        self.cache_path = (cache_path or MODELS_CACHE_FILE).resolve()
        self.ttl_seconds = float(ttl_seconds)

    def _read_entry(self, provider: str) -> dict[str, Any] | None:
        data = _load_cache_file(self.cache_path)
        entry = data.get(provider)
        if isinstance(entry, dict) and isinstance(entry.get("models"), list):
            return entry
        return None

    def _write_entry(self, provider: str, models: list[dict[str, Any]]) -> dict[str, Any]:
        data = _load_cache_file(self.cache_path)
        entry = {
            "fetched_at": time.time(),
            "pricing_reported": PRICING_REPORTED_BY_PROVIDER.get(provider, False),
            "source": "live",
            "total_count": len(models),
            "models": models,
        }
        data[provider] = entry
        _save_cache_file(self.cache_path, data)
        return entry

    def remove_provider(self, provider: str) -> None:
        """Delete any cached model entries for the given provider."""
        data = _load_cache_file(self.cache_path)
        if provider in data:
            data.pop(provider, None)
            _save_cache_file(self.cache_path, data)

    def resolve_max_output_tokens(
        self,
        provider: str,
        model_id: str,
        *,
        default: int = DEFAULT_CLOUD_MAX_TOKENS,
    ) -> int:
        """Look up advertised max output tokens from cached /models metadata, falling back to default."""
        entry = self._read_entry(provider)
        target = str(model_id or "").strip()
        target_low = target.lower()
        if entry and target:
            for item in entry.get("models") or []:
                if not isinstance(item, dict):
                    continue
                item_id = str(item.get("id") or "").strip()
                if item_id == target or item_id.lower() == target_low:
                    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
                    val = (
                        _coerce_positive_int(meta.get("max_output_tokens"))
                        or _coerce_positive_int(meta.get("max_completion_tokens"))
                        or _coerce_positive_int(item.get("max_output_tokens"))
                    )
                    if val is not None and 64 <= val <= 131_072:
                        return val
                    break
        return max(64, int(default))

    def get_cache_summary(self) -> dict[str, dict[str, Any]]:
        data = _load_cache_file(self.cache_path)
        out: dict[str, dict[str, Any]] = {}
        for prov in CLOUD_PROVIDERS:
            entry = data.get(prov)
            if isinstance(entry, dict) and isinstance(entry.get("models"), list):
                out[prov] = {
                    "fetched_at": entry.get("fetched_at"),
                    "total_count": len(entry["models"]),
                    "source": entry.get("source", "cache"),
                    "pricing_reported": PRICING_REPORTED_BY_PROVIDER.get(prov, False),
                }
            else:
                out[prov] = {
                    "fetched_at": None,
                    "total_count": 0,
                    "source": "none",
                    "pricing_reported": PRICING_REPORTED_BY_PROVIDER.get(prov, False),
                }
        return out

    async def get_models(
        self,
        provider: str,
        settings: KennySettings,
        *,
        force_refresh: bool = False,
        apply_filter: bool = True,
    ) -> dict[str, Any]:
        """Return model catalog result dict with models, source, fetched_at, and filter metadata."""
        free_only = bool(settings.provider_free_only.get(provider, False))
        if provider in CLOUD_PROVIDERS and not has_provider_credentials(provider, settings):
            return {
                "provider": provider,
                "models": [],
                "total_cached": 0,
                "filtered_count": 0,
                "free_only": free_only,
                "pricing_reported": PRICING_REPORTED_BY_PROVIDER.get(provider, False),
                "configured": False,
                "source": "unconfigured",
                "fetched_at": None,
                "error": None,
            }

        now = time.time()
        cached = self._read_entry(provider)
        cache_fresh = (
            cached is not None
            and isinstance(cached.get("fetched_at"), (int, float))
            and (now - float(cached["fetched_at"])) < self.ttl_seconds
            and len(cached.get("models") or []) > 0
        )

        full_models: list[dict[str, Any]]
        source: str
        fetched_at: float | None = None
        error_msg: str | None = None

        if cache_fresh and not force_refresh:
            full_models = list(cached["models"])  # type: ignore[index]
            source = "cache"
            fetched_at = float(cached["fetched_at"])  # type: ignore[index]
        else:
            try:
                live = await _fetch_live_models_for_provider(provider, settings)
                if live:
                    saved = self._write_entry(provider, live)
                    full_models = live
                    source = "live"
                    fetched_at = float(saved["fetched_at"])
                elif cached and cached.get("models"):
                    full_models = list(cached["models"])
                    source = "stale_cache"
                    fetched_at = cached.get("fetched_at")
                else:
                    full_models = list(MINIMAL_FALLBACK_MODELS.get(provider, []))
                    source = "fallback"
            except Exception as exc:
                error_msg = str(exc)
                logger.warning("[Catalog] Live fetch failed for %s: %s", provider, exc)
                if cached and cached.get("models"):
                    full_models = list(cached["models"])
                    source = "stale_cache"
                    fetched_at = cached.get("fetched_at")
                else:
                    full_models = list(MINIMAL_FALLBACK_MODELS.get(provider, []))
                    source = "fallback"

        free_only = bool(settings.provider_free_only.get(provider, False))
        filtered = (
            apply_free_filter(provider, full_models, free_only=free_only)
            if apply_filter
            else full_models
        )

        model_infos = [
            ModelInfo(
                id=str(m["id"]),
                name=str(m.get("name") or m["id"]),
                provider=provider,  # type: ignore[arg-type]
                description=str(m.get("description") or ""),
                context_length=m.get("context_length"),
                available=True,
                supports_vision=bool(m.get("supports_vision", False)),
                metadata={
                    **(m.get("metadata") if isinstance(m.get("metadata"), dict) else {}),
                    "is_free": is_model_free(provider, m),
                },
            )
            for m in filtered
        ]

        return {
            "provider": provider,
            "models": [m.model_dump() for m in model_infos],
            "total_cached": len(full_models),
            "filtered_count": len(model_infos),
            "free_only": free_only,
            "pricing_reported": PRICING_REPORTED_BY_PROVIDER.get(provider, False),
            "configured": True,
            "source": source,
            "fetched_at": fetched_at,
            "error": error_msg,
        }
