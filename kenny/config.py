"""Persistent configuration and API key storage for Kenny."""

from __future__ import annotations

import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

from .debug import env_debug_enabled
from .terminal_policy import DEFAULT_TERMINAL_BLACKLIST, DEFAULT_TERMINAL_WHITELIST

logger = logging.getLogger("kenny.config")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / ".kenny"
MODELS_DIR = BASE_DIR / "models"
SESSIONS_DIR = DATA_DIR / "sessions"
BROWSER_PROFILE_DIR = DATA_DIR / "browser_profile"
PROJECTS_FILE = DATA_DIR / "projects.json"
CONFIG_FILE = DATA_DIR / "config.json"
MODELS_CACHE_FILE = DATA_DIR / "models_cache.json"

CLOUD_PROVIDERS: tuple[str, ...] = (
    "gemini",
    "openrouter",
    "groq",
    "mistral",
    "cerebras",
    "cloudflare",
    "zai",
)

FAVORITE_CAPABLE_PROVIDERS: tuple[str, ...] = (
    "openrouter",
    "groq",
    "mistral",
    "cerebras",
    "cloudflare",
    "zai",
)


def default_provider_free_only() -> dict[str, bool]:
    """Default Free-only vs All-models filter per cloud provider."""
    return {
        "gemini": True,
        "openrouter": True,
        "groq": False,
        "mistral": False,
        "cerebras": False,
        "cloudflare": False,
        "zai": False,
    }


def default_favorite_models() -> dict[str, list[str]]:
    return {prov: [] for prov in FAVORITE_CAPABLE_PROVIDERS}


def normalize_provider_ref(raw: Any, fallback_provider: str = "gemini", fallback_model: str = "") -> dict[str, str]:
    """Normalize a {provider, model} reference used by Team Work and Switch Models."""
    if not isinstance(raw, dict):
        return {"provider": fallback_provider, "model": fallback_model}
    prov = str(raw.get("provider") or "").strip().lower()
    if prov not in (*CLOUD_PROVIDERS, "local"):
        prov = fallback_provider
    mod = str(raw.get("model") or "").strip()
    return {"provider": prov, "model": mod}


def normalize_switch_chain(raw_entries: Any) -> list[dict[str, str]]:
    """Normalize ordered [{provider, model}] fallback chain, preserving order and deduplicating."""
    if not isinstance(raw_entries, list):
        return []
    cleaned: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for entry in raw_entries:
        if not isinstance(entry, dict):
            continue
        prov = str(entry.get("provider") or "").strip().lower()
        mod = str(entry.get("model") or "").strip()
        if prov not in (*CLOUD_PROVIDERS, "local") or not mod:
            continue
        key = (prov, mod)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append({"provider": prov, "model": mod})
    return cleaned


def normalize_role_chain(
    raw_entries: Any,
    legacy_single: Any = None,
    *,
    fallback_provider: str = "gemini",
    fallback_model: str = "gemini-3.5-flash-lite",
) -> list[dict[str, str]]:
    """Normalize a Team Work role chain, migrating legacy single dual_planner/dual_executor refs."""
    if isinstance(raw_entries, list):
        return normalize_switch_chain(raw_entries)
    if isinstance(legacy_single, dict) and str(legacy_single.get("model") or "").strip():
        return [normalize_provider_ref(legacy_single, fallback_provider, fallback_model)]
    return []


def normalize_gemini_api_keys(raw_entries: Any) -> list[dict[str, str]]:
    """Normalize persisted Gemini rotation key entries to [{id, key, label}]."""
    if not isinstance(raw_entries, list):
        return []
    cleaned: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    for entry in raw_entries:
        if not isinstance(entry, dict):
            continue
        key_val = str(entry.get("key") or "").strip()
        if not key_val:
            continue
        label_val = str(entry.get("label") or "").strip()[:80]
        entry_id = str(entry.get("id") or "").strip() or uuid.uuid4().hex[:10]
        while entry_id in seen_ids:
            entry_id = uuid.uuid4().hex[:10]
        seen_ids.add(entry_id)
        cleaned.append({"id": entry_id, "key": key_val, "label": label_val})
    return cleaned


DEFAULT_CLOUD_HISTORY_LIMIT = 47
MIN_HISTORY_LIMIT = 2
MAX_HISTORY_LIMIT = 200


def _clamp_history_limit(val: Any, default: int) -> int:
    try:
        parsed = int(val)
    except (TypeError, ValueError):
        return default
    return max(MIN_HISTORY_LIMIT, min(MAX_HISTORY_LIMIT, parsed))


def resolve_history_limit(
    provider: str,
    settings: "KennySettings",
    override: int | None = None,
) -> tuple[int, str]:
    """Resolve effective history limit and scope ('local' vs 'cloud') for a request."""
    is_local = str(provider or "").strip().lower() == "local"
    scope = "local" if is_local else "cloud"
    if override is not None:
        return _clamp_history_limit(override, settings.chat_history_limit if is_local else settings.cloud_history_limit), scope
    if is_local:
        return _clamp_history_limit(settings.chat_history_limit, 12), "local"
    return _clamp_history_limit(settings.cloud_history_limit, DEFAULT_CLOUD_HISTORY_LIMIT), "cloud"


class KennySettings(BaseModel):
    """Runtime settings persisted to .kenny/config.json."""

    gemini_api_key: str = ""
    gemini_key_rotation_enabled: bool = False
    gemini_api_keys: list[dict[str, str]] = Field(default_factory=list)
    openrouter_api_key: str = ""
    groq_api_key: str = ""
    mistral_api_key: str = ""
    cerebras_api_key: str = ""
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""
    zai_api_key: str = ""
    default_provider: str = "gemini"
    default_model: str = "gemini-3.5-flash-lite"
    system_prompt: str = (
        "You are Kenny, an autonomous AI coding and software engineering agent "
        "working inside the user's active project workspace. "
        "Use the workspace file tools and system terminal tool when needed to inspect, "
        "build, edit, and verify project files."
    )
    agent_mode: bool = True
    workspace_dir: str = Field(default_factory=lambda: str(BASE_DIR))
    active_project_id: str | None = None
    language: str = "uk"  # "uk" (Ukrainian) | "en" (English)
    debug_mode: bool = False
    # Local model inference & quantization settings
    local_quantization: str = "Q4_K_M"
    local_temperature: float = 0.25
    local_top_p: float = 0.9
    local_min_p: float = 0.05
    local_top_k: int = 40
    local_disable_thinking: bool = True
    thinking_enabled: bool = True
    local_auto_continue: bool = True
    local_max_tokens: int = 2048
    chat_history_limit: int = 12
    cloud_history_limit: int = DEFAULT_CLOUD_HISTORY_LIMIT
    # Pinned / favorite models for multi-model cloud catalogs (persisted across restarts)
    favorite_models: dict[str, list[str]] = Field(default_factory=default_favorite_models)
    # Per-provider Free-only vs All-models display filter (applied on cached full lists)
    provider_free_only: dict[str, bool] = Field(default_factory=default_provider_free_only)
    # Virtual meta-provider configs: Team Work (Planners + Executors chains) and Switch Models (fallback chain)
    team_planners: list[dict[str, str]] = Field(
        default_factory=lambda: [{"provider": "gemini", "model": "gemini-3.5-flash-lite"}]
    )
    team_executors: list[dict[str, str]] = Field(
        default_factory=lambda: [{"provider": "gemini", "model": "gemini-3.5-flash-lite"}]
    )
    # Legacy single-model keys kept synced for backward compatibility
    dual_planner: dict[str, str] = Field(
        default_factory=lambda: {"provider": "gemini", "model": "gemini-3.5-flash-lite"}
    )
    dual_executor: dict[str, str] = Field(
        default_factory=lambda: {"provider": "gemini", "model": "gemini-3.5-flash-lite"}
    )
    switch_models_chain: list[dict[str, str]] = Field(default_factory=list)
    # Terminal command security settings (Turbo Mode OFF by default; Blacklist always enforced)
    terminal_turbo_mode: bool = False
    terminal_blacklist: list[str] = Field(default_factory=lambda: list(DEFAULT_TERMINAL_BLACKLIST))
    terminal_whitelist_enabled: bool = False
    terminal_whitelist: list[str] = Field(default_factory=lambda: list(DEFAULT_TERMINAL_WHITELIST))
    # Built-in Playwright browser automation tool settings
    browser_tool_enabled: bool = False
    browser_headless: bool = False
    # Legacy flag kept for config backwards-compatibility (auto-switch is disabled)
    smart_fallback_enabled: bool = False
    desktop_notifications_enabled: bool = True
    ui_theme: str = "dark"  # "light" | "dark" | "amoled"

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_dual_refs(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        data = dict(values)
        if "team_planners" not in data and isinstance(data.get("dual_planner"), dict):
            data["team_planners"] = normalize_role_chain(None, data.get("dual_planner"))
        if "team_executors" not in data and isinstance(data.get("dual_executor"), dict):
            data["team_executors"] = normalize_role_chain(None, data.get("dual_executor"))
        return data


def get_effective_gemini_keys(settings: KennySettings) -> list[str]:
    """Return ordered deduplicated Gemini API keys according to rotation setting.

    When rotation is OFF, returns only the primary single key (preserving legacy behavior).
    When rotation is ON, includes primary key (if set) plus all rotation entries, deduplicated.
    """
    primary = (settings.gemini_api_key or "").strip()
    if not settings.gemini_key_rotation_enabled:
        return [primary] if primary else []

    keys: list[str] = []
    seen: set[str] = set()
    if primary:
        keys.append(primary)
        seen.add(primary)
    for entry in normalize_gemini_api_keys(settings.gemini_api_keys):
        k = entry["key"]
        if k and k not in seen:
            keys.append(k)
            seen.add(k)
    return keys


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)


def load_settings() -> KennySettings:
    """Load settings from disk, falling back to environment variables for empty keys."""
    ensure_dirs()
    data: dict[str, Any] = {}
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.error("[Config] Failed to read %s: %s", CONFIG_FILE, exc)
            data = {}

    if isinstance(data, dict):
        # Drop legacy bogus 'grok' and retired 'github_models' settings cleanly on load
        data.pop("grok_api_key", None)
        data.pop("github_models_api_key", None)
        if data.get("default_provider") in ("grok", "github_models"):
            data["default_provider"] = "gemini"
        raw_favs = data.get("favorite_models")
        if isinstance(raw_favs, dict):
            cleaned_favs = default_favorite_models()
            for prov in FAVORITE_CAPABLE_PROVIDERS:
                raw_list = raw_favs.get(prov)
                if isinstance(raw_list, list):
                    cleaned_favs[prov] = [
                        str(mid).strip() for mid in raw_list if str(mid).strip()
                    ]
            data["favorite_models"] = cleaned_favs
        if "gemini_api_keys" in data:
            data["gemini_api_keys"] = normalize_gemini_api_keys(data["gemini_api_keys"])
        raw_free_only = data.get("provider_free_only")
        merged_free = default_provider_free_only()
        if isinstance(raw_free_only, dict):
            for prov in CLOUD_PROVIDERS:
                if prov in raw_free_only:
                    merged_free[prov] = bool(raw_free_only[prov])
        data["provider_free_only"] = merged_free
        if "dual_planner" in data:
            data["dual_planner"] = normalize_provider_ref(data["dual_planner"], "gemini", "gemini-3.5-flash-lite")
        if "dual_executor" in data:
            data["dual_executor"] = normalize_provider_ref(data["dual_executor"], "gemini", "gemini-3.5-flash-lite")
        # Migrate legacy Dual Mode single-model refs into ordered Team Work chains when absent
        if "team_planners" in data:
            data["team_planners"] = normalize_role_chain(data["team_planners"], data.get("dual_planner"))
        elif "dual_planner" in data:
            data["team_planners"] = normalize_role_chain(None, data.get("dual_planner"))
        if "team_executors" in data:
            data["team_executors"] = normalize_role_chain(data["team_executors"], data.get("dual_executor"))
        elif "dual_executor" in data:
            data["team_executors"] = normalize_role_chain(None, data.get("dual_executor"))
        if "switch_models_chain" in data:
            data["switch_models_chain"] = normalize_switch_chain(data["switch_models_chain"])
        # Auto-switch / smart fallback is permanently disabled
        data["smart_fallback_enabled"] = False

    settings = KennySettings(**data)
    settings.gemini_api_keys = normalize_gemini_api_keys(settings.gemini_api_keys)
    settings.chat_history_limit = _clamp_history_limit(settings.chat_history_limit, 12)
    settings.cloud_history_limit = _clamp_history_limit(settings.cloud_history_limit, DEFAULT_CLOUD_HISTORY_LIMIT)
    if settings.local_top_p <= 0.04:
        settings.local_top_p = 0.9
    settings.team_planners = normalize_role_chain(settings.team_planners, settings.dual_planner)
    settings.team_executors = normalize_role_chain(settings.team_executors, settings.dual_executor)
    settings.dual_planner = (
        dict(settings.team_planners[0])
        if settings.team_planners
        else normalize_provider_ref(settings.dual_planner, "gemini", "")
    )
    settings.dual_executor = (
        dict(settings.team_executors[0])
        if settings.team_executors
        else normalize_provider_ref(settings.dual_executor, "gemini", "")
    )
    settings.switch_models_chain = normalize_switch_chain(settings.switch_models_chain)
    settings.smart_fallback_enabled = False
    if env_debug_enabled():
        settings.debug_mode = True

    if not settings.gemini_api_key:
        settings.gemini_api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get(
            "GOOGLE_API_KEY", ""
        )
    if not settings.openrouter_api_key:
        settings.openrouter_api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not settings.groq_api_key:
        settings.groq_api_key = os.environ.get("GROQ_API_KEY", "")
    if not settings.mistral_api_key:
        settings.mistral_api_key = os.environ.get("MISTRAL_API_KEY", "")
    if not settings.cerebras_api_key:
        settings.cerebras_api_key = os.environ.get("CEREBRAS_API_KEY", "")
    if not settings.cloudflare_account_id:
        settings.cloudflare_account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "")
    if not settings.cloudflare_api_token:
        settings.cloudflare_api_token = os.environ.get("CLOUDFLARE_API_TOKEN", "")
    if not settings.zai_api_key:
        settings.zai_api_key = os.environ.get("ZAI_API_KEY", "")

    return settings


def save_settings(settings: KennySettings) -> KennySettings:
    """Persist settings to .kenny/config.json."""
    ensure_dirs()
    settings.gemini_api_keys = normalize_gemini_api_keys(settings.gemini_api_keys)
    settings.chat_history_limit = _clamp_history_limit(settings.chat_history_limit, 12)
    settings.cloud_history_limit = _clamp_history_limit(settings.cloud_history_limit, DEFAULT_CLOUD_HISTORY_LIMIT)
    if settings.local_top_p <= 0.04:
        settings.local_top_p = 0.9
    settings.team_planners = normalize_role_chain(settings.team_planners, settings.dual_planner)
    settings.team_executors = normalize_role_chain(settings.team_executors, settings.dual_executor)
    settings.dual_planner = (
        dict(settings.team_planners[0])
        if settings.team_planners
        else normalize_provider_ref(settings.dual_planner, "gemini", "")
    )
    settings.dual_executor = (
        dict(settings.team_executors[0])
        if settings.team_executors
        else normalize_provider_ref(settings.dual_executor, "gemini", "")
    )
    settings.switch_models_chain = normalize_switch_chain(settings.switch_models_chain)
    merged_free = default_provider_free_only()
    for prov in CLOUD_PROVIDERS:
        if prov in settings.provider_free_only:
            merged_free[prov] = bool(settings.provider_free_only[prov])
    settings.provider_free_only = merged_free
    settings.smart_fallback_enabled = False
    CONFIG_FILE.write_text(
        json.dumps(settings.model_dump(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return settings


def mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return "*" * len(key)
    return f"{key[:4]}...{key[-4:]}"
