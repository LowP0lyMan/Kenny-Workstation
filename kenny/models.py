"""Pydantic models for Kenny API requests and responses."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


ProviderName = Literal[
    "gemini",
    "openrouter",
    "groq",
    "mistral",
    "cerebras",
    "cloudflare",
    "zai",
    "local",
    "dual",
    "switch_models",
]

BaseProviderName = Literal[
    "gemini",
    "openrouter",
    "groq",
    "mistral",
    "cerebras",
    "cloudflare",
    "zai",
    "local",
]

FavoriteProviderName = Literal[
    "openrouter",
    "groq",
    "mistral",
    "cerebras",
    "cloudflare",
    "zai",
]


class ProviderModelRef(BaseModel):
    provider: BaseProviderName
    model: str


class GeminiKeyEntry(BaseModel):
    id: str = ""
    key: str = ""
    label: str = ""


class AttachmentRef(BaseModel):
    id: str
    session_id: str
    filename: str
    kind: Literal["text", "image", "archive"]
    mime_type: str = "application/octet-stream"
    size_bytes: int = 0
    url: str = ""
    stored_path: str | None = None
    extracted_dir: str | None = None
    archive_tree: str | None = None
    archive_file_count: int | None = None
    ocr_status: Literal["vision", "ocr_ok", "skipped"] | None = None
    ocr_text: str | None = None
    notice: str | None = None


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool", "error"]
    content: str
    timestamp: str | None = None
    thinking: str | None = None
    tool_events: list[dict[str, Any]] = Field(default_factory=list)
    blocks: list[dict[str, Any]] = Field(default_factory=list)
    attachments: list[AttachmentRef] = Field(default_factory=list)
    apply_target_path: str | None = None
    run_summary: dict[str, Any] | None = None


class LocalSamplingParams(BaseModel):
    quantization: str | None = None
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    top_k: int | None = Field(default=None, ge=1, le=500)
    disable_thinking: bool | None = None
    auto_continue: bool | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=8192)


class ChatRequest(BaseModel):
    provider: ProviderName
    model: str
    messages: list[ChatMessage]
    session_id: str | None = None
    project_id: str | None = None
    system_prompt: str | None = None
    max_tokens: int | None = None
    history_limit: int | None = Field(default=None, ge=2, le=200)
    agent_mode: bool = False
    thinking_enabled: bool | None = None
    previous_interaction_id: str | None = None
    local_params: LocalSamplingParams | None = None
    attachments: list[AttachmentRef] = Field(default_factory=list)
    debug: bool = False
    continue_tail: str | None = None


class ModelInfo(BaseModel):
    id: str
    name: str
    provider: ProviderName
    description: str = ""
    context_length: int | None = None
    available: bool = True
    supports_vision: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class SettingsUpdate(BaseModel):
    gemini_api_key: str | None = None
    gemini_key_rotation_enabled: bool | None = None
    gemini_api_keys: list[GeminiKeyEntry] | None = None
    openrouter_api_key: str | None = None
    groq_api_key: str | None = None
    mistral_api_key: str | None = None
    cerebras_api_key: str | None = None
    cloudflare_account_id: str | None = None
    cloudflare_api_token: str | None = None
    zai_api_key: str | None = None
    default_provider: ProviderName | None = None
    default_model: str | None = None
    system_prompt: str | None = None
    agent_mode: bool | None = None
    language: Literal["uk", "en"] | None = None
    debug_mode: bool | None = None
    local_quantization: str | None = None
    local_temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    local_top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    local_min_p: float | None = Field(default=None, ge=0.0, le=1.0)
    local_top_k: int | None = Field(default=None, ge=1, le=500)
    local_disable_thinking: bool | None = None
    thinking_enabled: bool | None = None
    local_auto_continue: bool | None = None
    local_max_tokens: int | None = Field(default=None, ge=128, le=8192)
    chat_history_limit: int | None = Field(default=None, ge=2, le=100)
    cloud_history_limit: int | None = Field(default=None, ge=2, le=200)
    favorite_models: dict[str, list[str]] | None = None
    provider_free_only: dict[str, bool] | None = None
    team_planners: list[ProviderModelRef] | None = None
    team_executors: list[ProviderModelRef] | None = None
    dual_planner: ProviderModelRef | None = None
    dual_executor: ProviderModelRef | None = None
    switch_models_chain: list[ProviderModelRef] | None = None
    terminal_turbo_mode: bool | None = None
    terminal_blacklist: list[str] | None = None
    terminal_whitelist_enabled: bool | None = None
    terminal_whitelist: list[str] | None = None
    browser_tool_enabled: bool | None = None
    browser_headless: bool | None = None
    smart_fallback_enabled: bool | None = None
    desktop_notifications_enabled: bool | None = None
    ui_theme: Literal["light", "dark", "amoled"] | None = None


class FavoriteToggleRequest(BaseModel):
    provider: FavoriteProviderName
    model_id: str


class SessionData(BaseModel):
    id: str
    title: str
    provider: str
    model: str
    project_id: str | None = None
    created_at: str
    updated_at: str
    previous_interaction_id: str | None = None
    messages: list[ChatMessage] = Field(default_factory=list)


class ProjectInfo(BaseModel):
    id: str
    name: str
    path: str
    created_at: str
    last_opened_at: str
