"""OpenRouter provider supporting all models via https://openrouter.ai/api/v1."""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..models import ChatMessage, ModelInfo
from .base import BaseProvider, ProviderError, stream_openai_compatible_chat

logger = logging.getLogger("kenny.openrouter")

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

DEFAULT_OPENROUTER_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="openai/gpt-4o-mini",
        name="OpenAI: GPT-4o Mini",
        provider="openrouter",
        description="Fast OpenAI model routed via OpenRouter",
        context_length=128_000,
        supports_vision=True,
    ),
    ModelInfo(
        id="anthropic/claude-sonnet-4",
        name="Anthropic: Claude Sonnet 4",
        provider="openrouter",
        description="Anthropic Claude routed via OpenRouter",
        context_length=200_000,
        supports_vision=True,
    ),
    ModelInfo(
        id="google/gemini-3-flash",
        name="Google: Gemini (OpenRouter)",
        provider="openrouter",
        description="Google Gemini routed via OpenRouter",
        supports_vision=True,
    ),
    ModelInfo(
        id="deepseek/deepseek-r1",
        name="DeepSeek: R1",
        provider="openrouter",
        description="DeepSeek reasoning model routed via OpenRouter",
        supports_vision=False,
    ),
    ModelInfo(
        id="meta-llama/llama-3.3-70b-instruct",
        name="Meta: Llama 3.3 70B Instruct",
        provider="openrouter",
        description="Open-weight Llama 3.3 70B via OpenRouter",
        supports_vision=False,
    ),
]

# Simple in-memory cache so we don't hammer OpenRouter's /models catalog
_CATALOG_CACHE: tuple[float, list[ModelInfo]] | None = None
_CACHE_TTL_SECONDS = 300.0


class OpenRouterProvider(BaseProvider):
    name = "openrouter"
    supports_native_tools = True

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key.strip()

    async def list_models(self) -> list[ModelInfo]:
        global _CATALOG_CACHE
        now = time.monotonic()
        if _CATALOG_CACHE and (now - _CATALOG_CACHE[0]) < _CACHE_TTL_SECONDS:
            return _CATALOG_CACHE[1]

        headers: dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.get(f"{OPENROUTER_BASE_URL}/models", headers=headers)
                if resp.status_code == 200:
                    payload = resp.json()
                    items: list[ModelInfo] = []
                    for entry in payload.get("data", []):
                        mid = entry.get("id")
                        if not mid:
                            continue
                        arch = entry.get("architecture") or {}
                        in_mods = arch.get("input_modalities") or []
                        modality = str(arch.get("modality") or "").lower()
                        has_vision = ("image" in in_mods) or ("image" in modality)
                        items.append(
                            ModelInfo(
                                id=mid,
                                name=entry.get("name") or mid,
                                provider="openrouter",
                                description=(entry.get("description") or "")[:180],
                                context_length=entry.get("context_length"),
                                supports_vision=has_vision,
                                metadata={
                                    "pricing": entry.get("pricing") or {},
                                },
                            )
                        )
                    if items:
                        _CATALOG_CACHE = (now, items)
                        return items
                elif resp.status_code >= 400:
                    logger.warning(
                        "[OpenRouter] GET /models returned HTTP %d: %s",
                        resp.status_code,
                        resp.text[:300],
                    )
        except Exception as exc:
            logger.warning("[OpenRouter] Failed to list remote models: %s", exc, exc_info=True)

        return list(DEFAULT_OPENROUTER_MODELS)

    async def stream_chat(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        previous_interaction_id: str | None = None,
        images: list[dict[str, Any]] | None = None,
        thinking_enabled: bool | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        if not self.api_key:
            raise ProviderError(
                "OpenRouter API key is not configured. Add it in Settings or set OPENROUTER_API_KEY."
            )
        async for ev in stream_openai_compatible_chat(
            base_url=OPENROUTER_BASE_URL,
            api_key=self.api_key,
            model=model,
            messages=messages,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            images=images,
            thinking_enabled=thinking_enabled,
            provider_id="openrouter",
            tools=tools,
            tool_choice=tool_choice,
            extra_headers={
                "HTTP-Referer": "http://localhost:8765",
                "X-Title": "Kenny AI Agent Environment",
            },
        ):
            yield ev
