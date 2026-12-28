"""OpenAI-compatible cloud providers for Kenny Workstation.

Supported providers:
  - Groq (`groq`) — https://api.groq.com/openai/v1
  - Mistral (`mistral`) — https://api.mistral.ai/v1
  - Cerebras (`cerebras`) — https://api.cerebras.ai/v1
  - Cloudflare Workers AI (`cloudflare`) — https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/v1
  - Z.ai / Zhipu (`zai`) — https://api.z.ai/api/paas/v4
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..models import ChatMessage, ModelInfo, ProviderName
from .base import BaseProvider, ProviderError, stream_openai_compatible_chat

logger = logging.getLogger("kenny.openai_compat")

_MODELS_CACHE: dict[str, tuple[float, list[ModelInfo]]] = {}
_CACHE_TTL_SECONDS = 300.0


class OpenAICompatibleProvider(BaseProvider):
    """Reusable OpenAI-compatible provider supporting dynamic /models with static fallback."""

    supports_native_tools = True

    def __init__(
        self,
        *,
        provider_id: ProviderName,
        display_name: str,
        base_url: str,
        api_key: str,
        default_models: list[ModelInfo],
        env_var_hint: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.name = provider_id
        self.display_name = display_name
        self.base_url = base_url.rstrip("/")
        self.api_key = (api_key or "").strip()
        self.default_models = list(default_models)
        self.env_var_hint = env_var_hint
        self.extra_headers = dict(extra_headers or {})

    async def list_models(self) -> list[ModelInfo]:
        models: dict[str, ModelInfo] = {m.id: m for m in self.default_models}
        if not self.api_key or not self.base_url:
            return list(models.values())

        cache_key = f"{self.name}:{self.base_url}"
        now = time.monotonic()
        cached = _MODELS_CACHE.get(cache_key)
        if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
            return list(cached[1])

        headers: dict[str, str] = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            **self.extra_headers,
        }
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.get(f"{self.base_url}/models", headers=headers)
                if resp.status_code == 200:
                    payload = resp.json()
                    raw_items: list[Any] = []
                    if isinstance(payload, dict):
                        if isinstance(payload.get("data"), list):
                            raw_items = payload["data"]
                        elif isinstance(payload.get("result"), list):
                            raw_items = payload["result"]
                    elif isinstance(payload, list):
                        raw_items = payload

                    fetched_any = False
                    for item in raw_items:
                        if not isinstance(item, dict):
                            continue
                        mid = str(item.get("id") or item.get("name") or "").strip()
                        if not mid:
                            continue
                        fetched_any = True
                        if mid in models:
                            continue
                        ctx = item.get("context_window") or item.get("context_length")
                        models[mid] = ModelInfo(
                            id=mid,
                            name=str(item.get("name") or mid),
                            provider=self.name,
                            description=str(
                                item.get("description")
                                or f"Owned by {item.get('owned_by', self.display_name)}"
                            )[:180],
                            context_length=int(ctx) if isinstance(ctx, int) else None,
                            supports_vision=bool(
                                any(tok in mid.lower() for tok in ("vision", "vl", "pixtral", "gpt-4o"))
                            ),
                        )
                    result = list(models.values())
                    if fetched_any:
                        _MODELS_CACHE[cache_key] = (now, result)
                    return result
                if resp.status_code >= 400:
                    logger.warning(
                        "[%s] GET /models returned HTTP %d: %s",
                        self.display_name,
                        resp.status_code,
                        resp.text[:300],
                    )
        except Exception as exc:
            logger.warning(
                "[%s] Failed to fetch remote models: %s",
                self.display_name,
                exc,
            )

        return list(models.values())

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
                f"{self.display_name} API key is not configured. "
                f"Add it in Settings or set {self.env_var_hint}."
            )
        async for ev in stream_openai_compatible_chat(
            base_url=self.base_url,
            api_key=self.api_key,
            model=model,
            messages=messages,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            images=images,
            extra_headers=self.extra_headers or None,
            thinking_enabled=thinking_enabled,
            provider_id=self.name,
            tools=tools,
            tool_choice=tool_choice,
        ):
            yield ev


GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="llama-3.3-70b-versatile",
        name="Llama 3.3 70B Versatile",
        provider="groq",
        description="High-speed Llama 3.3 70B on Groq LPU",
        context_length=128_000,
    ),
    ModelInfo(
        id="llama-3.1-8b-instant",
        name="Llama 3.1 8B Instant",
        provider="groq",
        description="Ultra-fast Llama 3.1 8B model on Groq",
        context_length=128_000,
    ),
    ModelInfo(
        id="meta-llama/llama-4-scout-17b-16e-instruct",
        name="Llama 4 Scout 17B",
        provider="groq",
        description="Multimodal Meta Llama 4 Scout via Groq",
        context_length=128_000,
        supports_vision=True,
    ),
    ModelInfo(
        id="qwen/qwen3-32b",
        name="Qwen3 32B",
        provider="groq",
        description="Qwen3 32B coding and reasoning model on Groq",
        context_length=131_072,
    ),
    ModelInfo(
        id="openai/gpt-oss-120b",
        name="GPT-OSS 120B",
        provider="groq",
        description="Open-weight 120B model hosted on Groq",
        context_length=128_000,
    ),
]


class GroqProvider(OpenAICompatibleProvider):
    def __init__(self, api_key: str) -> None:
        super().__init__(
            provider_id="groq",
            display_name="Groq",
            base_url=GROQ_BASE_URL,
            api_key=api_key,
            default_models=DEFAULT_GROQ_MODELS,
            env_var_hint="GROQ_API_KEY",
        )


MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
DEFAULT_MISTRAL_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="codestral-latest",
        name="Codestral Latest",
        provider="mistral",
        description="Mistral specialized coding model",
        context_length=256_000,
    ),
    ModelInfo(
        id="mistral-small-latest",
        name="Mistral Small Latest",
        provider="mistral",
        description="Fast, efficient general & coding model from Mistral",
        context_length=128_000,
        supports_vision=True,
    ),
    ModelInfo(
        id="devstral-small-latest",
        name="Devstral Small Latest",
        provider="mistral",
        description="Agentic software engineering model from Mistral",
        context_length=128_000,
    ),
    ModelInfo(
        id="mistral-large-latest",
        name="Mistral Large Latest",
        provider="mistral",
        description="Flagship Mistral reasoning and coding model",
        context_length=128_000,
    ),
    ModelInfo(
        id="pixtral-12b-2409",
        name="Pixtral 12B",
        provider="mistral",
        description="Multimodal vision model from Mistral",
        context_length=128_000,
        supports_vision=True,
    ),
]


class MistralProvider(OpenAICompatibleProvider):
    def __init__(self, api_key: str) -> None:
        super().__init__(
            provider_id="mistral",
            display_name="Mistral",
            base_url=MISTRAL_BASE_URL,
            api_key=api_key,
            default_models=DEFAULT_MISTRAL_MODELS,
            env_var_hint="MISTRAL_API_KEY",
        )


CEREBRAS_BASE_URL = "https://api.cerebras.ai/v1"
DEFAULT_CEREBRAS_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="llama-3.3-70b",
        name="Llama 3.3 70B",
        provider="cerebras",
        description="High-speed Llama 3.3 70B on Cerebras Wafer-Scale",
        context_length=128_000,
    ),
    ModelInfo(
        id="llama3.1-8b",
        name="Llama 3.1 8B",
        provider="cerebras",
        description="Ultra-low-latency Llama 3.1 8B on Cerebras",
        context_length=128_000,
    ),
    ModelInfo(
        id="qwen-3-32b",
        name="Qwen3 32B",
        provider="cerebras",
        description="Fast Qwen3 32B model on Cerebras",
        context_length=128_000,
    ),
    ModelInfo(
        id="qwen-3-235b-a22b-instruct-2507",
        name="Qwen3 235B A22B Instruct",
        provider="cerebras",
        description="Large MoE Qwen3 235B model on Cerebras",
        context_length=128_000,
    ),
]


class CerebrasProvider(OpenAICompatibleProvider):
    def __init__(self, api_key: str) -> None:
        super().__init__(
            provider_id="cerebras",
            display_name="Cerebras",
            base_url=CEREBRAS_BASE_URL,
            api_key=api_key,
            default_models=DEFAULT_CEREBRAS_MODELS,
            env_var_hint="CEREBRAS_API_KEY",
        )


DEFAULT_CLOUDFLARE_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        name="Llama 3.3 70B Instruct (FP8 Fast)",
        provider="cloudflare",
        description="Meta Llama 3.3 70B hosted on Cloudflare Workers AI",
        context_length=128_000,
    ),
    ModelInfo(
        id="@cf/meta/llama-3.1-8b-instruct",
        name="Llama 3.1 8B Instruct",
        provider="cloudflare",
        description="Fast Llama 3.1 8B on Cloudflare Workers AI",
        context_length=128_000,
    ),
    ModelInfo(
        id="@cf/qwen/qwen2.5-coder-32b-instruct",
        name="Qwen2.5 Coder 32B",
        provider="cloudflare",
        description="Coding-focused Qwen2.5 model on Cloudflare Workers AI",
        context_length=32_768,
    ),
    ModelInfo(
        id="@cf/deepseek-ai/deepseek-r1-distill-qwen-32b",
        name="DeepSeek R1 Distill Qwen 32B",
        provider="cloudflare",
        description="Reasoning model on Cloudflare Workers AI",
        context_length=80_000,
    ),
    ModelInfo(
        id="@cf/mistral/mistral-7b-instruct-v0.2-lora",
        name="Mistral 7B Instruct",
        provider="cloudflare",
        description="Mistral 7B on Cloudflare Workers AI",
        context_length=32_768,
    ),
]


class CloudflareWorkersAIProvider(OpenAICompatibleProvider):
    def __init__(self, account_id: str, api_token: str) -> None:
        self.account_id = (account_id or "").strip()
        base_url = (
            f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/ai/v1"
            if self.account_id
            else ""
        )
        super().__init__(
            provider_id="cloudflare",
            display_name="Cloudflare Workers AI",
            base_url=base_url,
            api_key=api_token,
            default_models=DEFAULT_CLOUDFLARE_MODELS,
            env_var_hint="CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN",
        )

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
        if not self.account_id:
            raise ProviderError(
                "Cloudflare Workers AI Account ID is not configured. "
                "Add it in Settings or set CLOUDFLARE_ACCOUNT_ID."
            )
        if not self.api_key:
            raise ProviderError(
                "Cloudflare Workers AI API Token is not configured. "
                "Add it in Settings or set CLOUDFLARE_API_TOKEN."
            )
        async for ev in super().stream_chat(
            model=model,
            messages=messages,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            previous_interaction_id=previous_interaction_id,
            images=images,
            thinking_enabled=thinking_enabled,
            tools=tools,
            tool_choice=tool_choice,
        ):
            yield ev


ZAI_BASE_URL = "https://api.z.ai/api/paas/v4"
DEFAULT_ZAI_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="glm-4.7-flash",
        name="GLM-4.7 Flash",
        provider="zai",
        description="Fast free-tier Z.ai GLM-4.7 Flash model",
        context_length=200_000,
    ),
    ModelInfo(
        id="glm-4.5-flash",
        name="GLM-4.5 Flash",
        provider="zai",
        description="Fast free-tier Z.ai GLM-4.5 Flash model",
        context_length=128_000,
    ),
    ModelInfo(
        id="glm-4.5-air",
        name="GLM-4.5 Air",
        provider="zai",
        description="Lightweight high-speed GLM-4.5 Air model",
        context_length=128_000,
    ),
    ModelInfo(
        id="glm-4.5",
        name="GLM-4.5",
        provider="zai",
        description="Capable Z.ai GLM-4.5 general & coding model",
        context_length=128_000,
    ),
    ModelInfo(
        id="glm-4-plus",
        name="GLM-4 Plus",
        provider="zai",
        description="High-capability GLM-4 Plus model",
        context_length=128_000,
    ),
]


class ZaiProvider(OpenAICompatibleProvider):
    def __init__(self, api_key: str) -> None:
        super().__init__(
            provider_id="zai",
            display_name="Z.ai (Zhipu)",
            base_url=ZAI_BASE_URL,
            api_key=api_key,
            default_models=DEFAULT_ZAI_MODELS,
            env_var_hint="ZAI_API_KEY",
        )
