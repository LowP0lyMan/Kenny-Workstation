"""Provider registry for Kenny."""

from .base import BaseProvider, ProviderError, QuotaExceededError, UpstreamProviderError
from .gemini import GeminiProvider
from .local import LocalProvider
from .openai_compat import (
    CerebrasProvider,
    CloudflareWorkersAIProvider,
    GroqProvider,
    MistralProvider,
    OpenAICompatibleProvider,
    ZaiProvider,
)
from .openrouter import OpenRouterProvider

__all__ = [
    "BaseProvider",
    "ProviderError",
    "QuotaExceededError",
    "UpstreamProviderError",
    "GeminiProvider",
    "OpenRouterProvider",
    "OpenAICompatibleProvider",
    "GroqProvider",
    "MistralProvider",
    "CerebrasProvider",
    "CloudflareWorkersAIProvider",
    "ZaiProvider",
    "LocalProvider",
]
