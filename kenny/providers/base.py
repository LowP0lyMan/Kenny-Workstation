"""Base provider interfaces and shared SSE streaming utilities."""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..debug import is_debug_enabled, record_debug, redact_secret
from ..models import ChatMessage, ModelInfo
from ..rate_limiter import format_quota_exceeded_message

logger = logging.getLogger("kenny.http")


DEFAULT_CLOUD_MAX_TOKENS = 8192
MAX_TOKENS_FALLBACK_CEILINGS: tuple[int, ...] = (4096, 2048, 1024)

_MAX_TOKENS_LIMIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"between\s+\d+\s+and\s+(\d+)", re.IGNORECASE),
    re.compile(r"(?:max(?:imum)?(?:\s+output|\s+completion)?(?:\s+tokens?)?|max_tokens|max_completion_tokens)\D{0,24}(?:<=|<|is|of|at most|exceeds?)\D{0,10}(\d+)", re.IGNORECASE),
    re.compile(r"less\s+than\s+or\s+equal\s+to\s+(\d+)", re.IGNORECASE),
    re.compile(r"must\s+be\s*<=?\s*(\d+)", re.IGNORECASE),
    re.compile(r"maximum\s+value\s+is\s+(\d+)", re.IGNORECASE),
)


class ProviderError(RuntimeError):
    """Base error raised by AI providers."""


class QuotaExceededError(ProviderError):
    """Raised when a model's API quota / rate limit (HTTP 429) is exhausted."""

    is_quota = True

    def __init__(self, model_id: str, detail: str = "") -> None:
        self.model_id = str(model_id or "").strip()
        self.detail = str(detail or "").strip()
        super().__init__(format_quota_exceeded_message(self.model_id))


class UpstreamProviderError(ProviderError):
    """Raised when an upstream provider/model endpoint is unavailable (e.g. OpenRouter HTTP 404)."""

    is_recoverable = True

    def __init__(self, model_id: str, status_code: int, detail: str = "") -> None:
        self.model_id = str(model_id or "").strip()
        self.status_code = int(status_code)
        self.detail = str(detail or "").strip()
        msg = (
            f"Upstream provider unavailable for '{self.model_id}' (HTTP {self.status_code})"
            + (f": {self.detail}" if self.detail else ".")
        )
        super().__init__(msg)


def _extract_error_message(detail: str) -> str:
    """Extract a concise human-readable error message from a JSON or plain-text HTTP error body."""
    raw = str(detail or "").strip()
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            err = obj.get("error")
            if isinstance(err, dict):
                msg = str(err.get("message") or err.get("raw") or "").strip()
                if msg:
                    return msg.splitlines()[0][:240]
            elif isinstance(err, str) and err.strip():
                return err.strip().splitlines()[0][:240]
            if obj.get("message"):
                return str(obj["message"]).strip().splitlines()[0][:240]
            errs = obj.get("errors")
            if isinstance(errs, list) and errs and isinstance(errs[0], dict) and errs[0].get("message"):
                return str(errs[0]["message"]).strip().splitlines()[0][:240]
    return raw.splitlines()[0][:240] if raw else ""


def _is_max_tokens_error(status_code: int, detail: str) -> bool:
    """Return True when an HTTP 400/422 response indicates max_tokens exceeded the model limit."""
    if status_code not in (400, 422):
        return False
    low = (detail or "").lower()
    return any(tok in low for tok in ("max_tokens", "max_completion_tokens", "max_output_tokens", "output token"))


def _parse_allowed_max_tokens(detail: str, current_max: int) -> int | None:
    """Parse an allowed max_tokens ceiling from a provider HTTP 400 message, if present."""
    for pat in _MAX_TOKENS_LIMIT_PATTERNS:
        m = pat.search(detail or "")
        if not m:
            continue
        try:
            val = int(m.group(1))
        except (TypeError, ValueError):
            continue
        if 64 <= val < current_max:
            return val
    return None


class BaseProvider(ABC):
    name: str

    @abstractmethod
    async def list_models(self) -> list[ModelInfo]:
        """Return available models for this provider."""

    @abstractmethod
    async def stream_chat(
        self,
        model: str,
        messages: list[ChatMessage],
        *,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        previous_interaction_id: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Yield normalized event dicts:
        - {"type": "delta", "text": "..."}
        - {"type": "meta", "interaction_id": "...", "usage": {...}}
        - {"type": "done"}
        """
        if False:  # pragma: no cover
            yield {}


async def stream_openai_compatible_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[ChatMessage],
    system_prompt: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    extra_headers: dict[str, str] | None = None,
    images: list[dict[str, Any]] | None = None,
    thinking_enabled: bool | None = None,
    provider_id: str = "",
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """Shared SSE streaming client for OpenAI-compatible chat/completions endpoints."""
    payload_messages: list[dict[str, Any]] = []
    if system_prompt:
        payload_messages.append({"role": "system", "content": system_prompt})
    last_user_idx = -1
    for i, m in enumerate(messages):
        if m.role == "user":
            last_user_idx = i
    for i, m in enumerate(messages):
        if m.role in ("system", "user", "assistant"):
            if images and i == last_user_idx:
                parts: list[dict[str, Any]] = []
                if m.content:
                    parts.append({"type": "text", "text": m.content})
                for img in images:
                    mime = img.get("mime_type") or "image/png"
                    b64 = img.get("data_b64") or ""
                    if b64:
                        parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{b64}"},
                            }
                        )
                payload_messages.append({"role": m.role, "content": parts})
            else:
                payload_messages.append({"role": m.role, "content": m.content})

    if max_tokens is not None and int(max_tokens) > 0:
        effective_max_tokens = int(max_tokens)
    else:
        effective_max_tokens = DEFAULT_CLOUD_MAX_TOKENS
    if thinking_enabled is True and effective_max_tokens < 512:
        effective_max_tokens = 512

    body: dict[str, Any] = {
        "model": model,
        "messages": payload_messages,
        "stream": True,
        "max_tokens": effective_max_tokens,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if top_p is not None:
        body["top_p"] = top_p
    if top_k is not None:
        body["top_k"] = top_k
    if tools:
        body["tools"] = tools
        body["tool_choice"] = tool_choice if tool_choice is not None else "auto"

    # Apply optional reasoning/thinking control parameters when user disables thinking
    optional_reasoning_keys: list[str] = []
    if thinking_enabled is False:
        prov_low = str(provider_id or "").strip().lower()
        mod_low = str(model or "").strip().lower()
        if prov_low == "openrouter" or "openrouter.ai" in base_url:
            body["reasoning"] = {"effort": "none"}
            body["include_reasoning"] = False
            optional_reasoning_keys = ["reasoning", "include_reasoning"]
        elif (prov_low == "groq" or "api.groq.com" in base_url) and any(
            tok in mod_low for tok in ("gpt-oss", "qwen3", "deepseek-r1", "-r1")
        ):
            body["reasoning_effort"] = "low"
            optional_reasoning_keys = ["reasoning_effort"]

    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    url = f"{base_url.rstrip('/')}/chat/completions"
    debug_on = is_debug_enabled()
    emitted_content = False
    emitted_tool_call = False
    thinking_parts: list[str] = []
    accumulated_tool_calls: dict[int, dict[str, str]] = {}
    is_openrouter = str(provider_id or "").strip().lower() == "openrouter" or "openrouter.ai" in base_url
    reasoning_retried = False
    tools_retried = False
    tried_max_tokens: set[int] = {int(body["max_tokens"])}

    for _attempt_idx in range(5):
        payload_bytes = len(json.dumps(body, ensure_ascii=False).encode("utf-8"))
        started_at = time.monotonic()
        tools_count = len(body.get("tools") or [])
        req_tool_choice = body.get("tool_choice")
        req_meta = {
            "stage": "request_start",
            "model": model,
            "endpoint": url,
            "payload_bytes": payload_bytes,
            "message_count": len(payload_messages),
            "max_tokens": int(body["max_tokens"]),
            "tools_count": tools_count,
            "tool_choice": req_tool_choice,
            "api_key_status": redact_secret(api_key),
            "thinking_enabled": thinking_enabled,
        }
        record_debug(
            "llm",
            f"POST {url} model={model} max_tokens={body['max_tokens']} tools={tools_count} tool_choice={req_tool_choice} ({payload_bytes} B)",
            level="INFO",
            details=req_meta,
        )
        if debug_on:
            yield {"type": "debug", **req_meta}

        retrying_request = False
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=180.0)) as client:
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                if resp.status_code >= 400:
                    raw = await resp.aread()
                    detail = raw.decode("utf-8", errors="replace")[:1500]
                    elapsed_ms = int((time.monotonic() - started_at) * 1000)

                    # Treat OpenRouter upstream HTTP 404 (e.g. "Function ... Not found for account") as recoverable
                    if is_openrouter and resp.status_code == 404:
                        clean_detail = _extract_error_message(detail)
                        logger.warning(
                            "[HTTP] %s returned upstream HTTP 404 for %s in %dms: %s",
                            url,
                            model,
                            elapsed_ms,
                            clean_detail,
                        )
                        err_details = {
                            "stage": "upstream_404",
                            "endpoint": url,
                            "model": model,
                            "http_status": 404,
                            "elapsed_ms": elapsed_ms,
                            "response_body": detail,
                        }
                        record_debug(
                            "http",
                            f"OpenRouter upstream HTTP 404 for {model}: {clean_detail}",
                            level="WARNING",
                            details=err_details,
                        )
                        if debug_on:
                            yield {"type": "debug", **err_details}
                        raise UpstreamProviderError(model, status_code=404, detail=clean_detail)

                    # Gracefully retry once without optional reasoning params if rejected by endpoint/model
                    # (including upstream 502/503 on OpenRouter when disabling reasoning triggers a provider error)
                    is_openrouter_reasoning_err = is_openrouter and resp.status_code in (400, 422, 502, 503)
                    current_max = int(body["max_tokens"])
                    if (
                        not reasoning_retried
                        and optional_reasoning_keys
                        and (
                            is_openrouter_reasoning_err
                            or (
                                resp.status_code in (400, 422)
                                and any(k in detail.lower() for k in ("reasoning", "include_reasoning", "thinking", "unsupported", "unknown"))
                            )
                        )
                    ):
                        for rk in optional_reasoning_keys:
                            body.pop(rk, None)
                        optional_reasoning_keys = []
                        reasoning_retried = True
                        retrying_request = True
                        logger.info(
                            "[HTTP] %s returned HTTP %d with reasoning override; retrying without it",
                            url,
                            resp.status_code,
                        )
                    elif (
                        not tools_retried
                        and "tools" in body
                        and resp.status_code in (400, 422)
                        and "tool_use_failed" not in detail.lower()
                        and any(
                            k in detail.lower()
                            for k in (
                                "does not support tools",
                                "tools are not supported",
                                "tool calling is not supported",
                                "function calling is not supported",
                                "unknown field \"tools\"",
                                "extra inputs are not permitted",
                            )
                        )
                    ):
                        body.pop("tools", None)
                        body.pop("tool_choice", None)
                        tools_retried = True
                        retrying_request = True
                        logger.warning(
                            "[HTTP] %s model=%s does not support native tools; retrying without tools",
                            url,
                            model,
                        )
                    elif _is_max_tokens_error(resp.status_code, detail):
                        next_cap = _parse_allowed_max_tokens(detail, current_max)
                        if next_cap is None or next_cap in tried_max_tokens:
                            next_cap = next(
                                (c for c in MAX_TOKENS_FALLBACK_CEILINGS if c < current_max and c not in tried_max_tokens),
                                None,
                            )
                        if next_cap is not None:
                            body["max_tokens"] = next_cap
                            tried_max_tokens.add(next_cap)
                            retrying_request = True
                            logger.info(
                                "[HTTP] %s rejected max_tokens=%d (HTTP %d); retrying with max_tokens=%d",
                                url,
                                current_max,
                                resp.status_code,
                                next_cap,
                            )
                            retry_dbg = {
                                "stage": "max_tokens_retry",
                                "endpoint": url,
                                "model": model,
                                "http_status": resp.status_code,
                                "previous_max_tokens": current_max,
                                "retry_max_tokens": next_cap,
                            }
                            record_debug(
                                "http",
                                f"Retrying {model} with lower max_tokens={next_cap} (was {current_max})",
                                level="WARNING",
                                details=retry_dbg,
                            )
                            if debug_on:
                                yield {"type": "debug", **retry_dbg}

                    if not retrying_request:
                        content_type = resp.headers.get("content-type", "")
                        is_html = "text/html" in content_type.lower() or detail.lstrip().lower().startswith(("<!doctype", "<html"))
                        logger.error(
                            "[HTTP] %s returned HTTP %d in %dms: %s",
                            url,
                            resp.status_code,
                            elapsed_ms,
                            detail[:400],
                        )
                        err_details = {
                            "stage": "http_error",
                            "endpoint": url,
                            "model": model,
                            "http_status": resp.status_code,
                            "elapsed_ms": elapsed_ms,
                            "response_body": detail,
                        }
                        record_debug("http", f"HTTP {resp.status_code} from {url}", level="ERROR", details=err_details)
                        if debug_on:
                            yield {"type": "debug", **err_details}
                        if resp.status_code == 429:
                            raise QuotaExceededError(model, detail=detail[:400])
                        if is_html:
                            raise ProviderError(
                                f"Endpoint {url} returned an HTML error page (HTTP {resp.status_code}) "
                                f"instead of an OpenAI-compatible AI API response. Check that your local AI server is running on the right port."
                            )
                        raise ProviderError(f"HTTP {resp.status_code} from {url}: {detail[:400]}")

                if not retrying_request:
                    ct_ok = str(resp.headers.get("content-type") or "").lower()
                    if "text/plain" in ct_ok and "event-stream" not in ct_ok:
                        raw_txt = (await resp.aread()).decode("utf-8", errors="replace").strip()[:300]
                        raise ProviderError(
                            f"Endpoint {url} returned non-streaming text/plain response (HTTP {resp.status_code}): {raw_txt!r}"
                        )
                    async for line in resp.aiter_lines():
                        if not line:
                            continue
                        if line.startswith(":"):
                            if debug_on:
                                yield {
                                    "type": "debug",
                                    "stage": "sse_comment",
                                    "elapsed_ms": int((time.monotonic() - started_at) * 1000),
                                    "raw": line[:200],
                                }
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError as exc:
                            logger.warning("[SSE] Malformed JSON chunk from %s: %s | raw=%r", url, exc, data_str[:300])
                            parse_err = {
                                "stage": "sse_parse_error",
                                "endpoint": url,
                                "error": str(exc),
                                "raw": data_str[:300],
                            }
                            record_debug("sse", f"JSON parse error: {exc}", level="WARNING", details=parse_err)
                            if debug_on:
                                yield {"type": "debug", **parse_err}
                            continue
                        if debug_on:
                            yield {
                                "type": "debug",
                                "stage": "raw_chunk",
                                "elapsed_ms": int((time.monotonic() - started_at) * 1000),
                                "raw": data_str[:400],
                            }
                        if "error" in event:
                            err_obj = event["error"]
                            msg = err_obj.get("message", str(err_obj)) if isinstance(err_obj, dict) else str(err_obj)
                            logger.error("[SSE] Error payload from %s: %s", url, err_obj)
                            raise ProviderError(msg)
                        choices = event.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                            if reasoning and thinking_enabled is not False:
                                r_text = str(reasoning)
                                thinking_parts.append(r_text)
                                yield {"type": "thinking", "text": r_text}
                            tc_deltas = delta.get("tool_calls")
                            if isinstance(tc_deltas, list):
                                for tc in tc_deltas:
                                    if not isinstance(tc, dict):
                                        continue
                                    tc_idx = int(tc.get("index", 0))
                                    entry = accumulated_tool_calls.setdefault(
                                        tc_idx, {"id": "", "name": "", "arguments": ""}
                                    )
                                    if tc.get("id"):
                                        entry["id"] = str(tc["id"])
                                    fn = tc.get("function")
                                    if isinstance(fn, dict):
                                        if fn.get("name"):
                                            entry["name"] += str(fn["name"])
                                        if fn.get("arguments"):
                                            entry["arguments"] += str(fn["arguments"])
                            text = delta.get("content")
                            if text:
                                emitted_content = True
                                yield {"type": "delta", "text": text}
                        if event.get("usage"):
                            yield {"type": "meta", "usage": event["usage"]}
                    break

    for tc_idx in sorted(accumulated_tool_calls):
        tc = accumulated_tool_calls[tc_idx]
        t_name = tc["name"].strip()
        if not t_name:
            continue
        raw_args = tc["arguments"].strip()
        try:
            parsed_args = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError:
            parsed_args = {"_parse_error": raw_args[:300]}
        if not isinstance(parsed_args, dict):
            parsed_args = {"value": parsed_args}
        emitted_tool_call = True
        yield {
            "type": "tool_call",
            "id": tc["id"] or "",
            "tool": t_name,
            "args": parsed_args,
        }

    if not emitted_content and not emitted_tool_call and thinking_parts and thinking_enabled is not False:
        # Surface reasoning gracefully when a reasoning model returned no separate final content
        combined_reasoning = "".join(thinking_parts).strip()
        if combined_reasoning:
            yield {
                "type": "delta",
                "text": f"_(Model returned reasoning only — final answer was empty or truncated; increase max_tokens for full output.)_\n\n{combined_reasoning}",
            }

    yield {"type": "done"}
