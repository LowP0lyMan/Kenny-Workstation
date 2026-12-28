"""Google Gemini provider using the official google-genai Async Interactions API.

FREE-TIER MODELS ONLY:
Only verified Google Gemini API Free Tier models are exposed in the Google
model list. Paid-only models (such as gemini-4-carbon, gemini-4-neon,
gemini-4-argon, gemini-nano-banana-3, lyria-4, models/genie-4) are excluded.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
import traceback
from collections.abc import AsyncIterator
from typing import Any

import httpx
from google import genai
from google.genai import types

from ..debug import is_debug_enabled, record_debug, redact_secret
from ..models import ChatMessage, ModelInfo
from ..rate_limiter import (
    MAX_RATE_LIMIT_RETRIES,
    RATE_LIMIT_BACKOFF_FACTOR,
    RATE_LIMIT_INITIAL_DELAY_S,
    RATE_LIMIT_MAX_DELAY_S,
    SLIDING_WINDOW_SECONDS,
    api_key_fingerprint,
    get_rate_limiter,
    is_rate_limit_error,
    normalize_model_id,
)
from .base import BaseProvider, ProviderError, QuotaExceededError

logger = logging.getLogger("kenny.gemini")

# Round-robin rotation index per normalized model ID so concurrent/sequential requests spread across keys.
_ROUND_ROBIN_INDEX: dict[str, int] = {}

# Verified Free Tier Google Gemini / Gemma models (per official Gemini Developer API pricing)
FREE_GEMINI_MODELS: list[ModelInfo] = [
    ModelInfo(
        id="gemini-3.5-flash-lite",
        name="Gemini 3.5 Flash-Lite",
        provider="gemini",
        description="Fastest, high-throughput Flash-Lite model (1M context)",
        context_length=1_048_576,
        supports_vision=True,
        metadata={"free_tier": True},
    ),
    ModelInfo(
        id="gemini-4-hydrogen",
        name="Gemini 4 Hydrogen",
        provider="gemini",
        description="Balanced Gemini 4 thinking model for coding & agentic tasks (1M context)",
        context_length=1_048_576,
        supports_vision=True,
        metadata={"free_tier": True},
    ),
    ModelInfo(
        id="gemini-3.8-flash",
        name="Gemini 3.8 Flash",
        provider="gemini",
        description="Flash model for long-horizon software engineering & agents (1M context)",
        context_length=1_048_576,
        supports_vision=True,
        metadata={"free_tier": True},
    ),
    ModelInfo(
        id="gemini-3.6-flash",
        name="Gemini 3.6 Flash",
        provider="gemini",
        description="Balanced Flash model for general multimodal & agentic tasks",
        context_length=1_048_576,
        supports_vision=True,
        metadata={"free_tier": True},
    ),
    ModelInfo(
        id="gemini-3.1-flash-lite",
        name="Gemini 3.1 Flash-Lite",
        provider="gemini",
        description="Lightweight high-frequency Flash-Lite model",
        context_length=1_048_576,
        supports_vision=True,
        metadata={"free_tier": True},
    ),
    ModelInfo(
        id="gemma-4-31b-it",
        name="Gemma 4 31B Instruct",
        provider="gemini",
        description="Hosted Google Gemma 4 31B dense open model",
        supports_vision=True,
        metadata={"free_tier": True},
    ),
    ModelInfo(
        id="gemma-4-26b-a4b-it",
        name="Gemma 4 26B A4B MoE",
        provider="gemini",
        description="Hosted Google Gemma 4 MoE model (26B total / 4B active)",
        supports_vision=True,
        metadata={"free_tier": True},
    ),
]

FREE_GEMINI_MODEL_IDS: frozenset[str] = frozenset(m.id for m in FREE_GEMINI_MODELS)

# Split HTTP timeouts for Google Gemini API:
# - connect=10s / pool=10s: fail fast and trigger fallback if API is unreachable
# - read=180s: allow thinking models and long responses to complete without 45s cutoffs
# - write=30s: reasonable upload deadline for multimodal/large prompts
GEMINI_CONNECT_TIMEOUT_S = 10.0
GEMINI_READ_TIMEOUT_S = 180.0
GEMINI_WRITE_TIMEOUT_S = 30.0
GEMINI_POOL_TIMEOUT_S = 10.0
GEMINI_HTTP_TIMEOUT = httpx.Timeout(
    connect=GEMINI_CONNECT_TIMEOUT_S,
    read=GEMINI_READ_TIMEOUT_S,
    write=GEMINI_WRITE_TIMEOUT_S,
    pool=GEMINI_POOL_TIMEOUT_S,
)

# Granular deadlines distinguishing silent connections vs. active thinking/streaming.
# Outer wait for initial response headers uses GEMINI_READ_TIMEOUT_S (180s) because
# thinking models may hold headers while thinking server-side; TCP/TLS connect errors
# still fail fast at 10s via GEMINI_HTTP_TIMEOUT.
CONNECT_DEADLINE_S = GEMINI_READ_TIMEOUT_S
SILENT_BEFORE_FIRST_EVENT_S = GEMINI_READ_TIMEOUT_S
IDLE_BETWEEN_EVENTS_S = 60.0        # Max silence once SSE events are actively flowing
THINKING_IDLE_DEADLINE_S = GEMINI_READ_TIMEOUT_S
TOTAL_STREAM_DEADLINE_S = 600.0     # Overall stream ceiling
HEARTBEAT_INTERVAL_S = 2.0


def _build_interactions_input(
    messages: list[ChatMessage],
    images: list[dict[str, Any]] | None = None,
) -> Any:
    """Convert Kenny ChatMessage list (and optional multimodal images) into Interactions API input."""
    convo = [m for m in messages if m.role in ("user", "assistant") and (m.content.strip() or images)]
    if not convo:
        if images:
            return [
                {
                    "type": "image",
                    "data": img["data_b64"],
                    "mime_type": img.get("mime_type") or "image/png",
                }
                for img in images
                if img.get("data_b64")
            ]
        return ""

    if len(convo) == 1 and convo[0].role == "user" and not images:
        return convo[0].content

    last_user_idx = -1
    for i, m in enumerate(convo):
        if m.role == "user":
            last_user_idx = i

    steps: list[dict[str, Any]] = []
    for i, msg in enumerate(convo):
        if msg.role == "user":
            content_parts: list[dict[str, Any]] = []
            if msg.content.strip():
                content_parts.append({"type": "text", "text": msg.content})
            if images and i == last_user_idx:
                for img in images:
                    if img.get("data_b64"):
                        content_parts.append(
                            {
                                "type": "image",
                                "data": img["data_b64"],
                                "mime_type": img.get("mime_type") or "image/png",
                            }
                        )
            steps.append({"type": "user_input", "content": content_parts})
        elif msg.role == "assistant":
            steps.append(
                {
                    "type": "model_output",
                    "content": [{"type": "text", "text": msg.content}],
                }
            )
    return steps


def _extract_thought_text(delta: Any) -> str:
    """Extract human-readable thought text from thought / thought_summary deltas."""
    content = getattr(delta, "content", None)
    if content is not None:
        txt = getattr(content, "text", None)
        if isinstance(txt, str) and txt:
            return txt
    for attr in ("text", "thought", "summary"):
        val = getattr(delta, attr, None)
        if isinstance(val, str) and val:
            return val
    return ""


def _extract_function_call_payload(obj: Any) -> tuple[str, dict[str, Any]] | None:
    """Extract (tool_name, args_dict) from a native Gemini Interactions function_call step/delta/item."""
    if obj is None:
        return None
    obj_type = str(getattr(obj, "type", "") or "").lower()
    fn_obj = getattr(obj, "function_call", None)
    if fn_obj is None and obj_type not in ("function_call", "tool_call"):
        return None
    target = fn_obj if fn_obj is not None else obj
    name = str(getattr(target, "name", "") or "").strip()
    if not name:
        return None
    raw_args = getattr(target, "arguments", None)
    if raw_args is None:
        raw_args = getattr(target, "args", None)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            args = parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            args = {}
    elif isinstance(raw_args, dict):
        args = dict(raw_args)
    else:
        args = {}
    return name, args


def _extract_completed_function_calls(inter: Any) -> list[tuple[str, dict[str, Any]]]:
    """Extract any native function_call items from a completed Interaction object."""
    calls: list[tuple[str, dict[str, Any]]] = []
    for step in getattr(inter, "steps", None) or []:
        direct = _extract_function_call_payload(step)
        if direct is not None:
            calls.append(direct)
        for item in getattr(step, "content", None) or []:
            nested = _extract_function_call_payload(item)
            if nested is not None:
                calls.append(nested)
    for out_item in getattr(inter, "outputs", None) or []:
        nested = _extract_function_call_payload(out_item)
        if nested is not None:
            calls.append(nested)
    return calls


def _extract_completed_output_text(inter: Any) -> str:
    """Extract final model output text from a completed Interaction object if no deltas arrived."""
    direct = getattr(inter, "output_text", None)
    if isinstance(direct, str) and direct:
        return direct

    parts: list[str] = []
    for step in getattr(inter, "steps", None) or []:
        if getattr(step, "type", None) != "model_output":
            continue
        for item in getattr(step, "content", None) or []:
            if getattr(item, "type", None) == "text":
                txt = getattr(item, "text", None)
                if isinstance(txt, str) and txt:
                    parts.append(txt)
    return "".join(parts)


def _extract_error_details(exc: Exception) -> dict[str, Any]:
    """Extract raw HTTP status, headers, and response body from Gemini SDK / HTTP errors."""
    resp = getattr(exc, "response", None)
    status_code = (
        getattr(exc, "status_code", None)
        or getattr(exc, "code", None)
        or (getattr(resp, "status_code", None) if resp is not None else None)
    )
    headers: dict[str, str] = {}
    raw_body: Any = getattr(exc, "body", None) or getattr(exc, "response_json", None)
    if resp is not None:
        try:
            headers = dict(getattr(resp, "headers", {}) or {})
        except Exception as hdr_exc:
            logger.debug("[Gemini] Could not read error response headers: %s", hdr_exc)
        if raw_body is None:
            try:
                raw_body = resp.text
            except Exception as body_exc:
                logger.debug("[Gemini] Could not read error response body text: %s", body_exc)
    if isinstance(raw_body, (bytes, bytearray)):
        raw_body = raw_body.decode("utf-8", errors="replace")
    return {
        "exception_type": type(exc).__name__,
        "http_status": status_code,
        "headers": headers,
        "raw_body": raw_body if isinstance(raw_body, (str, dict, list)) else (str(raw_body) if raw_body is not None else None),
        "message": str(exc),
    }


def _format_api_error(exc: Exception, details: dict[str, Any] | None = None) -> str:
    """Build a clear, user-readable error string including raw HTTP status and body."""
    info = details or _extract_error_details(exc)
    status_code = info.get("http_status")
    name = info.get("exception_type") or type(exc).__name__
    msg = info.get("message") or str(exc)
    raw_body = info.get("raw_body")
    body_suffix = ""
    if raw_body:
        body_str = json.dumps(raw_body, ensure_ascii=False) if isinstance(raw_body, (dict, list)) else str(raw_body)
        if body_str and body_str not in msg:
            body_suffix = f" | Raw API body: {body_str[:1200]}"
    if status_code == 429 or "RESOURCE_EXHAUSTED" in msg or "429" in msg:
        return f"Gemini API rate limit exceeded (HTTP 429): {msg}{body_suffix}"
    if status_code in (401, 403) or "API_KEY_INVALID" in msg:
        return f"Gemini API authentication error (HTTP {status_code or 401}): {msg}{body_suffix}"
    if status_code is not None and status_code >= 400:
        return f"Gemini API HTTP {status_code} ({name}): {msg}{body_suffix}"
    if "Timeout" in name or "timed out" in msg.lower():
        return f"Gemini API request timed out ({name}): {msg}{body_suffix}"
    return f"Gemini API error ({name}): {msg}{body_suffix}"


def _serialize_raw_event(event: Any) -> Any:
    """Serialize a raw Gemini SSE event cleanly for Debug Mode inspection."""
    for method in ("model_dump", "to_dict"):
        fn = getattr(event, method, None)
        if callable(fn):
            try:
                return fn(exclude_none=True) if method == "model_dump" else fn()
            except TypeError:
                return fn()
            except Exception as exc:
                logger.debug("[Gemini] Failed %s() on event: %s", method, exc)
    return repr(event)[:1000]


def _extract_stream_http_meta(stream: Any) -> dict[str, Any]:
    """Extract raw HTTP status, headers, and URL from an AsyncStream's underlying httpx.Response."""
    resp = getattr(stream, "response", None)
    if resp is None:
        return {}
    url_str = str(getattr(resp, "url", "") or "")
    if "key=" in url_str:
        url_str = url_str.split("key=", 1)[0] + "key=REDACTED"
    headers: dict[str, str] = {}
    try:
        headers = dict(getattr(resp, "headers", {}) or {})
    except Exception as exc:
        logger.debug("[Gemini] Failed reading stream response headers: %s", exc)
    return {
        "http_status": getattr(resp, "status_code", None),
        "url": url_str,
        "headers": headers,
    }


class GeminiProvider(BaseProvider):
    name = "gemini"
    # Single unambiguous XML tool-call contract for Agent Mode (no conflicting native tool declarations)
    supports_native_tools = False
    prefer_xml_file_write = True

    def __init__(
        self,
        api_key: str,
        *,
        api_keys: list[str] | None = None,
        key_rotation_enabled: bool = False,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.key_rotation_enabled = bool(key_rotation_enabled)
        keys: list[str] = []
        seen: set[str] = set()
        if self.key_rotation_enabled and api_keys:
            for raw_k in api_keys:
                k = str(raw_k or "").strip()
                if k and k not in seen:
                    keys.append(k)
                    seen.add(k)
        if self.api_key and self.api_key not in seen:
            if self.key_rotation_enabled:
                keys.append(self.api_key)
            else:
                keys = [self.api_key]
            seen.add(self.api_key)
        self.api_keys: list[str] = keys if self.key_rotation_enabled else ([self.api_key] if self.api_key else [])
        if not self.api_key and self.api_keys:
            self.api_key = self.api_keys[0]

    def _client(self, api_key: str | None = None) -> genai.Client:
        chosen_key = (api_key if api_key is not None else self.api_key).strip()
        if not chosen_key:
            raise ProviderError(
                "Google Gemini API key is not configured. Add it in Settings or set GEMINI_API_KEY."
            )
        return genai.Client(
            api_key=chosen_key,
            http_options=types.HttpOptions(
                client_args={"timeout": GEMINI_HTTP_TIMEOUT},
                async_client_args={"timeout": GEMINI_HTTP_TIMEOUT},
            ),
        )

    async def list_models(self) -> list[ModelInfo]:
        """Return ONLY verified Free Tier Google Gemini / Gemma models."""
        models: dict[str, ModelInfo] = {m.id: m for m in FREE_GEMINI_MODELS}
        if not self.api_key:
            return list(models.values())

        def _fetch() -> list[ModelInfo]:
            client = self._client()
            fetched: list[ModelInfo] = []
            for m in client.models.list():
                raw_name = getattr(m, "name", "") or ""
                model_id = raw_name.removeprefix("models/")
                if model_id not in FREE_GEMINI_MODEL_IDS:
                    continue
                base = models[model_id]
                ctx = getattr(m, "input_token_limit", None) or base.context_length
                fetched.append(
                    ModelInfo(
                        id=model_id,
                        name=base.name,
                        provider="gemini",
                        description=base.description,
                        context_length=ctx,
                        supports_vision=base.supports_vision,
                        metadata={"free_tier": True},
                    )
                )
            return fetched

        try:
            remote = await asyncio.to_thread(_fetch)
            for item in remote:
                models[item.id] = item
        except Exception as exc:
            logger.warning("[Gemini] Failed to refresh remote model list: %s", exc)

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
    ) -> AsyncIterator[dict[str, Any]]:
        if not self.api_keys:
            raise ProviderError(
                "Google Gemini API key is not configured. Add it in Settings or set GEMINI_API_KEY."
            )

        kwargs: dict[str, Any] = {
            "model": model,
            "stream": True,
        }
        if system_prompt:
            kwargs["system_instruction"] = system_prompt

        gen_cfg: dict[str, Any] = {}
        effective_max_tokens = max_tokens
        if thinking_enabled is True and effective_max_tokens is not None and effective_max_tokens < 512:
            effective_max_tokens = 512
        if effective_max_tokens is not None:
            gen_cfg["max_output_tokens"] = effective_max_tokens
        if thinking_enabled is False:
            gen_cfg["thinking_level"] = "minimal"
        if gen_cfg:
            kwargs["generation_config"] = gen_cfg

        if previous_interaction_id:
            latest_user = next(
                (m.content for m in reversed(messages) if m.role == "user"), ""
            )
            if images:
                parts: list[dict[str, Any]] = []
                if latest_user.strip():
                    parts.append({"type": "text", "text": latest_user})
                for img in images:
                    if img.get("data_b64"):
                        parts.append(
                            {
                                "type": "image",
                                "data": img["data_b64"],
                                "mime_type": img.get("mime_type") or "image/png",
                            }
                        )
                kwargs["input"] = parts
            else:
                kwargs["input"] = latest_user
            kwargs["previous_interaction_id"] = previous_interaction_id
        else:
            kwargs["input"] = _build_interactions_input(messages, images=images)

        logger.info(
            "[Gemini] Starting async stream: model=%s messages=%d chained=%s",
            model,
            len(messages),
            bool(previous_interaction_id),
        )

        started_at = time.monotonic()
        last_activity_at = started_at
        total_events = 0
        http_meta: dict[str, Any] = {}
        emitted_text = False
        emitted_tool_calls = False
        in_thought_step = False
        event_counts: dict[str, int] = {}
        debug_on = is_debug_enabled()
        payload_bytes = len(json.dumps(kwargs, default=str, ensure_ascii=False).encode("utf-8"))
        req_meta = {
            "stage": "request_start",
            "model": model,
            "endpoint": "https://generativelanguage.googleapis.com/v1/interactions?alt=sse",
            "payload_bytes": payload_bytes,
            "message_count": len(messages),
            "max_output_tokens": gen_cfg.get("max_output_tokens"),
            "chained": bool(previous_interaction_id),
            "api_key_status": redact_secret(self.api_key),
        }
        record_debug("gemini", f"POST interactions model={model} ({payload_bytes} B)", level="INFO", details=req_meta)
        if debug_on:
            yield {"type": "debug", **req_meta}

        pending_task: asyncio.Task[Any] | None = None

        async def _cancel_and_drain(task: asyncio.Task[Any] | None) -> None:
            """Cancel a pending task and await its completion before closing the async generator."""
            if task is None or task.done():
                return
            task.cancel()
            results = await asyncio.gather(task, return_exceptions=True)
            for res in results:
                if isinstance(res, Exception) and not isinstance(res, (asyncio.CancelledError, StopAsyncIteration)):
                    logger.debug("[Gemini] Pending task wound down with %s: %s", type(res).__name__, res)

        async def _next_event_with_heartbeat(
            coro_task: asyncio.Task[Any],
            *,
            stage: str,
        ) -> AsyncIterator[tuple[str, Any]]:
            nonlocal pending_task
            pending_task = coro_task
            try:
                while not coro_task.done():
                    now = time.monotonic()
                    elapsed = now - started_at
                    idle = now - last_activity_at

                    if stage == "connect" and elapsed > CONNECT_DEADLINE_S:
                        await _cancel_and_drain(coro_task)
                        raise ProviderError(
                            f"Gemini connection silent: no HTTP response headers from '{model}' "
                            f"within {int(CONNECT_DEADLINE_S)}s."
                        )

                    if stage == "event":
                        if total_events == 0 and idle > SILENT_BEFORE_FIRST_EVENT_S:
                            await _cancel_and_drain(coro_task)
                            http_status = http_meta.get("http_status")
                            raise ProviderError(
                                f"Gemini connection silent for '{model}': received HTTP {http_status or 'OK'} "
                                f"but 0 SSE events arrived within {int(SILENT_BEFORE_FIRST_EVENT_S)}s "
                                f"(server may be overloaded or queued; try gemini-3.5-flash-lite for faster responses)."
                            )
                        idle_limit = THINKING_IDLE_DEADLINE_S if in_thought_step else IDLE_BETWEEN_EVENTS_S
                        if total_events > 0 and idle > idle_limit:
                            await _cancel_and_drain(coro_task)
                            mode_label = "actively thinking" if in_thought_step else "streaming"
                            raise ProviderError(
                                f"Gemini stream stalled for '{model}' while {mode_label}: "
                                f"no SSE events received for {int(idle)}s (total events: {total_events}, "
                                f"counts: {event_counts})."
                            )

                    if elapsed > TOTAL_STREAM_DEADLINE_S:
                        await _cancel_and_drain(coro_task)
                        raise ProviderError(
                            f"Gemini request to '{model}' exceeded total timeout of {int(TOTAL_STREAM_DEADLINE_S)}s."
                        )

                    done, _ = await asyncio.wait({coro_task}, timeout=HEARTBEAT_INTERVAL_S)
                    if done:
                        break
                    phase = (
                        "connecting"
                        if stage == "connect"
                        else "thinking"
                        if (in_thought_step or not emitted_text)
                        else "streaming"
                    )
                    yield (
                        "heartbeat",
                        {
                            "type": "status",
                            "phase": phase,
                            "elapsed_s": int(time.monotonic() - started_at),
                            "idle_s": int(time.monotonic() - last_activity_at),
                            "events_received": total_events,
                        },
                    )

                try:
                    val = coro_task.result()
                except StopAsyncIteration:
                    yield ("eof", None)
                    return
                yield ("value", val)
            finally:
                if pending_task is coro_task and coro_task.done():
                    pending_task = None

        if not self.api_keys:
            raise ProviderError(
                "Google Gemini API key is not configured. Add it in Settings or set GEMINI_API_KEY."
            )
        use_rotation = self.key_rotation_enabled and len(self.api_keys) > 1
        norm_model_id = normalize_model_id(model)

        retry_delay = RATE_LIMIT_INITIAL_DELAY_S
        for retry_idx in range(MAX_RATE_LIMIT_RETRIES + 1):
            round_exhausted_keys: set[str] = set()
            round_should_backoff = False
            round_last_429_msg = ""

            key_cycle_limit = len(self.api_keys) if use_rotation else 1
            for _attempt_in_round in range(key_cycle_limit):
                active_key = self.api_keys[0]
                if not use_rotation:
                    # Single-key mode: identical flow using the key's sliding window limiter.
                    limiter = get_rate_limiter(model, provider="gemini", api_key=active_key)
                    if limiter is not None:
                        wait_q: asyncio.Queue[float | None] = asyncio.Queue()

                        def _on_limiter_wait(wait_s: float) -> None:
                            if wait_s > 1.0:
                                wait_q.put_nowait(wait_s)

                        acq_task = asyncio.create_task(limiter.acquire(on_wait=_on_limiter_wait))
                        acq_task.add_done_callback(lambda _t: wait_q.put_nowait(None))
                        try:
                            while True:
                                queued_wait = await wait_q.get()
                                if queued_wait is None:
                                    break
                                wait_msg = f"Ожидание лимита API ({model}, {math.ceil(queued_wait)} с)..."
                                record_debug(
                                    "gemini",
                                    f"Sliding-window limiter waiting {queued_wait:.1f}s for {model} (rpm={limiter.max_requests})",
                                    level="INFO",
                                    details={
                                        "model": model,
                                        "wait_s": round(queued_wait, 2),
                                        "rpm": limiter.max_requests,
                                        "window_s": limiter.window,
                                    },
                                )
                                yield {
                                    "type": "status",
                                    "phase": "rate_limit",
                                    "model": model,
                                    "wait_s": round(queued_wait, 1),
                                    "message": wait_msg,
                                }
                            await acq_task
                        except BaseException:
                            await _cancel_and_drain(acq_task)
                            raise
                else:
                    # Multi-key rotation mode: immediately pick the first untried key with a free slot.
                    while True:
                        untried = [k for k in self.api_keys if k not in round_exhausted_keys]
                        if not untried:
                            round_should_backoff = True
                            break
                        start_pos = _ROUND_ROBIN_INDEX.get(norm_model_id, 0) % len(self.api_keys)
                        ordered = [
                            self.api_keys[(start_pos + offset) % len(self.api_keys)]
                            for offset in range(len(self.api_keys))
                            if self.api_keys[(start_pos + offset) % len(self.api_keys)] not in round_exhausted_keys
                        ]
                        picked_key: str | None = None
                        min_wait_s: float | None = None
                        for cand_key in ordered:
                            cand_lim = get_rate_limiter(model, provider="gemini", api_key=cand_key)
                            if cand_lim is None:
                                picked_key = cand_key
                                break
                            ok, wait_needed = await cand_lim.try_acquire_now()
                            if ok:
                                picked_key = cand_key
                                break
                            if min_wait_s is None or wait_needed < min_wait_s:
                                min_wait_s = wait_needed
                        if picked_key is not None:
                            active_key = picked_key
                            picked_idx = self.api_keys.index(picked_key)
                            _ROUND_ROBIN_INDEX[norm_model_id] = (picked_idx + 1) % len(self.api_keys)
                            break
                        if not picked_key and retry_idx > 0:
                            # Backoff retry round: if only cooldown blocked keys (timestamps aren't full),
                            # clear cooldown once after waiting the backoff interval.
                            active_key = ordered[0]
                            picked_idx = self.api_keys.index(active_key)
                            _ROUND_ROBIN_INDEX[norm_model_id] = (picked_idx + 1) % len(self.api_keys)
                            break
                        sleep_s = max(0.05, float(min_wait_s or 1.0))
                        wait_msg = f"Waiting for API rate limit... ({model}, {math.ceil(sleep_s)}s)"
                        record_debug(
                            "gemini",
                            f"All {len(ordered)} Gemini key(s) exhausted window for {model}; waiting {sleep_s:.1f}s",
                            level="INFO",
                            details={
                                "model": model,
                                "wait_s": round(sleep_s, 2),
                                "keys_checked": len(ordered),
                            },
                        )
                        yield {
                            "type": "status",
                            "phase": "rate_limit",
                            "model": model,
                            "wait_s": round(sleep_s, 1),
                            "message": wait_msg,
                        }
                        await asyncio.sleep(sleep_s)

                    if round_should_backoff:
                        break

                client = self._client(active_key) if use_rotation else self._client()
                active_key_fp = api_key_fingerprint(active_key)
                started_at = time.monotonic()
                last_activity_at = started_at
                total_events = 0
                http_meta = {}
                emitted_text = False
                emitted_tool_calls = False
                in_thought_step = False
                event_counts = {}
                stream = None
                pending_task = None
                should_retry_429 = False
                rotated_to_next_key = False
                retry_sleep_s = 0.0

                try:
                    create_task = asyncio.create_task(
                        client.aio.interactions.create(**kwargs, timeout=GEMINI_HTTP_TIMEOUT)
                    )
                    async for kind, payload in _next_event_with_heartbeat(create_task, stage="connect"):
                        if kind == "heartbeat":
                            yield payload
                        elif kind == "value":
                            stream = payload

                    last_activity_at = time.monotonic()
                    http_meta = _extract_stream_http_meta(stream)
                    if http_meta:
                        http_log = {
                            "stage": "http_response",
                            "model": model,
                            "key_id": active_key_fp,
                            "http_status": http_meta.get("http_status"),
                            "url": http_meta.get("url"),
                            "headers": http_meta.get("headers"),
                            "elapsed_ms": int((last_activity_at - started_at) * 1000),
                        }
                        logger.info(
                            "[Gemini] HTTP %s from %s (%.2fs, key=%s) headers=%s",
                            http_meta.get("http_status"),
                            http_meta.get("url"),
                            last_activity_at - started_at,
                            active_key_fp,
                            http_meta.get("headers"),
                        )
                        record_debug(
                            "gemini",
                            f"HTTP {http_meta.get('http_status')} {http_meta.get('url')} (key={active_key_fp})",
                            level="INFO",
                            details=http_log,
                        )
                        if debug_on:
                            yield {"type": "debug", **http_log}

                    aiter = stream.__aiter__()
                    while True:
                        next_task = asyncio.create_task(aiter.__anext__())
                        event = None
                        eof = False
                        async for kind, payload in _next_event_with_heartbeat(next_task, stage="event"):
                            if kind == "heartbeat":
                                yield payload
                            elif kind == "eof":
                                eof = True
                            else:
                                event = payload
                        if eof or event is None:
                            break

                        now = time.monotonic()
                        last_activity_at = now
                        total_events += 1

                        ev_type = getattr(event, "event_type", "") or type(event).__name__
                        event_counts[ev_type] = event_counts.get(ev_type, 0) + 1
                        if debug_on:
                            raw_ev = {
                                "stage": "raw_sse_event",
                                "model": model,
                                "event_index": total_events,
                                "event_type": ev_type,
                                "elapsed_ms": int((now - started_at) * 1000),
                                "raw": _serialize_raw_event(event),
                            }
                            record_debug(
                                "gemini",
                                f"SSE #{total_events} {ev_type} ({raw_ev['elapsed_ms']}ms)",
                                level="DEBUG",
                                details=raw_ev,
                            )
                            yield {"type": "debug", **raw_ev}

                        if ev_type == "interaction.created":
                            inter = getattr(event, "interaction", None)
                            if inter and getattr(inter, "id", None):
                                logger.info(
                                    "[Gemini] interaction.created id=%s (%.2fs)",
                                    inter.id,
                                    now - started_at,
                                )
                                yield {"type": "meta", "interaction_id": inter.id}

                        elif ev_type == "interaction.status_update":
                            status = getattr(event, "status", None)
                            logger.info("[Gemini] status_update: %s", status)
                            if status in ("failed", "cancelled"):
                                err = getattr(event, "error", None)
                                err_msg = f"Gemini interaction {status}: {err or 'no details'}"
                                logger.error("[Gemini] %s | raw=%r", err_msg, event)
                                raise ProviderError(err_msg)

                        elif ev_type == "step.start":
                            step_obj = getattr(event, "step", None)
                            step_type = getattr(step_obj, "type", "") if step_obj else ""
                            if step_type == "thought":
                                in_thought_step = True
                                yield {"type": "thinking_start"}
                            elif step_type == "model_output":
                                if in_thought_step:
                                    in_thought_step = False
                                    yield {"type": "thinking_end"}
                            else:
                                fn_call = _extract_function_call_payload(step_obj)
                                if fn_call is not None:
                                    if in_thought_step:
                                        in_thought_step = False
                                        yield {"type": "thinking_end"}
                                    emitted_tool_calls = True
                                    yield {"type": "tool_call", "tool": fn_call[0], "args": fn_call[1]}

                        elif ev_type == "step.delta":
                            delta = getattr(event, "delta", None)
                            if delta is None:
                                continue
                            delta_type = getattr(delta, "type", "") or type(delta).__name__
                            event_counts[f"delta:{delta_type}"] = (
                                event_counts.get(f"delta:{delta_type}", 0) + 1
                            )

                            if delta_type == "text":
                                if in_thought_step:
                                    in_thought_step = False
                                    yield {"type": "thinking_end"}
                                text = getattr(delta, "text", "")
                                if text:
                                    emitted_text = True
                                    yield {"type": "delta", "text": text}
                            elif delta_type in ("function_call", "tool_call") or getattr(delta, "function_call", None) is not None:
                                fn_call = _extract_function_call_payload(delta)
                                if fn_call is not None:
                                    if in_thought_step:
                                        in_thought_step = False
                                        yield {"type": "thinking_end"}
                                    emitted_tool_calls = True
                                    yield {"type": "tool_call", "tool": fn_call[0], "args": fn_call[1]}
                            elif delta_type in ("thought_summary", "thought"):
                                in_thought_step = True
                                thought_text = _extract_thought_text(delta)
                                if thought_text and thinking_enabled is not False:
                                    yield {"type": "thinking", "text": thought_text}
                            elif delta_type == "thought_signature":
                                if not in_thought_step:
                                    in_thought_step = True
                                    if thinking_enabled is not False:
                                        yield {"type": "thinking_start"}
                            else:
                                logger.debug(
                                    "[Gemini] Unhandled step.delta type=%s repr=%r",
                                    delta_type,
                                    delta,
                                )

                        elif ev_type == "step.stop":
                            if in_thought_step:
                                in_thought_step = False
                                yield {"type": "thinking_end"}

                        elif ev_type == "interaction.completed":
                            if in_thought_step:
                                in_thought_step = False
                                yield {"type": "thinking_end"}
                            inter = getattr(event, "interaction", None)
                            if inter is not None:
                                inter_status = getattr(inter, "status", None)
                                inter_error = getattr(inter, "error", None)
                                if inter_status == "failed" or inter_error:
                                    err_msg = f"Gemini interaction failed: {inter_error or inter_status}"
                                    logger.error("[Gemini] %s | raw=%r", err_msg, inter)
                                    raise ProviderError(err_msg)

                                if not emitted_tool_calls:
                                    for fn_name, fn_args in _extract_completed_function_calls(inter):
                                        emitted_tool_calls = True
                                        yield {"type": "tool_call", "tool": fn_name, "args": fn_args}

                                if not emitted_text:
                                    recovered = _extract_completed_output_text(inter)
                                    if recovered:
                                        emitted_text = True
                                        yield {"type": "delta", "text": recovered}

                                finish_reason = (
                                    getattr(inter, "finish_reason", None)
                                    or getattr(inter, "stop_reason", None)
                                )
                                if finish_reason is not None:
                                    fr_low = str(finish_reason).lower()
                                    norm_fr = "length" if ("max_token" in fr_low or fr_low == "length") else fr_low
                                    yield {"type": "stream_meta", "finish_reason": norm_fr}

                                usage = getattr(inter, "usage", None)
                                meta: dict[str, Any] = {"type": "meta"}
                                if getattr(inter, "id", None):
                                    meta["interaction_id"] = inter.id
                                if usage is not None:
                                    meta["usage"] = {
                                        "total_tokens": getattr(usage, "total_tokens", None),
                                        "input_tokens": getattr(usage, "total_input_tokens", None),
                                        "output_tokens": getattr(usage, "total_output_tokens", None),
                                    }
                                yield meta

                        elif ev_type == "error" or getattr(event, "error", None):
                            err_obj = getattr(event, "error", event)
                            err_msg = f"Gemini stream error event: {err_obj}"
                            logger.error("[Gemini] %s", err_msg)
                            raise ProviderError(err_msg)

                    elapsed = time.monotonic() - started_at
                    logger.info(
                        "[Gemini] Async stream completed model=%s elapsed=%.2fs key=%s emitted_text=%s emitted_tool_calls=%s counts=%s",
                        model,
                        elapsed,
                        active_key_fp,
                        emitted_text,
                        emitted_tool_calls,
                        event_counts,
                    )
                    if debug_on:
                        yield {
                            "type": "debug",
                            "stage": "stream_complete",
                            "model": model,
                            "key_id": active_key_fp,
                            "http_status": http_meta.get("http_status"),
                            "elapsed_ms": int(elapsed * 1000),
                            "emitted_text": emitted_text,
                            "emitted_tool_calls": emitted_tool_calls,
                            "event_counts": event_counts,
                        }

                    if not emitted_text and not emitted_tool_calls:
                        msg = (
                            f"Gemini model '{model}' finished after {elapsed:.1f}s without returning "
                            f"any text or tool output (HTTP {http_meta.get('http_status')}, events received: {event_counts})."
                        )
                        logger.error("[Gemini] %s", msg)
                        raise ProviderError(msg)

                    yield {"type": "done"}
                    return
                except ProviderError as exc:
                    if is_rate_limit_error(exc) and not emitted_text and not emitted_tool_calls:
                        round_last_429_msg = str(exc)
                        if use_rotation:
                            round_exhausted_keys.add(active_key)
                            remaining_keys = [k for k in self.api_keys if k not in round_exhausted_keys]
                            if remaining_keys:
                                rotated_to_next_key = True
                                lim_hit = get_rate_limiter(model, provider="gemini", api_key=active_key)
                                if lim_hit is not None:
                                    lim_hit.mark_cooldown(SLIDING_WINDOW_SECONDS)
                                logger.warning(
                                    "[Gemini] 429 on key=%s for model=%s; rotating immediately to next key (%d remaining)",
                                    active_key_fp,
                                    model,
                                    len(remaining_keys),
                                )
                                record_debug(
                                    "gemini",
                                    f"429 on key={active_key_fp} for {model}; switching to next key immediately",
                                    level="WARNING",
                                    details={"model": model, "key_id": active_key_fp, "remaining_keys": len(remaining_keys)},
                                )
                            else:
                                round_should_backoff = True
                        elif retry_idx < MAX_RATE_LIMIT_RETRIES:
                            should_retry_429 = True
                            retry_sleep_s = retry_delay
                            retry_delay = min(retry_delay * RATE_LIMIT_BACKOFF_FACTOR, RATE_LIMIT_MAX_DELAY_S)
                            logger.warning(
                                "[Gemini] 429/RESOURCE_EXHAUSTED on model=%s (retry %d/%d in %.1fs): %s",
                                model,
                                retry_idx + 1,
                                MAX_RATE_LIMIT_RETRIES,
                                retry_sleep_s,
                                exc,
                            )
                            record_debug(
                                "gemini",
                                f"429 RESOURCE_EXHAUSTED on {model}; retrying {retry_idx + 1}/{MAX_RATE_LIMIT_RETRIES} after {retry_sleep_s:.1f}s",
                                level="WARNING",
                                details={
                                    "model": model,
                                    "retry_attempt": retry_idx + 1,
                                    "max_retries": MAX_RATE_LIMIT_RETRIES,
                                    "backoff_s": round(retry_sleep_s, 1),
                                    "error": str(exc),
                                },
                            )
                        else:
                            raise QuotaExceededError(model, detail=str(exc)) from exc
                    else:
                        logger.error("[Gemini] ProviderError for model=%s: %s", model, exc)
                        record_debug(
                            "gemini",
                            str(exc),
                            level="ERROR",
                            details={
                                "model": model,
                                "key_id": active_key_fp,
                                "http_status": http_meta.get("http_status"),
                                "headers": http_meta.get("headers"),
                                "event_counts": event_counts,
                                "elapsed_ms": int((time.monotonic() - started_at) * 1000),
                            },
                        )
                        raise
                except asyncio.CancelledError:
                    logger.info("[Gemini] Stream cancelled by client for model=%s", model)
                    raise
                except Exception as exc:
                    err_details = _extract_error_details(exc)
                    formatted = _format_api_error(exc, err_details)
                    # Gracefully retry without thinking_level if this specific Gemini/Gemma model rejects it
                    if (
                        "thinking_level" in (kwargs.get("generation_config") or {})
                        and not emitted_text
                        and not emitted_tool_calls
                        and err_details.get("http_status") in (400, 422)
                        and ("thinking" in formatted.lower() or "invalid" in formatted.lower())
                    ):
                        kwargs["generation_config"].pop("thinking_level", None)
                        if not kwargs["generation_config"]:
                            kwargs.pop("generation_config", None)
                        logger.info("[Gemini] Model %s rejected thinking_level; retrying without it", model)
                        rotated_to_next_key = True
                        continue
                    if (
                        is_rate_limit_error(exc, err_details)
                        and not emitted_text
                        and not emitted_tool_calls
                    ):
                        round_last_429_msg = formatted
                        if use_rotation:
                            round_exhausted_keys.add(active_key)
                            remaining_keys = [k for k in self.api_keys if k not in round_exhausted_keys]
                            if remaining_keys:
                                rotated_to_next_key = True
                                lim_hit = get_rate_limiter(model, provider="gemini", api_key=active_key)
                                if lim_hit is not None:
                                    lim_hit.mark_cooldown(SLIDING_WINDOW_SECONDS)
                                logger.warning(
                                    "[Gemini] 429 on key=%s for model=%s; rotating immediately to next key (%d remaining)",
                                    active_key_fp,
                                    model,
                                    len(remaining_keys),
                                )
                                record_debug(
                                    "gemini",
                                    f"429 on key={active_key_fp} for {model}; switching to next key immediately",
                                    level="WARNING",
                                    details={"model": model, "key_id": active_key_fp, "remaining_keys": len(remaining_keys), **err_details},
                                )
                            else:
                                round_should_backoff = True
                        elif retry_idx < MAX_RATE_LIMIT_RETRIES:
                            should_retry_429 = True
                            retry_sleep_s = retry_delay
                            retry_delay = min(retry_delay * RATE_LIMIT_BACKOFF_FACTOR, RATE_LIMIT_MAX_DELAY_S)
                            logger.warning(
                                "[Gemini] 429/RESOURCE_EXHAUSTED on model=%s (retry %d/%d in %.1fs): %s",
                                model,
                                retry_idx + 1,
                                MAX_RATE_LIMIT_RETRIES,
                                retry_sleep_s,
                                formatted,
                            )
                            record_debug(
                                "gemini",
                                f"429 RESOURCE_EXHAUSTED on {model}; retrying {retry_idx + 1}/{MAX_RATE_LIMIT_RETRIES} after {retry_sleep_s:.1f}s",
                                level="WARNING",
                                details={
                                    "model": model,
                                    "retry_attempt": retry_idx + 1,
                                    "max_retries": MAX_RATE_LIMIT_RETRIES,
                                    "backoff_s": round(retry_sleep_s, 1),
                                    **err_details,
                                },
                            )
                        else:
                            raise QuotaExceededError(model, detail=formatted) from exc
                    else:
                        tb = traceback.format_exc()
                        logger.error(
                            "[Gemini] Exception for model=%s: %s\nRaw details: %s\n%s",
                            model,
                            formatted,
                            err_details,
                            tb,
                        )
                        record_debug(
                            "gemini",
                            formatted,
                            level="ERROR",
                            details={
                                "model": model,
                                "key_id": active_key_fp,
                                "elapsed_ms": int((time.monotonic() - started_at) * 1000),
                                **err_details,
                                "traceback": tb,
                            },
                        )
                        if debug_on:
                            yield {
                                "type": "debug",
                                "stage": "http_error",
                                "model": model,
                                "elapsed_ms": int((time.monotonic() - started_at) * 1000),
                                **err_details,
                            }
                        raise ProviderError(formatted) from exc
                finally:
                    await _cancel_and_drain(pending_task)
                    if stream is not None and hasattr(stream, "close"):
                        try:
                            close_res = stream.close()
                            if asyncio.iscoroutine(close_res):
                                await close_res
                        except Exception as close_exc:
                            logger.warning("[Gemini] Error closing stream cleanly: %s", close_exc)

                if rotated_to_next_key:
                    continue

                if should_retry_429:
                    if retry_sleep_s > 1.0:
                        yield {
                            "type": "status",
                            "phase": "rate_limit",
                            "model": model,
                            "wait_s": round(retry_sleep_s, 1),
                            "retry_attempt": retry_idx + 1,
                            "max_retries": MAX_RATE_LIMIT_RETRIES,
                            "message": f"Ожидание лимита API ({model}, {math.ceil(retry_sleep_s)} с)...",
                        }
                    await asyncio.sleep(retry_sleep_s)
                    break

            if use_rotation and round_should_backoff:
                if retry_idx < MAX_RATE_LIMIT_RETRIES:
                    wait_s = retry_delay
                    retry_delay = min(retry_delay * RATE_LIMIT_BACKOFF_FACTOR, RATE_LIMIT_MAX_DELAY_S)
                    yield {
                        "type": "status",
                        "phase": "rate_limit",
                        "model": model,
                        "wait_s": round(wait_s, 1),
                        "retry_attempt": retry_idx + 1,
                        "max_retries": MAX_RATE_LIMIT_RETRIES,
                        "message": f"Waiting for API rate limit... ({model}, {math.ceil(wait_s)}s)",
                    }
                    await asyncio.sleep(wait_s)
                    for k in self.api_keys:
                        lim_k = get_rate_limiter(model, provider="gemini", api_key=k)
                        if lim_k is not None:
                            lim_k.clear_cooldown()
                    continue
                raise QuotaExceededError(model, detail=round_last_429_msg)
