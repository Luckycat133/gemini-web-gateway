"""Anthropic and OpenAI inference endpoints facade (/v1/messages, /v1/chat/completions, /v1/images/generations, /v1/images/edits)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .concurrency import _ChatRetriesPaused, _ConcurrencyLimiter, _api_error_response_parts
from .routes_anthropic import build_anthropic_routes
from .routes_gateway import _temporary_chat_enabled
from .routes_images import (
    _IMAGE_SIZE_MAP,
    _MAX_EDIT_BODY_BYTES,
    _MAX_EDIT_IMAGE_BYTES,
    _MAX_EDIT_IMAGES,
    _VALID_IMAGE_ASPECTS,
    _VALID_IMAGE_FORMATS,
    _VALID_IMAGE_RESOLUTIONS,
    _decode_image_b64,
    _enter_image_scope,
    _parse_image_edit_request,
    _parse_image_generation_options,
    _sniff_image_ext,
    build_image_routes,
)
from .routes_openai import build_openai_routes
from .routes_responses import build_responses_routes
from .sticky_store import StickyChatStore
from .telemetry import GatewayTelemetry

_MAX_JSON_BODY_BYTES = 16 * 1024 * 1024
_LONE_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")

__all__ = [
    "_IMAGE_SIZE_MAP",
    "_MAX_EDIT_BODY_BYTES",
    "_MAX_EDIT_IMAGE_BYTES",
    "_MAX_EDIT_IMAGES",
    "_VALID_IMAGE_ASPECTS",
    "_VALID_IMAGE_FORMATS",
    "_VALID_IMAGE_RESOLUTIONS",
    "_decode_image_b64",
    "_enter_image_scope",
    "_header_truthy",
    "_http_api_attr",
    "_parse_image_edit_request",
    "_parse_image_generation_options",
    "_resolve_temporary_chat",
    "_sniff_image_ext",
    "_time_mod",
    "build_inference_routes",
]


def _error_envelope(
    error_type: str,
    message: str,
    *,
    anthropic: bool,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a normalized OpenAI or Anthropic error envelope dictionary."""
    error: dict[str, Any] = {"type": error_type, "message": message}
    if extra:
        error.update(extra)
    return {"type": "error", "error": error} if anthropic else {"error": error}


def _error_response(
    status_code: int,
    error_type: str,
    message: str,
    *,
    anthropic: bool,
    headers: Mapping[str, str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> JSONResponse:
    """Build a JSONResponse with a normalized OpenAI or Anthropic error envelope."""
    return JSONResponse(
        _error_envelope(error_type, message, anthropic=anthropic, extra=extra),
        status_code=status_code,
        headers=dict(headers) if headers else None,
    )


def _contains_lone_surrogate(val: Any) -> bool:
    if isinstance(val, str):
        return _LONE_SURROGATE_RE.search(val) is not None
    if isinstance(val, Mapping):
        return any(_contains_lone_surrogate(k) or _contains_lone_surrogate(v) for k, v in val.items())
    if isinstance(val, (list, tuple)):
        return any(_contains_lone_surrogate(item) for item in val)
    return False


async def _read_json_body_with_limit(
    request: Request,
    *,
    max_bytes: int,
) -> tuple[dict[str, Any] | None, int | None, str | None, str | None]:
    """Stream and validate a JSON object body up to max_bytes.

    Returns ``(body, status_code, error_type, message)``.
    """
    cl_raw = (request.headers.get("content-length") or "").strip()
    if cl_raw:
        try:
            content_length = int(cl_raw)
        except ValueError:
            content_length = -1
        if content_length > max_bytes:
            return (
                None,
                413,
                "request_too_large",
                f"Request body exceeds maximum allowed size ({max_bytes} bytes)",
            )

    chunks: list[bytes] = []
    total_bytes = 0
    try:
        async for chunk in request.stream():
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                return (
                    None,
                    413,
                    "request_too_large",
                    f"Request body exceeds maximum allowed size ({max_bytes} bytes)",
                )
            chunks.append(chunk)
    except Exception:
        return None, 400, "invalid_request_error", "Malformed JSON request body"

    raw_bytes = b"".join(chunks)
    try:
        raw_text = raw_bytes.decode("utf-8")
        body = json.loads(raw_text)
    except UnicodeDecodeError:
        return (
            None,
            400,
            "invalid_request_error",
            "Request JSON contains invalid lone UTF-16 surrogate code points",
        )
    except Exception:
        return None, 400, "invalid_request_error", "Malformed JSON request body"

    if not isinstance(body, dict):
        return None, 400, "invalid_request_error", "Expected JSON object"

    if (b"\\u" in raw_bytes or b"\\U" in raw_bytes) and _contains_lone_surrogate(body):
        return (
            None,
            400,
            "invalid_request_error",
            "Request JSON contains invalid lone UTF-16 surrogate code points",
        )
    return body, None, None, None


def _http_api_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _time_mod() -> Any:
    return _http_api_attr("time", time)


def _header_truthy(request: Request, *names: str) -> bool:
    for name in names:
        raw = (request.headers.get(name) or "").strip().lower()
        if raw in {"1", "true", "yes", "on"}:
            return True
    return False


def _resolve_temporary_chat(request: Request, *, one_shot: bool) -> bool:
    raw = (request.headers.get("X-Gemini-Temporary") or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    temp_fn = _http_api_attr("_temporary_chat_enabled", _temporary_chat_enabled)
    return bool(one_shot or temp_fn())


def build_inference_routes(
    *,
    store: StickyChatStore,
    limiter: _ConcurrencyLimiter,
    telemetry: GatewayTelemetry,
    media_dir: Path,
    execute_gemini_stream: Callable[..., Awaitable[tuple[bool, str | None, int, AsyncIterator[tuple[str, Any]]]]],
    upstream_timeout_fn: Callable[..., float],
) -> list[Route]:
    """Build Anthropic Messages, token counting, OpenAI Chat Completions, and Image Generation routes."""

    def _chat_error(err: Exception, anthropic: bool) -> tuple[int, dict[str, Any], dict[str, str]]:
        code, error_type, message, headers = _api_error_response_parts(err, anthropic=anthropic)
        extra: dict[str, Any] | None = None
        if isinstance(err, _ChatRetriesPaused):
            remaining = limiter.process_session_cooldowns().get(err.model, 0)
            extra = {
                "model": f"gemini-4-{err.model}",
                "attempts": err.attempts,
                "retry_cooldown_seconds": remaining,
                "should_retry": False,
                "hint": (
                    f"{err.model} generation failed. Automatic retries paused for {remaining}s. "
                    "New requests can still run once."
                    if remaining
                    else "Automatic retries are available again."
                ),
            }
        body = _error_envelope(error_type, message, anthropic=anthropic, extra=extra)
        return code, body, headers

    def _base_headers(
        *,
        request_id: str,
        sticky_hit: bool,
        chat_id: str | None,
        temporary_chat: bool | None = None,
    ) -> dict[str, str]:
        snap = limiter.snapshot()
        temp_fn = _http_api_attr("_temporary_chat_enabled", _temporary_chat_enabled)
        effective_temp = temp_fn() if temporary_chat is None else temporary_chat
        hdrs = {
            "X-Request-Id": request_id,
            "X-Gemini-Sticky-Session": "hit" if sticky_hit else "miss",
            "X-Gemini-Temporary-Chat": "1" if effective_temp else "0",
            "X-Gemini-Cache-TTL": str(int(store.idle_ttl_seconds)),
            "X-RateLimit-Limit-Requests": str(snap["max"]),
            "X-RateLimit-Remaining-Requests": str(max(0, snap["max"] - snap["active"])),
        }
        if chat_id:
            hdrs["X-Gemini-Chat-Id"] = chat_id
        return hdrs

    async def _read_json_object(request: Request, anthropic: bool) -> tuple[Mapping[str, Any] | None, JSONResponse | None]:
        max_bytes = _http_api_attr("_MAX_JSON_BODY_BYTES", _MAX_JSON_BODY_BYTES)
        body, status_code, error_type, message = await _read_json_body_with_limit(
            request, max_bytes=max_bytes
        )
        if status_code is not None or body is None:
            return None, _error_response(
                status_code or 400,
                error_type or "invalid_request_error",
                message or "Expected JSON object",
                anthropic=anthropic,
            )
        return body, None

    routes: list[Route] = []
    routes.extend(
        build_anthropic_routes(
            store=store,
            limiter=limiter,
            telemetry=telemetry,
            media_dir=media_dir,
            execute_gemini_stream=execute_gemini_stream,
            http_api_attr=_http_api_attr,
            header_truthy=_header_truthy,
            resolve_temporary_chat=_resolve_temporary_chat,
            chat_error=_chat_error,
            base_headers=_base_headers,
            read_json_object=_read_json_object,
            time_mod_fn=_time_mod,
        )
    )
    routes.extend(
        build_openai_routes(
            store=store,
            limiter=limiter,
            telemetry=telemetry,
            media_dir=media_dir,
            execute_gemini_stream=execute_gemini_stream,
            http_api_attr=_http_api_attr,
            header_truthy=_header_truthy,
            resolve_temporary_chat=_resolve_temporary_chat,
            chat_error=_chat_error,
            base_headers=_base_headers,
            read_json_object=_read_json_object,
            time_mod_fn=_time_mod,
        )
    )
    routes.extend(
        build_responses_routes(
            store=store,
            limiter=limiter,
            telemetry=telemetry,
            media_dir=media_dir,
            execute_gemini_stream=execute_gemini_stream,
            http_api_attr=_http_api_attr,
            header_truthy=_header_truthy,
            resolve_temporary_chat=_resolve_temporary_chat,
            chat_error=_chat_error,
            base_headers=_base_headers,
            read_json_object=_read_json_object,
            time_mod_fn=_time_mod,
        )
    )
    routes.extend(
        build_image_routes(
            limiter=limiter,
            media_dir=media_dir,
            upstream_timeout_fn=upstream_timeout_fn,
            read_json_object=_read_json_object,
            time_mod_fn=_time_mod,
        )
    )
    return routes
