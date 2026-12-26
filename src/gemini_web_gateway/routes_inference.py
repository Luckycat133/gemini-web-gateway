"""Anthropic and OpenAI inference endpoints facade (/v1/messages, /v1/chat/completions, /v1/images/generations, /v1/images/edits)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
import json
from pathlib import Path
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
from .routes_openai_responses import build_openai_responses_routes
from .sticky_store import StickyChatStore
from .telemetry import GatewayTelemetry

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
        error: dict[str, Any] = {"type": error_type, "message": message}
        if isinstance(err, _ChatRetriesPaused):
            remaining = limiter.process_session_cooldowns().get(err.model, 0)
            error.update(
                model=f"gemini-4-{err.model}",
                attempts=err.attempts,
                retry_cooldown_seconds=remaining,
                should_retry=False,
                hint=(f"{err.model} generation failed. Automatic retries paused for {remaining}s. "
                      "New requests can still run once." if remaining else "Automatic retries are available again."),
            )
        body = {"type": "error", "error": error} if anthropic else {"error": error}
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
        def _invalid(message: str) -> JSONResponse:
            err_body: dict[str, Any] = {"error": {"type": "invalid_request_error", "message": message}}
            if anthropic:
                err_body["type"] = "error"
            return JSONResponse(err_body, status_code=400)

        try:
            body = await request.json()
        except Exception:
            return None, _invalid("Malformed JSON request body")
        if not isinstance(body, Mapping):
            return None, _invalid("Expected JSON object")
        try:
            json.dumps(body, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            return None, _invalid("Request JSON contains invalid lone UTF-16 surrogate code points")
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
        build_openai_responses_routes(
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
            execute_gemini_stream=execute_gemini_stream,
        )
    )
    return routes
