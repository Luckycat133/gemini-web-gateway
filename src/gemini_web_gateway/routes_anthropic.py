"""Anthropic Messages and token counting endpoints (/v1/messages, /v1/messages/count_tokens)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any
import uuid

from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .concurrency import (
    _ConcurrencyLimiter,
    _collect_events_with_disconnect,
)
from .protocol import (
    _estimate_tokens,
    _extract_tools,
    _format_tools_instructions,
    _prepare_conversation,
    _resolve_model_and_thinking,
)
from .routes_anthropic_helpers import (
    build_anthropic_non_streaming_payload,
    compute_anthropic_input_usage,
    record_anthropic_route_error,
    stream_anthropic_sse,
)
from .sticky_store import StickyChatStore
from .telemetry import GatewayTelemetry


def _anthropic_error_response(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    status_code: int = 400,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        {"type": "error", "error": {"type": error_type, "message": message}},
        status_code=status_code,
        headers=headers,
    )


def build_anthropic_routes(
    *,
    store: StickyChatStore,
    limiter: _ConcurrencyLimiter,
    telemetry: GatewayTelemetry,
    media_dir: Path,
    execute_gemini_stream: Callable[..., Awaitable[tuple[bool, str | None, int, AsyncIterator[tuple[str, Any]]]]],
    http_api_attr: Callable[[str, Any], Any],
    header_truthy: Callable[..., bool],
    resolve_temporary_chat: Callable[..., bool],
    chat_error: Callable[[Exception, bool], tuple[int, dict[str, Any], dict[str, str]]],
    base_headers: Callable[..., dict[str, str]],
    read_json_object: Callable[[Request, bool], Awaitable[tuple[Mapping[str, Any] | None, JSONResponse | None]]],
    time_mod_fn: Callable[[], Any],
) -> list[Route]:
    """Build Anthropic /v1/messages and /v1/messages/count_tokens routes."""

    async def count_tokens(request: Request) -> JSONResponse:
        body_map, err_resp = await read_json_object(request, True)
        if err_resp is not None or body_map is None:
            return err_resp or _anthropic_error_response("Expected JSON object")
        try:
            sys_text, msgs = _prepare_conversation(body_map)
        except ValueError as exc:
            return _anthropic_error_response(str(exc))
        tools, choice_mode = _extract_tools(body_map)
        effective_system = "\n\n".join(p for p in (sys_text, _format_tools_instructions(tools, choice_mode)) if p)
        total = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in msgs)
        return JSONResponse({"input_tokens": max(1, total)})

    async def anthropic_messages(request: Request) -> Response:
        body, err_resp = await read_json_object(request, True)
        if err_resp is not None or body is None:
            return err_resp or _anthropic_error_response("Expected JSON object")
        try:
            system_text, messages = _prepare_conversation(body)
        except ValueError as exc:
            return _anthropic_error_response(str(exc))
        if not messages:
            return _anthropic_error_response("messages must not be empty")
        tools, choice_mode = _extract_tools(body)
        tools_prompt = _format_tools_instructions(tools, choice_mode)
        effective_system = "\n\n".join(p for p in (system_text, tools_prompt) if p)
        allowed_tools = {t["name"] for t in tools}

        raw_out_cfg = body.get("output_config")
        raw_think_cfg = body.get("thinking")
        out_cfg: Mapping[str, Any] = raw_out_cfg if isinstance(raw_out_cfg, Mapping) else {}
        think_cfg: Mapping[str, Any] = raw_think_cfg if isinstance(raw_think_cfg, Mapping) else {}
        requested_model = str(body.get("model") or "gemini-4-helium")
        raw_max_val = body.get("max_tokens")
        raw_max_tokens = raw_max_val if (isinstance(raw_max_val, int) and not isinstance(raw_max_val, bool)) else None
        model, thinking_level = _resolve_model_and_thinking(
            requested_model,
            effort=str(out_cfg.get("effort") or "") or None,
            thinking_type=str(think_cfg.get("type") or "") or None,
            max_tokens=raw_max_tokens,
            has_tools=bool(tools),
        )
        one_shot = header_truthy(request, "X-Gemini-Temporary", "X-Gemini-One-Shot") or (
            not tools and isinstance(raw_max_tokens, int) and 0 < raw_max_tokens <= 128 and len(messages) == 1
        )
        temporary_chat = resolve_temporary_chat(request, one_shot=one_shot)
        base_url = str(request.base_url).rstrip("/")
        total_input_tokens = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
        exec_stream_fn = http_api_attr("_execute_gemini_stream", execute_gemini_stream)
        try:
            sticky_hit, chat_id, cached_tokens, events = await exec_stream_fn(
                store=store,
                limiter=limiter,
                endpoint="/v1/messages",
                model=model,
                thinking_level=thinking_level,
                effective_system=effective_system,
                messages=messages,
                allowed_tools=allowed_tools,
                media_dir=media_dir,
                base_url=base_url,
                one_shot=one_shot,
                temporary_chat=temporary_chat,
                telemetry=telemetry,
                is_disconnected=request.is_disconnected,
                require_tool_call=bool(
                    allowed_tools and choice_mode and (choice_mode == "any" or choice_mode.startswith("tool:"))
                ),
            )
        except Exception as err:
            code, error_body, err_hdrs = chat_error(err, True)
            record_anthropic_route_error(
                telemetry=telemetry,
                err=err,
                model=model,
                thinking_level=thinking_level,
                temporary_chat=temporary_chat,
                allowed_tools_count=len(allowed_tools),
                total_input_tokens=total_input_tokens,
                timestamp=time_mod_fn().time(),
            )
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)

        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        headers = base_headers(request_id=msg_id, sticky_hit=sticky_hit, chat_id=chat_id, temporary_chat=temporary_chat)
        anthropic_input_usage = compute_anthropic_input_usage(
            total_input_tokens=total_input_tokens,
            effective_system=effective_system,
            sticky_hit=sticky_hit,
            cached_tokens=cached_tokens,
            one_shot=one_shot,
        )

        if body.get("stream"):
            return StreamingResponse(
                stream_anthropic_sse(
                    events=events,
                    msg_id=msg_id,
                    requested_model=requested_model,
                    anthropic_input_usage=anthropic_input_usage,
                    http_api_attr=http_api_attr,
                    chat_error=chat_error,
                ),
                media_type="text/event-stream",
                headers=headers,
            )

        done_info: dict[str, Any] = {}
        thinking_buf: list[str] = []
        collect_fn = http_api_attr("_collect_events_with_disconnect", _collect_events_with_disconnect)
        try:
            for kind, payload in await collect_fn(events, is_disconnected=request.is_disconnected):
                if kind == "thinking":
                    thinking_buf.append(str(payload))
                elif kind == "done" and isinstance(payload, dict):
                    done_info = payload
        except asyncio.CancelledError:
            return _anthropic_error_response(
                "Client disconnected before completion.", error_type="client_cancelled", status_code=499
            )
        except Exception as err:
            code, error_body, err_hdrs = chat_error(err, True)
            if not getattr(events, "telemetry_recorded", False):
                record_anthropic_route_error(
                    telemetry=telemetry,
                    err=err,
                    model=model,
                    thinking_level=thinking_level,
                    temporary_chat=temporary_chat,
                    allowed_tools_count=len(allowed_tools),
                    total_input_tokens=total_input_tokens,
                    timestamp=time_mod_fn().time(),
                )
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)
        if done_info.get("chat_id"):
            headers["X-Gemini-Chat-Id"] = str(done_info["chat_id"])
        return JSONResponse(
            build_anthropic_non_streaming_payload(
                msg_id=msg_id,
                requested_model=requested_model,
                anthropic_input_usage=anthropic_input_usage,
                done_info=done_info,
                thinking_buf=thinking_buf,
            ),
            headers=headers,
        )

    return [
        Route("/v1/messages/count_tokens", count_tokens, methods=["POST"]),
        Route("/messages/count_tokens", count_tokens, methods=["POST"]),
        Route("/v1/messages", anthropic_messages, methods=["POST"]),
        Route("/messages", anthropic_messages, methods=["POST"]),
    ]
