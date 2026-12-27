"""Anthropic Messages and token counting endpoints (/v1/messages, /v1/messages/count_tokens)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import suppress
import json
from pathlib import Path
from typing import Any
import uuid

from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from gemini_web_core.services.process_session_transport import (
    process_session_enabled,
    process_session_models,
)

from .concurrency import (
    _ConcurrencyLimiter,
    _api_error_response_parts,
    _collect_events_with_disconnect,
)
from .protocol import (
    _anthropic_sse,
    _estimate_tokens,
    _estimate_tool_call_tokens,
    _extract_tools,
    _format_tools_instructions,
    _prepare_conversation,
    _resolve_model_and_thinking,
)
from .sticky_store import StickyChatStore
from .stream_filter import _iter_with_keepalive
from .telemetry import GatewayTelemetry, RequestRecord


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
            )
        except Exception as err:
            code, error_body, err_hdrs = chat_error(err, True)
            status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=True)
            telemetry.record(
                RequestRecord(
                    id=f"req_{uuid.uuid4().hex[:12]}",
                    timestamp=time_mod_fn().time(),
                    endpoint="/v1/messages",
                    model=model,
                    thinking_level=thinking_level,
                    transport="process_session"
                    if (process_session_enabled() and model in process_session_models())
                    else "stream_generate",
                    temporary=temporary_chat,
                    sticky_hit=False,
                    tools_count=len(allowed_tools),
                    tool_calls_count=0,
                    input_tokens_est=total_input_tokens,
                    output_tokens_est=0,
                    cached_tokens_est=0,
                    wait_ms=0,
                    elapsed_ms=0,
                    status="error",
                    error_type=err_type,
                    error_code=str(status_code),
                )
            )
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)

        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        headers = base_headers(request_id=msg_id, sticky_hit=sticky_hit, chat_id=chat_id, temporary_chat=temporary_chat)
        if sticky_hit:
            cache_read_tokens = min(cached_tokens, max(0, total_input_tokens - 1))
            cache_creation_tokens = 0
            uncached_input_tokens = max(1, total_input_tokens - cache_read_tokens)
        elif not one_shot:
            cache_read_tokens = 0
            cache_creation_tokens = min(_estimate_tokens(effective_system), max(0, total_input_tokens - 1))
            uncached_input_tokens = max(1, total_input_tokens - cache_creation_tokens)
        else:
            cache_read_tokens = 0
            cache_creation_tokens = 0
            uncached_input_tokens = max(1, total_input_tokens)
        anthropic_input_usage = {
            "input_tokens": uncached_input_tokens,
            "cache_creation_input_tokens": cache_creation_tokens,
            "cache_read_input_tokens": cache_read_tokens,
        }

        if body.get("stream"):

            async def sse_gen() -> AsyncIterator[bytes]:
                try:
                    yield _anthropic_sse(
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "model": requested_model,
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {**anthropic_input_usage, "output_tokens": 0},
                            },
                        },
                    )
                    block_idx = 0
                    thinking_open = False
                    text_open = False
                    text_idx = 0
                    out_text = ""
                    tool_count = 0
                    tool_arg_chars = 0
                    thinking_tokens = 0
                    tool_tokens = 0
                    keepalive_fn = http_api_attr("_iter_with_keepalive", _iter_with_keepalive)
                    async for kind, payload in keepalive_fn(events):
                        if kind == "keepalive":
                            yield _anthropic_sse("ping", {"type": "ping"})
                        elif kind == "thinking":
                            if not thinking_open:
                                thinking_open = True
                                yield _anthropic_sse(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": block_idx,
                                        "content_block": {"type": "thinking", "thinking": ""},
                                    },
                                )
                            thinking_tokens += _estimate_tokens(str(payload))
                            yield _anthropic_sse(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {"type": "thinking_delta", "thinking": payload},
                                },
                            )
                        elif kind == "text":
                            if thinking_open:
                                yield _anthropic_sse(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": block_idx,
                                        "delta": {"type": "signature_delta", "signature": "gemini-web"},
                                    },
                                )
                                yield _anthropic_sse(
                                    "content_block_stop", {"type": "content_block_stop", "index": block_idx}
                                )
                                thinking_open = False
                                block_idx += 1
                            if not text_open:
                                text_open = True
                                text_idx = block_idx
                                yield _anthropic_sse(
                                    "content_block_start",
                                    {
                                        "type": "content_block_start",
                                        "index": text_idx,
                                        "content_block": {"type": "text", "text": ""},
                                    },
                                )
                            out_text += str(payload)
                            yield _anthropic_sse(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": text_idx,
                                    "delta": {"type": "text_delta", "text": payload},
                                },
                            )
                        elif kind == "tool_use":
                            if thinking_open:
                                yield _anthropic_sse(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": block_idx,
                                        "delta": {"type": "signature_delta", "signature": "gemini-web"},
                                    },
                                )
                                yield _anthropic_sse(
                                    "content_block_stop", {"type": "content_block_stop", "index": block_idx}
                                )
                                thinking_open = False
                                block_idx += 1
                            if text_open:
                                yield _anthropic_sse(
                                    "content_block_stop", {"type": "content_block_stop", "index": text_idx}
                                )
                                text_open = False
                                block_idx += 1
                            tool_idx = block_idx
                            block_idx += 1
                            tool_count += 1
                            args_json = json.dumps(payload["input"], ensure_ascii=False)
                            tool_arg_chars += len(args_json)
                            tool_tokens += _estimate_tool_call_tokens(str(payload.get("name") or ""), args_json)
                            yield _anthropic_sse(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": tool_idx,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": payload["id"],
                                        "name": payload["name"],
                                        "input": {},
                                    },
                                },
                            )
                            yield _anthropic_sse(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": tool_idx,
                                    "delta": {"type": "input_json_delta", "partial_json": args_json},
                                },
                            )
                            yield _anthropic_sse(
                                "content_block_stop", {"type": "content_block_stop", "index": tool_idx}
                            )

                    if thinking_open:
                        yield _anthropic_sse(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {"type": "signature_delta", "signature": "gemini-web"},
                            },
                        )
                        yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                        block_idx += 1
                    if not text_open and not out_text and tool_count == 0:
                        yield _anthropic_sse(
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": block_idx,
                                "content_block": {"type": "text", "text": ""},
                            },
                        )
                        text_open = True
                        text_idx = block_idx
                    if text_open:
                        yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": text_idx})
                    stop_reason = "tool_use" if tool_count > 0 else "end_turn"
                    total_out_tokens = thinking_tokens + _estimate_tokens(out_text) + tool_tokens
                    yield _anthropic_sse(
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                            "usage": {"output_tokens": total_out_tokens},
                        },
                    )
                    yield _anthropic_sse("message_stop", {"type": "message_stop"})
                except Exception as err:
                    _code, error_body, _hdrs = chat_error(err, True)
                    yield _anthropic_sse("error", error_body)
                finally:
                    with suppress(Exception):
                        await events.aclose()  # type: ignore[attr-defined]

            return StreamingResponse(sse_gen(), media_type="text/event-stream", headers=headers)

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
                status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=True)
                telemetry.record(
                    RequestRecord(
                        id=f"req_{uuid.uuid4().hex[:12]}",
                        timestamp=time_mod_fn().time(),
                        endpoint="/v1/messages",
                        model=model,
                        thinking_level=thinking_level,
                        transport="process_session"
                        if (process_session_enabled() and model in process_session_models())
                        else "stream_generate",
                        temporary=temporary_chat,
                        sticky_hit=False,
                        tools_count=len(allowed_tools),
                        tool_calls_count=0,
                        input_tokens_est=total_input_tokens,
                        output_tokens_est=0,
                        cached_tokens_est=0,
                        wait_ms=0,
                        elapsed_ms=0,
                        status="error",
                        error_type=err_type,
                        error_code=str(status_code),
                    )
                )
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)
        if done_info.get("chat_id"):
            headers["X-Gemini-Chat-Id"] = str(done_info["chat_id"])
        content_blocks: list[dict[str, Any]] = []
        if thinking_buf:
            content_blocks.append({"type": "thinking", "thinking": "".join(thinking_buf), "signature": "gemini-web"})
        final_text = str(done_info.get("text") or "")
        raw_done_tools = done_info.get("tool_calls")
        done_tools: list[dict[str, Any]] = raw_done_tools if isinstance(raw_done_tools, list) else []
        raw_done_blocks = done_info.get("blocks")
        done_tool_calls: list[tuple[str, str]] = []
        if isinstance(raw_done_blocks, list) and raw_done_blocks:
            content_blocks.extend(raw_done_blocks)
            for block in raw_done_blocks:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    done_tool_calls.append(
                        (
                            str(block.get("name") or ""),
                            json.dumps(block.get("input", {}), ensure_ascii=False),
                        )
                    )
        else:
            if final_text or not done_tools:
                content_blocks.append({"type": "text", "text": final_text})
            for call in done_tools:
                content_blocks.append(
                    {
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": call["input"],
                    }
                )
                done_tool_calls.append(
                    (
                        str(call.get("name") or ""),
                        json.dumps(call["input"], ensure_ascii=False),
                    )
                )
        stop_reason = "tool_use" if done_tools else "end_turn"
        thinking_text = "".join(thinking_buf)
        out_tokens = (
            _estimate_tokens(thinking_text)
            + _estimate_tokens(final_text)
            + sum(_estimate_tool_call_tokens(name, args_json) for name, args_json in done_tool_calls)
        )
        return JSONResponse(
            {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": requested_model,
                "content": content_blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {**anthropic_input_usage, "output_tokens": out_tokens},
            },
            headers=headers,
        )

    return [
        Route("/v1/messages/count_tokens", count_tokens, methods=["POST"]),
        Route("/messages/count_tokens", count_tokens, methods=["POST"]),
        Route("/v1/messages", anthropic_messages, methods=["POST"]),
        Route("/messages", anthropic_messages, methods=["POST"]),
    ]
