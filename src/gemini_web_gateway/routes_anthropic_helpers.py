"""SSE encoding, usage calculation, and non-streaming response builders for Anthropic routes."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import suppress
import json
from typing import Any
import uuid

from gemini_web_core.services.process_session_transport import (
    process_session_enabled,
    process_session_models,
)

from .concurrency import _api_error_response_parts
from .protocol import (
    _anthropic_sse,
    _estimate_tokens,
    _estimate_tool_call_tokens,
)
from .stream_filter import _iter_with_keepalive
from .telemetry import GatewayTelemetry, RequestRecord


def compute_anthropic_input_usage(
    *,
    total_input_tokens: int,
    effective_system: str,
    sticky_hit: bool,
    cached_tokens: int,
    one_shot: bool,
) -> dict[str, int]:
    """Compute Anthropic input/cache usage breakdown for a request."""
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
    return {
        "input_tokens": uncached_input_tokens,
        "cache_creation_input_tokens": cache_creation_tokens,
        "cache_read_input_tokens": cache_read_tokens,
    }


def record_anthropic_route_error(
    *,
    telemetry: GatewayTelemetry,
    err: Exception,
    model: str,
    thinking_level: str,
    temporary_chat: bool,
    allowed_tools_count: int,
    total_input_tokens: int,
    timestamp: float,
) -> None:
    """Record a failed /v1/messages attempt in gateway telemetry."""
    status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=True)
    telemetry.record(
        RequestRecord(
            id=f"req_{uuid.uuid4().hex[:12]}",
            timestamp=timestamp,
            endpoint="/v1/messages",
            model=model,
            thinking_level=thinking_level,
            transport="process_session"
            if (process_session_enabled() and model in process_session_models())
            else "stream_generate",
            temporary=temporary_chat,
            sticky_hit=False,
            tools_count=allowed_tools_count,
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


async def stream_anthropic_sse(
    *,
    events: AsyncIterator[tuple[str, Any]],
    msg_id: str,
    requested_model: str,
    anthropic_input_usage: dict[str, int],
    http_api_attr: Callable[[str, Any], Any],
    chat_error: Callable[[Exception, bool], tuple[int, dict[str, Any], dict[str, str]]],
) -> AsyncIterator[bytes]:
    """Translate normalized gateway stream events into Anthropic SSE frames."""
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
                    yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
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
                    yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                    thinking_open = False
                    block_idx += 1
                if text_open:
                    yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": text_idx})
                    text_open = False
                    block_idx += 1
                tool_idx = block_idx
                block_idx += 1
                tool_count += 1
                args_json = json.dumps(payload["input"], ensure_ascii=False)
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
                yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": tool_idx})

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


def build_anthropic_non_streaming_payload(
    *,
    msg_id: str,
    requested_model: str,
    anthropic_input_usage: dict[str, int],
    done_info: dict[str, Any],
    thinking_buf: list[str],
) -> dict[str, Any]:
    """Build a non-streaming Anthropic Messages JSON response body."""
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
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {**anthropic_input_usage, "output_tokens": out_tokens},
    }
