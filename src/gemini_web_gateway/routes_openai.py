"""OpenAI Chat Completions endpoint (/v1/chat/completions)."""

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
    _estimate_tokens,
    _estimate_tool_call_tokens,
    _extract_tools,
    _format_tools_instructions,
    _openai_sse,
    _prepare_conversation,
    _resolve_model_and_thinking,
)
from .sticky_store import StickyChatStore
from .stream_filter import _iter_with_keepalive
from .telemetry import GatewayTelemetry, RequestRecord


def build_openai_routes(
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
    """Build OpenAI /v1/chat/completions route."""

    async def openai_chat_completions(request: Request) -> Response:
        body, err_resp = await read_json_object(request, False)
        if err_resp is not None or body is None:
            return err_resp or JSONResponse(
                {"error": {"message": "Expected JSON object", "type": "invalid_request_error"}}, status_code=400
            )
        try:
            system_text, messages = _prepare_conversation(body)
        except ValueError as exc:
            return JSONResponse({"error": {"message": str(exc), "type": "invalid_request_error"}}, status_code=400)
        if not messages:
            return JSONResponse(
                {"error": {"message": "messages must not be empty", "type": "invalid_request_error"}}, status_code=400
            )
        tools, choice_mode = _extract_tools(body)
        tools_prompt = _format_tools_instructions(tools, choice_mode)
        effective_system = "\n\n".join(p for p in (system_text, tools_prompt) if p)
        allowed_tools = {t["name"] for t in tools}

        requested_model = str(body.get("model") or "gemini-4-helium")
        raw_oai_max = body.get("max_completion_tokens")
        if not (isinstance(raw_oai_max, int) and not isinstance(raw_oai_max, bool)):
            raw_oai_fallback = body.get("max_tokens")
            raw_oai_max = (
                raw_oai_fallback
                if (isinstance(raw_oai_fallback, int) and not isinstance(raw_oai_fallback, bool))
                else None
            )
        model, thinking_level = _resolve_model_and_thinking(
            requested_model,
            effort=str(body.get("reasoning_effort") or "") or None,
            max_tokens=raw_oai_max,
            has_tools=bool(tools),
        )
        one_shot = header_truthy(request, "X-Gemini-Temporary", "X-Gemini-One-Shot") or (
            not tools and isinstance(raw_oai_max, int) and 0 < raw_oai_max <= 128 and len(messages) == 1
        )
        temporary_chat = resolve_temporary_chat(request, one_shot=one_shot)
        base_url = str(request.base_url).rstrip("/")
        prompt_tokens = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
        exec_stream_fn = http_api_attr("_execute_gemini_stream", execute_gemini_stream)
        try:
            sticky_hit, chat_id, cached_tokens, events = await exec_stream_fn(
                store=store,
                limiter=limiter,
                endpoint="/v1/chat/completions",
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
            code, error_body, err_hdrs = chat_error(err, False)
            status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=False)
            telemetry.record(
                RequestRecord(
                    id=f"req_{uuid.uuid4().hex[:12]}",
                    timestamp=time_mod_fn().time(),
                    endpoint="/v1/chat/completions",
                    model=model,
                    thinking_level=thinking_level,
                    transport="process_session"
                    if (process_session_enabled() and model in process_session_models())
                    else "stream_generate",
                    temporary=temporary_chat,
                    sticky_hit=False,
                    tools_count=len(allowed_tools),
                    tool_calls_count=0,
                    input_tokens_est=prompt_tokens,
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

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        headers = base_headers(request_id=req_id, sticky_hit=sticky_hit, chat_id=chat_id, temporary_chat=temporary_chat)
        created = int(time_mod_fn().time())
        stream_opts = body.get("stream_options")
        include_usage = isinstance(stream_opts, Mapping) and bool(stream_opts.get("include_usage"))
        cached_prompt_tokens = min(cached_tokens, prompt_tokens) if sticky_hit else 0

        if body.get("stream"):

            async def oai_sse() -> AsyncIterator[bytes]:
                try:
                    yield _openai_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": requested_model,
                            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                        }
                    )
                    tool_idx = 0
                    out_text = ""
                    reasoning_text = ""
                    tool_calls_est: list[tuple[str, str]] = []
                    keepalive_fn = http_api_attr("_iter_with_keepalive", _iter_with_keepalive)
                    async for kind, payload in keepalive_fn(events):
                        if kind == "keepalive":
                            yield b": keepalive\n\n"
                        elif kind == "thinking":
                            reasoning_text += str(payload)
                            yield _openai_sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": requested_model,
                                    "choices": [
                                        {"index": 0, "delta": {"reasoning_content": payload}, "finish_reason": None}
                                    ],
                                }
                            )
                        elif kind == "text":
                            out_text += str(payload)
                            yield _openai_sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": requested_model,
                                    "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                                }
                            )
                        elif kind == "tool_use":
                            args_str = json.dumps(payload["input"], ensure_ascii=False)
                            tool_calls_est.append((str(payload.get("name") or ""), args_str))
                            yield _openai_sse(
                                {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": requested_model,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {
                                                "tool_calls": [
                                                    {
                                                        "index": tool_idx,
                                                        "id": payload["id"],
                                                        "type": "function",
                                                        "function": {"name": payload["name"], "arguments": args_str},
                                                    }
                                                ],
                                            },
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                            )
                            tool_idx += 1
                    finish_reason = "tool_calls" if tool_idx > 0 else "stop"
                    yield _openai_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": requested_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        }
                    )
                    if include_usage:
                        reasoning_tokens = _estimate_tokens(reasoning_text)
                        comp_tokens = (
                            reasoning_tokens
                            + _estimate_tokens(out_text)
                            + sum(_estimate_tool_call_tokens(name, args_str) for name, args_str in tool_calls_est)
                        )
                        yield _openai_sse(
                            {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": requested_model,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": comp_tokens,
                                    "total_tokens": prompt_tokens + comp_tokens,
                                    "prompt_tokens_details": {"cached_tokens": cached_prompt_tokens},
                                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                                },
                            }
                        )
                    yield _openai_sse("[DONE]")
                except Exception as err:
                    _code, error_body, _hdrs = chat_error(err, False)
                    yield _openai_sse(error_body)
                    yield _openai_sse("[DONE]")
                finally:
                    with suppress(Exception):
                        await events.aclose()  # type: ignore[attr-defined]

            return StreamingResponse(oai_sse(), media_type="text/event-stream", headers=headers)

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
            return JSONResponse(
                {"error": {"type": "client_cancelled", "message": "Client disconnected before completion."}},
                status_code=499,
            )
        except Exception as err:
            code, error_body, err_hdrs = chat_error(err, False)
            if not getattr(events, "telemetry_recorded", False):
                status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=False)
                telemetry.record(
                    RequestRecord(
                        id=f"req_{uuid.uuid4().hex[:12]}",
                        timestamp=time_mod_fn().time(),
                        endpoint="/v1/chat/completions",
                        model=model,
                        thinking_level=thinking_level,
                        transport="process_session"
                        if (process_session_enabled() and model in process_session_models())
                        else "stream_generate",
                        temporary=temporary_chat,
                        sticky_hit=False,
                        tools_count=len(allowed_tools),
                        tool_calls_count=0,
                        input_tokens_est=prompt_tokens,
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
        final_text = str(done_info.get("text") or "")
        raw_done_tools = done_info.get("tool_calls")
        done_tools: list[dict[str, Any]] = raw_done_tools if isinstance(raw_done_tools, list) else []
        message: dict[str, Any] = {
            "role": "assistant",
            "content": final_text if (final_text or not done_tools) else None,
        }
        raw_thinking = done_info.get("thinking")
        thinking_text = str(raw_thinking) if raw_thinking else "".join(thinking_buf)
        reasoning_tokens = _estimate_tokens(thinking_text)
        if done_tools:
            serialized_tools: list[tuple[dict[str, Any], str]] = [
                (call, json.dumps(call.get("input", {}), ensure_ascii=False)) for call in done_tools
            ]
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": args_json},
                }
                for call, args_json in serialized_tools
            ]
            comp_tokens = (
                reasoning_tokens
                + _estimate_tokens(final_text)
                + sum(
                    _estimate_tool_call_tokens(str(call.get("name") or ""), args_json)
                    for call, args_json in serialized_tools
                )
            )
        else:
            comp_tokens = reasoning_tokens + _estimate_tokens(final_text)
        finish_reason = "tool_calls" if done_tools else "stop"
        return JSONResponse(
            {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": requested_model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tokens + comp_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_prompt_tokens},
                    "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
                },
            },
            headers=headers,
        )

    return [
        Route("/v1/chat/completions", openai_chat_completions, methods=["POST"]),
        Route("/chat/completions", openai_chat_completions, methods=["POST"]),
    ]
