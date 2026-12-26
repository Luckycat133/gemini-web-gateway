"""OpenAI Responses API endpoint (/v1/responses and /responses)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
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
    _format_tools_instructions,
    _resolve_model_and_thinking,
)
from .responses_protocol import (
    _build_responses_output,
    _extract_custom_tool_names,
    _extract_reasoning_effort,
    _extract_responses_tools,
    _format_custom_tool_input_str,
    _format_tool_args_str,
    _parse_responses_input,
)
from .responses_stream import _responses_sse, stream_responses_sse
from .sticky_store import StickyChatStore
from .telemetry import GatewayTelemetry, RequestRecord

__all__ = [
    "_build_responses_output",
    "_extract_reasoning_effort",
    "_extract_responses_tools",
    "_parse_responses_input",
    "_responses_sse",
    "build_responses_routes",
]


def build_responses_routes(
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
    """Build OpenAI /v1/responses and /responses routes."""

    async def responses_create(request: Request) -> Response:
        body, err_resp = await read_json_object(request, False)
        if err_resp is not None or body is None:
            return err_resp or JSONResponse(
                {"error": {"message": "Expected JSON object", "type": "invalid_request_error"}},
                status_code=400,
            )
        try:
            system_text, messages = _parse_responses_input(body)
        except ValueError as exc:
            return JSONResponse(
                {"error": {"message": str(exc), "type": "invalid_request_error"}},
                status_code=400,
            )
        if not messages:
            return JSONResponse(
                {"error": {"message": "input must not be empty", "type": "invalid_request_error"}},
                status_code=400,
            )

        tools, choice_mode = _extract_responses_tools(body)
        tools_prompt = _format_tools_instructions(tools, choice_mode)
        effective_system = "\n\n".join(p for p in (system_text, tools_prompt) if p)
        allowed_tools = {t["name"] for t in tools}

        requested_model = str(body.get("model") or "gemini-4-helium")
        raw_max = body.get("max_output_tokens")
        max_output_tokens = raw_max if (isinstance(raw_max, int) and not isinstance(raw_max, bool)) else None
        effort = _extract_reasoning_effort(body)
        model, thinking_level = _resolve_model_and_thinking(
            requested_model,
            effort=effort,
            max_tokens=max_output_tokens,
            has_tools=bool(tools),
        )

        one_shot = (
            header_truthy(request, "X-Gemini-Temporary", "X-Gemini-One-Shot")
            or (not tools and isinstance(max_output_tokens, int) and 0 < max_output_tokens <= 128 and len(messages) == 1)
        )
        temporary_chat = resolve_temporary_chat(request, one_shot=one_shot)
        base_url = str(request.base_url).rstrip("/")
        prompt_tokens = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
        exec_stream_fn = http_api_attr("_execute_gemini_stream", execute_gemini_stream)

        def _record_error_telemetry(err: Exception) -> None:
            status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=False)
            telemetry.record(
                RequestRecord(
                    id=f"req_{uuid.uuid4().hex[:12]}",
                    timestamp=time_mod_fn().time(),
                    endpoint="/v1/responses",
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

        try:
            sticky_hit, chat_id, cached_tokens, events = await exec_stream_fn(
                store=store,
                limiter=limiter,
                endpoint="/v1/responses",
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
            _record_error_telemetry(err)
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)

        resp_id = f"resp_{uuid.uuid4().hex[:24]}"
        headers = base_headers(
            request_id=resp_id,
            sticky_hit=sticky_hit,
            chat_id=chat_id,
            temporary_chat=temporary_chat,
        )
        created_at = int(time_mod_fn().time())
        cached_input_tokens = min(cached_tokens, prompt_tokens) if sticky_hit else 0

        if body.get("stream"):
            custom_tool_names = _extract_custom_tool_names(body)
            return StreamingResponse(
                stream_responses_sse(
                    events=events,
                    resp_id=resp_id,
                    created_at=created_at,
                    requested_model=requested_model,
                    prompt_tokens=prompt_tokens,
                    cached_input_tokens=cached_input_tokens,
                    http_api_attr=http_api_attr,
                    chat_error=chat_error,
                    record_error_telemetry=_record_error_telemetry,
                    custom_tool_names=custom_tool_names,
                ),
                media_type="text/event-stream",
                headers=headers,
            )

        done_info: dict[str, Any] = {}
        thinking_buf: list[str] = []
        collect_fn = http_api_attr("_collect_events_with_disconnect", _collect_events_with_disconnect)
        try:
            for kind, payload in await collect_fn(
                events, is_disconnected=request.is_disconnected
            ):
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
                _record_error_telemetry(err)
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)

        if done_info.get("chat_id"):
            headers["X-Gemini-Chat-Id"] = str(done_info["chat_id"])
        final_text = str(done_info.get("text") or "")
        thinking_text = str(done_info.get("thinking") or "") or "".join(thinking_buf)
        raw_done_tools = done_info.get("tool_calls")
        done_tools: list[dict[str, Any]] = raw_done_tools if isinstance(raw_done_tools, list) else []
        custom_tool_names = _extract_custom_tool_names(body)
        output = _build_responses_output(
            text=final_text,
            thinking=thinking_text,
            tool_calls=done_tools,
            custom_tool_names=custom_tool_names,
        )
        reasoning_tokens = _estimate_tokens(thinking_text)
        output_tokens = (
            reasoning_tokens
            + _estimate_tokens(final_text)
            + sum(
                _estimate_tool_call_tokens(
                    str(call.get("name") or ""),
                    _format_custom_tool_input_str(call.get("input", {}))
                    if str(call.get("name") or "") in custom_tool_names
                    else _format_tool_args_str(call.get("input", {})),
                )
                for call in done_tools
            )
        )
        return JSONResponse(
            {
                "id": resp_id,
                "object": "response",
                "created_at": created_at,
                "status": "completed",
                "model": requested_model,
                "output": output,
                "output_text": final_text,
                "usage": {
                    "input_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": prompt_tokens + output_tokens,
                    "input_tokens_details": {"cached_tokens": cached_input_tokens},
                    "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
                },
            },
            headers=headers,
        )

    return [
        Route("/v1/responses", responses_create, methods=["POST"]),
        Route("/responses", responses_create, methods=["POST"]),
    ]
