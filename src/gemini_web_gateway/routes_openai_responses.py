"""OpenAI Responses API endpoint (/v1/responses) for Codex CLI/App compatibility."""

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
from .models_catalog import build_live_advertised_models
from .protocol import (
    _estimate_tokens,
    _estimate_tool_call_tokens,
    _extract_tools,
    _format_tools_instructions,
    _prepare_conversation,
    _resolve_model_and_thinking,
)
from .routes_gateway import _peek_initialized_client
from .sticky_store import StickyChatStore
from .stream_filter import _iter_with_keepalive
from .telemetry import GatewayTelemetry, RequestRecord

_CODEX_EFFORT_DESCRIPTIONS: dict[str, str] = {
    "low": "Fast responses with lighter reasoning",
    "medium": "Balanced reasoning depth and speed",
    "high": "Extra high reasoning depth for complex problems",
}


def _build_codex_model_catalog(raw_models: list[dict[str, Any]]) -> dict[str, Any]:
    """Convert gateway advertised models into Codex's model_catalog_url schema."""
    entries: list[dict[str, Any]] = []
    # Prefer neon first as Codex's coding default when available.
    ordered = sorted(
        raw_models,
        key=lambda m: (
            {"gemini-4-neon": 0, "gemini-4-carbon": 1, "gemini-4-helium": 2, "gemini-4-auto": 3}.get(
                str(m.get("id") or ""), 99
            ),
            str(m.get("id") or ""),
        ),
    )
    for idx, item in enumerate(ordered, start=1):
        slug = str(item.get("id") or "").strip()
        if not slug:
            continue
        display_name = str(item.get("name") or slug)
        efforts = [
            str(e).strip().lower()
            for e in (item.get("effort_levels") or ["low", "medium", "high"])
            if str(e).strip()
        ]
        if not efforts:
            efforts = ["low", "medium", "high"]
        default_effort = (
            "medium" if "medium" in efforts else ("low" if "low" in efforts else efforts[0])
        )
        ctx = int(item.get("context_length") or 1048576)
        entries.append({
            "slug": slug,
            "display_name": display_name,
            "description": f"{display_name} via local Gemini Web Studio gateway.",
            "default_reasoning_level": default_effort,
            "supported_reasoning_levels": [
                {"effort": e, "description": _CODEX_EFFORT_DESCRIPTIONS.get(e, f"{e} reasoning")}
                for e in efforts
            ],
            "shell_type": "shell_command",
            "visibility": "list",
            "minimal_client_version": "0.144.0",
            "supported_in_api": True,
            "priority": idx,
            "input_modalities": ["text"],
            "supports_image_detail_original": False,
            "supports_parallel_tool_calls": True,
            "supports_reasoning_summaries": True,
            "supports_search_tool": True,
            "include_skills_usage_instructions": True,
            "include_plugin_usage_instructions": True,
            "include_apps_usage_instructions": True,
            "multi_agent_version": "v2",
            "reasoning_summary_format": "experimental",
            "default_reasoning_summary": "none",
            "support_verbosity": True,
            "default_verbosity": "low",
            "apply_patch_tool_type": "freeform",
            "web_search_tool_type": "text",
            "truncation_policy": {"mode": "tokens", "limit": 10000},
            "context_window": ctx,
            "max_context_window": ctx,
            "effective_context_window_percent": 95,
            "base_instructions": (
                "You are Codex, a coding agent running inside the user's workspace. "
                "Use the available tools directly to inspect, edit, and verify files before reporting completion."
            ),
            "experimental_supported_tools": [],
        })
    return {"models": entries}


def _responses_sse(event_name: str, payload: Mapping[str, Any]) -> bytes:
    """Format one OpenAI Responses API Server-Sent Event frame."""
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def _extract_responses_content_parts(content: Any) -> str | list[dict[str, Any]]:
    """Normalize Responses API content field into Chat Completions content."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    parts: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
            continue
        if not isinstance(item, Mapping):
            continue
        itype = str(item.get("type") or "")
        if itype in {"input_text", "output_text", "text", "summary_text"}:
            parts.append({"type": "text", "text": str(item.get("text") or "")})
        elif itype in {"input_image", "image_url"}:
            url = item.get("image_url")
            if isinstance(url, str) and url:
                parts.append({"type": "image_url", "image_url": {"url": url}})
            elif isinstance(url, Mapping) and url.get("url"):
                parts.append({"type": "image_url", "image_url": {"url": str(url["url"])}})
    if not parts:
        return ""
    if all(p.get("type") == "text" for p in parts):
        return "".join(str(p.get("text") or "") for p in parts)
    return parts


def _normalize_tool_output(output: Any) -> str:
    """Convert Responses API function_call_output/custom_tool_call_output to string."""
    if isinstance(output, str):
        return output
    if isinstance(output, list):
        chunks: list[str] = []
        for item in output:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, Mapping):
                if item.get("text") is not None:
                    chunks.append(str(item["text"]))
                else:
                    chunks.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(chunks)
    if output is None:
        return ""
    return json.dumps(output, ensure_ascii=False)


def _responses_body_to_chat_body(body: Mapping[str, Any]) -> dict[str, Any]:
    """Translate an OpenAI Responses API request into an internal Chat Completions body."""
    messages: list[dict[str, Any]] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})

    pending_tool_calls: list[dict[str, Any]] = []

    def flush_tool_calls() -> None:
        nonlocal pending_tool_calls
        if pending_tool_calls:
            if messages and messages[-1].get("role") == "assistant" and not messages[-1].get("tool_calls"):
                messages[-1]["tool_calls"] = list(pending_tool_calls)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": list(pending_tool_calls)})
            pending_tool_calls = []

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                flush_tool_calls()
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, Mapping):
                continue
            itype = str(item.get("type") or "")
            if itype == "reasoning":
                continue
            if itype in {"function_call", "custom_tool_call"}:
                call_id = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                name = str(item.get("name") or "")
                raw_args = item.get("arguments") if itype == "function_call" else item.get("input")
                if isinstance(raw_args, str):
                    args_str = raw_args
                elif raw_args is None:
                    args_str = "{}"
                else:
                    args_str = json.dumps(raw_args, ensure_ascii=False)
                if itype == "custom_tool_call":
                    args_str = json.dumps({"input": raw_args if isinstance(raw_args, str) else args_str}, ensure_ascii=False)
                if name:
                    pending_tool_calls.append({
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    })
                continue
            if itype in {"function_call_output", "custom_tool_call_output"}:
                flush_tool_calls()
                call_id = str(item.get("call_id") or item.get("id") or "")
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _normalize_tool_output(item.get("output")),
                })
                continue
            flush_tool_calls()
            role = str(item.get("role") or "user")
            if role == "developer":
                role = "system"
            if role not in {"system", "user", "assistant", "tool"}:
                role = "user"
            content = _extract_responses_content_parts(item.get("content"))
            messages.append({"role": role, "content": content})
        flush_tool_calls()

    chat_tools: list[dict[str, Any]] = []
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list):
        for tool in raw_tools:
            if not isinstance(tool, Mapping):
                continue
            ttype = str(tool.get("type") or "")
            if ttype == "function":
                if isinstance(tool.get("function"), Mapping):
                    chat_tools.append(dict(tool))
                elif tool.get("name"):
                    chat_tools.append({
                        "type": "function",
                        "function": {
                            "name": str(tool["name"]),
                            "description": str(tool.get("description") or ""),
                            "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
                        },
                    })
            elif ttype == "custom" and tool.get("name"):
                chat_tools.append({
                    "type": "function",
                    "function": {
                        "name": str(tool["name"]),
                        "description": str(tool.get("description") or ""),
                        "parameters": {
                            "type": "object",
                            "properties": {"input": {"type": "string"}},
                            "required": ["input"],
                        },
                    },
                })

    chat_body: dict[str, Any] = {
        "model": body.get("model") or "gemini-4-neon",
        "messages": messages,
    }
    if chat_tools:
        chat_body["tools"] = chat_tools
    if body.get("tool_choice") is not None:
        chat_body["tool_choice"] = body["tool_choice"]
    reasoning = body.get("reasoning")
    if isinstance(reasoning, Mapping) and reasoning.get("effort"):
        chat_body["reasoning_effort"] = str(reasoning["effort"])
    max_out = body.get("max_output_tokens")
    if isinstance(max_out, int) and not isinstance(max_out, bool):
        chat_body["max_completion_tokens"] = max_out
    return chat_body


def _build_response_object(
    *,
    resp_id: str,
    created: int,
    model: str,
    status: str,
    output: list[dict[str, Any]],
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": status,
        "model": model,
        "output": output,
    }
    if usage is not None:
        obj["usage"] = usage
    return obj


def _make_usage(prompt_tokens: int, output_tokens: int, cached_tokens: int, reasoning_tokens: int) -> dict[str, Any]:
    return {
        "input_tokens": prompt_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens},
        "output_tokens": output_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "total_tokens": prompt_tokens + output_tokens,
    }


def build_openai_responses_routes(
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
    """Build OpenAI /v1/responses route backed by the gateway stream engine."""

    async def openai_responses(request: Request) -> Response:
        body, err_resp = await read_json_object(request, False)
        if err_resp is not None or body is None:
            return err_resp or JSONResponse({"error": {"message": "Expected JSON object", "type": "invalid_request_error"}}, status_code=400)

        custom_tool_names: set[str] = set()
        raw_tools = body.get("tools")
        if isinstance(raw_tools, list):
            for t in raw_tools:
                if isinstance(t, Mapping) and str(t.get("type") or "") == "custom" and t.get("name"):
                    custom_tool_names.add(str(t["name"]))

        chat_body = _responses_body_to_chat_body(body)
        try:
            system_text, messages = _prepare_conversation(chat_body)
        except ValueError as exc:
            return JSONResponse({"error": {"message": str(exc), "type": "invalid_request_error"}}, status_code=400)
        if not messages:
            return JSONResponse({"error": {"message": "input must not be empty", "type": "invalid_request_error"}}, status_code=400)

        tools, choice_mode = _extract_tools(chat_body)
        tools_prompt = _format_tools_instructions(tools, choice_mode)
        effective_system = "\n\n".join(p for p in (system_text, tools_prompt) if p)
        allowed_tools = {t["name"] for t in tools}

        requested_model = str(chat_body.get("model") or "gemini-4-neon")
        raw_max = chat_body.get("max_completion_tokens")
        model, thinking_level = _resolve_model_and_thinking(
            requested_model,
            effort=str(chat_body.get("reasoning_effort") or "") or None,
            max_tokens=raw_max if isinstance(raw_max, int) else None,
            has_tools=bool(tools),
        )
        one_shot = (
            header_truthy(request, "X-Gemini-Temporary", "X-Gemini-One-Shot")
            or (not tools and isinstance(raw_max, int) and 0 < raw_max <= 128 and len(messages) == 1)
        )
        temporary_chat = resolve_temporary_chat(request, one_shot=one_shot)
        base_url = str(request.base_url).rstrip("/")
        prompt_tokens = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
        exec_stream_fn = http_api_attr("_execute_gemini_stream", execute_gemini_stream)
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
            )
        except Exception as err:
            code, error_body, err_hdrs = chat_error(err, False)
            status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=False)
            telemetry.record(
                RequestRecord(
                    id=f"req_{uuid.uuid4().hex[:12]}",
                    timestamp=time_mod_fn().time(),
                    endpoint="/v1/responses",
                    model=model,
                    thinking_level=thinking_level,
                    transport="process_session" if (process_session_enabled() and model in process_session_models()) else "stream_generate",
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

        resp_id = f"resp_{uuid.uuid4().hex[:24]}"
        headers = base_headers(request_id=resp_id, sticky_hit=sticky_hit, chat_id=chat_id, temporary_chat=temporary_chat)
        created = int(time_mod_fn().time())
        cached_prompt_tokens = min(cached_tokens, prompt_tokens) if sticky_hit else 0

        def format_tool_output_item(item_id: str, call_id: str, name: str, raw_input_obj: Any) -> dict[str, Any]:
            if name in custom_tool_names:
                val = raw_input_obj.get("input", "") if isinstance(raw_input_obj, Mapping) else str(raw_input_obj)
                return {
                    "id": item_id,
                    "type": "custom_tool_call",
                    "status": "completed",
                    "call_id": call_id,
                    "name": name,
                    "input": val if isinstance(val, str) else json.dumps(val, ensure_ascii=False),
                }
            return {
                "id": item_id,
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": name,
                "arguments": json.dumps(raw_input_obj, ensure_ascii=False),
            }

        if body.get("stream"):
            async def responses_sse_stream() -> AsyncIterator[bytes]:
                seq = 0
                output_items: list[dict[str, Any]] = []
                msg_item_id = f"msg_{uuid.uuid4().hex[:20]}"
                msg_output_index: int | None = None
                out_text = ""
                thinking_parts: list[str] = []
                tool_out_tokens = 0

                def next_seq() -> int:
                    nonlocal seq
                    s = seq
                    seq += 1
                    return s

                try:
                    yield _responses_sse(
                        "response.created",
                        {
                            "type": "response.created",
                            "sequence_number": next_seq(),
                            "response": _build_response_object(
                                resp_id=resp_id, created=created, model=requested_model, status="in_progress", output=[]
                            ),
                        },
                    )
                    yield _responses_sse(
                        "response.in_progress",
                        {
                            "type": "response.in_progress",
                            "sequence_number": next_seq(),
                            "response": _build_response_object(
                                resp_id=resp_id, created=created, model=requested_model, status="in_progress", output=[]
                            ),
                        },
                    )

                    keepalive_fn = http_api_attr("_iter_with_keepalive", _iter_with_keepalive)
                    async for kind, payload in keepalive_fn(events):
                        if kind == "keepalive":
                            yield b": keepalive\n\n"
                        elif kind == "thinking":
                            thinking_parts.append(str(payload))
                        elif kind == "text":
                            delta_text = str(payload)
                            if msg_output_index is None:
                                msg_output_index = len(output_items)
                                output_items.append({
                                    "id": msg_item_id,
                                    "type": "message",
                                    "status": "in_progress",
                                    "role": "assistant",
                                    "content": [],
                                })
                                yield _responses_sse(
                                    "response.output_item.added",
                                    {
                                        "type": "response.output_item.added",
                                        "sequence_number": next_seq(),
                                        "output_index": msg_output_index,
                                        "item": output_items[msg_output_index],
                                    },
                                )
                                yield _responses_sse(
                                    "response.content_part.added",
                                    {
                                        "type": "response.content_part.added",
                                        "sequence_number": next_seq(),
                                        "item_id": msg_item_id,
                                        "output_index": msg_output_index,
                                        "content_index": 0,
                                        "part": {"type": "output_text", "text": "", "annotations": []},
                                    },
                                )
                            out_text += delta_text
                            yield _responses_sse(
                                "response.output_text.delta",
                                {
                                    "type": "response.output_text.delta",
                                    "sequence_number": next_seq(),
                                    "item_id": msg_item_id,
                                    "output_index": msg_output_index,
                                    "content_index": 0,
                                    "delta": delta_text,
                                },
                            )
                        elif kind == "tool_use":
                            call_id = str(payload["id"])
                            name = str(payload["name"])
                            raw_in = payload["input"]
                            fc_id = f"fc_{uuid.uuid4().hex[:20]}"
                            fc_idx = len(output_items)
                            completed_item = format_tool_output_item(fc_id, call_id, name, raw_in)
                            is_custom = completed_item["type"] == "custom_tool_call"
                            args_text = completed_item["input"] if is_custom else completed_item["arguments"]
                            tool_out_tokens += _estimate_tool_call_tokens(name, args_text)

                            in_progress_item = dict(completed_item)
                            in_progress_item["status"] = "in_progress"
                            if is_custom:
                                in_progress_item["input"] = ""
                            else:
                                in_progress_item["arguments"] = ""
                            output_items.append(completed_item)

                            yield _responses_sse(
                                "response.output_item.added",
                                {
                                    "type": "response.output_item.added",
                                    "sequence_number": next_seq(),
                                    "output_index": fc_idx,
                                    "item": in_progress_item,
                                },
                            )
                            if is_custom:
                                yield _responses_sse(
                                    "response.custom_tool_call_input.delta",
                                    {
                                        "type": "response.custom_tool_call_input.delta",
                                        "sequence_number": next_seq(),
                                        "item_id": fc_id,
                                        "output_index": fc_idx,
                                        "delta": args_text,
                                    },
                                )
                                yield _responses_sse(
                                    "response.custom_tool_call_input.done",
                                    {
                                        "type": "response.custom_tool_call_input.done",
                                        "sequence_number": next_seq(),
                                        "item_id": fc_id,
                                        "output_index": fc_idx,
                                        "input": args_text,
                                    },
                                )
                            else:
                                yield _responses_sse(
                                    "response.function_call_arguments.delta",
                                    {
                                        "type": "response.function_call_arguments.delta",
                                        "sequence_number": next_seq(),
                                        "item_id": fc_id,
                                        "output_index": fc_idx,
                                        "delta": args_text,
                                    },
                                )
                                yield _responses_sse(
                                    "response.function_call_arguments.done",
                                    {
                                        "type": "response.function_call_arguments.done",
                                        "sequence_number": next_seq(),
                                        "item_id": fc_id,
                                        "output_index": fc_idx,
                                        "arguments": args_text,
                                    },
                                )
                            yield _responses_sse(
                                "response.output_item.done",
                                {
                                    "type": "response.output_item.done",
                                    "sequence_number": next_seq(),
                                    "output_index": fc_idx,
                                    "item": completed_item,
                                },
                            )

                    if msg_output_index is not None:
                        part_done = {"type": "output_text", "text": out_text, "annotations": []}
                        msg_done = {
                            "id": msg_item_id,
                            "type": "message",
                            "status": "completed",
                            "role": "assistant",
                            "content": [part_done],
                        }
                        output_items[msg_output_index] = msg_done
                        yield _responses_sse(
                            "response.output_text.done",
                            {
                                "type": "response.output_text.done",
                                "sequence_number": next_seq(),
                                "item_id": msg_item_id,
                                "output_index": msg_output_index,
                                "content_index": 0,
                                "text": out_text,
                            },
                        )
                        yield _responses_sse(
                            "response.content_part.done",
                            {
                                "type": "response.content_part.done",
                                "sequence_number": next_seq(),
                                "item_id": msg_item_id,
                                "output_index": msg_output_index,
                                "content_index": 0,
                                "part": part_done,
                            },
                        )
                        yield _responses_sse(
                            "response.output_item.done",
                            {
                                "type": "response.output_item.done",
                                "sequence_number": next_seq(),
                                "output_index": msg_output_index,
                                "item": msg_done,
                            },
                        )

                    reasoning_tokens = _estimate_tokens("".join(thinking_parts))
                    output_tokens = reasoning_tokens + _estimate_tokens(out_text) + tool_out_tokens
                    yield _responses_sse(
                        "response.completed",
                        {
                            "type": "response.completed",
                            "sequence_number": next_seq(),
                            "response": _build_response_object(
                                resp_id=resp_id,
                                created=created,
                                model=requested_model,
                                status="completed",
                                output=output_items,
                                usage=_make_usage(prompt_tokens, output_tokens, cached_prompt_tokens, reasoning_tokens),
                            ),
                        },
                    )
                except Exception as err:
                    _code, error_body, _hdrs = chat_error(err, False)
                    yield _responses_sse(
                        "response.failed",
                        {
                            "type": "response.failed",
                            "sequence_number": next_seq(),
                            "response": {
                                "id": resp_id,
                                "object": "response",
                                "created_at": created,
                                "status": "failed",
                                "model": requested_model,
                                "output": output_items,
                                "error": error_body.get("error", {"message": str(err)}),
                            },
                        },
                    )
                finally:
                    with suppress(Exception):
                        await events.aclose()  # type: ignore[attr-defined]

            return StreamingResponse(responses_sse_stream(), media_type="text/event-stream", headers=headers)

        done_info: dict[str, Any] = {}
        collect_fn = http_api_attr("_collect_events_with_disconnect", _collect_events_with_disconnect)
        try:
            for kind, payload in await collect_fn(events, is_disconnected=request.is_disconnected):
                if kind == "done" and isinstance(payload, dict):
                    done_info = payload
        except asyncio.CancelledError:
            return JSONResponse(
                {"error": {"type": "client_cancelled", "message": "Client disconnected before completion."}},
                status_code=499,
            )
        except Exception as err:
            code, error_body, err_hdrs = chat_error(err, False)
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)

        final_text = str(done_info.get("text") or "")
        raw_done_tools = done_info.get("tool_calls")
        done_tools: list[dict[str, Any]] = raw_done_tools if isinstance(raw_done_tools, list) else []
        output: list[dict[str, Any]] = []
        if final_text or not done_tools:
            output.append({
                "id": f"msg_{uuid.uuid4().hex[:20]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": final_text, "annotations": []}],
            })
        tool_out_tokens = 0
        for call in done_tools:
            fc_id = f"fc_{uuid.uuid4().hex[:20]}"
            item = format_tool_output_item(fc_id, str(call["id"]), str(call["name"]), call["input"])
            args_text = item["input"] if item["type"] == "custom_tool_call" else item["arguments"]
            tool_out_tokens += _estimate_tool_call_tokens(str(call["name"]), args_text)
            output.append(item)

        reasoning_tokens = _estimate_tokens(str(done_info.get("thinking") or ""))
        output_tokens = reasoning_tokens + _estimate_tokens(final_text) + tool_out_tokens
        return JSONResponse(
            _build_response_object(
                resp_id=resp_id,
                created=created,
                model=requested_model,
                status="completed",
                output=output,
                usage=_make_usage(prompt_tokens, output_tokens, cached_prompt_tokens, reasoning_tokens),
            ),
            headers=headers,
        )

    async def codex_models(_request: Request) -> JSONResponse:
        build_live_fn = http_api_attr("build_live_advertised_models", build_live_advertised_models)
        raw_models = list(build_live_fn(_peek_initialized_client()))
        return JSONResponse(_build_codex_model_catalog(raw_models))

    return [
        Route("/v1/responses", openai_responses, methods=["POST"]),
        Route("/v1/codex/models", codex_models, methods=["GET"]),
    ]
