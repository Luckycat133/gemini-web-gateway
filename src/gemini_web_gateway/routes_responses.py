"""OpenAI Responses API endpoint (/v1/responses and /responses)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import suppress
import hashlib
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
    _DATA_URI_RE,
    _PreparedMessage,
    _decode_base64_attachment,
    _estimate_tokens,
    _estimate_tool_call_tokens,
    _format_tools_instructions,
    _parse_message,
    _prepare_conversation,
    _resolve_model_and_thinking,
    _sha256_text,
)
from .sticky_store import StickyChatStore
from .stream_filter import _iter_with_keepalive
from .telemetry import GatewayTelemetry, RequestRecord


def _responses_sse(event_type: str, payload: Mapping[str, Any]) -> bytes:
    body = json.dumps(dict(payload), ensure_ascii=False)
    return f"event: {event_type}\ndata: {body}\n\n".encode("utf-8")


def _extract_image_url(item: Mapping[str, Any]) -> str | None:
    img = item.get("image_url")
    if isinstance(img, Mapping):
        url = img.get("url")
        if isinstance(url, str) and url.strip():
            return url.strip()
    elif isinstance(img, str) and img.strip():
        return img.strip()
    url = item.get("url")
    if isinstance(url, str) and url.strip():
        return url.strip()
    return None


def _normalize_content_to_blocks(
    content: Any,
    *,
    serialize_mapping_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Convert Responses API content into `_parse_message`-compatible blocks."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    if isinstance(content, Mapping):
        for key in ("text", "output_text", "input_text", "value"):
            val = content.get(key)
            if isinstance(val, str):
                return [{"type": "text", "text": val}] if val.strip() else []
        if serialize_mapping_fallback:
            dumped = json.dumps(dict(content), ensure_ascii=False)
            return [{"type": "text", "text": dumped}] if dumped else []
        return []
    if not isinstance(content, list):
        return []

    blocks: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            if item.strip():
                blocks.append({"type": "text", "text": item})
            continue
        if not isinstance(item, Mapping):
            continue
        item_type = str(item.get("type") or "").strip().lower()
        if item_type in {"input_text", "output_text", "text"}:
            txt = item.get("text")
            if isinstance(txt, str) and txt.strip():
                blocks.append({"type": "text", "text": txt})
            elif isinstance(txt, Mapping) and isinstance(txt.get("value"), str) and txt["value"].strip():
                blocks.append({"type": "text", "text": txt["value"]})
        elif item_type in {"input_image", "image_url"}:
            url = _extract_image_url(item)
            if url:
                blocks.append({"type": "image_url", "image_url": {"url": url}})
        elif isinstance(item.get("text"), str) and item["text"].strip():
            blocks.append({"type": "text", "text": item["text"]})
    return blocks


def _extract_content_text(content: Any, *, serialize_mapping_fallback: bool = False) -> str:
    blocks = _normalize_content_to_blocks(
        content, serialize_mapping_fallback=serialize_mapping_fallback
    )
    parts: list[str] = []
    for blk in blocks:
        btype = blk.get("type")
        if btype == "text":
            txt = str(blk.get("text") or "")
            if txt:
                parts.append(txt)
        elif btype == "image_url":
            url = str((blk.get("image_url") or {}).get("url") or "")
            if url and not _DATA_URI_RE.match(url):
                parts.append(f"[image: {url}]")
    return "\n".join(p for p in parts if p != "")


def _parse_tool_args_value(raw_args: Any) -> Any:
    if isinstance(raw_args, Mapping):
        return dict(raw_args)
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except Exception:
            pass
        return stripped
    return {}


def _parse_responses_input(body: Mapping[str, Any]) -> tuple[str, list[_PreparedMessage]]:
    raw_instructions = body.get("instructions")
    instructions_text = raw_instructions.strip() if isinstance(raw_instructions, str) else ""

    raw_input = body.get("input")
    messages: list[_PreparedMessage] = []
    extra_system_parts: list[str] = []

    pending_assistant_blocks: list[dict[str, Any]] = []

    def _flush_pending_assistant() -> None:
        if not pending_assistant_blocks:
            return
        msg = _parse_message({"role": "assistant", "content": list(pending_assistant_blocks)})
        pending_assistant_blocks.clear()
        if msg.text or msg.attachments:
            messages.append(msg)

    if isinstance(raw_input, str):
        if raw_input.strip():
            messages.append(_parse_message({"role": "user", "content": raw_input}))
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                if item.strip():
                    _flush_pending_assistant()
                    messages.append(_parse_message({"role": "user", "content": item}))
                continue
            if not isinstance(item, Mapping):
                continue
            item_type = str(item.get("type") or "").strip().lower()
            if item_type in {"function_call", "custom_tool_call"}:
                name = str(item.get("name") or "tool")
                if item_type == "custom_tool_call":
                    raw_in = item.get("input")
                    args_val = (
                        {"input": raw_in}
                        if isinstance(raw_in, str)
                        else _parse_tool_args_value(raw_in)
                    )
                else:
                    args_val = _parse_tool_args_value(item.get("arguments"))
                pending_assistant_blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(item.get("call_id") or item.get("id") or "call_unknown"),
                        "name": name,
                        "input": args_val,
                    }
                )
            elif item_type in {"function_call_output", "custom_tool_call_output"}:
                _flush_pending_assistant()
                call_id = str(item.get("call_id") or "call_unknown")
                output_blocks = _normalize_content_to_blocks(
                    item.get("output"), serialize_mapping_fallback=True
                )
                attachments: list[tuple[bytes, str]] = []
                fp_parts = ["role=user"]
                text_parts: list[str] = []
                for blk in output_blocks:
                    if blk.get("type") == "text":
                        txt = str(blk.get("text") or "").strip()
                        if txt:
                            text_parts.append(txt)
                    elif blk.get("type") == "image_url":
                        url = str((blk.get("image_url") or {}).get("url") or "").strip()
                        match = _DATA_URI_RE.match(url)
                        if match:
                            decoded = _decode_base64_attachment(match.group(1), match.group(2))
                            if decoded is not None:
                                attachments.append(decoded)
                                fp_parts.append(
                                    f"blob={hashlib.sha256(decoded[0]).hexdigest()[:16]}"
                                )
                        elif url:
                            text_parts.append(url)
                inner = "\n".join(text_parts).strip()
                if not inner and attachments:
                    inner = "(See attached file(s))"
                snippet = f"[tool_result:{call_id}] {inner}".strip()
                fp_parts.append(f"tr={_sha256_text(snippet)}")
                messages.append(
                    _PreparedMessage(
                        role="user",
                        fingerprint="|".join(fp_parts),
                        text=snippet,
                        attachments=tuple(attachments),
                        user_text="",
                    )
                )
            elif item_type == "message" or "role" in item:
                role = str(item.get("role") or "user").strip().lower()
                raw_content = item.get("content")
                blocks = _normalize_content_to_blocks(raw_content)
                if not blocks and isinstance(item.get("text"), str) and item["text"].strip():
                    blocks = [{"type": "text", "text": item["text"]}]
                if not blocks:
                    continue
                if role in {"system", "developer"}:
                    if not messages and not pending_assistant_blocks:
                        sys_txt = _extract_content_text(raw_content) or str(item.get("text") or "").strip()
                        if sys_txt:
                            extra_system_parts.append(sys_txt)
                    else:
                        _flush_pending_assistant()
                        messages.append(_parse_message({"role": "system", "content": blocks}))
                elif role == "assistant":
                    pending_assistant_blocks.extend(blocks)
                else:
                    _flush_pending_assistant()
                    msg = _parse_message({"role": "user", "content": blocks})
                    if msg.text or msg.attachments:
                        messages.append(msg)

    _flush_pending_assistant()

    if not messages and isinstance(body.get("messages"), list):
        fallback_sys, fallback_msgs = _prepare_conversation(body)
        if fallback_sys:
            extra_system_parts.insert(0, fallback_sys)
        messages.extend(fallback_msgs)

    system_parts = [p for p in (instructions_text, *extra_system_parts) if p]
    return "\n\n".join(system_parts), messages


def _extract_responses_tools(body: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    raw_choice = body.get("tool_choice")
    choice_mode: str | None = None
    forced_name: str | None = None

    if isinstance(raw_choice, str):
        normalized = raw_choice.strip().lower()
        if normalized == "none":
            return [], None
        if normalized in {"required", "any"}:
            choice_mode = "any"
    elif isinstance(raw_choice, Mapping):
        choice_type = str(raw_choice.get("type") or "").strip().lower()
        if choice_type == "none":
            return [], None
        if choice_type in {"required", "any"}:
            choice_mode = "any"
        elif choice_type in {"function", "custom", "tool"}:
            fn_map = raw_choice.get("function")
            target_name = (
                str(fn_map.get("name") or "").strip()
                if isinstance(fn_map, Mapping)
                else str(raw_choice.get("name") or "").strip()
            )
            if target_name:
                forced_name = target_name
                choice_mode = f"tool:{target_name}"

    raw_tools = body.get("tools")
    tools: list[dict[str, Any]] = []
    if isinstance(raw_tools, list):
        for entry in raw_tools:
            if not isinstance(entry, Mapping):
                continue
            entry_type = str(entry.get("type") or "").strip().lower()
            if entry_type not in {"function", "custom"}:
                continue
            nested = entry.get("function")
            if isinstance(nested, Mapping):
                name = str(nested.get("name") or "").strip()
                if not name:
                    continue
                tools.append(
                    {
                        "name": name,
                        "description": str(nested.get("description") or ""),
                        "parameters": nested.get("parameters")
                        if isinstance(nested.get("parameters"), Mapping)
                        else {},
                    }
                )
            else:
                name = str(entry.get("name") or "").strip()
                if not name:
                    continue
                params = entry.get("parameters")
                if not isinstance(params, Mapping):
                    params = (
                        {
                            "type": "object",
                            "properties": {"input": {"type": "string"}},
                            "required": ["input"],
                        }
                        if entry_type == "custom"
                        else {}
                    )
                tools.append(
                    {
                        "name": name,
                        "description": str(entry.get("description") or ""),
                        "parameters": params,
                    }
                )

    if forced_name:
        filtered = [t for t in tools if t["name"] == forced_name]
        if filtered:
            tools = filtered
    return tools, choice_mode


def _extract_reasoning_effort(body: Mapping[str, Any]) -> str | None:
    reasoning = body.get("reasoning")
    if isinstance(reasoning, Mapping):
        effort = reasoning.get("effort")
        if isinstance(effort, str) and effort.strip():
            return effort.strip().lower()
    return None


def _normalize_call_id(raw_id: Any) -> str:
    candidate = str(raw_id).strip() if raw_id is not None else ""
    if not candidate:
        return f"call_{uuid.uuid4().hex[:16]}"
    return candidate if candidate.startswith("call_") else f"call_{candidate}"


def _format_tool_args_str(raw_args: Any) -> str:
    if isinstance(raw_args, str):
        return raw_args
    return json.dumps(raw_args if raw_args is not None else {}, ensure_ascii=False)


def _build_responses_output(
    *,
    text: str,
    thinking: str,
    tool_calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    if thinking:
        output.append(
            {
                "id": f"rs_{uuid.uuid4().hex[:20]}",
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": thinking}],
            }
        )
    if text or not tool_calls:
        output.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:20]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        )
    for call in tool_calls:
        args_str = _format_tool_args_str(call.get("input", {}))
        call_id = _normalize_call_id(call.get("id"))
        output.append(
            {
                "id": f"fc_{uuid.uuid4().hex[:20]}",
                "type": "function_call",
                "status": "completed",
                "call_id": call_id,
                "name": str(call.get("name") or ""),
                "arguments": args_str,
            }
        )
    return output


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
            async def responses_sse() -> AsyncIterator[bytes]:
                seq = 0

                def _next_seq() -> int:
                    nonlocal seq
                    current = seq
                    seq += 1
                    return current

                all_out_text: list[str] = []
                all_thinking: list[str] = []
                finalized_output: list[dict[str, Any]] = []
                tool_out_tokens = 0

                reasoning_open = False
                reasoning_item_id = ""
                reasoning_buf: list[str] = []

                msg_open = False
                msg_item_id = ""
                msg_buf: list[str] = []

                output_index = 0

                def _base_response_obj(
                    status: str,
                    output: list[dict[str, Any]],
                    usage: dict[str, Any] | None,
                ) -> dict[str, Any]:
                    obj: dict[str, Any] = {
                        "id": resp_id,
                        "object": "response",
                        "created_at": created_at,
                        "status": status,
                        "model": requested_model,
                        "output": output,
                        "output_text": "".join(all_out_text),
                    }
                    if usage is not None:
                        obj["usage"] = usage
                    return obj

                def _close_reasoning_events() -> list[bytes]:
                    nonlocal reasoning_open, reasoning_item_id, reasoning_buf, output_index
                    if not reasoning_open:
                        return []
                    summary_txt = "".join(reasoning_buf)
                    item = {
                        "id": reasoning_item_id,
                        "type": "reasoning",
                        "summary": [{"type": "summary_text", "text": summary_txt}],
                    }
                    evts = [
                        _responses_sse(
                            "response.reasoning_summary_text.done",
                            {
                                "type": "response.reasoning_summary_text.done",
                                "sequence_number": _next_seq(),
                                "item_id": reasoning_item_id,
                                "output_index": output_index,
                                "summary_index": 0,
                                "text": summary_txt,
                            },
                        ),
                        _responses_sse(
                            "response.reasoning_summary_part.done",
                            {
                                "type": "response.reasoning_summary_part.done",
                                "sequence_number": _next_seq(),
                                "item_id": reasoning_item_id,
                                "output_index": output_index,
                                "summary_index": 0,
                                "part": {"type": "summary_text", "text": summary_txt},
                            },
                        ),
                        _responses_sse(
                            "response.output_item.done",
                            {
                                "type": "response.output_item.done",
                                "sequence_number": _next_seq(),
                                "output_index": output_index,
                                "item": item,
                            },
                        ),
                    ]
                    finalized_output.append(item)
                    reasoning_open = False
                    reasoning_item_id = ""
                    reasoning_buf = []
                    output_index += 1
                    return evts

                def _close_message_events() -> list[bytes]:
                    nonlocal msg_open, msg_item_id, msg_buf, output_index
                    if not msg_open:
                        return []
                    msg_txt = "".join(msg_buf)
                    item = {
                        "id": msg_item_id,
                        "type": "message",
                        "status": "completed",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": msg_txt, "annotations": []}],
                    }
                    evts = [
                        _responses_sse(
                            "response.output_text.done",
                            {
                                "type": "response.output_text.done",
                                "sequence_number": _next_seq(),
                                "item_id": msg_item_id,
                                "output_index": output_index,
                                "content_index": 0,
                                "text": msg_txt,
                            },
                        ),
                        _responses_sse(
                            "response.content_part.done",
                            {
                                "type": "response.content_part.done",
                                "sequence_number": _next_seq(),
                                "item_id": msg_item_id,
                                "output_index": output_index,
                                "content_index": 0,
                                "part": {"type": "output_text", "text": msg_txt, "annotations": []},
                            },
                        ),
                        _responses_sse(
                            "response.output_item.done",
                            {
                                "type": "response.output_item.done",
                                "sequence_number": _next_seq(),
                                "output_index": output_index,
                                "item": item,
                            },
                        ),
                    ]
                    finalized_output.append(item)
                    msg_open = False
                    msg_item_id = ""
                    msg_buf = []
                    output_index += 1
                    return evts

                try:
                    yield _responses_sse(
                        "response.created",
                        {
                            "type": "response.created",
                            "sequence_number": _next_seq(),
                            "response": _base_response_obj("in_progress", [], None),
                        },
                    )
                    yield _responses_sse(
                        "response.in_progress",
                        {
                            "type": "response.in_progress",
                            "sequence_number": _next_seq(),
                            "response": _base_response_obj("in_progress", [], None),
                        },
                    )

                    keepalive_fn = http_api_attr("_iter_with_keepalive", _iter_with_keepalive)
                    async for kind, payload in keepalive_fn(events):
                        if kind == "keepalive":
                            yield b": keepalive\n\n"
                        elif kind == "thinking":
                            for chunk in _close_message_events():
                                yield chunk
                            delta_txt = str(payload)
                            all_thinking.append(delta_txt)
                            if not reasoning_open:
                                reasoning_open = True
                                reasoning_item_id = f"rs_{uuid.uuid4().hex[:20]}"
                                reasoning_buf = []
                                yield _responses_sse(
                                    "response.output_item.added",
                                    {
                                        "type": "response.output_item.added",
                                        "sequence_number": _next_seq(),
                                        "output_index": output_index,
                                        "item": {
                                            "id": reasoning_item_id,
                                            "type": "reasoning",
                                            "summary": [],
                                        },
                                    },
                                )
                                yield _responses_sse(
                                    "response.reasoning_summary_part.added",
                                    {
                                        "type": "response.reasoning_summary_part.added",
                                        "sequence_number": _next_seq(),
                                        "item_id": reasoning_item_id,
                                        "output_index": output_index,
                                        "summary_index": 0,
                                        "part": {"type": "summary_text", "text": ""},
                                    },
                                )
                            reasoning_buf.append(delta_txt)
                            yield _responses_sse(
                                "response.reasoning_summary_text.delta",
                                {
                                    "type": "response.reasoning_summary_text.delta",
                                    "sequence_number": _next_seq(),
                                    "item_id": reasoning_item_id,
                                    "output_index": output_index,
                                    "summary_index": 0,
                                    "delta": delta_txt,
                                },
                            )
                        elif kind == "text":
                            for chunk in _close_reasoning_events():
                                yield chunk
                            delta_txt = str(payload)
                            if not msg_open:
                                msg_open = True
                                msg_item_id = f"msg_{uuid.uuid4().hex[:20]}"
                                msg_buf = []
                                yield _responses_sse(
                                    "response.output_item.added",
                                    {
                                        "type": "response.output_item.added",
                                        "sequence_number": _next_seq(),
                                        "output_index": output_index,
                                        "item": {
                                            "id": msg_item_id,
                                            "type": "message",
                                            "status": "in_progress",
                                            "role": "assistant",
                                            "content": [],
                                        },
                                    },
                                )
                                yield _responses_sse(
                                    "response.content_part.added",
                                    {
                                        "type": "response.content_part.added",
                                        "sequence_number": _next_seq(),
                                        "item_id": msg_item_id,
                                        "output_index": output_index,
                                        "content_index": 0,
                                        "part": {"type": "output_text", "text": "", "annotations": []},
                                    },
                                )
                            msg_buf.append(delta_txt)
                            all_out_text.append(delta_txt)
                            yield _responses_sse(
                                "response.output_text.delta",
                                {
                                    "type": "response.output_text.delta",
                                    "sequence_number": _next_seq(),
                                    "item_id": msg_item_id,
                                    "output_index": output_index,
                                    "content_index": 0,
                                    "delta": delta_txt,
                                },
                            )
                        elif kind == "tool_use":
                            for chunk in _close_reasoning_events():
                                yield chunk
                            for chunk in _close_message_events():
                                yield chunk

                            call_name = str(payload.get("name") or "")
                            args_str = _format_tool_args_str(payload.get("input", {}))
                            tool_out_tokens += _estimate_tool_call_tokens(call_name, args_str)
                            call_id = _normalize_call_id(payload.get("id"))
                            fc_item_id = f"fc_{uuid.uuid4().hex[:20]}"
                            fc_item = {
                                "id": fc_item_id,
                                "type": "function_call",
                                "status": "completed",
                                "call_id": call_id,
                                "name": call_name,
                                "arguments": args_str,
                            }
                            yield _responses_sse(
                                "response.output_item.added",
                                {
                                    "type": "response.output_item.added",
                                    "sequence_number": _next_seq(),
                                    "output_index": output_index,
                                    "item": {
                                        "id": fc_item_id,
                                        "type": "function_call",
                                        "status": "in_progress",
                                        "call_id": call_id,
                                        "name": call_name,
                                        "arguments": "",
                                    },
                                },
                            )
                            yield _responses_sse(
                                "response.function_call_arguments.delta",
                                {
                                    "type": "response.function_call_arguments.delta",
                                    "sequence_number": _next_seq(),
                                    "item_id": fc_item_id,
                                    "output_index": output_index,
                                    "delta": args_str,
                                },
                            )
                            yield _responses_sse(
                                "response.function_call_arguments.done",
                                {
                                    "type": "response.function_call_arguments.done",
                                    "sequence_number": _next_seq(),
                                    "item_id": fc_item_id,
                                    "output_index": output_index,
                                    "arguments": args_str,
                                },
                            )
                            yield _responses_sse(
                                "response.output_item.done",
                                {
                                    "type": "response.output_item.done",
                                    "sequence_number": _next_seq(),
                                    "output_index": output_index,
                                    "item": fc_item,
                                },
                            )
                            finalized_output.append(fc_item)
                            output_index += 1

                    for chunk in _close_reasoning_events():
                        yield chunk
                    for chunk in _close_message_events():
                        yield chunk

                    thinking_text = "".join(all_thinking)
                    joined_out_text = "".join(all_out_text)
                    reasoning_tokens = _estimate_tokens(thinking_text)
                    output_tokens = reasoning_tokens + _estimate_tokens(joined_out_text) + tool_out_tokens
                    usage = {
                        "input_tokens": prompt_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": prompt_tokens + output_tokens,
                        "input_tokens_details": {"cached_tokens": cached_input_tokens},
                        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
                    }
                    yield _responses_sse(
                        "response.completed",
                        {
                            "type": "response.completed",
                            "sequence_number": _next_seq(),
                            "response": _base_response_obj("completed", finalized_output, usage),
                        },
                    )
                except Exception as err:
                    if not getattr(events, "telemetry_recorded", False):
                        _record_error_telemetry(err)
                    _code, error_body, _hdrs = chat_error(err, False)
                    err_obj = error_body.get("error") if isinstance(error_body, Mapping) else {}
                    yield _responses_sse(
                        "response.failed",
                        {
                            "type": "response.failed",
                            "sequence_number": _next_seq(),
                            "response": {
                                "id": resp_id,
                                "object": "response",
                                "created_at": created_at,
                                "status": "failed",
                                "model": requested_model,
                                "output": [],
                                "output_text": "",
                                "error": err_obj,
                            },
                        },
                    )
                finally:
                    with suppress(Exception):
                        await events.aclose()  # type: ignore[attr-defined]

            return StreamingResponse(responses_sse(), media_type="text/event-stream", headers=headers)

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
        output = _build_responses_output(
            text=final_text,
            thinking=thinking_text,
            tool_calls=done_tools,
        )
        reasoning_tokens = _estimate_tokens(thinking_text)
        output_tokens = (
            reasoning_tokens
            + _estimate_tokens(final_text)
            + sum(
                _estimate_tool_call_tokens(
                    str(call.get("name") or ""),
                    _format_tool_args_str(call.get("input", {})),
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
