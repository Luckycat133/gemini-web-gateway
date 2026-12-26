"""OpenAI Responses API SSE streaming state machine."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import suppress
import json
from typing import Any
import uuid

from .protocol import _estimate_tokens, _estimate_tool_call_tokens
from .responses_protocol import _build_responses_tool_output_item, _normalize_call_id
from .stream_filter import _iter_with_keepalive


def _responses_sse(event_type: str, payload: Mapping[str, Any]) -> bytes:
    body = json.dumps(dict(payload), ensure_ascii=False)
    return f"event: {event_type}\ndata: {body}\n\n".encode("utf-8")


async def stream_responses_sse(
    *,
    events: AsyncIterator[tuple[str, Any]],
    resp_id: str,
    created_at: int,
    requested_model: str,
    prompt_tokens: int,
    cached_input_tokens: int,
    http_api_attr: Callable[[str, Any], Any],
    chat_error: Callable[[Exception, bool], tuple[int, dict[str, Any], dict[str, str]]],
    record_error_telemetry: Callable[[Exception], None],
    custom_tool_names: set[str] | None = None,
) -> AsyncIterator[bytes]:
    """Stream Gemini gateway events as OpenAI Responses API SSE events with 1:1 item ID parity."""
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
                call_id = _normalize_call_id(payload.get("id"))
                fc_item_id = f"fc_{uuid.uuid4().hex[:20]}"
                fc_item, args_str, is_custom = _build_responses_tool_output_item(
                    item_id=fc_item_id,
                    call_id=call_id,
                    name=call_name,
                    raw_input=payload.get("input", {}),
                    custom_tool_names=custom_tool_names,
                    status="completed",
                )
                tool_out_tokens += _estimate_tool_call_tokens(call_name, args_str)
                in_progress_item = dict(fc_item)
                in_progress_item["status"] = "in_progress"
                if is_custom:
                    in_progress_item["input"] = ""
                else:
                    in_progress_item["arguments"] = ""
                yield _responses_sse(
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "sequence_number": _next_seq(),
                        "output_index": output_index,
                        "item": in_progress_item,
                    },
                )
                if is_custom:
                    yield _responses_sse(
                        "response.custom_tool_call_input.delta",
                        {
                            "type": "response.custom_tool_call_input.delta",
                            "sequence_number": _next_seq(),
                            "item_id": fc_item_id,
                            "output_index": output_index,
                            "delta": args_str,
                        },
                    )
                    yield _responses_sse(
                        "response.custom_tool_call_input.done",
                        {
                            "type": "response.custom_tool_call_input.done",
                            "sequence_number": _next_seq(),
                            "item_id": fc_item_id,
                            "output_index": output_index,
                            "input": args_str,
                        },
                    )
                else:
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
            record_error_telemetry(err)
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
