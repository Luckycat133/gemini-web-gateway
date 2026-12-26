"""OpenAI Responses API input, tool, and output normalization helpers."""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any
import uuid

from .protocol import (
    _DATA_URI_RE,
    _PreparedMessage,
    _compact_schema,
    _parse_message,
    _prepare_conversation,
)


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
    """Convert Responses API content into canonical `_parse_message` blocks."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    if isinstance(content, Mapping):
        should_unwrap = (
            not serialize_mapping_fallback
            or "type" in content
            or len(content) == 1
        )
        if should_unwrap:
            for key in ("text", "output_text", "input_text", "value"):
                val = content.get(key)
                if isinstance(val, str):
                    if val.strip():
                        return [{"type": "text", "text": val}]
                    if not serialize_mapping_fallback:
                        return []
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


def _blocks_to_plain_text(blocks: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for blk in blocks:
        btype = blk.get("type")
        if btype == "text":
            txt = str(blk.get("text") or "").strip()
            if txt:
                parts.append(txt)
        elif btype == "image_url":
            url = str((blk.get("image_url") or {}).get("url") or "").strip()
            if url and not _DATA_URI_RE.match(url):
                parts.append(f"[image: {url}]")
    return "\n".join(parts)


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
                messages.append(
                    _parse_message(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": output_blocks,
                        }
                    )
                )
            elif item_type == "message" or "role" in item:
                role = str(item.get("role") or "user").strip().lower()
                blocks = _normalize_content_to_blocks(item.get("content"))
                if not blocks and isinstance(item.get("text"), str) and item["text"].strip():
                    blocks = [{"type": "text", "text": item["text"]}]
                if not blocks:
                    continue
                if role in {"system", "developer"}:
                    if not messages and not pending_assistant_blocks:
                        sys_txt = _blocks_to_plain_text(blocks)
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


def _iter_expanded_responses_tools(raw_tools: Any) -> list[Mapping[str, Any]]:
    """Flatten top-level and namespace-grouped tool declarations."""
    expanded: list[Mapping[str, Any]] = []
    if not isinstance(raw_tools, list):
        return expanded
    for entry in raw_tools:
        if not isinstance(entry, Mapping):
            continue
        entry_type = str(entry.get("type") or "").strip().lower()
        if entry_type == "namespace":
            expanded.extend(_iter_expanded_responses_tools(entry.get("tools")))
            continue
        expanded.append(entry)
    return expanded


def _extract_custom_tool_names(body: Mapping[str, Any]) -> set[str]:
    """Return names of declared type=custom tools (including inside namespace groups)."""
    names: set[str] = set()
    for entry in _iter_expanded_responses_tools(body.get("tools")):
        entry_type = str(entry.get("type") or "").strip().lower()
        if entry_type != "custom":
            continue
        nested = entry.get("function")
        name = (
            str(nested.get("name") or "").strip()
            if isinstance(nested, Mapping)
            else str(entry.get("name") or "").strip()
        )
        if name:
            names.add(name)
    return names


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

    tools: list[dict[str, Any]] = []
    for entry in _iter_expanded_responses_tools(body.get("tools")):
        entry_type = str(entry.get("type") or "").strip().lower()
        if entry_type not in {"function", "custom"}:
            continue
        nested = entry.get("function")
        if isinstance(nested, Mapping):
            name = str(nested.get("name") or "").strip()
            desc = str(nested.get("description") or "").strip()
            raw_params = nested.get("parameters")
        else:
            name = str(entry.get("name") or "").strip()
            desc = str(entry.get("description") or "").strip()
            raw_params = entry.get("parameters")
        if not name:
            continue
        if forced_name and name != forced_name:
            continue
        if not isinstance(raw_params, Mapping):
            raw_params = (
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
                "description": desc[:400],
                "parameters": _compact_schema(dict(raw_params)),
            }
        )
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


def _format_custom_tool_input_str(raw_input: Any) -> str:
    if isinstance(raw_input, Mapping) and "input" in raw_input:
        inner = raw_input["input"]
        return inner if isinstance(inner, str) else json.dumps(inner, ensure_ascii=False)
    return _format_tool_args_str(raw_input)


def _build_responses_tool_output_item(
    *,
    item_id: str,
    call_id: str,
    name: str,
    raw_input: Any,
    custom_tool_names: set[str] | None = None,
    status: str = "completed",
) -> tuple[dict[str, Any], str, bool]:
    is_custom = bool(custom_tool_names and name in custom_tool_names)
    if is_custom:
        input_str = _format_custom_tool_input_str(raw_input)
        return (
            {
                "id": item_id,
                "type": "custom_tool_call",
                "status": status,
                "call_id": call_id,
                "name": name,
                "input": input_str,
            },
            input_str,
            True,
        )
    args_str = _format_tool_args_str(raw_input)
    return (
        {
            "id": item_id,
            "type": "function_call",
            "status": status,
            "call_id": call_id,
            "name": name,
            "arguments": args_str,
        },
        args_str,
        False,
    )


def _build_responses_output(
    *,
    text: str,
    thinking: str,
    tool_calls: list[dict[str, Any]],
    custom_tool_names: set[str] | None = None,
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
        call_id = _normalize_call_id(call.get("id"))
        item, _payload_str, _is_custom = _build_responses_tool_output_item(
            item_id=f"fc_{uuid.uuid4().hex[:20]}",
            call_id=call_id,
            name=str(call.get("name") or ""),
            raw_input=call.get("input", {}),
            custom_tool_names=custom_tool_names,
        )
        output.append(item)
    return output
