"""Tool schema compaction, signature formatting, and client-side tool instructions."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import json
from typing import Any


def _format_tool_use_snippet(name: str, args_value: Any) -> str:
    if isinstance(args_value, str):
        try:
            parsed = json.loads(args_value)
            inp = json.dumps(parsed, ensure_ascii=False, sort_keys=True)
        except Exception:
            inp = args_value.strip() or "{}"
    elif isinstance(args_value, Mapping):
        inp = json.dumps(dict(args_value), ensure_ascii=False, sort_keys=True)
    else:
        inp = json.dumps({}, ensure_ascii=False, sort_keys=True)
    return f"[tool_use:{name}] {inp}"


def _compact_schema(schema: Any, depth: int = 0) -> Any:
    if depth >= 4:
        return schema
    if isinstance(schema, list):
        return [_compact_schema(item, depth + 1) for item in schema]
    if not isinstance(schema, Mapping):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in {"$schema", "additionalProperties", "examples", "default"}:
            continue
        if key == "description" and isinstance(value, str):
            trimmed = " ".join(value.strip().split())
            if depth > 0 and len(trimmed) > 200:
                trimmed = trimmed[:197].rstrip() + "..."
            out[key] = trimmed
        else:
            out[key] = _compact_schema(value, depth + 1)
    return out


def _extract_tools(body: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    raw_choice = body.get("tool_choice")
    forced_name: str | None = None
    choice_mode: str | None = None
    if isinstance(raw_choice, str):
        normalized = raw_choice.strip().lower()
        if normalized == "none":
            return [], None
        if normalized in {"any", "required"}:
            choice_mode = "any"
    elif isinstance(raw_choice, Mapping):
        ctype = str(raw_choice.get("type") or "").strip().lower()
        if ctype == "none":
            return [], None
        if ctype == "any":
            choice_mode = "any"
        elif ctype == "tool" and isinstance(raw_choice.get("name"), str):
            forced_name = raw_choice["name"].strip()
            choice_mode = f"tool:{forced_name}"
        elif ctype == "function":
            fn = raw_choice.get("function")
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
                forced_name = fn["name"].strip()
                choice_mode = f"tool:{forced_name}"

    raw_tools = body.get("tools")
    if not isinstance(raw_tools, list):
        return [], choice_mode

    tools: list[dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, Mapping):
            continue
        if isinstance(item.get("function"), Mapping):
            fn = item["function"]
            name = str(fn.get("name") or "").strip()
            desc = str(fn.get("description") or "").strip()
            schema = fn.get("parameters") if isinstance(fn.get("parameters"), Mapping) else {}
        else:
            name = str(item.get("name") or "").strip()
            desc = str(item.get("description") or "").strip()
            schema = item.get("input_schema") if isinstance(item.get("input_schema"), Mapping) else {}
        if not name:
            continue
        if forced_name and name != forced_name:
            continue
        collapsed_desc = " ".join(desc.split()) if desc else ""
        if len(collapsed_desc) > 320:
            collapsed_desc = collapsed_desc[:317].rstrip() + "..."
        tools.append(
            {
                "name": name,
                "description": collapsed_desc,
                "parameters": _compact_schema(schema),
            }
        )
    return tools, choice_mode


def _format_param_type(prop_schema: Any, depth: int = 0) -> str:
    if not isinstance(prop_schema, Mapping):
        return "any"
    enum_vals = prop_schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        return "|".join(json.dumps(v, ensure_ascii=False) for v in enum_vals[:12])
    for union_key in ("anyOf", "oneOf"):
        variants = prop_schema.get(union_key)
        if isinstance(variants, list) and variants and depth < 2:
            rendered = [_format_param_type(v, depth + 1) for v in variants[:6]]
            return "|".join(dict.fromkeys(rendered))
    ptype = prop_schema.get("type")
    if isinstance(ptype, list):
        return "|".join(str(t) for t in ptype)
    if ptype == "array":
        item_t = _format_param_type(prop_schema.get("items"), depth + 1) if depth < 2 else "any"
        return f"{item_t}[]"
    if ptype == "object" and isinstance(prop_schema.get("properties"), Mapping) and depth < 1:
        props = prop_schema["properties"]
        req = set(prop_schema.get("required") or []) if isinstance(prop_schema.get("required"), list) else set()
        fields = [
            f"{k}{'' if k in req else '?'}: {_format_param_type(v, depth + 1)}" for k, v in list(props.items())[:12]
        ]
        if len(props) > 12:
            fields.append("...")
        return "{" + ", ".join(fields) + "}"
    return str(ptype) if ptype else "any"


@lru_cache(maxsize=256)
def _format_tool_signature_from_json(tool_json: str) -> str:
    tool = json.loads(tool_json)
    name = str(tool["name"])
    raw_params = tool.get("parameters")
    params: Mapping[str, Any] = raw_params if isinstance(raw_params, Mapping) else {}
    raw_props = params.get("properties")
    props: Mapping[str, Any] = raw_props if isinstance(raw_props, Mapping) else {}
    raw_req = params.get("required")
    req = set(raw_req) if isinstance(raw_req, list) else set()
    sig_parts = [
        f"{pname}{'' if pname in req else '?'}: {_format_param_type(pschema)}" for pname, pschema in props.items()
    ]
    raw_desc = str(tool.get("description") or "").strip()
    desc = raw_desc[:297].rstrip() + "..." if len(raw_desc) > 300 else raw_desc
    sig = f"{name}({', '.join(sig_parts)})"
    header = f"* {sig} — {desc}" if desc else f"* {sig}"
    param_lines: list[str] = []
    for pname, pschema in props.items():
        if not isinstance(pschema, Mapping):
            continue
        pdesc = " ".join(str(pschema.get("description") or "").split())
        if not pdesc:
            continue
        if len(pdesc) > 120:
            pdesc = pdesc[:117].rstrip() + "..."
        param_lines.append(f"  - {pname}: {pdesc}")
    if param_lines:
        return "\n".join([header, *param_lines])
    return header


def _format_tool_signature(tool: Mapping[str, Any]) -> str:
    try:
        key = json.dumps(tool, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        key = ""
    if key:
        return _format_tool_signature_from_json(key)
    name = str(tool["name"])
    raw_params = tool.get("parameters")
    params: Mapping[str, Any] = raw_params if isinstance(raw_params, Mapping) else {}
    raw_props = params.get("properties")
    props: Mapping[str, Any] = raw_props if isinstance(raw_props, Mapping) else {}
    raw_req = params.get("required")
    req = set(raw_req) if isinstance(raw_req, list) else set()
    sig_parts = [
        f"{pname}{'' if pname in req else '?'}: {_format_param_type(pschema)}" for pname, pschema in props.items()
    ]
    raw_desc = str(tool.get("description") or "").strip()
    desc = raw_desc[:297].rstrip() + "..." if len(raw_desc) > 300 else raw_desc
    sig = f"{name}({', '.join(sig_parts)})"
    header = f"* {sig} — {desc}" if desc else f"* {sig}"
    return header


def _format_tools_instructions(tools: list[dict[str, Any]], tool_choice: str | None) -> str:
    if not tools:
        return ""
    lines = [
        "Output Protocol (Client-Side Tool Execution):",
        "Write `<tool_call>` JSON blocks as PLAIN TEXT in your reply (no fences, one JSON object per block); my local client executes them and returns `[tool_result:...]` next turn:",
        "<tool_call>",
        '{"name": "<tool_name>", "arguments": { ... }}',
        "</tool_call>",
        "- Emit plain-text `<tool_call>` block(s) and stop for `[tool_result:...]` (never invent `[tool_result:...]`).",
        "- Never call native function APIs or built-in Gemini tools/extensions (`default_api:*`, `google:*`, `notebooklm:*`, `retriever:*`; client tools are not in the server registry).",
    ]
    if tool_choice == "any":
        lines.append("- Requirement: Output at least one `<tool_call>` block from the list below in this reply.")
    elif tool_choice and tool_choice.startswith("tool:"):
        target = tool_choice.split(":", 1)[1]
        lines.append(f"- Requirement: Output a `<tool_call>` block for `{target}` in this reply.")
    lines.append("Available tools:")
    for tool in tools:
        lines.append(_format_tool_signature(tool))
    return "\n".join(lines)


def _format_sticky_tool_reminder(allowed_tools: set[str]) -> str:
    if not allowed_tools:
        return ""
    names = ", ".join(sorted(allowed_tools))
    return (
        f'(Client parser active for tools: {names}. Write plain-text `<tool_call>{{"name":"<tool_name>","arguments":{{...}}}}</tool_call>` '
        "(one object/block, no fences) and stop for `[tool_result:...]`; "
        "do not call built-in Gemini tools/extensions.)"
    )
