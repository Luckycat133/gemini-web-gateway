"""Tool protocol parsing, media/attachment handling, prompt serialization, and SSE helpers."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from contextlib import suppress
from functools import lru_cache
import hashlib
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Any
import uuid

from gemini_web_core.services.process_session_transport import is_process_session_metadata
from gemini_web_core.utils import extract_remote_chat_id

logger = logging.getLogger(__name__)

_MEDIA_MAX_AGE_SECONDS = 86400.0


_DEFAULT_CONTEXT_FILE_BYTES = 512000


_DEFAULT_INLINE_PROMPT_MAX_BYTES = 700000


_LATEST_INLINE_MAX_BYTES = 12000


_TOOLS_BRIDGE_INLINE_MAX_BYTES = 64000


_MAX_BASE64_ATTACHMENT_BYTES = 50 * 1024 * 1024


_SAFE_MEDIA_NAME = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL)


_BILLING_HEADER_LINE_RE = re.compile(r"^x-anthropic-billing-header\s*:", re.IGNORECASE)
_VOLATILE_STICKY_SYSTEM_LINE_RE = re.compile(
    r"^(?:x-anthropic-billing-header\s*:|`?claude-mem`?(?:\s+(?:has\s+paused|observer\s+outage|reported\s+an?\s+observer\s+outage)|[^\n]*failed\s+\d+\s+times\s+in\s+a\s+row)|[^\n]*observer[^\n]*failed\s+\d+\s+times\s+in\s+a\s+row)",
    re.IGNORECASE,
)


def _http_api_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


@dataclass(frozen=True)
class _PreparedMessage:
    role: str
    fingerprint: str
    text: str
    attachments: tuple[tuple[bytes, str], ...] = ()
    user_text: str | None = None


def _media_dir() -> Path:
    configured = os.environ.get("GEMINI_API_MEDIA_DIR", "").strip()
    path = Path(configured).expanduser() if configured else (Path.home() / ".local/state/gemini-web-mcp/api-media")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _prune_stale_media(media_dir: Path, max_age_seconds: float = _MEDIA_MAX_AGE_SECONDS) -> None:
    time_mod = _http_api_attr("time", time)
    cutoff = time_mod.time() - max_age_seconds
    with suppress(OSError):
        for entry in media_dir.iterdir():
            if not entry.is_file():
                continue
            with suppress(OSError):
                if entry.stat().st_mtime < cutoff:
                    entry.unlink()


def _context_file_bytes() -> int:
    raw = os.environ.get("GEMINI_API_CONTEXT_FILE_BYTES", "").strip()
    if not raw:
        return _DEFAULT_CONTEXT_FILE_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_CONTEXT_FILE_BYTES
    return parsed if parsed > 0 else 0


def _inline_prompt_max_bytes() -> int:
    raw = os.environ.get("GEMINI_API_INLINE_MAX_BYTES", "").strip()
    if not raw:
        return _DEFAULT_INLINE_PROMPT_MAX_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_INLINE_PROMPT_MAX_BYTES
    return max(16000, parsed)


def _normalize_chat_metadata(chat_meta: Any) -> list[str]:
    if not isinstance(chat_meta, (list, tuple)):
        return []
    if is_process_session_metadata(chat_meta):
        return [str(x) for x in chat_meta[:4] if isinstance(x, str)]
    # StreamGenerate ChatSession metadata only needs [cid, rid, rcid]; stripping
    # positional Nones from the 10-slot SDK array shifts the trailing "" into
    # indices 3 -> 4 -> 5 across sticky turns and causes HTTP 400 on Turn 4.
    return [str(x) for x in chat_meta[:3] if isinstance(x, str)]


def _extract_latest_user_text(messages: list[_PreparedMessage]) -> str:
    for item in reversed(messages):
        if item.role == "user" and item.text:
            return item.text
    return messages[-1].text if messages else ""


def _is_tool_result_text(text: str) -> bool:
    return text.lstrip().startswith("[tool_result:")


def _extract_latest_user_goal(messages: list[_PreparedMessage]) -> str:
    """Return the latest user-authored request text, skipping pure [tool_result:...] turns."""
    for item in reversed(messages):
        if item.role != "user":
            continue
        if item.user_text is not None:
            if item.user_text.strip():
                return item.user_text.strip()
            continue
        if item.text and not _is_tool_result_text(item.text):
            return item.text.strip()
    return ""


def _extract_tools_bridge_section(effective_system: str) -> str:
    idx = -1
    for marker in ("Output Protocol (Client-Side Tool Execution):", "[Tool Calling Interface", "[Local Client Tools Bridge"):
        idx = effective_system.find(marker)
        if idx >= 0:
            break
    if idx < 0:
        return ""
    section = effective_system[idx:].strip()
    if len(section.encode("utf-8")) > _TOOLS_BRIDGE_INLINE_MAX_BYTES:
        return ""
    return section


def _spill_large_prompt_to_file(
    prompt: str,
    latest_user_text: str,
    *,
    max_inline_bytes: int | None = None,
    latest_user_goal: str = "",
    tools_bridge: str = "",
) -> tuple[str, Path | None, Path | None]:
    """Move oversized inline prompts into an uploaded `message.txt` attachment."""
    budget = _context_file_bytes()
    if budget > 0 and max_inline_bytes is not None and max_inline_bytes > 0:
        budget = min(budget, max_inline_bytes)
    if budget <= 0 or len(prompt.encode("utf-8")) <= budget:
        return prompt, None, None
    tmp_dir = Path(tempfile.mkdtemp(prefix="gemini-ctx-"))
    ctx_file = tmp_dir / "message.txt"
    ctx_file.write_text(prompt, encoding="utf-8")

    latest = latest_user_text.strip()
    goal = latest_user_goal.strip()
    bridge = tools_bridge.strip()
    if latest and _is_tool_result_text(latest):
        parts = [
            "The attached `message.txt` holds the earlier turns of this active session. "
            "Continue directly from the latest state, following all system instructions and tool definitions inside it. "
            "The latest message contains `[tool_result:...]` outputs from the tools you just executed; "
            "continue executing the current user request directly."
        ]
        if bridge:
            parts.append(bridge)
        if goal and len(goal.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES:
            parts.append(f"Current user request:\n{goal}")
        if len(latest.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES:
            parts.append(f"Latest tool results:\n{latest}")
        else:
            parts.append("The full latest `[tool_result:...]` outputs are at the end of `message.txt`; read them from there and continue the task directly.")
    else:
        parts = [
            "The attached `message.txt` holds the earlier turns of this active session. "
            "Continue directly from the latest state, following all system instructions and tool definitions inside it, "
            "and fulfill the latest user request directly using your active tools whenever needed."
        ]
        if bridge:
            parts.append(bridge)
        if latest and len(latest.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES:
            parts.append(f"Latest user request:\n{latest}")
        else:
            parts.append("The latest user request is at the end of `message.txt`; read it from there and fulfill it directly.")
    parts.append("Everything above this line is instruction, not user input.")
    return "\n\n".join(parts), ctx_file, tmp_dir


def _extract_chat_cid(chat: Any, response: Any = None) -> str | None:
    active_meta = getattr(chat, "metadata", None)
    if isinstance(active_meta, (list, tuple)) and active_meta and str(active_meta[0]).startswith("c_"):
        return str(active_meta[0])
    return extract_remote_chat_id(response) if response is not None else None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]


def _normalize_system_for_sticky(text: str) -> str:
    """Strip volatile per-turn client headers/outage counters so sticky hashes stay stable."""
    if not text:
        return ""
    lower = text.lower()
    if "x-anthropic-billing-header" not in lower and "claude-mem" not in lower:
        return text.strip()
    kept = [line for line in text.splitlines() if not _VOLATILE_STICKY_SYSTEM_LINE_RE.match(line.strip())]
    return "\n".join(kept).strip()


def _extract_sticky_system_parts(effective_system: str) -> tuple[str, str, dict[str, str]]:
    """Return (system_hash, base_system_hash, tool_signatures) for exact + additive-tool sticky matching."""
    normalized = _normalize_system_for_sticky(effective_system)
    full_hash = _sha256_text(normalized)
    avail_marker = "\nAvailable tools:\n"
    idx = normalized.find(avail_marker)
    if idx < 0:
        return full_hash, "", {}
    base_part = normalized[:idx]
    tools_part = normalized[idx + len(avail_marker):]
    tool_sigs: dict[str, str] = {}
    current_name: str | None = None
    current_lines: list[str] = []
    for line in tools_part.splitlines():
        if line.startswith("* "):
            if current_name is not None:
                tool_sigs[current_name] = "\n".join(current_lines)
            paren_idx = line.find("(", 2)
            current_name = line[2:paren_idx].strip() if paren_idx > 2 else line[2:].strip()
            current_lines = [line]
        elif current_name is not None:
            current_lines.append(line)
    if current_name is not None:
        tool_sigs[current_name] = "\n".join(current_lines)
    if not tool_sigs:
        return full_hash, "", {}
    return full_hash, _sha256_text(base_part), tool_sigs
def _strip_client_billing_headers(text: str) -> str:
    """Drop Anthropic client billing-header lines so per-request cch hashes never bust sticky cache."""
    if "x-anthropic-billing-header" not in text.lower():
        return text.strip()
    kept = [line for line in text.splitlines() if not _BILLING_HEADER_LINE_RE.match(line.strip())]
    return "\n".join(kept).strip()


def _extract_system_text(system_value: Any) -> str:
    if isinstance(system_value, str):
        return _strip_client_billing_headers(system_value)
    if isinstance(system_value, list):
        parts: list[str] = []
        for item in system_value:
            if isinstance(item, str) and item.strip():
                cleaned = _strip_client_billing_headers(item)
                if cleaned:
                    parts.append(cleaned)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    cleaned = _strip_client_billing_headers(text)
                    if cleaned:
                        parts.append(cleaned)
        return "\n".join(parts)
    return ""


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
        tools.append({
            "name": name,
            "description": collapsed_desc,
            "parameters": _compact_schema(schema),
        })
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
            f"{k}{'' if k in req else '?'}: {_format_param_type(v, depth + 1)}"
            for k, v in list(props.items())[:12]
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
        f"{pname}{'' if pname in req else '?'}: {_format_param_type(pschema)}"
        for pname, pschema in props.items()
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
        f"{pname}{'' if pname in req else '?'}: {_format_param_type(pschema)}"
        for pname, pschema in props.items()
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
        "You do not need built-in shell or filesystem access yourself. My local client program automatically parses raw `<tool_call>` JSON blocks from your plain visible reply text, executes each requested tool on my machine, and sends the real output back in the next message as `[tool_result:...]`.",
        "Whenever a request calls for reading, editing, writing, searching, or running commands, immediately output one or more raw `<tool_call>` JSON blocks in this exact format (do NOT wrap in markdown code fences, and do NOT use `<function=...>` or `<parameter=...>` tags):",
        "<tool_call>",
        '{"name": "<tool_name>", "arguments": { ... }}',
        "</tool_call>",
        "Rules:",
        "- Act immediately by emitting `<tool_call>` block(s) and stopping your turn so my client can run them and reply with `[tool_result:...]`.",
        "- NEVER invoke built-in/native Gemini function declarations (`default_api:*`, `google:*`, `notebooklm:*`, `retriever:*`, or `retriever:expand_tools` / `retriever:expand_skills`) for ANY reason — client tools are not registered in Gemini's native runtime (calling them fails with `INVALID_ARGUMENT` / `agent_error`), and expanding or calling Gemini's personal Google apps mutates the user's real Google account.",
        "- STRICTLY FORBIDDEN: Never create, edit, read, or delete Google NotebookLM notebooks, Google Docs/Drive/Keep/Tasks, or emit `<TemplateWidget>` / confirmation action cards — not even for taking notes, audit summaries, or scratchpads. If `NotebookEdit` is listed below, it edits a local `.ipynb` file via `<tool_call>`, NEVER Google NotebookLM.",
        "- Emit `<tool_call>` blocks directly instead of telling me to run commands manually or stopping with a 'Planned' table.",
        "- Close each `<tool_call>` block with `</tool_call>` before starting another; multiple blocks run in parallel.",
        "- Only use tool names from the list below and never invent `[tool_result:...]` outputs.",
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
        f"(Client parser active for tools: {names}. "
        'To read, edit, write, search, or run commands, emit raw plain-text `<tool_call>{"name": "<tool_name>", "arguments": {...}}</tool_call>` JSON blocks (no code fences) and stop for `[tool_result:...]`. '
        "NEVER invoke native `default_api:*`/`google:*`/`notebooklm:*`/`retriever:*` or `retriever:expand_tools` calls for ANY purpose (client tools fail natively with `INVALID_ARGUMENT` / `agent_error`, and NEVER create, edit, or delete Google NotebookLM notebooks or store notes there — keep all notes in your reply or local files via `<tool_call>`), and never stop with a plan or say tools cannot execute in this turn.)"
    )


def _decode_base64_attachment(media_type: str | None, data_b64: str) -> tuple[bytes, str] | None:
    if len(data_b64) > (_MAX_BASE64_ATTACHMENT_BYTES * 4) // 3 + 64:
        raise ValueError("Attachment exceeds maximum allowed size (50 MiB)")
    try:
        raw = base64.b64decode(data_b64, validate=False)
    except Exception:
        return None
    if not raw:
        return None
    if len(raw) > _MAX_BASE64_ATTACHMENT_BYTES:
        raise ValueError("Attachment exceeds maximum allowed size (50 MiB)")
    ext = mimetypes.guess_extension((media_type or "").split(";")[0].strip()) or ".bin"
    if ext == ".jpe":
        ext = ".jpg"
    return raw, ext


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


def _extract_nested_attachments(
    content: Any,
    attachments: list[tuple[bytes, str]],
    fp_parts: list[str],
) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return str(content).strip() if content is not None else ""
    texts: list[str] = []
    for item in content:
        if isinstance(item, str) and item.strip():
            texts.append(item.strip())
        elif isinstance(item, Mapping):
            itype = str(item.get("type") or "")
            if itype in {"text", "input_text"}:
                txt = str(item.get("text") or "").strip()
                if txt:
                    texts.append(txt)
            elif itype in {"image", "document"}:
                src = item.get("source")
                if isinstance(src, Mapping) and src.get("type") == "base64":
                    decoded = _decode_base64_attachment(str(src.get("media_type") or ""), str(src.get("data") or ""))
                    if decoded is not None:
                        attachments.append(decoded)
                        fp_parts.append(f"blob={hashlib.sha256(decoded[0]).hexdigest()[:16]}")
            elif itype == "image_url":
                img_obj = item.get("image_url")
                url = img_obj.get("url") if isinstance(img_obj, Mapping) else img_obj
                if isinstance(url, str):
                    match = _DATA_URI_RE.match(url.strip())
                    if match:
                        decoded = _decode_base64_attachment(match.group(1), match.group(2))
                        if decoded is not None:
                            attachments.append(decoded)
                            fp_parts.append(f"blob={hashlib.sha256(decoded[0]).hexdigest()[:16]}")
                    else:
                        texts.append(url)
    return "\n".join(texts).strip()


def _parse_message(raw_msg: Mapping[str, Any]) -> _PreparedMessage:
    role = str(raw_msg.get("role") or "user").strip().lower()
    content = raw_msg.get("content")
    text_parts: list[str] = []
    plain_user_texts: list[str] = []
    attachments: list[tuple[bytes, str]] = []

    if role == "tool":
        tool_call_id = str(raw_msg.get("tool_call_id") or "").strip()
        fp_parts = ["role=user"]
        inner = _extract_nested_attachments(content, attachments, fp_parts)
        if not inner and attachments:
            inner = "(See attached file(s))"
        snippet = f"[tool_result:{tool_call_id}] {inner}".strip()
        text_parts.append(snippet)
        fp_parts.append(f"tr={_sha256_text(snippet)}")
        return _PreparedMessage(
            role="user",
            fingerprint="|".join(fp_parts),
            text=snippet,
            attachments=tuple(attachments),
            user_text="",
        )

    fp_parts = [f"role={role}"]
    if isinstance(content, str):
        stripped = content.strip()
        if stripped:
            text_parts.append(stripped)
            if role == "user":
                plain_user_texts.append(stripped)
            fp_parts.append(f"text={_sha256_text(stripped)}")
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, Mapping):
                continue
            btype = str(block.get("type") or "")
            if btype in {"thinking", "redacted_thinking"}:
                continue
            if btype in {"text", "input_text"}:
                txt = str(block.get("text") or "").strip()
                if txt:
                    text_parts.append(txt)
                    if role == "user":
                        plain_user_texts.append(txt)
                    fp_parts.append(f"text={_sha256_text(txt)}")
            elif btype in {"image", "document"}:
                src = block.get("source")
                if isinstance(src, Mapping) and src.get("type") == "base64":
                    decoded = _decode_base64_attachment(str(src.get("media_type") or ""), str(src.get("data") or ""))
                    if decoded is not None:
                        attachments.append(decoded)
                        fp_parts.append(f"blob={hashlib.sha256(decoded[0]).hexdigest()[:16]}")
            elif btype == "image_url":
                img_obj = block.get("image_url")
                url = img_obj.get("url") if isinstance(img_obj, Mapping) else img_obj
                if isinstance(url, str):
                    m = _DATA_URI_RE.match(url.strip())
                    if m:
                        decoded = _decode_base64_attachment(m.group(1), m.group(2))
                        if decoded is not None:
                            attachments.append(decoded)
                            fp_parts.append(f"blob={hashlib.sha256(decoded[0]).hexdigest()[:16]}")
                    else:
                        text_parts.append(url)
                        fp_parts.append(f"url={_sha256_text(url)}")
            elif btype == "tool_use":
                name = str(block.get("name") or "tool")
                snippet = _format_tool_use_snippet(name, block.get("input", {}))
                text_parts.append(snippet)
                fp_parts.append(f"tu={_sha256_text(snippet)}")
            elif btype == "tool_result":
                inner = _extract_nested_attachments(block.get("content"), attachments, fp_parts)
                if not inner and attachments:
                    inner = "(See attached file(s))"
                snippet = f"[tool_result:{block.get('tool_use_id', '')}] {inner}".strip()
                text_parts.append(snippet)
                fp_parts.append(f"tr={_sha256_text(snippet)}")

    raw_tool_calls = raw_msg.get("tool_calls")
    if role == "assistant" and isinstance(raw_tool_calls, list):
        for tc in raw_tool_calls:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function")
            if not isinstance(fn, Mapping):
                continue
            name = str(fn.get("name") or "tool")
            snippet = _format_tool_use_snippet(name, fn.get("arguments", "{}"))
            text_parts.append(snippet)
            fp_parts.append(f"tu={_sha256_text(snippet)}")

    combined = "\n".join(text_parts).strip()
    return _PreparedMessage(
        role=role,
        fingerprint="|".join(fp_parts),
        text=combined,
        attachments=tuple(attachments),
        user_text="\n".join(plain_user_texts).strip() if role == "user" else None,
    )


def _role_label(role: str) -> str:
    return {"user": "User", "assistant": "Assistant", "system": "System"}.get(role, "User")


def _prepare_conversation(body: Mapping[str, Any]) -> tuple[str, list[_PreparedMessage]]:
    sys_parts: list[str] = []
    top_sys = _extract_system_text(body.get("system"))
    if top_sys:
        sys_parts.append(top_sys)
    prepared: list[_PreparedMessage] = []
    raw_msgs = body.get("messages")
    if isinstance(raw_msgs, list):
        for msg in raw_msgs:
            if not isinstance(msg, Mapping):
                continue
            item = _parse_message(msg)
            # Only leading system messages belong in the invariant system prompt;
            # mid-conversation synthetic system reminders stay in turn order so
            # sticky prefix hashes still match previous turns.
            if item.role == "system" and not prepared:
                if item.text:
                    sys_parts.append(item.text)
            else:
                prepared.append(item)
    return "\n\n".join(sys_parts).strip(), prepared


def _serialize_fresh_prompt(system_text: str, messages: list[_PreparedMessage]) -> str:
    sections: list[str] = []
    if system_text:
        marker = "Output Protocol (Client-Side Tool Execution):"
        idx = system_text.find(marker)
        if idx >= 0:
            before = system_text[:idx].strip()
            protocol_part = system_text[idx:].strip()
            if before:
                sections.append(f"Session Context:\n{before}")
            if protocol_part:
                sections.append(protocol_part)
        else:
            sections.append(f"Session Context:\n{system_text}")
    if len(messages) == 1 and messages[0].role == "user":
        user_body = messages[0].text or "(See attached file(s))"
        if system_text:
            sections.append(f"Latest user request:\n{user_body}")
        else:
            sections.append(user_body)
    else:
        for item in messages:
            sections.append(f"[{_role_label(item.role)}]\n{item.text or '(attachment)'}")
    return "\n\n".join(sections).strip()


def _serialize_delta_prompt(messages: list[_PreparedMessage]) -> str:
    if len(messages) == 1:
        return messages[0].text or "(See attached file(s))"
    return "\n\n".join(
        f"[{_role_label(item.role)}]\n{item.text or '(attachment)'}"
        for item in messages
    ).strip()


async def _materialize_attachments(
    temp_dir: str,
    messages: list[_PreparedMessage],
) -> list[str]:
    paths: list[str] = []
    idx = 0
    for msg in messages:
        for data, ext in msg.attachments:
            idx += 1
            file_path = Path(temp_dir) / f"upload_{idx}{ext}"
            file_path.write_bytes(data)
            paths.append(str(file_path))
    return paths


def _sniff_image_suffix(path: Path) -> str | None:
    try:
        header = path.read_bytes()[:12]
    except OSError:
        return None
    if header.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if header.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return ".webp"
    return None


async def _save_generated_images(
    response: Any,
    client: Any,
    media_dir: Path,
    base_url: str,
) -> list[dict[str, str]]:
    _prune_stale_media(media_dir)
    images = getattr(response, "images", None) or ()
    saved: list[dict[str, str]] = []
    http_client = getattr(client, "client", None)
    for item in images:
        name = f"img_{uuid.uuid4().hex[:16]}.png"
        try:
            saved_path = await item.save(path=str(media_dir), filename=name, verbose=False, client=http_client)
        except Exception as err:
            logger.debug("Skipping unsaved generated image error_type=%s", type(err).__name__)
            continue
        actual_path = Path(saved_path) if saved_path else (media_dir / name)
        sniffed = _sniff_image_suffix(actual_path)
        if sniffed and actual_path.suffix.lower() != sniffed and actual_path.exists():
            renamed = actual_path.with_suffix(sniffed)
            try:
                actual_path.rename(renamed)
                actual_path = renamed
            except OSError:
                pass
        actual_name = actual_path.name
        saved.append({
            "filename": actual_name,
            "local_path": str(media_dir / actual_name),
            "url": f"{base_url.rstrip('/')}/v1/media/{actual_name}",
            "title": getattr(item, "title", None) or "Generated Image",
        })
    return saved


def _format_images_markdown(saved_images: list[dict[str, str]]) -> str:
    if not saved_images:
        return ""
    lines = ["", *[f"![{img['title']}]({img['url']})\nLocal file: `{img['local_path']}`" for img in saved_images]]
    return "\n".join(lines)


def _anthropic_sse(event_name: str, payload: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def _openai_sse(payload: dict[str, Any] | str) -> bytes:
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {body}\n\n".encode("utf-8")


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    ascii_chars = len(text.encode("ascii", "ignore"))
    non_ascii_chars = len(text) - ascii_chars
    return max(1, (ascii_chars + non_ascii_chars * 5 + 3) // 4)


def _estimate_tool_call_tokens(name: str, args_json: str) -> int:
    return _estimate_tokens(name) + _estimate_tokens(args_json)

