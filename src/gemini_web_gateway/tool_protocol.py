"""Tool protocol parsing, media/attachment handling, prompt serialization, and SSE helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import re
from typing import Any

from gemini_web_core.services.process_session_transport import is_process_session_metadata
from gemini_web_core.utils import extract_remote_chat_id

from .tool_protocol_media import (
    _DATA_URI_RE as _DATA_URI_RE,
    _DEFAULT_CONTEXT_FILE_BYTES as _DEFAULT_CONTEXT_FILE_BYTES,
    _DEFAULT_INLINE_PROMPT_MAX_BYTES as _DEFAULT_INLINE_PROMPT_MAX_BYTES,
    _LATEST_INLINE_MAX_BYTES as _LATEST_INLINE_MAX_BYTES,
    _MAX_BASE64_ATTACHMENT_BYTES as _MAX_BASE64_ATTACHMENT_BYTES,
    _MEDIA_MAX_AGE_SECONDS as _MEDIA_MAX_AGE_SECONDS,
    _SAFE_MEDIA_NAME as _SAFE_MEDIA_NAME,
    _TOOLS_BRIDGE_INLINE_MAX_BYTES as _TOOLS_BRIDGE_INLINE_MAX_BYTES,
    _anthropic_sse as _anthropic_sse,
    _context_file_bytes as _context_file_bytes,
    _decode_base64_attachment as _decode_base64_attachment,
    _estimate_tokens as _estimate_tokens,
    _estimate_tool_call_tokens as _estimate_tool_call_tokens,
    _format_images_markdown as _format_images_markdown,
    _http_api_attr as _http_api_attr,
    _inline_prompt_max_bytes as _inline_prompt_max_bytes,
    _is_tool_result_text as _is_tool_result_text,
    _media_dir as _media_dir,
    _openai_sse as _openai_sse,
    _prune_stale_media as _prune_stale_media,
    _save_generated_images as _save_generated_images,
    _sniff_image_suffix as _sniff_image_suffix,
    _spill_large_prompt_to_file as _spill_large_prompt_to_file,
)
from .tool_protocol_schemas import (
    _compact_schema as _compact_schema,
    _extract_tools as _extract_tools,
    _format_param_type as _format_param_type,
    _format_sticky_tool_reminder as _format_sticky_tool_reminder,
    _format_tool_signature as _format_tool_signature,
    _format_tool_use_snippet as _format_tool_use_snippet,
    _format_tools_instructions as _format_tools_instructions,
)

logger = logging.getLogger(__name__)

_BILLING_HEADER_LINE_RE = re.compile(r"^x-anthropic-billing-header\s*:", re.IGNORECASE)
_VOLATILE_STICKY_SYSTEM_LINE_RE = re.compile(
    r"^(?:x-anthropic-billing-header\s*:"
    r"|`?claude-mem`?(?:\s+(?:has\s+paused|observer\s+outage|reported\s+an?\s+observer\s+outage)|[^\n]*failed\s+\d+\s+times\s+in\s+a\s+row)"
    r"|[^\n]*observer[^\n]*failed\s+\d+\s+times\s+in\s+a\s+row"
    r"|-\s+Requirement:\s+Output\s+(?:at\s+least\s+one|a)\s+`<tool_call>`\s+block\b.*in\s+this\s+reply\.?$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _PreparedMessage:
    role: str
    fingerprint: str
    text: str
    attachments: tuple[tuple[bytes, str], ...] = ()
    user_text: str | None = None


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


_ROUTING_PROTOCOL_MARKERS = (
    "Action Routing Protocol:",
    "Output Protocol (Client-Side Tool Execution):",
)


def _extract_tools_bridge_section(effective_system: str) -> str:
    idx = -1
    for marker in (
        *_ROUTING_PROTOCOL_MARKERS,
        "[Tool Calling Interface",
        "[Local Client Tools Bridge",
    ):
        idx = effective_system.find(marker)
        if idx >= 0:
            break
    if idx < 0:
        return ""
    section = effective_system[idx:].strip()
    if len(section.encode("utf-8")) > _TOOLS_BRIDGE_INLINE_MAX_BYTES:
        return ""
    return section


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
    if (
        "x-anthropic-billing-header" not in lower
        and "claude-mem" not in lower
        and "- requirement: output " not in lower
    ):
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
    tools_part = normalized[idx + len(avail_marker) :]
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
        idx = -1
        for marker in _ROUTING_PROTOCOL_MARKERS:
            idx = system_text.find(marker)
            if idx >= 0:
                break
        if idx >= 0:
            before = system_text[:idx].strip()
            protocol_part = system_text[idx:].strip()
            if protocol_part:
                sections.append(protocol_part)
            if before:
                sections.append(f"Session Context:\n{before}")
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
    return "\n\n".join(f"[{_role_label(item.role)}]\n{item.text or '(attachment)'}" for item in messages).strip()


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
