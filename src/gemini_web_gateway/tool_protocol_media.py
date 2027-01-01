"""Media storage, attachment decoding, image persistence, and SSE helpers."""

from __future__ import annotations

import base64
from contextlib import suppress
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any
import uuid

logger = logging.getLogger(__name__)

_MEDIA_MAX_AGE_SECONDS = 86400.0
_DEFAULT_CONTEXT_FILE_BYTES = 512000
_DEFAULT_INLINE_PROMPT_MAX_BYTES = 700000
_LATEST_INLINE_MAX_BYTES = 12000
_TOOLS_BRIDGE_INLINE_MAX_BYTES = 64000
_MAX_BASE64_ATTACHMENT_BYTES = 50 * 1024 * 1024
_SAFE_MEDIA_NAME = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL)


def _http_api_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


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
            parts.append(
                "The full latest `[tool_result:...]` outputs are at the end of `message.txt`; read them from there and continue the task directly."
            )
    elif bridge:
        parts = [
            "The attached `message.txt` holds the earlier turns of this active session. "
            "Continue directly from the latest state, following all system instructions and tool definitions inside it, "
            "and fulfill the latest user request directly using your active tools whenever needed."
        ]
        parts.append(bridge)
        if latest and len(latest.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES:
            parts.append(f"Latest user request:\n{latest}")
        else:
            parts.append(
                "The latest user request is at the end of `message.txt`; read it from there and fulfill it directly."
            )
    else:
        parts = [
            "The attached `message.txt` holds the earlier turns of this conversation. "
            "Continue from the latest state, following any system instructions inside it, "
            "and respond to the latest user message."
        ]
        if latest and len(latest.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES:
            parts.append(f"Latest user message:\n{latest}")
        else:
            parts.append(
                "The latest user message is at the end of `message.txt`; read it from there and respond directly."
            )
    parts.append("Everything above this line is instruction, not user input.")
    return "\n\n".join(parts), ctx_file, tmp_dir


def _is_tool_result_text(text: str) -> bool:
    return text.lstrip().startswith("[tool_result:")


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
        saved.append(
            {
                "filename": actual_name,
                "local_path": str(media_dir / actual_name),
                "url": f"{base_url.rstrip('/')}/v1/media/{actual_name}",
                "title": getattr(item, "title", None) or "Generated Image",
            }
        )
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
