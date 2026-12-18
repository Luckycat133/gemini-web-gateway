"""Anthropic and OpenAI inference endpoints (/v1/messages, /v1/chat/completions, /v1/images/generations, /v1/images/edits)."""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import nullcontext, suppress
from email.parser import BytesParser
from email.policy import default as email_default_policy
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any
import uuid

from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from gemini_web_core.client_wrapper import initialize_client
from gemini_web_core.services.process_session_transport import (
    process_session_enabled,
    process_session_models,
)
from gemini_web_core.utils import extract_remote_chat_id

from .concurrency import (
    _ChatRetriesPaused,
    _ConcurrencyLimiter,
    _api_error_response_parts,
    _collect_events_with_disconnect,
)
from .protocol import (
    _anthropic_sse,
    _estimate_tokens,
    _extract_tools,
    _format_tools_instructions,
    _openai_sse,
    _prepare_conversation,
    _resolve_model_and_thinking,
    _save_generated_images,
)
from .routes_gateway import _temporary_chat_enabled
from .sticky_store import StickyChatStore, _cleanup_chat_ids
from .stream_filter import _iter_with_keepalive
from .telemetry import GatewayTelemetry, RequestRecord

_IMAGE_SIZE_MAP: dict[str, tuple[str | None, str | None]] = {
    "1024x1024": ("1:1", "1K"),
    "2048x2048": ("1:1", "2K"),
    "1792x1024": ("16:9", None),
    "1344x768": ("16:9", None),
    "1920x1080": ("16:9", "2K"),
    "2560x1440": ("16:9", "2K"),
    "1024x1792": ("9:16", None),
    "768x1344": ("9:16", None),
    "1080x1920": ("9:16", "2K"),
    "1440x2560": ("9:16", "2K"),
    "1536x1024": ("4:3", None),
    "1200x896": ("4:3", None),
    "1152x896": ("4:3", None),
    "1024x768": ("4:3", None),
    "1024x1536": ("3:4", None),
    "896x1200": ("3:4", None),
    "896x1152": ("3:4", None),
    "768x1024": ("3:4", None),
    "1k": (None, "1K"),
    "2k": (None, "2K"),
    "1:1": ("1:1", None),
    "9:16": ("9:16", None),
    "3:4": ("3:4", None),
    "4:3": ("4:3", None),
    "16:9": ("16:9", None),
}
_VALID_IMAGE_ASPECTS = frozenset({"1:1", "9:16", "3:4", "4:3", "16:9"})
_VALID_IMAGE_RESOLUTIONS = frozenset({"1K", "2K"})
_VALID_IMAGE_FORMATS = frozenset({"image", "gif"})
_MAX_EDIT_IMAGES = 10
_MAX_EDIT_IMAGE_BYTES = 25 * 1024 * 1024
_MAX_EDIT_BODY_BYTES = 64 * 1024 * 1024


def _sniff_image_ext(data: bytes, filename: str = "") -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return ".gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    ext = Path(filename).suffix.lower() if filename else ""
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        return ".jpg" if ext == ".jpeg" else ext
    return None


def _decode_image_b64(raw: str) -> tuple[bytes | None, str | None]:
    text = raw.strip()
    if not text:
        return None, "Empty image payload."
    if text.startswith("data:"):
        comma = text.find(",")
        if comma == -1 or ";base64" not in text[:comma].lower():
            return None, "Image data URL must be base64-encoded."
        text = text[comma + 1 :]
    if len(text) > (_MAX_EDIT_IMAGE_BYTES * 4) // 3 + 128:
        return None, f"Image exceeds maximum allowed size ({_MAX_EDIT_IMAGE_BYTES // (1024 * 1024)} MiB)."
    try:
        data = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None, "Invalid base64 image data."
    if not data:
        return None, "Empty image payload."
    if len(data) > _MAX_EDIT_IMAGE_BYTES:
        return None, f"Image exceeds maximum allowed size ({_MAX_EDIT_IMAGE_BYTES // (1024 * 1024)} MiB)."
    if _sniff_image_ext(data) is None:
        return None, "Unsupported image bytes (expected PNG, JPEG, WebP, or GIF)."
    return data, None


async def _parse_image_edit_request(
    request: Request,
) -> tuple[dict[str, Any] | None, list[tuple[str, bytes]] | None, str | None]:
    content_type = (request.headers.get("content-type") or "").strip()
    ct_lower = content_type.lower()
    if ct_lower.startswith("multipart/form-data"):
        raw_body = await request.body()
        if len(raw_body) > _MAX_EDIT_BODY_BYTES:
            return None, None, f"Multipart request exceeds maximum size ({_MAX_EDIT_BODY_BYTES // (1024 * 1024)} MiB)."
        msg = BytesParser(policy=email_default_policy).parsebytes(
            f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + raw_body
        )
        if not msg.is_multipart():
            return None, None, "Malformed multipart/form-data request body."
        fields: dict[str, Any] = {}
        images: list[tuple[str, bytes]] = []
        for part in msg.iter_parts():
            field_name = part.get_param("name", header="content-disposition")
            if not isinstance(field_name, str) or not field_name:
                continue
            filename = part.get_filename()
            payload = part.get_payload(decode=True)
            if payload is None:
                continue
            if field_name in {"image", "image[]"}:
                if len(images) >= _MAX_EDIT_IMAGES:
                    return None, None, f"At most {_MAX_EDIT_IMAGES} images are supported per edit request."
                if not payload:
                    return None, None, "Uploaded image file must not be empty."
                if len(payload) > _MAX_EDIT_IMAGE_BYTES:
                    return None, None, f"Image exceeds maximum allowed size ({_MAX_EDIT_IMAGE_BYTES // (1024 * 1024)} MiB)."
                ext = _sniff_image_ext(payload, filename or "")
                if ext is None:
                    return None, None, "Unsupported image file (expected PNG, JPEG, WebP, or GIF)."
                images.append((f"input_{len(images)}{ext}", payload))
            elif filename is None:
                fields[field_name] = payload.decode("utf-8", errors="replace")
        if not images:
            return None, None, "At least one 'image' file is required."
        return fields, images, None

    try:
        body = await request.json()
    except Exception:
        return None, None, "Malformed request body (expected multipart/form-data or JSON object)."
    if not isinstance(body, Mapping):
        return None, None, "Expected JSON object."
    raw_items: list[Any] = []
    if body.get("images") is not None:
        if not isinstance(body["images"], list) or not body["images"]:
            return None, None, "'images' must be a non-empty list of base64 image strings."
        raw_items.extend(body["images"])
    if body.get("image") is not None:
        if isinstance(body["image"], list):
            raw_items.extend(body["image"])
        else:
            raw_items.append(body["image"])
    if not raw_items:
        return None, None, "At least one 'image' or 'images' entry is required."
    if len(raw_items) > _MAX_EDIT_IMAGES:
        return None, None, f"At most {_MAX_EDIT_IMAGES} images are supported per edit request."
    images = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, str):
            return None, None, "Each image must be a base64 string or data URL."
        data, err = _decode_image_b64(item)
        if err is not None or data is None:
            return None, None, err or "Invalid image payload."
        ext = _sniff_image_ext(data) or ".png"
        images.append((f"input_{idx}{ext}", data))
    return dict(body), images, None


def _parse_image_generation_options(
    body: dict[str, Any],
) -> tuple[str | None, str | None, str | None, str | None]:
    aspect_ratio: str | None = None
    resolution: str | None = None
    size_raw = body.get("size")
    if size_raw is not None:
        size_key = str(size_raw).strip().lower()
        if size_key:
            mapped = _IMAGE_SIZE_MAP.get(size_key)
            if mapped is None:
                return (
                    None,
                    None,
                    None,
                    "Unsupported size. Use 1024x1024, 2048x2048, 1792x1024, 1024x1792, 1536x1024, 1024x1536, 1K, 2K, or an aspect ratio.",
                )
            aspect_ratio, resolution = mapped
    aspect_raw = body.get("aspect_ratio")
    if aspect_raw is not None:
        aspect_ratio = str(aspect_raw).strip()
        if aspect_ratio not in _VALID_IMAGE_ASPECTS:
            return None, None, None, "aspect_ratio must be one of '1:1', '9:16', '3:4', '4:3', or '16:9'."
    res_raw = body.get("resolution") if body.get("resolution") is not None else body.get("image_size")
    explicit_resolution = res_raw is not None
    if res_raw is not None:
        resolution = str(res_raw).strip().upper()
        if resolution not in _VALID_IMAGE_RESOLUTIONS:
            return None, None, None, "resolution must be '1K' or '2K'."
    fmt_raw = body.get("output_format")
    output_format: str | None = None
    if fmt_raw is not None:
        output_format = str(fmt_raw).strip().lower()
        if output_format not in _VALID_IMAGE_FORMATS:
            return None, None, None, "output_format must be 'image' or 'gif'."
    if output_format == "gif":
        if explicit_resolution:
            return None, None, None, "resolution is not supported when output_format is 'gif'."
        resolution = None
        if aspect_ratio is not None and aspect_ratio not in {"16:9", "9:16"}:
            return None, None, None, "aspect_ratio for GIF images must be '16:9' or '9:16'."
    return aspect_ratio, resolution, output_format, None


def _enter_image_scope(
    client: Any,
    *,
    aspect_ratio: str | None,
    resolution: str | None,
    output_format: str | None,
) -> Any:
    scope_factory = getattr(client, "image_generation_scope", None)
    if not callable(scope_factory):
        return nullcontext()
    try:
        params = inspect.signature(scope_factory).parameters
    except (TypeError, ValueError):
        params = {}
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs: dict[str, Any] = {}
    for name, value in (
        ("aspect_ratio", aspect_ratio),
        ("resolution", resolution),
        ("output_format", output_format),
    ):
        if value is not None and (name in params or has_var_kw):
            kwargs[name] = value
    return scope_factory(**kwargs)


def _http_api_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _time_mod() -> Any:
    return _http_api_attr("time", time)


def _header_truthy(request: Request, *names: str) -> bool:
    for name in names:
        raw = (request.headers.get(name) or "").strip().lower()
        if raw in {"1", "true", "yes", "on"}:
            return True
    return False


def _resolve_temporary_chat(request: Request, *, one_shot: bool) -> bool:
    raw = (request.headers.get("X-Gemini-Temporary") or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    temp_fn = _http_api_attr("_temporary_chat_enabled", _temporary_chat_enabled)
    return bool(one_shot or temp_fn())


def build_inference_routes(
    *,
    store: StickyChatStore,
    limiter: _ConcurrencyLimiter,
    telemetry: GatewayTelemetry,
    media_dir: Path,
    execute_gemini_stream: Callable[..., Awaitable[tuple[bool, str | None, int, AsyncIterator[tuple[str, Any]]]]],
    upstream_timeout_fn: Callable[..., float],
) -> list[Route]:
    """Build Anthropic Messages, token counting, OpenAI Chat Completions, and Image Generation routes."""

    def _chat_error(err: Exception, *, anthropic: bool) -> tuple[int, dict[str, Any], dict[str, str]]:
        code, error_type, message, headers = _api_error_response_parts(err, anthropic=anthropic)
        error: dict[str, Any] = {"type": error_type, "message": message}
        if isinstance(err, _ChatRetriesPaused):
            remaining = limiter.process_session_cooldowns().get(err.model, 0)
            error.update(
                model=f"gemini-4-{err.model}",
                attempts=err.attempts,
                retry_cooldown_seconds=remaining,
                should_retry=False,
                hint=(f"{err.model} generation failed. Automatic retries paused for {remaining}s. "
                      "New requests can still run once." if remaining else "Automatic retries are available again."),
            )
        body = {"type": "error", "error": error} if anthropic else {"error": error}
        return code, body, headers

    def _base_headers(
        *,
        request_id: str,
        sticky_hit: bool,
        chat_id: str | None,
        temporary_chat: bool | None = None,
    ) -> dict[str, str]:
        snap = limiter.snapshot()
        temp_fn = _http_api_attr("_temporary_chat_enabled", _temporary_chat_enabled)
        effective_temp = temp_fn() if temporary_chat is None else temporary_chat
        hdrs = {
            "X-Request-Id": request_id,
            "X-Gemini-Sticky-Session": "hit" if sticky_hit else "miss",
            "X-Gemini-Temporary-Chat": "1" if effective_temp else "0",
            "X-Gemini-Cache-TTL": str(int(store.idle_ttl_seconds)),
            "X-RateLimit-Limit-Requests": str(snap["max"]),
            "X-RateLimit-Remaining-Requests": str(max(0, snap["max"] - snap["active"])),
        }
        if chat_id:
            hdrs["X-Gemini-Chat-Id"] = chat_id
        return hdrs

    async def _read_json_object(request: Request, *, anthropic: bool) -> tuple[Mapping[str, Any] | None, JSONResponse | None]:
        def _invalid(message: str) -> JSONResponse:
            err_body: dict[str, Any] = {"error": {"type": "invalid_request_error", "message": message}}
            if anthropic:
                err_body["type"] = "error"
            return JSONResponse(err_body, status_code=400)

        try:
            body = await request.json()
        except Exception:
            return None, _invalid("Malformed JSON request body")
        if not isinstance(body, Mapping):
            return None, _invalid("Expected JSON object")
        try:
            json.dumps(body, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            return None, _invalid("Request JSON contains invalid lone UTF-16 surrogate code points")
        return body, None

    async def count_tokens(request: Request) -> JSONResponse:
        body_map, err_resp = await _read_json_object(request, anthropic=True)
        if err_resp is not None or body_map is None:
            return err_resp or JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": "Expected JSON object"}}, status_code=400)
        try:
            sys_text, msgs = _prepare_conversation(body_map)
        except ValueError as exc:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}}, status_code=400)
        tools, choice_mode = _extract_tools(body_map)
        effective_system = "\n\n".join(p for p in (sys_text, _format_tools_instructions(tools, choice_mode)) if p)
        total = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in msgs)
        return JSONResponse({"input_tokens": max(1, total)})

    async def anthropic_messages(request: Request) -> Response:
        body, err_resp = await _read_json_object(request, anthropic=True)
        if err_resp is not None or body is None:
            return err_resp or JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": "Expected JSON object"}}, status_code=400)
        try:
            system_text, messages = _prepare_conversation(body)
        except ValueError as exc:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}}, status_code=400)
        if not messages:
            return JSONResponse(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "messages must not be empty"}},
                status_code=400,
            )
        tools, choice_mode = _extract_tools(body)
        tools_prompt = _format_tools_instructions(tools, choice_mode)
        effective_system = "\n\n".join(p for p in (system_text, tools_prompt) if p)
        allowed_tools = {t["name"] for t in tools}

        raw_out_cfg = body.get("output_config")
        raw_think_cfg = body.get("thinking")
        out_cfg: Mapping[str, Any] = raw_out_cfg if isinstance(raw_out_cfg, Mapping) else {}
        think_cfg: Mapping[str, Any] = raw_think_cfg if isinstance(raw_think_cfg, Mapping) else {}
        requested_model = str(body.get("model") or "gemini-4-hydrogen")
        raw_max_val = body.get("max_tokens")
        raw_max_tokens = raw_max_val if (isinstance(raw_max_val, int) and not isinstance(raw_max_val, bool)) else None
        model, thinking_level = _resolve_model_and_thinking(
            requested_model,
            effort=str(out_cfg.get("effort") or "") or None,
            thinking_type=str(think_cfg.get("type") or "") or None,
            max_tokens=raw_max_tokens,
            has_tools=bool(tools),
        )
        one_shot = (
            _header_truthy(request, "X-Gemini-Temporary", "X-Gemini-One-Shot")
            or (not tools and isinstance(raw_max_tokens, int) and 0 < raw_max_tokens <= 128 and len(messages) == 1)
        )
        temporary_chat = _resolve_temporary_chat(request, one_shot=one_shot)
        base_url = str(request.base_url).rstrip("/")
        total_input_tokens = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
        exec_stream_fn = _http_api_attr("_execute_gemini_stream", execute_gemini_stream)
        try:
            sticky_hit, chat_id, cached_tokens, events = await exec_stream_fn(
                store=store,
                limiter=limiter,
                endpoint="/v1/messages",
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
            code, error_body, err_hdrs = _chat_error(err, anthropic=True)
            status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=True)
            telemetry.record(
                RequestRecord(
                    id=f"req_{uuid.uuid4().hex[:12]}",
                    timestamp=_time_mod().time(),
                    endpoint="/v1/messages",
                    model=model,
                    thinking_level=thinking_level,
                    transport="process_session" if (process_session_enabled() and model in process_session_models()) else "stream_generate",
                    temporary=temporary_chat,
                    sticky_hit=False,
                    tools_count=len(allowed_tools),
                    tool_calls_count=0,
                    input_tokens_est=total_input_tokens,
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

        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        headers = _base_headers(request_id=msg_id, sticky_hit=sticky_hit, chat_id=chat_id, temporary_chat=temporary_chat)
        if sticky_hit:
            cache_read_tokens = min(cached_tokens, max(0, total_input_tokens - 1))
            cache_creation_tokens = 0
            uncached_input_tokens = max(1, total_input_tokens - cache_read_tokens)
        elif not one_shot:
            cache_read_tokens = 0
            cache_creation_tokens = min(_estimate_tokens(effective_system), max(0, total_input_tokens - 1))
            uncached_input_tokens = max(1, total_input_tokens - cache_creation_tokens)
        else:
            cache_read_tokens = 0
            cache_creation_tokens = 0
            uncached_input_tokens = max(1, total_input_tokens)
        anthropic_input_usage = {
            "input_tokens": uncached_input_tokens,
            "cache_creation_input_tokens": cache_creation_tokens,
            "cache_read_input_tokens": cache_read_tokens,
        }

        if body.get("stream"):
            async def sse_gen() -> AsyncIterator[bytes]:
                try:
                    yield _anthropic_sse("message_start", {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": requested_model,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {**anthropic_input_usage, "output_tokens": 0},
                        },
                    })
                    block_idx = 0
                    thinking_open = False
                    text_open = False
                    text_idx = 0
                    out_text = ""
                    tool_count = 0
                    tool_arg_chars = 0
                    keepalive_fn = _http_api_attr("_iter_with_keepalive", _iter_with_keepalive)
                    async for kind, payload in keepalive_fn(events):
                        if kind == "keepalive":
                            yield _anthropic_sse("ping", {"type": "ping"})
                        elif kind == "thinking":
                            if not thinking_open:
                                thinking_open = True
                                yield _anthropic_sse("content_block_start", {
                                    "type": "content_block_start",
                                    "index": block_idx,
                                    "content_block": {"type": "thinking", "thinking": ""},
                                })
                            yield _anthropic_sse("content_block_delta", {
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {"type": "thinking_delta", "thinking": payload},
                            })
                        elif kind == "text":
                            if thinking_open:
                                yield _anthropic_sse("content_block_delta", {
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {"type": "signature_delta", "signature": "gemini-web"},
                                })
                                yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                                thinking_open = False
                                block_idx += 1
                            if not text_open:
                                text_open = True
                                text_idx = block_idx
                                yield _anthropic_sse("content_block_start", {
                                    "type": "content_block_start",
                                    "index": text_idx,
                                    "content_block": {"type": "text", "text": ""},
                                })
                            out_text += str(payload)
                            yield _anthropic_sse("content_block_delta", {
                                "type": "content_block_delta",
                                "index": text_idx,
                                "delta": {"type": "text_delta", "text": payload},
                            })
                        elif kind == "tool_use":
                            if thinking_open:
                                yield _anthropic_sse("content_block_delta", {
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {"type": "signature_delta", "signature": "gemini-web"},
                                })
                                yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                                thinking_open = False
                                block_idx += 1
                            if text_open:
                                yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": text_idx})
                                text_open = False
                                block_idx += 1
                            tool_idx = block_idx
                            block_idx += 1
                            tool_count += 1
                            args_json = json.dumps(payload["input"], ensure_ascii=False)
                            tool_arg_chars += len(args_json)
                            yield _anthropic_sse("content_block_start", {
                                "type": "content_block_start",
                                "index": tool_idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": payload["id"],
                                    "name": payload["name"],
                                    "input": {},
                                },
                            })
                            yield _anthropic_sse("content_block_delta", {
                                "type": "content_block_delta",
                                "index": tool_idx,
                                "delta": {"type": "input_json_delta", "partial_json": args_json},
                            })
                            yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": tool_idx})

                    if thinking_open:
                        yield _anthropic_sse("content_block_delta", {
                            "type": "content_block_delta",
                            "index": block_idx,
                            "delta": {"type": "signature_delta", "signature": "gemini-web"},
                        })
                        yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                        block_idx += 1
                    if not text_open and not out_text and tool_count == 0:
                        yield _anthropic_sse("content_block_start", {
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {"type": "text", "text": ""},
                        })
                        text_open = True
                        text_idx = block_idx
                    if text_open:
                        yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": text_idx})
                    stop_reason = "tool_use" if tool_count > 0 else "end_turn"
                    total_out_tokens = _estimate_tokens(out_text) + max(0, (tool_arg_chars + 3) // 4)
                    yield _anthropic_sse("message_delta", {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                        "usage": {"output_tokens": total_out_tokens},
                    })
                    yield _anthropic_sse("message_stop", {"type": "message_stop"})
                except Exception as err:
                    _code, error_body, _hdrs = _chat_error(err, anthropic=True)
                    yield _anthropic_sse("error", error_body)
                finally:
                    with suppress(Exception):
                        await events.aclose()  # type: ignore[attr-defined]

            return StreamingResponse(sse_gen(), media_type="text/event-stream", headers=headers)

        done_info: dict[str, Any] = {}
        thinking_buf: list[str] = []
        collect_fn = _http_api_attr("_collect_events_with_disconnect", _collect_events_with_disconnect)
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
                {"type": "error", "error": {"type": "client_cancelled", "message": "Client disconnected before completion."}},
                status_code=499,
            )
        except Exception as err:
            code, error_body, err_hdrs = _chat_error(err, anthropic=True)
            if not getattr(events, "telemetry_recorded", False):
                status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=True)
                telemetry.record(
                    RequestRecord(
                        id=f"req_{uuid.uuid4().hex[:12]}",
                        timestamp=_time_mod().time(),
                        endpoint="/v1/messages",
                        model=model,
                        thinking_level=thinking_level,
                        transport="process_session" if (process_session_enabled() and model in process_session_models()) else "stream_generate",
                        temporary=temporary_chat,
                        sticky_hit=False,
                        tools_count=len(allowed_tools),
                        tool_calls_count=0,
                        input_tokens_est=total_input_tokens,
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
        content_blocks: list[dict[str, Any]] = []
        if thinking_buf:
            content_blocks.append({"type": "thinking", "thinking": "".join(thinking_buf), "signature": "gemini-web"})
        final_text = str(done_info.get("text") or "")
        raw_done_tools = done_info.get("tool_calls")
        done_tools: list[dict[str, Any]] = raw_done_tools if isinstance(raw_done_tools, list) else []
        raw_done_blocks = done_info.get("blocks")
        if isinstance(raw_done_blocks, list) and raw_done_blocks:
            content_blocks.extend(raw_done_blocks)
        else:
            if final_text or not done_tools:
                content_blocks.append({"type": "text", "text": final_text})
            for call in done_tools:
                content_blocks.append({
                    "type": "tool_use",
                    "id": call["id"],
                    "name": call["name"],
                    "input": call["input"],
                })
        stop_reason = "tool_use" if done_tools else "end_turn"
        out_tokens = _estimate_tokens(final_text) + sum(
            _estimate_tokens(json.dumps(call["input"], ensure_ascii=False)) for call in done_tools
        )
        return JSONResponse(
            {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": requested_model,
                "content": content_blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {**anthropic_input_usage, "output_tokens": out_tokens},
            },
            headers=headers,
        )

    async def openai_chat_completions(request: Request) -> Response:
        body, err_resp = await _read_json_object(request, anthropic=False)
        if err_resp is not None or body is None:
            return err_resp or JSONResponse({"error": {"message": "Expected JSON object", "type": "invalid_request_error"}}, status_code=400)
        try:
            system_text, messages = _prepare_conversation(body)
        except ValueError as exc:
            return JSONResponse({"error": {"message": str(exc), "type": "invalid_request_error"}}, status_code=400)
        if not messages:
            return JSONResponse({"error": {"message": "messages must not be empty", "type": "invalid_request_error"}}, status_code=400)
        tools, choice_mode = _extract_tools(body)
        tools_prompt = _format_tools_instructions(tools, choice_mode)
        effective_system = "\n\n".join(p for p in (system_text, tools_prompt) if p)
        allowed_tools = {t["name"] for t in tools}

        requested_model = str(body.get("model") or "gemini-4-hydrogen")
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
        one_shot = (
            _header_truthy(request, "X-Gemini-Temporary", "X-Gemini-One-Shot")
            or (not tools and isinstance(raw_oai_max, int) and 0 < raw_oai_max <= 128 and len(messages) == 1)
        )
        temporary_chat = _resolve_temporary_chat(request, one_shot=one_shot)
        base_url = str(request.base_url).rstrip("/")
        prompt_tokens = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
        exec_stream_fn = _http_api_attr("_execute_gemini_stream", execute_gemini_stream)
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
            )
        except Exception as err:
            code, error_body, err_hdrs = _chat_error(err, anthropic=False)
            status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=False)
            telemetry.record(
                RequestRecord(
                    id=f"req_{uuid.uuid4().hex[:12]}",
                    timestamp=_time_mod().time(),
                    endpoint="/v1/chat/completions",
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

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        headers = _base_headers(request_id=req_id, sticky_hit=sticky_hit, chat_id=chat_id, temporary_chat=temporary_chat)
        created = int(_time_mod().time())
        stream_opts = body.get("stream_options")
        include_usage = isinstance(stream_opts, Mapping) and bool(stream_opts.get("include_usage"))
        cached_prompt_tokens = min(cached_tokens, prompt_tokens) if sticky_hit else 0

        if body.get("stream"):
            async def oai_sse() -> AsyncIterator[bytes]:
                try:
                    yield _openai_sse({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": requested_model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    })
                    tool_idx = 0
                    out_text = ""
                    tool_arg_chars = 0
                    keepalive_fn = _http_api_attr("_iter_with_keepalive", _iter_with_keepalive)
                    async for kind, payload in keepalive_fn(events):
                        if kind == "keepalive":
                            yield b": keepalive\n\n"
                        elif kind == "thinking":
                            yield _openai_sse({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": requested_model,
                                "choices": [{"index": 0, "delta": {"reasoning_content": payload}, "finish_reason": None}],
                            })
                        elif kind == "text":
                            out_text += str(payload)
                            yield _openai_sse({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": requested_model,
                                "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                            })
                        elif kind == "tool_use":
                            args_str = json.dumps(payload["input"], ensure_ascii=False)
                            tool_arg_chars += len(args_str)
                            yield _openai_sse({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": requested_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": tool_idx,
                                            "id": payload["id"],
                                            "type": "function",
                                            "function": {"name": payload["name"], "arguments": args_str},
                                        }],
                                    },
                                    "finish_reason": None,
                                }],
                            })
                            tool_idx += 1
                    finish_reason = "tool_calls" if tool_idx > 0 else "stop"
                    yield _openai_sse({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": requested_model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    })
                    if include_usage:
                        comp_tokens = _estimate_tokens(out_text) + max(0, (tool_arg_chars + 3) // 4)
                        yield _openai_sse({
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
                            },
                        })
                    yield _openai_sse("[DONE]")
                except Exception as err:
                    _code, error_body, _hdrs = _chat_error(err, anthropic=False)
                    yield _openai_sse(error_body)
                    yield _openai_sse("[DONE]")
                finally:
                    with suppress(Exception):
                        await events.aclose()  # type: ignore[attr-defined]

            return StreamingResponse(oai_sse(), media_type="text/event-stream", headers=headers)

        done_info: dict[str, Any] = {}
        collect_fn = _http_api_attr("_collect_events_with_disconnect", _collect_events_with_disconnect)
        try:
            for kind, payload in await collect_fn(
                events, is_disconnected=request.is_disconnected
            ):
                if kind == "done" and isinstance(payload, dict):
                    done_info = payload
        except asyncio.CancelledError:
            return JSONResponse(
                {"error": {"type": "client_cancelled", "message": "Client disconnected before completion."}},
                status_code=499,
            )
        except Exception as err:
            code, error_body, err_hdrs = _chat_error(err, anthropic=False)
            if not getattr(events, "telemetry_recorded", False):
                status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=False)
                telemetry.record(
                    RequestRecord(
                        id=f"req_{uuid.uuid4().hex[:12]}",
                        timestamp=_time_mod().time(),
                        endpoint="/v1/chat/completions",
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
        if done_info.get("chat_id"):
            headers["X-Gemini-Chat-Id"] = str(done_info["chat_id"])
        final_text = str(done_info.get("text") or "")
        raw_done_tools = done_info.get("tool_calls")
        done_tools: list[dict[str, Any]] = raw_done_tools if isinstance(raw_done_tools, list) else []
        message: dict[str, Any] = {"role": "assistant", "content": final_text if (final_text or not done_tools) else None}
        if done_tools:
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["input"], ensure_ascii=False)},
                }
                for call in done_tools
            ]
        if done_info.get("thinking"):
            message["reasoning_content"] = done_info["thinking"]
        if done_info.get("images"):
            message["images"] = done_info["images"]
        finish_reason = "tool_calls" if done_tools else "stop"
        comp_tokens = _estimate_tokens(final_text) + sum(
            _estimate_tokens(json.dumps(call["input"], ensure_ascii=False)) for call in done_tools
        )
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
                },
            },
            headers=headers,
        )

    async def openai_images_generations(request: Request) -> JSONResponse:
        body, err_resp = await _read_json_object(request, anthropic=False)
        if err_resp is not None or body is None:
            return err_resp or JSONResponse({"error": {"message": "Expected JSON object", "type": "invalid_request_error"}}, status_code=400)
        raw_prompt = str(body.get("prompt") or "").strip()
        if not raw_prompt:
            return JSONResponse({"error": {"message": "prompt must not be empty", "type": "invalid_request_error"}}, status_code=400)
        aspect_ratio, resolution, output_format, opt_err = _parse_image_generation_options(body)
        if opt_err is not None:
            return JSONResponse({"error": {"message": opt_err, "type": "invalid_request_error"}}, status_code=400)
        prompt = (
            f"Generate a GIF: {raw_prompt}"
            if output_format == "gif"
            else f"Generate an image: {raw_prompt}"
        )
        model, _ = _resolve_model_and_thinking(str(body.get("model") or "gemini-4-hydrogen"))
        base_url = str(request.base_url).rstrip("/")
        init_client_fn = _http_api_attr("initialize_client", initialize_client)
        temp_fn = _http_api_attr("_temporary_chat_enabled", _temporary_chat_enabled)
        timeout_fn = _http_api_attr("_upstream_timeout", upstream_timeout_fn)
        try:
            client = await init_client_fn()
            async with limiter.slot(model=model, serialized=True) as slot_id:
                if not getattr(client, "_running", True):
                    client = await limiter.acquire_slot_client(slot_id)
                chat = client.start_chat(model=model)
                with _enter_image_scope(
                    client,
                    aspect_ratio=aspect_ratio,
                    resolution=resolution,
                    output_format=output_format,
                ):
                    response = await client.generate_content(
                        prompt=prompt,
                        model=model,
                        chat=chat,
                        temporary=temp_fn(),
                        timeout=timeout_fn(model=model),
                    )
        except Exception as err:
            code, err_type, msg, err_hdrs = _api_error_response_parts(err, anthropic=False)
            return JSONResponse({"error": {"message": msg, "type": err_type}}, status_code=code, headers=err_hdrs)
        save_images_fn = _http_api_attr("_save_generated_images", _save_generated_images)
        saved = await save_images_fn(response, client, media_dir, base_url)
        cid = extract_remote_chat_id(response)
        if cid:
            cleanup_fn = _http_api_attr("_cleanup_chat_ids", _cleanup_chat_ids)
            await cleanup_fn([cid], retry_delay=1.5)
        if not saved:
            return JSONResponse({"error": {"message": getattr(response, "text", None) or "No image generated"}}, status_code=502)
        items: list[dict[str, str]] = []
        for entry in saved:
            item: dict[str, str] = {"url": entry["url"]}
            if body.get("response_format") == "b64_json":
                item["b64_json"] = base64.b64encode(Path(entry["local_path"]).read_bytes()).decode("ascii")
            items.append(item)
        return JSONResponse({"created": int(_time_mod().time()), "data": items})

    async def openai_images_edits(request: Request) -> JSONResponse:
        fields, images, parse_err = await _parse_image_edit_request(request)
        if parse_err is not None or fields is None or not images:
            return JSONResponse(
                {"error": {"message": parse_err or "Invalid image edit request", "type": "invalid_request_error"}},
                status_code=400,
            )
        raw_prompt = str(fields.get("prompt") or "").strip()
        if not raw_prompt:
            return JSONResponse(
                {"error": {"message": "prompt must not be empty", "type": "invalid_request_error"}},
                status_code=400,
            )
        aspect_ratio, resolution, output_format, opt_err = _parse_image_generation_options(fields)
        if opt_err is not None:
            return JSONResponse({"error": {"message": opt_err, "type": "invalid_request_error"}}, status_code=400)
        if output_format == "gif":
            prefix = (
                "Edit the first attached image using the other images as references to create an animated GIF: "
                if len(images) > 1
                else "Edit this image into an animated GIF: "
            )
        else:
            prefix = (
                "Edit the first attached image using the other images as references: "
                if len(images) > 1
                else "Edit this image: "
            )
        prompt = f"{prefix}{raw_prompt}"
        model, _ = _resolve_model_and_thinking(str(fields.get("model") or "gemini-4-hydrogen"))
        base_url = str(request.base_url).rstrip("/")
        init_client_fn = _http_api_attr("initialize_client", initialize_client)
        temp_fn = _http_api_attr("_temporary_chat_enabled", _temporary_chat_enabled)
        timeout_fn = _http_api_attr("_upstream_timeout", upstream_timeout_fn)
        try:
            with TemporaryDirectory(prefix="gemini-image-edit-") as tmp_dir:
                temp_paths: list[str] = []
                for filename, data in images:
                    target = Path(tmp_dir) / filename
                    target.write_bytes(data)
                    temp_paths.append(str(target))
                client = await init_client_fn()
                async with limiter.slot(model=model, serialized=True) as slot_id:
                    if not getattr(client, "_running", True):
                        client = await limiter.acquire_slot_client(slot_id)
                    chat = client.start_chat(model=model)
                    with _enter_image_scope(
                        client,
                        aspect_ratio=aspect_ratio,
                        resolution=resolution,
                        output_format=output_format,
                    ):
                        response = await client.generate_content(
                            prompt=prompt,
                            files=temp_paths,
                            model=model,
                            chat=chat,
                            temporary=temp_fn(),
                            timeout=timeout_fn(model=model),
                        )
        except Exception as err:
            code, err_type, msg, err_hdrs = _api_error_response_parts(err, anthropic=False)
            return JSONResponse({"error": {"message": msg, "type": err_type}}, status_code=code, headers=err_hdrs)
        save_images_fn = _http_api_attr("_save_generated_images", _save_generated_images)
        saved = await save_images_fn(response, client, media_dir, base_url)
        cid = extract_remote_chat_id(response)
        if cid:
            cleanup_fn = _http_api_attr("_cleanup_chat_ids", _cleanup_chat_ids)
            await cleanup_fn([cid], retry_delay=1.5)
        if not saved:
            return JSONResponse(
                {"error": {"message": getattr(response, "text", None) or "No image generated"}},
                status_code=502,
            )
        items: list[dict[str, str]] = []
        for entry in saved:
            item: dict[str, str] = {"url": entry["url"]}
            if fields.get("response_format") == "b64_json":
                item["b64_json"] = base64.b64encode(Path(entry["local_path"]).read_bytes()).decode("ascii")
            items.append(item)
        return JSONResponse({"created": int(_time_mod().time()), "data": items})

    return [
        Route("/v1/messages/count_tokens", count_tokens, methods=["POST"]),
        Route("/v1/messages", anthropic_messages, methods=["POST"]),
        Route("/v1/chat/completions", openai_chat_completions, methods=["POST"]),
        Route("/v1/images/generations", openai_images_generations, methods=["POST"]),
        Route("/v1/images/edits", openai_images_edits, methods=["POST"]),
    ]
