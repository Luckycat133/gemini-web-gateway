"""OpenAI-compatible image generation and edit endpoints (/v1/images/generations, /v1/images/edits)."""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import Awaitable, Callable, Mapping
from contextlib import nullcontext
from email.parser import BytesParser
from email.policy import default as email_default_policy
import inspect
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from gemini_web_core.client_wrapper import initialize_client

from .concurrency import _ConcurrencyLimiter, _api_error_response_parts
from .protocol import _resolve_model_and_thinking
from .routes_gateway import _temporary_chat_enabled
from .protocol import _http_api_attr


def _read_json_body_with_limit_hook(request: Request, *, max_bytes: int) -> Any:
    from .routes_inference import _read_json_body_with_limit

    return _http_api_attr("_read_json_body_with_limit", _read_json_body_with_limit)(request, max_bytes=max_bytes)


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
_MAX_JSON_BODY_BYTES = 16 * 1024 * 1024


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


async def _read_multipart_body_with_limit(
    request: Request,
    *,
    max_bytes: int,
) -> tuple[bytes | None, str | None]:
    content_length_header = request.headers.get("content-length")
    if content_length_header:
        try:
            content_length = int(content_length_header.strip())
        except ValueError:
            content_length = None
        if content_length is not None and content_length > max_bytes:
            return None, f"Multipart request exceeds maximum size ({max_bytes // (1024 * 1024)} MiB)."
    chunks: list[bytes] = []
    total_bytes = 0
    stream = request.stream()
    try:
        async for chunk in stream:
            if not chunk:
                continue
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                return None, f"Multipart request exceeds maximum size ({max_bytes // (1024 * 1024)} MiB)."
            chunks.append(chunk)
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:
                pass
    return b"".join(chunks), None


async def _parse_image_edit_request(
    request: Request,
) -> tuple[dict[str, Any] | None, list[tuple[str, bytes]] | None, str | None]:
    content_type = (request.headers.get("content-type") or "").strip()
    ct_lower = content_type.lower()
    if ct_lower.startswith("multipart/form-data"):
        raw_body, size_err = await _read_multipart_body_with_limit(request, max_bytes=_MAX_EDIT_BODY_BYTES)
        if size_err is not None or raw_body is None:
            return None, None, f"__413__:{size_err or 'Multipart request exceeds maximum size.'}"
        try:
            header_prefix = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
        except UnicodeEncodeError:
            return None, None, "Invalid multipart Content-Type header."
        msg = BytesParser(policy=email_default_policy).parsebytes(header_prefix + raw_body)
        if not msg.is_multipart():
            return None, None, "Malformed multipart/form-data request body."
        fields: dict[str, Any] = {}
        images: list[tuple[str, bytes]] = []
        part_count = 0
        max_parts = _MAX_EDIT_IMAGES * 4 + 16
        for part in msg.iter_parts():
            part_count += 1
            if part_count > max_parts:
                return None, None, f"Multipart form exceeds maximum allowed parts ({max_parts})."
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
                    return (
                        None,
                        None,
                        f"Image exceeds maximum allowed size ({_MAX_EDIT_IMAGE_BYTES // (1024 * 1024)} MiB).",
                    )
                payload_bytes = payload if isinstance(payload, bytes) else bytes(str(payload), "utf-8")
                ext = _sniff_image_ext(payload_bytes, filename or "")
                if ext is None:
                    return None, None, "Unsupported image file (expected PNG, JPEG, WebP, or GIF)."
                images.append((f"input_{len(images)}{ext}", payload_bytes))
            elif filename is None:
                fields[field_name] = (
                    payload.decode("utf-8", errors="replace") if isinstance(payload, bytes) else str(payload)
                )
        if not images:
            return None, None, "At least one 'image' file is required."
        return fields, images, None

    max_json_bytes = _http_api_attr("_MAX_JSON_BODY_BYTES", _MAX_JSON_BODY_BYTES)

    body, status_code, _err_type, err_msg = await _read_json_body_with_limit_hook(request, max_bytes=max_json_bytes)
    if status_code is not None or body is None:
        prefix = "__413__:" if status_code == 413 else ""
        return (
            None,
            None,
            f"{prefix}{err_msg or 'Malformed request body (expected multipart/form-data or JSON object).'}",
        )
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


async def _finalize_image_response(
    response: Any,
    client: Any,
    media_dir: Path,
    base_url: str,
    *,
    response_format: Any,
    now_ts: int,
) -> JSONResponse:
    from gemini_web_core.utils import extract_remote_chat_id

    from .protocol import _save_generated_images
    from .sticky_store import _cleanup_chat_ids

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
        if response_format == "b64_json":
            raw_bytes = await asyncio.to_thread(Path(entry["local_path"]).read_bytes)
            item["b64_json"] = base64.b64encode(raw_bytes).decode("ascii")
        items.append(item)
    return JSONResponse({"created": now_ts, "data": items})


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
        params = {}  # type: ignore[assignment]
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


def _openai_error_response(
    message: str,
    *,
    error_type: str = "invalid_request_error",
    status_code: int = 400,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    return JSONResponse(
        {"error": {"message": message, "type": error_type}},
        status_code=status_code,
        headers=headers,
    )


def build_image_routes(
    *,
    limiter: _ConcurrencyLimiter,
    media_dir: Path,
    upstream_timeout_fn: Callable[..., float],
    read_json_object: Callable[[Request, bool], Awaitable[tuple[Mapping[str, Any] | None, JSONResponse | None]]],
    time_mod_fn: Callable[[], Any],
) -> list[Route]:
    """Build OpenAI-compatible image generation and edit routes."""

    async def openai_images_generations(request: Request) -> JSONResponse:
        body, err_resp = await read_json_object(request, False)
        if err_resp is not None or body is None:
            return err_resp or _openai_error_response("Expected JSON object")
        raw_prompt = str(body.get("prompt") or "").strip()
        if not raw_prompt:
            return _openai_error_response("prompt must not be empty")
        aspect_ratio, resolution, output_format, opt_err = _parse_image_generation_options(dict(body))
        if opt_err is not None:
            return _openai_error_response(opt_err)
        prompt = f"Generate a GIF: {raw_prompt}" if output_format == "gif" else f"Generate an image: {raw_prompt}"
        model, _ = _resolve_model_and_thinking(str(body.get("model") or "gemini-4-helium"))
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
            return _openai_error_response(msg, error_type=err_type, status_code=code, headers=err_hdrs)
        return await _finalize_image_response(
            response,
            client,
            media_dir,
            base_url,
            response_format=body.get("response_format"),
            now_ts=int(time_mod_fn().time()),
        )

    async def openai_images_edits(request: Request) -> JSONResponse:
        fields, images, parse_err = await _parse_image_edit_request(request)
        if parse_err is not None or fields is None or not images:
            if parse_err and parse_err.startswith("__413__:"):
                return JSONResponse(
                    {"error": {"message": parse_err.removeprefix("__413__:"), "type": "request_too_large"}},
                    status_code=413,
                )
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
            return _openai_error_response(opt_err)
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
        model, _ = _resolve_model_and_thinking(str(fields.get("model") or "gemini-4-helium"))
        base_url = str(request.base_url).rstrip("/")
        init_client_fn = _http_api_attr("initialize_client", initialize_client)
        temp_fn = _http_api_attr("_temporary_chat_enabled", _temporary_chat_enabled)
        timeout_fn = _http_api_attr("_upstream_timeout", upstream_timeout_fn)
        try:
            with TemporaryDirectory(prefix="gemini-image-edit-") as tmp_dir:
                temp_paths: list[str] = []
                for filename, data in images:
                    target = Path(tmp_dir) / filename
                    await asyncio.to_thread(target.write_bytes, data)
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
            return _openai_error_response(msg, error_type=err_type, status_code=code, headers=err_hdrs)
        return await _finalize_image_response(
            response,
            client,
            media_dir,
            base_url,
            response_format=fields.get("response_format"),
            now_ts=int(time_mod_fn().time()),
        )

    return [
        Route("/v1/images/generations", openai_images_generations, methods=["POST"]),
        Route("/images/generations", openai_images_generations, methods=["POST"]),
        Route("/v1/images/edits", openai_images_edits, methods=["POST"]),
        Route("/images/edits", openai_images_edits, methods=["POST"]),
    ]
