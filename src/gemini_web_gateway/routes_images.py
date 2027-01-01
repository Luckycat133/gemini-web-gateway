"""OpenAI-compatible image generation and edit endpoints (/v1/images/generations, /v1/images/edits)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from gemini_web_core.client_wrapper import initialize_client

from .concurrency import _ConcurrencyLimiter, _api_error_response_parts
from .protocol import _http_api_attr, _resolve_model_and_thinking
from .routes_gateway import _temporary_chat_enabled
from .routes_images_helpers import (
    _IMAGE_SIZE_MAP as _IMAGE_SIZE_MAP,
    _MAX_EDIT_BODY_BYTES as _MAX_EDIT_BODY_BYTES,
    _MAX_EDIT_IMAGES as _MAX_EDIT_IMAGES,
    _MAX_EDIT_IMAGE_BYTES as _MAX_EDIT_IMAGE_BYTES,
    _MAX_JSON_BODY_BYTES as _MAX_JSON_BODY_BYTES,
    _VALID_IMAGE_ASPECTS as _VALID_IMAGE_ASPECTS,
    _VALID_IMAGE_FORMATS as _VALID_IMAGE_FORMATS,
    _VALID_IMAGE_RESOLUTIONS as _VALID_IMAGE_RESOLUTIONS,
    _decode_image_b64 as _decode_image_b64,
    _enter_image_scope as _enter_image_scope,
    _finalize_image_response as _finalize_image_response,
    _openai_error_response as _openai_error_response,
    _parse_image_edit_request as _parse_image_edit_request,
    _parse_image_generation_options as _parse_image_generation_options,
    _read_json_body_with_limit_hook as _read_json_body_with_limit_hook,
    _read_multipart_body_with_limit as _read_multipart_body_with_limit,
    _sniff_image_ext as _sniff_image_ext,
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
