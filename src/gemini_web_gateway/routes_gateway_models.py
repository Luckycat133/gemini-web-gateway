"""Model catalog, Codex compatibility payload, and generated media routes for gateway control plane."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from gemini_web_core.constants import DEPRECATED_MODEL_MIGRATIONS
from gemini_web_core.services.model_policy import account_model_tier

from .protocol import (
    _MODEL_BASE_ALIASES,
    _SAFE_MEDIA_NAME,
    build_live_advertised_models,
)

_CODEX_EFFORT_DESCRIPTIONS: dict[str, str] = {
    "low": "Fast responses with lighter reasoning",
    "medium": "Balances speed and reasoning depth for everyday tasks",
    "high": "Greater reasoning depth for complex problems",
}
_CODEX_MODEL_PRIORITY: dict[str, int] = {
    "gemini-4-neon": 1,
    "gemini-4-helium": 2,
    "gemini-4-carbon": 3,
    "gemini-4-auto": 4,
}


def build_codex_models_payload(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build Codex-compatible model list with lowest priority on the default model."""
    ordered = sorted(
        items,
        key=lambda m: (_CODEX_MODEL_PRIORITY.get(str(m.get("id") or ""), 50), str(m.get("id") or "")),
    )
    codex_models: list[dict[str, Any]] = []
    for idx, item in enumerate(ordered, start=1):
        slug = str(item.get("id") or "").strip()
        if not slug:
            continue
        display_name = str(item.get("name") or slug)
        raw_efforts = item.get("effort_levels")
        efforts = (
            [str(e) for e in raw_efforts if isinstance(e, str) and e]
            if isinstance(raw_efforts, list) and raw_efforts
            else ["low", "medium", "high"]
        )
        default_effort = "medium" if "medium" in efforts else efforts[0]
        ctx = int(item.get("context_length") or 1048576)
        codex_models.append({
            "slug": slug,
            "display_name": display_name,
            "description": f"{display_name} via local Gemini Web Studio gateway.",
            "default_reasoning_level": default_effort,
            "supported_reasoning_levels": [
                {
                    "effort": e,
                    "description": _CODEX_EFFORT_DESCRIPTIONS.get(e, f"{e} reasoning effort"),
                }
                for e in efforts
            ],
            "shell_type": "unified_exec",
            "visibility": "list",
            "supported_in_api": True,
            "priority": _CODEX_MODEL_PRIORITY.get(slug, idx + 10),
            "additional_speed_tiers": [],
            "service_tiers": [],
            "availability_nux": None,
            "upgrade": None,
            "base_instructions": "",
            "include_skills_usage_instructions": False,
            "include_plugin_usage_instructions": False,
            "include_apps_usage_instructions": False,
            "default_reasoning_summary": "none",
            "support_verbosity": False,
            "default_verbosity": "medium",
            "apply_patch_tool_type": "function",
            "web_search_tool_type": "text",
            "truncation_policy": {"mode": "tokens", "limit": 10000},
            "supports_image_detail_original": True,
            "context_window": ctx,
            "max_context_window": ctx,
            "effective_context_window_percent": 95,
            "experimental_supported_tools": [],
            "input_modalities": ["text", "image"],
            "supports_search_tool": False,
            "supports_experimental_context": False,
            "use_responses_lite": False,
            "supports_reasoning_effort_updates": len(efforts) > 1,
            "node_repl_auto_review_required": False,
            "node_repl_disabled": False,
        })
    return codex_models


def build_model_and_media_routes(
    *,
    media_dir: Path,
    http_api_attr: Callable[[str, Any], Any],
    peek_initialized_client: Callable[[], Any | None],
    routes_gateway_attr: Callable[[str, Any], Any],
) -> list[Route]:
    """Build /v1/models, /v1/gateway/catalog, and /v1/media routes."""

    async def list_models(request: Request) -> JSONResponse:
        build_live_fn = http_api_attr("build_live_advertised_models", build_live_advertised_models)
        data = list(build_live_fn(peek_initialized_client()))
        if request.query_params.get("client_version"):
            return JSONResponse({"models": build_codex_models_payload(data)})
        return JSONResponse({"object": "list", "data": data})

    async def gateway_catalog(_request: Request) -> JSONResponse:
        build_live_fn = http_api_attr("build_live_advertised_models", build_live_advertised_models)
        tier_fn = routes_gateway_attr("account_model_tier", account_model_tier)
        client = peek_initialized_client()
        tier = None
        if client is not None:
            with suppress(Exception):
                tier = tier_fn(client)
        return JSONResponse({
            "account_tier": tier,
            "web_models": build_live_fn(client),
            "deprecated_migrations": dict(DEPRECATED_MODEL_MIGRATIONS),
        })

    async def get_model(request: Request) -> JSONResponse:
        raw_id = str(request.path_params.get("model_id") or "").strip().lower()
        build_live_fn = http_api_attr("build_live_advertised_models", build_live_advertised_models)
        live_models = build_live_fn(peek_initialized_client())
        canonical_base = _MODEL_BASE_ALIASES.get(raw_id)
        for item in live_models:
            item_id = str(item.get("id") or "").lower()
            upstream_id = str(item.get("upstream_model_id") or "").lower()
            if (
                item_id == raw_id
                or (upstream_id and upstream_id == raw_id)
                or (canonical_base and item_id == f"gemini-4-{canonical_base}")
            ):
                return JSONResponse(dict(item))
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": f"Model '{raw_id}' not found", "code": "model_not_found"}},
            status_code=404,
        )

    async def get_media(request: Request) -> Response:
        name = request.path_params.get("filename", "")
        if not _SAFE_MEDIA_NAME.fullmatch(name):
            return JSONResponse({"error": "Invalid filename"}, status_code=400)
        target = (media_dir / name).resolve()
        if target.parent != media_dir.resolve() or not target.is_file():
            return JSONResponse({"error": "Media not found"}, status_code=404)
        return FileResponse(target)

    return [
        Route("/v1/gateway/catalog", gateway_catalog, methods=["GET"]),
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/models", list_models, methods=["GET"]),
        Route("/v1/models/{model_id:path}", get_model, methods=["GET"]),
        Route("/models/{model_id:path}", get_model, methods=["GET"]),
        Route("/v1/media/{filename}", get_media, methods=["GET"]),
    ]
