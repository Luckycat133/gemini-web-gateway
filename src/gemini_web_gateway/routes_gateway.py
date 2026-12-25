"""Gateway control-plane, health, model listing, quota, media, and auth middleware."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
import hmac
import math
import os
from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from gemini_auto_approver import __version__ as mac_app_approver_version
from gemini_auto_approver import prefer_conversation_allow_enabled
from gemini_web_core.client_wrapper import get_gemini_client, initialize_client
from gemini_web_core.constants import DEPRECATED_MODEL_MIGRATIONS
from gemini_web_core.services.process_session_transport import (
    process_session_enabled,
    process_session_models,
)
from gemini_web_core.services.quota import fetch_initialized_quota_summary
from gemini_web_core.services.web_task_approvals import (
    mac_app_approvals_enabled,
    mac_app_ax_backend_status,
    set_task_prefer_conversation_allow,
    set_web_task_approvals_enabled,
    watch_web_task_approvals,
    web_task_approval_status_snapshot,
    web_task_approvals_enabled,
)

from . import __version__
from .concurrency import _ConcurrencyLimiter
from .protocol import (
    _MODEL_BASE_ALIASES,
    _SAFE_MEDIA_NAME,
    _http_api_attr,
    build_live_advertised_models,
)
from .sticky_store import StickyChatStore
from .telemetry import GatewayTelemetry

_DEFAULT_PS_MAX_PROMPT_BYTES = 700000
_DEFAULT_CORS_ORIGIN_REGEX = r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$"
_DEFAULT_CORS_DISPLAY = ["http://127.0.0.1:*", "http://localhost:*"]
_HEALTH_DEGRADED_REASONS = frozenset({
    "queue_wait_high",
    "request_slow",
    "auth_expired",
    "auth_missing",
    "account_abuse_flagged",
    "upstream_block_cooldown",
})


def _auth_degraded_reason(auth_status: str | None, auth_reason: str | None) -> str | None:
    """Map non-ready auth_status into the closed /health degraded_reasons enum."""
    status_norm = str(auth_status or "").strip().lower()
    if status_norm in {"ok", "ready"}:
        return None
    reason_norm = str(auth_reason or "").strip().lower()
    if (
        status_norm in {"expired", "invalid", "unauthenticated", "rejected", "error"}
        or any(
            tok in reason_norm
            for tok in ("expired", "invalid", "rejected", "401", "unauthorized", "rate_limit", "rotated")
        )
    ):
        return "auth_expired"
    return "auth_missing"


def _peek_initialized_client() -> Any | None:
    """Return an already-initialized Gemini client without triggering blocking auth/init."""
    get_client_fn = _http_api_attr("get_gemini_client", get_gemini_client)
    if get_client_fn is not get_gemini_client:
        with suppress(Exception):
            return get_client_fn()
        return None
    from gemini_web_core import client_wrapper

    cm = getattr(client_wrapper, "_client_manager", None)
    return getattr(cm, "_client", None)


def _ps_max_prompt_bytes() -> int:
    raw = os.environ.get("GEMINI_API_PS_MAX_PROMPT_BYTES", "").strip()
    if not raw:
        return _DEFAULT_PS_MAX_PROMPT_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_PS_MAX_PROMPT_BYTES
    return max(0, parsed)


def _gateway_api_keys() -> tuple[str, ...]:
    raw = os.environ.get("GEMINI_GATEWAY_API_KEY", "").strip()
    if not raw:
        return ()
    return tuple(k.strip() for k in raw.split(",") if k.strip())


def _cors_policy() -> tuple[list[str], str | None, list[str]]:
    """Return (allow_origins, allow_origin_regex, display_origins)."""
    raw_env = os.environ.get("GEMINI_API_CORS_ORIGINS")
    if raw_env is None:
        return [], _DEFAULT_CORS_ORIGIN_REGEX, list(_DEFAULT_CORS_DISPLAY)
    raw = raw_env.strip()
    if not raw or raw.lower() in {"0", "false", "no", "off", "none"}:
        return [], None, []
    if raw == "*":
        return ["*"], None, ["*"]
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins, None, origins


def _cors_origins() -> list[str]:
    return _cors_policy()[2]


def _temporary_chat_enabled() -> bool:
    """Use native Gemini Web temporary chat by default to isolate personal memory and keep history clean."""
    return os.environ.get("GEMINI_API_TEMPORARY_CHAT", "1").strip().lower() not in {"0", "false", "no", "off"}


def gateway_runtime_summary() -> dict[str, Any]:
    """Return active non-secret gateway configuration for /health and CLI startup banner."""
    return {
        "temporary_chat": _temporary_chat_enabled(),
        "chat_only": True,
        "automatic_transport_fallback": False,
        "process_session_models": sorted(process_session_models()) if process_session_enabled() else [],
        "process_session_max_prompt_bytes": _ps_max_prompt_bytes(),
        "auth_required": bool(_gateway_api_keys()),
        "cors_origins": _cors_policy()[2],
    }


class _GatewayAuthMiddleware:
    _PUBLIC_PATHS = frozenset({"/health", "/api/hello"})

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        if scope.get("method") == "OPTIONS" or scope.get("path") in self._PUBLIC_PATHS:
            await self.app(scope, receive, send)
            return
        keys = _http_api_attr("_gateway_api_keys", _gateway_api_keys)()
        if not keys:
            await self.app(scope, receive, send)
            return
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1").strip()
            for k, v in (scope.get("headers") or ())
        }
        candidate = headers.get("x-api-key", "")
        if not candidate:
            auth_header = headers.get("authorization", "")
            if auth_header.lower().startswith("bearer "):
                candidate = auth_header[7:].strip()
        if not candidate or not any(hmac.compare_digest(candidate, expected) for expected in keys):
            resp = _json_error_response(
                "Invalid or missing gateway API key",
                status_code=401,
                error_type="authentication_error",
                headers={"WWW-Authenticate": "Bearer"},
            )
            await resp(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _json_error_response(
    message: str,
    *,
    status_code: int = 400,
    error_type: str | None = None,
    code: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    if error_type is None:
        return JSONResponse({"error": message}, status_code=status_code, headers=headers)
    err_obj: dict[str, Any] = {"type": error_type, "message": message}
    if code is not None:
        err_obj["code"] = code
    return JSONResponse({"error": err_obj}, status_code=status_code, headers=headers)


def build_gateway_routes(
    *,
    store: StickyChatStore,
    limiter: _ConcurrencyLimiter,
    telemetry: GatewayTelemetry,
    media_dir: Path,
) -> list[Route]:
    """Build control-plane, health, model-catalog, quota, and media routes."""

    async def hello(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def health(_request: Request) -> JSONResponse:
        from gemini_web_core import client_wrapper

        cm = getattr(client_wrapper, "_client_manager", None)
        client = getattr(cm, "_client", None)
        if client is not None and hasattr(limiter, "note_client_abuse_status"):
            limiter.note_client_abuse_status(getattr(client, "_abuse_status", None))
        auth_snap = cm.auth_status_snapshot() if cm is not None and hasattr(cm, "auth_status_snapshot") else {
            "auth_status": "uninitialized",
            "auth_reason": None,
        }
        summary = _http_api_attr("gateway_runtime_summary", gateway_runtime_summary)()
        watcher = getattr(_request.app.state, "approval_task", None)
        watcher_running = watcher is not None and not watcher.done()
        web_approval_snap = {**web_task_approval_status_snapshot(), "watcher_running": watcher_running}
        signals = limiter.health_signals()
        degraded_reasons = list(signals["degraded_reasons"])
        auth_degraded = _auth_degraded_reason(auth_snap.get("auth_status"), auth_snap.get("auth_reason"))
        if auth_degraded and auth_degraded not in degraded_reasons:
            degraded_reasons.append(auth_degraded)
        web_approvals_fn = _http_api_attr("web_task_approvals_enabled", web_task_approvals_enabled)
        mac_approvals_on = mac_app_approvals_enabled()
        return JSONResponse({
            "status": "degraded" if degraded_reasons else "ok",
            "degraded_reasons": degraded_reasons,
            "oldest_running_ms": signals["oldest_running_ms"],
            "oldest_queued_ms": signals["oldest_queued_ms"],
            "service": "gemini-web-api",
            "version": __version__,
            "client_initialized": bool(client is not None and getattr(client, "_running", False)),
            "auth_status": auth_snap["auth_status"],
            "auth_reason": auth_snap["auth_reason"],
            "web_task_approvals_enabled": web_approvals_fn(),
            "task_approval_watcher_running": watcher_running,
            "task_prefer_conversation_allow": prefer_conversation_allow_enabled(),
            "web_task_approvals": web_approval_snap,
            "mac_app_approver_version": mac_app_approver_version,
            "mac_app_approvals_enabled": mac_approvals_on,
            "mac_app_ax_backend": mac_app_ax_backend_status() if mac_approvals_on else "disabled",
            "chat_only": summary["chat_only"],
            "automatic_transport_fallback": summary["automatic_transport_fallback"],
            "temporary_chat": summary["temporary_chat"],
            "process_session_models": summary["process_session_models"],
            "process_session_max_prompt_bytes": summary["process_session_max_prompt_bytes"],
            "process_session_cooldowns": limiter.process_session_cooldowns(),
            "account_abuse_guard": limiter.abuse_guard_snapshot(),
            "auth_required": summary["auth_required"],
            "cors_origins": summary["cors_origins"],
            "prompt_cache_ttl_seconds": int(store.idle_ttl_seconds),
            "sticky_sessions": store.active_count,
            "sticky_chats": store.chat_count,
            "sticky_hits": store.hits,
            "sticky_misses": store.misses,
            "concurrency": limiter.snapshot(),
        })

    async def gateway_queue(_request: Request) -> JSONResponse:
        return JSONResponse(limiter.queue_snapshot())

    def _gateway_config_payload(request: Request | None = None) -> dict[str, Any]:
        summary = _http_api_attr("gateway_runtime_summary", gateway_runtime_summary)()
        watcher = getattr(request.app.state, "approval_task", None) if request is not None else None
        web_approvals_fn = _http_api_attr("web_task_approvals_enabled", web_task_approvals_enabled)
        return {
            "max_concurrency": limiter.max_concurrent,
            "max_queue": limiter.max_queued,
            "queue_timeout_seconds": limiter.queue_timeout,
            "model_concurrency_limits": limiter.model_concurrency_limits(),
            "temporary_chat": summary["temporary_chat"],
            "prompt_cache_ttl_seconds": int(store.idle_ttl_seconds),
            "process_session_models": summary["process_session_models"],
            "process_session_max_prompt_bytes": summary["process_session_max_prompt_bytes"],
            "chat_only": summary["chat_only"],
            "web_task_approvals_enabled": web_approvals_fn(),
            "task_prefer_conversation_allow": prefer_conversation_allow_enabled(),
            "task_approval_watcher_running": watcher is not None and not watcher.done(),
            "mac_app_approvals_enabled": mac_app_approvals_enabled(),
        }

    async def gateway_get_config(request: Request) -> JSONResponse:
        return JSONResponse(_gateway_config_payload(request))

    def _invalid_config_request(message: str) -> JSONResponse:
        return _json_error_response(message, status_code=400, error_type="invalid_request_error")

    config_lock = asyncio.Lock()
    async def gateway_patch_config(request: Request) -> JSONResponse:
        from .routes_inference import _read_json_body_with_limit

        read_json_body = _http_api_attr("_read_json_body_with_limit", _read_json_body_with_limit)
        body, status_code, error_type, message = await read_json_body(
            request,
            max_bytes=256 * 1024,
        )
        if status_code is not None:
            return _json_error_response(
                message or "Invalid JSON payload",
                status_code=status_code,
                error_type=error_type or "invalid_request_error",
            )
        if not isinstance(body, Mapping):
            return _invalid_config_request("Expected JSON object")
        max_conc: int | None = None
        if "max_concurrency" in body:
            raw_mc = body["max_concurrency"]
            if type(raw_mc) is not int or not (1 <= raw_mc <= 16):
                return _invalid_config_request("max_concurrency must be an integer between 1 and 16")
            max_conc = raw_mc
        update_mq = "max_queue" in body
        max_q: int | None = None
        if update_mq:
            raw_mq = body["max_queue"]
            if raw_mq is not None and (type(raw_mq) is not int or not (0 <= raw_mq <= 1000)):
                return _invalid_config_request(
                    "max_queue must be null (unbounded) or an integer between 0 and 1000"
                )
            max_q = raw_mq
        q_timeout: float | None = None
        if "queue_timeout_seconds" in body:
            raw_qt = body["queue_timeout_seconds"]
            if (
                isinstance(raw_qt, bool)
                or not isinstance(raw_qt, (int, float))
                or not math.isfinite(raw_qt)
                or raw_qt < 0
                or raw_qt > 3600
            ):
                return _invalid_config_request(
                    "queue_timeout_seconds must be a finite number between 0 and 3600"
                )
            q_timeout = float(raw_qt)
        web_approvals: bool | None = None
        if "web_task_approvals_enabled" in body:
            raw_wa = body["web_task_approvals_enabled"]
            if type(raw_wa) is not bool:
                return _invalid_config_request("web_task_approvals_enabled must be a boolean")
            web_approvals = raw_wa
        prefer_conv: bool | None = None
        if "task_prefer_conversation_allow" in body:
            raw_pc = body["task_prefer_conversation_allow"]
            if type(raw_pc) is not bool:
                return _invalid_config_request("task_prefer_conversation_allow must be a boolean")
            prefer_conv = raw_pc
        async with config_lock:
            prev_conc = limiter.max_concurrent
            prev_mq = limiter.max_queued
            prev_qt = limiter.queue_timeout
            prev_prefer_conv = prefer_conversation_allow_enabled()
            prev_web_approvals = web_task_approvals_enabled()
            prev_watcher = getattr(request.app.state, "approval_task", None)
            try:
                limiter.configure(
                    max_concurrent=max_conc,
                    max_queued=max_q,
                    update_max_queued=update_mq,
                    queue_timeout=q_timeout,
                )
                if prefer_conv is not None:
                    set_task_prefer_conversation_allow(prefer_conv)
                if web_approvals is not None:
                    set_web_task_approvals_enabled(web_approvals)
                    current_watcher = getattr(request.app.state, "approval_task", None)
                    if web_approvals:
                        if current_watcher is not None and not current_watcher.done():
                            pass
                        else:
                            watch_fn = _http_api_attr("watch_web_task_approvals", watch_web_task_approvals)
                            request.app.state.approval_task = asyncio.create_task(watch_fn())
                    else:
                        request.app.state.approval_task = None
                        if current_watcher is not None and not current_watcher.done():
                            current_watcher.cancel()
                            with suppress(asyncio.CancelledError, Exception):
                                await current_watcher
            except Exception:
                limiter.configure(
                    max_concurrent=prev_conc,
                    max_queued=prev_mq,
                    update_max_queued=True,
                    queue_timeout=prev_qt,
                )
                set_task_prefer_conversation_allow(prev_prefer_conv)
                set_web_task_approvals_enabled(prev_web_approvals)
                current_watcher = getattr(request.app.state, "approval_task", None)
                if current_watcher is not None and current_watcher is not prev_watcher and not current_watcher.done():
                    current_watcher.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await current_watcher
                request.app.state.approval_task = prev_watcher
                raise
        return JSONResponse(_gateway_config_payload(request))

    async def gateway_stats(request: Request) -> JSONResponse:
        stats = telemetry.stats_snapshot()
        watcher = getattr(request.app.state, "approval_task", None)
        return JSONResponse(
            {
                **stats,
                "version": __version__,
                "sticky": {
                    "sessions": store.active_count,
                    "chats": store.chat_count,
                    "hits": store.hits,
                    "misses": store.misses,
                    "ttl_seconds": int(store.idle_ttl_seconds),
                },
                "concurrency": limiter.snapshot(),
                "process_session_cooldowns": limiter.process_session_cooldowns(),
                "web_task_approvals": {
                    **web_task_approval_status_snapshot(),
                    "watcher_running": watcher is not None and not watcher.done(),
                },
            }
        )

    async def gateway_requests(request: Request) -> JSONResponse:
        raw_limit = request.query_params.get("limit", "50")
        try:
            limit = int(raw_limit)
        except ValueError:
            limit = 50
        limit = max(1, min(limit, 500))
        model_filter = request.query_params.get("model")
        status_filter = request.query_params.get("status")
        items = telemetry.recent_requests(limit=limit, model=model_filter, status=status_filter)
        return JSONResponse({"count": len(items), "requests": items})

    async def list_models(_request: Request) -> JSONResponse:
        build_live_fn = _http_api_attr("build_live_advertised_models", build_live_advertised_models)
        data = list(build_live_fn(_peek_initialized_client()))
        return JSONResponse({"object": "list", "data": data})

    async def gateway_catalog(_request: Request) -> JSONResponse:
        build_live_fn = _http_api_attr("build_live_advertised_models", build_live_advertised_models)
        return JSONResponse({
            "web_models": build_live_fn(_peek_initialized_client()),
            "deprecated_migrations": dict(DEPRECATED_MODEL_MIGRATIONS),
        })

    async def get_model(request: Request) -> JSONResponse:
        raw_id = str(request.path_params.get("model_id") or "").strip().lower()
        build_live_fn = _http_api_attr("build_live_advertised_models", build_live_advertised_models)
        live_models = build_live_fn(_peek_initialized_client())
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
        return _json_error_response(
            f"Model '{raw_id}' not found",
            status_code=404,
            error_type="invalid_request_error",
            code="model_not_found",
        )

    async def quota(_request: Request) -> JSONResponse:
        get_client_fn = _http_api_attr("get_gemini_client", get_gemini_client)
        init_client_fn = _http_api_attr("initialize_client", initialize_client)
        res = await fetch_initialized_quota_summary(get_client_fn, init_client_fn)
        status = 200 if res.ok else 503
        return JSONResponse(
            {"ok": res.ok, "data": res.data, "error": res.error.message if res.error else None},
            status_code=status,
        )

    async def get_media(request: Request) -> Response:
        name = request.path_params.get("filename", "")
        if not _SAFE_MEDIA_NAME.fullmatch(name):
            return _json_error_response("Invalid filename", status_code=400)
        target = (media_dir / name).resolve()
        if target.parent != media_dir.resolve() or not target.is_file():
            return _json_error_response("Media not found", status_code=404)
        return FileResponse(target)

    return [
        Route("/api/hello", hello, methods=["GET", "HEAD"]),
        Route("/health", health, methods=["GET"]),
        Route("/v1/gateway/queue", gateway_queue, methods=["GET"]),
        Route("/v1/gateway/config", gateway_get_config, methods=["GET"]),
        Route("/v1/gateway/config", gateway_patch_config, methods=["PATCH"]),
        Route("/v1/gateway/stats", gateway_stats, methods=["GET"]),
        Route("/v1/gateway/requests", gateway_requests, methods=["GET"]),
        Route("/v1/gateway/catalog", gateway_catalog, methods=["GET"]),
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/v1/models/{model_id:path}", get_model, methods=["GET"]),
        Route("/v1/quota", quota, methods=["GET"]),
        Route("/v1/media/{filename}", get_media, methods=["GET"]),
    ]
