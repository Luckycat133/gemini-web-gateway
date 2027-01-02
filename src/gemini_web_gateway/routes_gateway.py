"""Gateway control-plane, health, config, stats, and auth middleware."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import hmac
import os
from pathlib import Path
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from gemini_auto_approver import __version__ as mac_app_approver_version
from gemini_auto_approver import prefer_conversation_allow_enabled
from gemini_web_core.client_wrapper import get_gemini_client as get_gemini_client
from gemini_web_core.client_wrapper import initialize_client as initialize_client
from gemini_web_core.infrastructure.account_identity import current_account_key as current_account_key
from gemini_web_core.services.model_policy import account_model_tier as account_model_tier
from gemini_web_core.services.process_session_transport import (
    process_session_enabled,
    process_session_models,
)
from gemini_web_core.services.quota import fetch_initialized_quota_summary as fetch_initialized_quota_summary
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
from ._hooks import _http_api_attr
from .concurrency import _ConcurrencyLimiter
from .mcp_monitor import read_mcp_monitor_snapshot
from .protocol import build_live_advertised_models as build_live_advertised_models
from .quota_reserve import evaluate_quota_reserve
from .routes_gateway_config import (
    build_gateway_config_payload,
    parse_gateway_config_patch,
)
from .routes_gateway_models import build_model_and_media_routes
from .routes_gateway_quota import (
    _DEFAULT_QUOTA_CACHE_TTL_SECONDS as _DEFAULT_QUOTA_CACHE_TTL_SECONDS,
    _is_quota_rate_limited as _is_quota_rate_limited,
    _is_rate_limit_error as _is_rate_limit_error,
    _quota_cache_ttl_seconds as _quota_cache_ttl_seconds,
    build_quota_handler,
)
from .sticky_store import StickyChatStore
from .telemetry import GatewayTelemetry

_DEFAULT_PS_MAX_PROMPT_BYTES = 700000
_latest_quota_snapshot: Any = None
_latest_quota_account: str | None = None
_latest_quota_captured_at: float | None = None
_DEFAULT_CORS_ORIGIN_REGEX = r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$"
_DEFAULT_CORS_DISPLAY = ["http://127.0.0.1:*", "http://localhost:*"]
_HEALTH_DEGRADED_REASONS = frozenset(
    {
        "queue_wait_high",
        "request_slow",
        "auth_expired",
        "auth_missing",
        "rate_limited",
    }
)


def _auth_degraded_reason(auth_status: str | None, auth_reason: str | None) -> str | None:
    """Map non-ready auth_status into the closed /health degraded_reasons enum."""
    status_norm = str(auth_status or "").strip().lower()
    if status_norm in {"ok", "ready"}:
        return None
    reason_norm = str(auth_reason or "").strip().lower()
    if status_norm == "rate_limited" or "rate_limit" in reason_norm:
        return "rate_limited"
    if status_norm in {"expired", "invalid", "unauthenticated", "rejected", "error"} or any(
        tok in reason_norm for tok in ("expired", "invalid", "rejected", "401", "unauthorized", "rotated")
    ):
        return "auth_expired"
    return "auth_missing"


def _self_attr(name: str, default: Any) -> Any:
    return globals().get(name, default)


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
        "cors_origins": _cors_origins(),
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
        headers = {k.decode("latin-1").lower(): v.decode("latin-1").strip() for k, v in (scope.get("headers") or ())}
        candidate = headers.get("x-api-key", "")
        if not candidate:
            auth_header = headers.get("authorization", "")
            if auth_header.lower().startswith("bearer "):
                candidate = auth_header[7:].strip()
        if not candidate or not any(hmac.compare_digest(candidate, expected) for expected in keys):
            resp = JSONResponse(
                {
                    "error": {
                        "type": "authentication_error",
                        "message": "Invalid or missing gateway API key",
                    }
                },
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await resp(scope, receive, send)
            return
        await self.app(scope, receive, send)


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
        if client is not None:
            limiter.note_client_abuse_status(getattr(client, "_abuse_status", None))
        auth_snap = (
            cm.auth_status_snapshot()
            if cm is not None and hasattr(cm, "auth_status_snapshot")
            else {
                "auth_status": "uninitialized",
                "auth_reason": None,
            }
        )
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
        tier = None
        if client is not None:
            with suppress(Exception):
                tier = account_model_tier(client)
        reserve_status = evaluate_quota_reserve(client)
        return JSONResponse(
            {
                "status": "degraded" if degraded_reasons else "ok",
                "degraded_reasons": degraded_reasons,
                "oldest_running_ms": signals["oldest_running_ms"],
                "oldest_queued_ms": signals["oldest_queued_ms"],
                "service": "gemini-web-api",
                "version": __version__,
                "account_tier": tier,
                "client_initialized": bool(client is not None and getattr(client, "_running", False)),
                "auth_status": auth_snap["auth_status"],
                "auth_reason": auth_snap["auth_reason"],
                "quota_reserve": {
                    "enabled": reserve_status.enabled,
                    "reserve_percent": reserve_status.reserve_percent,
                    "protected": reserve_status.protected,
                    "remaining_percent": reserve_status.remaining_percent,
                    "reset_at": reserve_status.reset_at,
                },
                "web_task_approvals_enabled": web_approvals_fn(),
                "task_approval_watcher_running": watcher_running,
                "task_prefer_conversation_allow": bool(
                    web_approval_snap.get("prefer_conversation_allow", prefer_conversation_allow_enabled())
                ),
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
            }
        )

    async def gateway_queue(_request: Request) -> JSONResponse:
        return JSONResponse(limiter.queue_snapshot())

    def _gateway_config_payload(request: Request | None = None) -> dict[str, Any]:
        summary = _http_api_attr("gateway_runtime_summary", gateway_runtime_summary)()
        watcher = getattr(request.app.state, "approval_task", None) if request is not None else None
        web_approvals_fn = _http_api_attr("web_task_approvals_enabled", web_task_approvals_enabled)
        return build_gateway_config_payload(
            summary=summary,
            limiter=limiter,
            store=store,
            watcher=watcher,
            web_approvals_enabled=web_approvals_fn(),
            prefer_conversation_allow=bool(
                web_task_approval_status_snapshot().get(
                    "prefer_conversation_allow", prefer_conversation_allow_enabled()
                )
            ),
            mac_approvals_enabled=mac_app_approvals_enabled(),
        )

    async def gateway_get_config(request: Request) -> JSONResponse:
        return JSONResponse(_gateway_config_payload(request))

    async def gateway_patch_config(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {"error": {"type": "invalid_request_error", "message": "Expected JSON object"}},
                status_code=400,
            )
        parsed, err_resp = parse_gateway_config_patch(body)
        if err_resp is not None or parsed is None:
            return err_resp or JSONResponse(
                {"error": {"type": "invalid_request_error", "message": "Expected JSON object"}},
                status_code=400,
            )
        limiter.configure(
            max_concurrent=parsed["max_concurrency"],
            max_queued=parsed["max_queue"],
            update_max_queued=parsed["update_max_queue"],
            queue_timeout=parsed["queue_timeout_seconds"],
        )
        if parsed["task_prefer_conversation_allow"] is not None:
            set_task_prefer_conversation_allow(parsed["task_prefer_conversation_allow"])
        web_approvals = parsed["web_task_approvals_enabled"]
        if web_approvals is not None:
            set_web_task_approvals_enabled(web_approvals)
            current_watcher = getattr(request.app.state, "approval_task", None)
            if web_approvals:
                if os.environ.get("GEMINI_API_SKIP_WARMUP") != "1" and (
                    current_watcher is None or current_watcher.done()
                ):
                    watch_fn = _http_api_attr("watch_web_task_approvals", watch_web_task_approvals)
                    request.app.state.approval_task = asyncio.create_task(watch_fn())
            else:
                request.app.state.approval_task = None
                if current_watcher is not None and not current_watcher.done():
                    current_watcher.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await current_watcher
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
        model_filter = request.query_params.get("model")
        status_filter = request.query_params.get("status")
        items = telemetry.recent_requests(limit=limit, model=model_filter, status=status_filter)
        return JSONResponse({"count": len(items), "requests": items})

    async def gateway_mcp_status(request: Request) -> JSONResponse:
        raw_limit = request.query_params.get("limit", "30")
        try:
            limit = int(raw_limit)
        except ValueError:
            limit = 30
        snapshot = await asyncio.to_thread(read_mcp_monitor_snapshot, limit=limit)
        return JSONResponse(snapshot)

    model_and_media_routes = build_model_and_media_routes(
        media_dir=media_dir,
        http_api_attr=_http_api_attr,
        peek_initialized_client=_peek_initialized_client,
        routes_gateway_attr=_self_attr,
    )
    quota_handler = build_quota_handler(limiter=limiter, http_api_attr=_http_api_attr)

    return [
        Route("/api/hello", hello, methods=["GET", "HEAD"]),
        Route("/health", health, methods=["GET"]),
        Route("/v1/gateway/queue", gateway_queue, methods=["GET"]),
        Route("/v1/gateway/config", gateway_get_config, methods=["GET"]),
        Route("/v1/gateway/config", gateway_patch_config, methods=["PATCH"]),
        Route("/v1/gateway/stats", gateway_stats, methods=["GET"]),
        Route("/v1/gateway/requests", gateway_requests, methods=["GET"]),
        Route("/v1/gateway/mcp-status", gateway_mcp_status, methods=["GET"]),
        *model_and_media_routes,
        Route("/v1/quota", quota_handler, methods=["GET"]),
    ]
