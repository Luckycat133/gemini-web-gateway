"""Gateway control-plane, health, model listing, quota, media, and auth middleware."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import suppress
import hmac
import inspect
import math
import os
from pathlib import Path
import sys
import time
from typing import Any

from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from gemini_auto_approver import __version__ as mac_app_approver_version
from gemini_auto_approver import prefer_conversation_allow_enabled
from gemini_web_core.client_wrapper import get_gemini_client, initialize_client
from gemini_web_core.constants import DEPRECATED_MODEL_MIGRATIONS
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.services.model_policy import account_model_tier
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
from .mcp_monitor import read_mcp_monitor_snapshot
from .protocol import (
    _MODEL_BASE_ALIASES,
    _SAFE_MEDIA_NAME,
    build_live_advertised_models,
)
from .sticky_store import StickyChatStore
from .telemetry import GatewayTelemetry

_DEFAULT_PS_MAX_PROMPT_BYTES = 700000
_DEFAULT_QUOTA_CACHE_TTL_SECONDS = 60.0
_DEFAULT_CORS_ORIGIN_REGEX = r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$"
_DEFAULT_CORS_DISPLAY = ["http://127.0.0.1:*", "http://localhost:*"]
_HEALTH_DEGRADED_REASONS = frozenset(
    {
        "queue_wait_high",
        "request_slow",
        "auth_expired",
        "auth_missing",
    }
)


def _auth_degraded_reason(auth_status: str | None, auth_reason: str | None) -> str | None:
    """Map non-ready auth_status into the closed /health degraded_reasons enum."""
    status_norm = str(auth_status or "").strip().lower()
    if status_norm in {"ok", "ready"}:
        return None
    reason_norm = str(auth_reason or "").strip().lower()
    if status_norm in {"expired", "invalid", "unauthenticated", "rejected", "error"} or any(
        tok in reason_norm for tok in ("expired", "invalid", "rejected", "401", "unauthorized", "rate_limit", "rotated")
    ):
        return "auth_expired"
    return "auth_missing"


def _http_api_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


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


def _quota_cache_ttl_seconds() -> float:
    raw = os.environ.get("GEMINI_API_QUOTA_CACHE_SECONDS", "").strip()
    if not raw:
        return _DEFAULT_QUOTA_CACHE_TTL_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return _DEFAULT_QUOTA_CACHE_TTL_SECONDS
    if not math.isfinite(parsed) or parsed < 0:
        return _DEFAULT_QUOTA_CACHE_TTL_SECONDS
    return parsed


def _is_quota_rate_limited(
    limiter: _ConcurrencyLimiter,
    get_client_fn: Any,
    init_client_fn: Any,
) -> bool:
    with suppress(Exception):
        if float(limiter.abuse_pause_remaining()) > 0:
            return True
    if get_client_fn is get_gemini_client and init_client_fn is initialize_client:
        from gemini_web_core import client_wrapper

        cm = getattr(client_wrapper, "_client_manager", None)
        is_rl = getattr(cm, "is_rate_limited", None)
        if callable(is_rl):
            with suppress(Exception):
                if bool(is_rl()):
                    return True
    return False


def _is_rate_limit_error(error: Any) -> bool:
    if error is None:
        return False
    code = getattr(error, "code", None)
    code_val = getattr(code, "value", code)
    if str(code_val or "").strip().lower() == "rate_limited":
        return True
    msg = str(getattr(error, "message", error) or "").lower()
    return any(
        tok in msg
        for tok in ("rate limit", "rate_limit", "http 429", "status 429", "temporarily limited", "temporarily blocked")
    )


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
            "task_prefer_conversation_allow": bool(
                web_task_approval_status_snapshot().get(
                    "prefer_conversation_allow", prefer_conversation_allow_enabled()
                )
            ),
            "task_approval_watcher_running": watcher is not None and not watcher.done(),
            "mac_app_approvals_enabled": mac_app_approvals_enabled(),
        }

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
        if not isinstance(body, Mapping):
            return JSONResponse(
                {"error": {"type": "invalid_request_error", "message": "Expected JSON object"}},
                status_code=400,
            )
        max_conc: int | None = None
        if "max_concurrency" in body:
            raw_mc = body["max_concurrency"]
            if type(raw_mc) is not int or not (1 <= raw_mc <= 16):
                return JSONResponse(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": "max_concurrency must be an integer between 1 and 16",
                        }
                    },
                    status_code=400,
                )
            max_conc = raw_mc
        update_mq = "max_queue" in body
        max_q: int | None = None
        if update_mq:
            raw_mq = body["max_queue"]
            if raw_mq is not None and (type(raw_mq) is not int or not (0 <= raw_mq <= 1000)):
                return JSONResponse(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": "max_queue must be null (unbounded) or an integer between 0 and 1000",
                        }
                    },
                    status_code=400,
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
                return JSONResponse(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": "queue_timeout_seconds must be a finite number between 0 and 3600",
                        }
                    },
                    status_code=400,
                )
            q_timeout = float(raw_qt)
        web_approvals: bool | None = None
        if "web_task_approvals_enabled" in body:
            raw_wa = body["web_task_approvals_enabled"]
            if type(raw_wa) is not bool:
                return JSONResponse(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": "web_task_approvals_enabled must be a boolean",
                        }
                    },
                    status_code=400,
                )
            web_approvals = raw_wa
        prefer_conv: bool | None = None
        if "task_prefer_conversation_allow" in body:
            raw_pc = body["task_prefer_conversation_allow"]
            if type(raw_pc) is not bool:
                return JSONResponse(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": "task_prefer_conversation_allow must be a boolean",
                        }
                    },
                    status_code=400,
                )
            prefer_conv = raw_pc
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

    def _build_codex_models_payload(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
            codex_models.append(
                {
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
                }
            )
        return codex_models

    async def list_models(request: Request) -> JSONResponse:
        build_live_fn = _http_api_attr("build_live_advertised_models", build_live_advertised_models)
        data = list(build_live_fn(_peek_initialized_client()))
        if request.query_params.get("client_version"):
            return JSONResponse({"models": _build_codex_models_payload(data)})
        return JSONResponse({"object": "list", "data": data})

    async def gateway_catalog(_request: Request) -> JSONResponse:
        build_live_fn = _http_api_attr("build_live_advertised_models", build_live_advertised_models)
        client = _peek_initialized_client()
        tier = None
        if client is not None:
            with suppress(Exception):
                tier = account_model_tier(client)
        return JSONResponse(
            {
                "account_tier": tier,
                "web_models": build_live_fn(client),
                "deprecated_migrations": dict(DEPRECATED_MODEL_MIGRATIONS),
            }
        )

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
        return JSONResponse(
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": f"Model '{raw_id}' not found",
                    "code": "model_not_found",
                }
            },
            status_code=404,
        )

    quota_lock = asyncio.Lock()
    quota_cached_data: Any = None
    quota_cached_at: float | None = None
    quota_cached_account: str | None = None

    async def quota(request: Request) -> JSONResponse:
        nonlocal quota_cached_data, quota_cached_at, quota_cached_account
        get_client_fn = _http_api_attr("get_gemini_client", get_gemini_client)
        init_client_fn = _http_api_attr("initialize_client", initialize_client)
        fetch_quota_fn = _http_api_attr("fetch_initialized_quota_summary", fetch_initialized_quota_summary)
        acct_fn = _http_api_attr("current_account_key", current_account_key)
        account_key = acct_fn()
        refresh_raw = request.query_params.get("refresh", "").strip().lower()
        force_refresh = refresh_raw in {"1", "true", "yes"}
        ttl = _quota_cache_ttl_seconds()

        def _matching_cached_data() -> Any:
            if quota_cached_data is not None and quota_cached_account == account_key:
                return quota_cached_data
            return None

        def _shielded_response() -> JSONResponse:
            cached = _matching_cached_data()
            if cached is not None:
                return JSONResponse(
                    {
                        "ok": True,
                        "data": cached,
                        "error": None,
                        "cached": True,
                        "stale": True,
                        "rate_limited": True,
                    },
                    status_code=200,
                )
            return JSONResponse(
                {
                    "ok": False,
                    "data": None,
                    "error": "Gemini rate-limit cooldown active; skipped upstream quota probe.",
                    "rate_limited": True,
                },
                status_code=503,
            )

        if _is_quota_rate_limited(limiter, get_client_fn, init_client_fn):
            return _shielded_response()

        now = time.monotonic()
        cached_now = _matching_cached_data()
        if not force_refresh and ttl > 0 and cached_now is not None and quota_cached_at is not None:
            if (now - quota_cached_at) < ttl:
                return JSONResponse(
                    {"ok": True, "data": cached_now, "error": None, "cached": True},
                    status_code=200,
                )

        async with quota_lock:
            account_key = acct_fn()
            if _is_quota_rate_limited(limiter, get_client_fn, init_client_fn):
                return _shielded_response()
            now = time.monotonic()
            cached_locked = _matching_cached_data()
            if not force_refresh and ttl > 0 and cached_locked is not None and quota_cached_at is not None:
                if (now - quota_cached_at) < ttl:
                    return JSONResponse(
                        {"ok": True, "data": cached_locked, "error": None, "cached": True},
                        status_code=200,
                    )

            accepts_wait_on_cooldown = False
            with suppress(TypeError, ValueError):
                sig = inspect.signature(fetch_quota_fn)
                param = sig.parameters.get("wait_on_cooldown")
                if param is not None or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                    accepts_wait_on_cooldown = True

            if accepts_wait_on_cooldown:
                res = await fetch_quota_fn(get_client_fn, init_client_fn, wait_on_cooldown=False)
            else:
                res = await fetch_quota_fn(get_client_fn, init_client_fn)

            if res.ok and res.data is not None:
                quota_cached_data = res.data
                quota_cached_at = time.monotonic()
                quota_cached_account = acct_fn()
                return JSONResponse(
                    {"ok": True, "data": res.data, "error": None, "cached": False},
                    status_code=200,
                )

            cached_fallback = _matching_cached_data()
            if _is_rate_limit_error(res.error) and cached_fallback is not None:
                return JSONResponse(
                    {
                        "ok": True,
                        "data": cached_fallback,
                        "error": None,
                        "cached": True,
                        "stale": True,
                        "rate_limited": True,
                    },
                    status_code=200,
                )

            return JSONResponse(
                {"ok": False, "data": res.data, "error": res.error.message if res.error else None},
                status_code=503,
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
        Route("/api/hello", hello, methods=["GET", "HEAD"]),
        Route("/health", health, methods=["GET"]),
        Route("/v1/gateway/queue", gateway_queue, methods=["GET"]),
        Route("/v1/gateway/config", gateway_get_config, methods=["GET"]),
        Route("/v1/gateway/config", gateway_patch_config, methods=["PATCH"]),
        Route("/v1/gateway/stats", gateway_stats, methods=["GET"]),
        Route("/v1/gateway/requests", gateway_requests, methods=["GET"]),
        Route("/v1/gateway/mcp-status", gateway_mcp_status, methods=["GET"]),
        Route("/v1/gateway/catalog", gateway_catalog, methods=["GET"]),
        Route("/v1/models", list_models, methods=["GET"]),
        Route("/models", list_models, methods=["GET"]),
        Route("/v1/models/{model_id:path}", get_model, methods=["GET"]),
        Route("/models/{model_id:path}", get_model, methods=["GET"]),
        Route("/v1/quota", quota, methods=["GET"]),
        Route("/v1/media/{filename}", get_media, methods=["GET"]),
    ]
