"""Lightweight local Anthropic + OpenAI HTTP API with sticky Gemini Web sessions."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
import inspect
import logging
import os
from pathlib import Path as Path
import shutil as shutil
import time
from typing import Any, cast

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware

from gemini_web_core.client_wrapper import (
    cleanup_due_remote_chats,
    delete_remote_chat as delete_remote_chat,
    get_gemini_client as get_gemini_client,
    initialize_client,
    list_pending_remote_chat_cleanup,
    recover_client_connection as recover_client_connection,
    schedule_remote_chat_cleanup as schedule_remote_chat_cleanup,
)
from gemini_web_core.constants import (
    GEMINI_GENERIC_FAILURE_REPLY as GEMINI_GENERIC_FAILURE_REPLY,
    is_generation_failure_reply as is_generation_failure_reply,
    is_research_refusal_reply as is_research_refusal_reply,
)
from gemini_web_core.domain import CleanupState
from gemini_web_core.infrastructure.account_identity import (
    current_account_key as current_account_key,
)
from gemini_web_core.remote_chat_cleanup_manager import (
    default_cleanup_guard as default_cleanup_guard,
)
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentError as ProcessSessionAttachmentError,
    is_process_session_metadata as is_process_session_metadata,
    process_session_enabled as process_session_enabled,
    process_session_models as process_session_models,
    supports_process_session_files as supports_process_session_files,
)
from gemini_web_core.services.resilience import (
    try_auto_refresh_auth as try_auto_refresh_auth,
)
from gemini_web_core.services.web_task_approvals import (
    register_active_request_probe,
    watch_web_task_approvals,
    web_task_approvals_enabled,
)

from .concurrency import (
    _CODE_1095_COOLDOWN_SECONDS as _CODE_1095_COOLDOWN_SECONDS,
    _CODE_1095_PACE_SECONDS as _CODE_1095_PACE_SECONDS,
    _DEFAULT_CARBON_CONCURRENCY as _DEFAULT_CARBON_CONCURRENCY,
    _DEFAULT_MAX_CONCURRENCY as _DEFAULT_MAX_CONCURRENCY,
    _DEFAULT_MAX_QUEUE as _DEFAULT_MAX_QUEUE,
    _DEFAULT_NEON_CONCURRENCY as _DEFAULT_NEON_CONCURRENCY,
    _DEFAULT_QUEUE_TIMEOUT_SECONDS as _DEFAULT_QUEUE_TIMEOUT_SECONDS,
    _DISCONNECT_POLL_SECONDS as _DISCONNECT_POLL_SECONDS,
    _HEALTH_DEGRADED_QUEUED_MS as _HEALTH_DEGRADED_QUEUED_MS,
    _HEALTH_DEGRADED_RUNNING_MS as _HEALTH_DEGRADED_RUNNING_MS,
    _PS_COOLDOWN_SECONDS as _PS_COOLDOWN_SECONDS,
    _PS_FAILURE_THRESHOLD as _PS_FAILURE_THRESHOLD,
    _PS_HEAVY_PACE_SECONDS as _PS_HEAVY_PACE_SECONDS,
    _ChatUpstreamError as _ChatUpstreamError,
    _ConcurrencyLimiter,
    _GatewayOverloadedError as _GatewayOverloadedError,
    _LimiterSnapshot as _LimiterSnapshot,
    _StreamGenerateRateLimitedError as _StreamGenerateRateLimitedError,
    _api_error_response_parts as _api_error_response_parts,
    _await_or_disconnect as _await_or_disconnect,
    _collect_events_with_disconnect as _collect_events_with_disconnect,
    _is_retryable_upstream_error as _is_retryable_upstream_error,
    _max_concurrency,
    _max_queue,
    _ps_heavy_pace_seconds as _ps_heavy_pace_seconds,
    _ps_model_concurrency as _ps_model_concurrency,
    _queue_timeout,
    _sleep_or_disconnect as _sleep_or_disconnect,
)
from .protocol import (
    _ADVERTISED_MODELS as _ADVERTISED_MODELS,
    _BILLING_HEADER_LINE_RE as _BILLING_HEADER_LINE_RE,
    _DATA_URI_RE as _DATA_URI_RE,
    _DEFAULT_CONTEXT_FILE_BYTES as _DEFAULT_CONTEXT_FILE_BYTES,
    _DEFAULT_INLINE_PROMPT_MAX_BYTES as _DEFAULT_INLINE_PROMPT_MAX_BYTES,
    _MAX_BASE64_ATTACHMENT_BYTES as _MAX_BASE64_ATTACHMENT_BYTES,
    _MEDIA_MAX_AGE_SECONDS as _MEDIA_MAX_AGE_SECONDS,
    _MODEL_BASE_ALIASES as _MODEL_BASE_ALIASES,
    _SAFE_MEDIA_NAME as _SAFE_MEDIA_NAME,
    _TOOLS_BRIDGE_INLINE_MAX_BYTES as _TOOLS_BRIDGE_INLINE_MAX_BYTES,
    _PreparedMessage as _PreparedMessage,
    _anthropic_sse as _anthropic_sse,
    _compact_schema as _compact_schema,
    _context_file_bytes as _context_file_bytes,
    _decode_base64_attachment as _decode_base64_attachment,
    _extract_latest_user_goal as _extract_latest_user_goal,
    _extract_latest_user_text as _extract_latest_user_text,
    _extract_nested_attachments as _extract_nested_attachments,
    _extract_system_text as _extract_system_text,
    _extract_tools as _extract_tools,
    _format_param_type as _format_param_type,
    _format_sticky_tool_reminder as _format_sticky_tool_reminder,
    _format_tool_signature as _format_tool_signature,
    _format_tool_use_snippet as _format_tool_use_snippet,
    _format_tools_instructions as _format_tools_instructions,
    _materialize_attachments as _materialize_attachments,
    _media_dir,
    _normalize_chat_metadata as _normalize_chat_metadata,
    _openai_sse as _openai_sse,
    _parse_message as _parse_message,
    _prepare_conversation as _prepare_conversation,
    _prune_stale_media as _prune_stale_media,
    _resolve_model_and_thinking as _resolve_model_and_thinking,
    _role_label as _role_label,
    _save_generated_images as _save_generated_images,
    _serialize_fresh_prompt as _serialize_fresh_prompt,
    _sha256_text as _sha256_text,
    _spill_large_prompt_to_file as _spill_large_prompt_to_file,
    _strip_client_billing_headers as _strip_client_billing_headers,
    build_live_advertised_models as build_live_advertised_models,
)
from .routes_gateway import (
    _DEFAULT_CORS_DISPLAY as _DEFAULT_CORS_DISPLAY,
    _DEFAULT_CORS_ORIGIN_REGEX as _DEFAULT_CORS_ORIGIN_REGEX,
    _DEFAULT_PS_MAX_PROMPT_BYTES as _DEFAULT_PS_MAX_PROMPT_BYTES,
    _GatewayAuthMiddleware,
    _cors_origins as _cors_origins,
    _cors_policy,
    _gateway_api_keys as _gateway_api_keys,
    _temporary_chat_enabled as _temporary_chat_enabled,
    build_gateway_routes,
    gateway_runtime_summary as gateway_runtime_summary,
)
from .routes_inference import (
    _MAX_JSON_BODY_BYTES as _MAX_JSON_BODY_BYTES,
    _header_truthy as _header_truthy,
    _resolve_temporary_chat as _resolve_temporary_chat,
    build_inference_routes,
)
from .sticky_store import (
    _STICKY_IDLE_TTL_SECONDS as _STICKY_IDLE_TTL_SECONDS,
    _STICKY_MAX_CHECKPOINTS_PER_CHAT as _STICKY_MAX_CHECKPOINTS_PER_CHAT,
    _STICKY_MAX_SESSIONS as _STICKY_MAX_SESSIONS,
    _SWEEP_INTERVAL_SECONDS as _SWEEP_INTERVAL_SECONDS,
    _UNCERTAIN_REQUEST_TTL_SECONDS as _UNCERTAIN_REQUEST_TTL_SECONDS,
    StickyChatStore,
    _HttpChatCleanupLease as _HttpChatCleanupLease,
    _StickyEntry as _StickyEntry,
    _cleanup_chat_ids as _cleanup_chat_ids,
    _sticky_idle_ttl,
    _sweep_interval,
    _uncertain_fence_ttl_seconds as _uncertain_fence_ttl_seconds,
)
from .stream_filter import (
    _CANNED_REFUSAL_RE as _CANNED_REFUSAL_RE,
    _CANNED_REFUSAL_REPLIES as _CANNED_REFUSAL_REPLIES,
    _PROVISIONAL_BUFFER_MAX_CHARS as _PROVISIONAL_BUFFER_MAX_CHARS,
    _SSE_KEEPALIVE_INTERVAL_SECONDS as _SSE_KEEPALIVE_INTERVAL_SECONDS,
    _TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS as _TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS,
    _TRANSIENT_FAILURE_PHRASES as _TRANSIENT_FAILURE_PHRASES,
    _TRANSIENT_FAILURE_REPEAT_RE as _TRANSIENT_FAILURE_REPEAT_RE,
    _TRANSIENT_FAILURE_SUFFIX_RE as _TRANSIENT_FAILURE_SUFFIX_RE,
    _FieldDeltaAccumulator as _FieldDeltaAccumulator,
    _StreamTagFilter as _StreamTagFilter,
    _is_retryable_canned_refusal as _is_retryable_canned_refusal,
    _is_tool_amnesia_refusal as _is_tool_amnesia_refusal,
    _is_transient_failure_prefix as _is_transient_failure_prefix,
    _is_transient_generation_failure as _is_transient_generation_failure,
    _is_truncated_unclosed_tool_call as _is_truncated_unclosed_tool_call,
    _iter_with_keepalive as _iter_with_keepalive,
    _should_hold_provisional_buffer as _should_hold_provisional_buffer,
    _strip_transient_generation_failure_suffix as _strip_transient_generation_failure_suffix,
)
from .stream_runner import (
    _CODE_1095_BACKOFF_SECONDS as _CODE_1095_BACKOFF_SECONDS,
    _COMPLETED_FAILURE_BACKOFF_SECONDS as _COMPLETED_FAILURE_BACKOFF_SECONDS,
    _LARGE_TOOL_RESULT_ANCHOR_BYTES as _LARGE_TOOL_RESULT_ANCHOR_BYTES,
    _SLOW_ELAPSED_WARNING_MS as _SLOW_ELAPSED_WARNING_MS,
    _SLOW_WAIT_WARNING_MS as _SLOW_WAIT_WARNING_MS,
    _can_use_process_session as _can_use_process_session,
    _delete_task_metadata as _delete_task_metadata,
    _execute_gemini_stream,
    _stream_process_session as _stream_process_session,
    _total_retry_budget_seconds as _total_retry_budget_seconds,
    _upstream_timeout,
)
from .telemetry import GatewayTelemetry

logger = logging.getLogger(__name__)


def _format_exc(exc: BaseException) -> str:
    detail = " ".join(str(exc).split())[:240]
    name = type(exc).__name__
    return f"{name}: {detail}" if detail else name


def _reap_orphaned_active_pins(
    store: StickyChatStore,
    *,
    cleanup_manager: Any = None,
    schedule_fn: Any = None,
) -> int:
    """Release orphaned `http_api:active` retained pins left behind by prior gateway restarts."""
    if cleanup_manager is None:
        with suppress(Exception):
            from gemini_web_core import client_wrapper

            cleanup_manager = getattr(client_wrapper, "_cleanup_manager", None)
    list_obs = getattr(cleanup_manager, "list_cleanup_observations", None)
    if not callable(list_obs):
        return 0
    try:
        observations = list_obs()
    except Exception:
        return 0
    if not isinstance(observations, dict):
        return 0
    sched = schedule_fn or schedule_remote_chat_cleanup
    reaped = 0
    for obs in observations.values():
        cid = getattr(obs, "upstream_chat_id", None)
        if (
            getattr(obs, "state", None) == CleanupState.RETAINED
            and getattr(obs, "source", None) == "http_api:active"
            and isinstance(cid, str)
            and cid
            and not store._cid_protected(cid)
        ):
            with suppress(Exception):
                sched(
                    cid,
                    retain_chat=False,
                    delete_after_seconds=0,
                    source="http_api:startup_reap",
                    reschedule_pending=True,
                )
                reaped += 1
    if reaped:
        logger.info("Reaped %d orphaned http_api:active retained chat pin(s) on startup.", reaped)
    return reaped


def _get_client_manager() -> object | None:
    with suppress(Exception):
        from gemini_web_core import client_wrapper

        return getattr(client_wrapper, "_client_manager", None)
    return None


def _has_running_client() -> bool:
    from .routes_gateway import _peek_initialized_client

    client = _peek_initialized_client()
    return client is not None and bool(getattr(client, "_running", True))


async def _call_cleanup_due_remote_chats(*, allow_init: bool = True) -> object:
    try:
        sig = inspect.signature(cleanup_due_remote_chats)
    except (TypeError, ValueError):
        sig = None
    kwargs: dict[str, object] = {}
    has_var_kw = False
    if sig is not None:
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if has_var_kw or ("max_items" in params and "time_budget_seconds" in params):
            kwargs["max_items"] = 10
            kwargs["time_budget_seconds"] = 15.0
        if has_var_kw or "allow_init" in params:
            kwargs["allow_init"] = allow_init
    if kwargs:
        cleanup_fn = cast(Any, cleanup_due_remote_chats)
        return await cleanup_fn(**kwargs)
    return await cleanup_due_remote_chats()


def create_app() -> Starlette:
    """Create the ASGI application exposing Anthropic + OpenAI endpoints over Gemini Web."""
    store = StickyChatStore(idle_ttl_seconds=_sticky_idle_ttl())
    limiter = _ConcurrencyLimiter(
        max_concurrent=_max_concurrency(),
        max_queued=_max_queue(),
        queue_timeout=_queue_timeout(),
    )
    telemetry = GatewayTelemetry()
    media_dir = _media_dir()

    async def _warmup_client() -> None:
        try:
            await initialize_client()
            with suppress(Exception):
                await asyncio.to_thread(_reap_orphaned_active_pins, store)
            with suppress(Exception):
                await cleanup_due_remote_chats()
            logger.info("Gemini Web client warmup complete.")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gemini Web client warmup failed: %s", _format_exc(exc))

    async def _cleanup_if_due() -> None:
        pending = list_pending_remote_chat_cleanup()
        if not any(item["delete_at"] <= time.time() for item in pending.values()):
            return
        cm = _get_client_manager()
        is_rate_limited = getattr(cm, "is_rate_limited", None)
        if callable(is_rate_limited):
            with suppress(Exception):
                if bool(is_rate_limited()):
                    return
        if not _has_running_client():
            return
        await asyncio.wait_for(_call_cleanup_due_remote_chats(allow_init=False), timeout=45.0)

    async def _sweep_loop(interval: float) -> None:
        cleanup_failures = 0
        cleanup_skip_ticks = 0
        await asyncio.sleep(min(5.0, interval))
        try:
            await _cleanup_if_due()
        except Exception as exc:  # noqa: BLE001
            cleanup_failures += 1
            cleanup_skip_ticks = 1
            logger.warning("Initial cleanup sweep failed: %s", _format_exc(exc))
        while True:
            await asyncio.sleep(interval)
            try:
                await store.prune_expired()
            except Exception as exc:  # noqa: BLE001
                logger.warning("Sticky store prune failed: %s", _format_exc(exc))
            try:
                await asyncio.to_thread(_prune_stale_media, media_dir)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Stale media prune failed: %s", _format_exc(exc))
            if cleanup_skip_ticks > 0:
                cleanup_skip_ticks -= 1
            else:
                try:
                    await _cleanup_if_due()
                    cleanup_failures = 0
                except Exception as exc:  # noqa: BLE001
                    cleanup_failures += 1
                    cleanup_skip_ticks = min(8, 2 ** min(cleanup_failures - 1, 3))
                    logger.warning(
                        "Cleanup sweep failed (failures=%d next_skip_ticks=%d): %s",
                        cleanup_failures,
                        cleanup_skip_ticks,
                        _format_exc(exc),
                    )
            if not os.environ.get("PYTEST_CURRENT_TEST"):
                try:
                    from .cli import rotate_gateway_log_if_needed

                    await asyncio.to_thread(rotate_gateway_log_if_needed)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Gateway log rotation failed: %s", _format_exc(exc))

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        warmup_task: asyncio.Task[None] | None = None
        sweep_task: asyncio.Task[None] | None = None
        approval_task: asyncio.Task[None] | None = None
        register_active_request_probe(lambda: (snap := limiter.snapshot())["active"] > 0 or snap["queued"] > 0)
        with suppress(Exception):
            await asyncio.to_thread(_prune_stale_media, media_dir)
        if os.environ.get("GEMINI_API_SKIP_WARMUP") != "1":
            warmup_task = asyncio.create_task(_warmup_client())
            if web_task_approvals_enabled():
                approval_task = asyncio.create_task(watch_web_task_approvals())
        _app.state.approval_task = approval_task
        sweep_interval = _sweep_interval()
        if sweep_interval > 0:
            sweep_task = asyncio.create_task(_sweep_loop(sweep_interval))
        try:
            yield
        finally:
            current_approval = getattr(_app.state, "approval_task", None)
            _app.state.approval_task = None
            register_active_request_probe(None)
            for bg_task in {approval_task, current_approval, sweep_task, warmup_task}:
                if bg_task is not None and not bg_task.done():
                    bg_task.cancel()
                    try:
                        await bg_task
                    except asyncio.CancelledError:
                        pass
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Background task failed during shutdown: %s", exc)
            try:
                await asyncio.wait_for(limiter.close(), timeout=5.0)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Limiter close failed or timed out: %s", exc)
            try:
                await asyncio.wait_for(store.close(), timeout=10.0)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Sticky store close failed or timed out: %s", exc)

    middlewares: list[Middleware] = [Middleware(_GatewayAuthMiddleware)]
    allow_origins, allow_origin_regex, _ = _cors_policy()
    if allow_origins or allow_origin_regex:
        middlewares.insert(
            0,
            Middleware(
                CORSMiddleware,
                allow_origins=allow_origins,
                allow_origin_regex=allow_origin_regex,
                allow_methods=["*"],
                allow_headers=["*"],
                expose_headers=[
                    "X-Request-Id",
                    "X-Gemini-Sticky-Session",
                    "X-Gemini-Temporary-Chat",
                    "X-Gemini-Chat-Id",
                    "X-Gemini-Cache-TTL",
                    "X-RateLimit-Limit-Requests",
                    "X-RateLimit-Remaining-Requests",
                ],
            ),
        )

    routes = [
        *build_gateway_routes(store=store, limiter=limiter, telemetry=telemetry, media_dir=media_dir),
        *build_inference_routes(
            store=store,
            limiter=limiter,
            telemetry=telemetry,
            media_dir=media_dir,
            execute_gemini_stream=_execute_gemini_stream,
            upstream_timeout_fn=_upstream_timeout,
        ),
    ]
    return Starlette(
        routes=routes,
        middleware=middlewares,
        lifespan=lifespan,
    )
