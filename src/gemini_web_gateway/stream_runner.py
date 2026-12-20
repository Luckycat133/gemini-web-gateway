"""Stream execution engine extracted from http_api.py."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
import logging
import math
import os
from pathlib import Path
import sys
from typing import Any

from gemini_web_core.client_wrapper import initialize_client
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.services.process_session_transport import (
    is_process_session_metadata,
    process_session_enabled,
    process_session_models,
    stream_process_session,
    supports_process_session_files,
)
from gemini_web_core.services.web_context_transport import delete_task_metadata

from .concurrency import (
    _SERIALIZED_STREAM_MODELS,
    _ConcurrencyLimiter,
    _StreamGenerateRateLimitedError,
)
from .protocol import _MODEL_BASE_ALIASES, _PreparedMessage, _sha256_text
from .routes_gateway import _ps_max_prompt_bytes
from .sticky_store import StickyChatStore
from .stream_execution import run_locked_stream_execution
from .stream_filter import _StreamLease
from .stream_helpers import prepare_sticky_prompt
from .stream_telemetry import StreamTelemetryState
from .telemetry import GatewayTelemetry

logger = logging.getLogger(__name__)

_CODE_1095_BACKOFF_SECONDS = (2.0,)
_COMPLETED_FAILURE_BACKOFF_SECONDS = (2.0, 5.0)
_LARGE_TOOL_RESULT_ANCHOR_BYTES = 16_000
_SLOW_WAIT_WARNING_MS = 60_000
_SLOW_ELAPSED_WARNING_MS = 180_000

_stream_process_session = stream_process_session
_delete_task_metadata = delete_task_metadata


def _resolve_hook(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None:
        return getattr(mod, name, default)
    return default


def _can_use_process_session(
    client: Any,
    model: str,
    thinking_level: str,
    file_paths: list[str],
    existing_meta: tuple[str, ...] | None,
    *,
    prompt_bytes: int = 0,
) -> bool:
    """Use /v1/processSession for eligible non-Task Gemini 4 Chat turns on real initialized clients."""
    if not _resolve_hook("process_session_enabled", process_session_enabled)():
        return False
    canonical_model = _MODEL_BASE_ALIASES.get((model or "").strip().lower(), model)
    if (
        canonical_model not in _resolve_hook("process_session_models", process_session_models)()
        or thinking_level not in {"low", "medium", "high"}
        or not _resolve_hook("supports_process_session_files", supports_process_session_files)(file_paths)
    ):
        return False
    max_bytes = _ps_max_prompt_bytes()
    if max_bytes > 0 and prompt_bytes > max_bytes:
        return False
    if existing_meta is not None and not _resolve_hook("is_process_session_metadata", is_process_session_metadata)(existing_meta):
        return False
    return bool(getattr(client, "_running", False) and getattr(client, "build_label", None))


def _upstream_timeout(thinking_level: str = "medium", model: str = "helium") -> float:
    """Leave generation uncapped unless an explicit positive budget is configured."""
    raw = os.environ.get("GEMINI_API_UPSTREAM_TIMEOUT", "").strip()
    if not raw:
        return 0.0
    try:
        parsed = float(raw)
    except ValueError:
        return 0.0
    if not math.isfinite(parsed) or parsed <= 0:
        return 0.0
    base = parsed
    if model == "carbon":
        return max(base, 180.0 if thinking_level == "high" else 90.0)
    if model == "neon":
        if thinking_level == "high":
            return max(base, 120.0)
        if thinking_level == "medium":
            return max(base, 90.0)
        return max(base, 60.0)
    if thinking_level == "high":
        return max(base, 90.0)
    return base


def _total_retry_budget_seconds(upstream_timeout: float) -> float:
    """Cap cumulative execution time spent retrying confirmed generation failures."""
    raw = os.environ.get("GEMINI_API_TOTAL_RETRY_BUDGET_SECONDS", "").strip()
    if raw:
        try:
            parsed = float(raw)
        except ValueError:
            parsed = 0.0
        if not math.isfinite(parsed) or parsed <= 0:
            return 0.0
        return parsed
    return max(240.0, upstream_timeout) if upstream_timeout > 0 else 300.0


async def _execute_gemini_stream(
    *,
    store: StickyChatStore,
    limiter: _ConcurrencyLimiter,
    endpoint: str,
    model: str,
    thinking_level: str,
    effective_system: str,
    messages: list[_PreparedMessage],
    allowed_tools: set[str],
    media_dir: Path,
    base_url: str,
    one_shot: bool = False,
    temporary_chat: bool | None = None,
    telemetry: GatewayTelemetry | None = None,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> tuple[bool, str | None, int, AsyncIterator[tuple[str, Any]]]:
    """Resolve sticky session + reserve concurrency slot, then yield normalized stream events."""
    ps_enabled_fn = _resolve_hook("process_session_enabled", process_session_enabled)
    ps_models_fn = _resolve_hook("process_session_models", process_session_models)
    if model in _SERIALIZED_STREAM_MODELS and not (ps_enabled_fn() and model in ps_models_fn()):
        cooldown_rem = limiter.stream_generate_cooldown_remaining()
        if cooldown_rem > 0:
            raise _StreamGenerateRateLimitedError(retry_after=max(1, int(cooldown_rem + 0.99)))
    ticket_id = limiter.reserve(endpoint=endpoint, model=model, thinking_level=thinking_level)
    cleanup_lease = store.cleanup_lease()
    telemetry_state: StreamTelemetryState = {"recorded": False}
    try:
        system_hash = _sha256_text(effective_system)
        fingerprints = [m.fingerprint for m in messages]
        match = await store.match_prefix(
            model=model,
            thinking_level=thinking_level,
            system_hash=system_hash,
            fingerprints=fingerprints,
            cleanup_lease=cleanup_lease,
        )
        sticky_hit = match is not None
        (
            fresh_prompt,
            prompt_text,
            latest_user_text,
            latest_user_goal,
            tools_bridge,
            attach_msgs,
            existing_meta,
            prev_cid,
            cached_tokens,
        ) = prepare_sticky_prompt(
            store=store,
            match=match,
            effective_system=effective_system,
            messages=messages,
            allowed_tools=allowed_tools,
            large_tool_result_anchor_bytes=_LARGE_TOOL_RESULT_ANCHOR_BYTES,
        )
        client = await _resolve_hook("initialize_client", initialize_client)()
        if cleanup_lease.owner is None and not cleanup_lease.cids:
            cleanup_lease.owner = _resolve_hook("current_account_key", current_account_key)()
    except BaseException:
        limiter.cancel_reservation(ticket_id)
        await cleanup_lease.release()
        raise

    async def run_stream_locked() -> AsyncIterator[tuple[str, Any]]:
        async for event in run_locked_stream_execution(
            store=store,
            limiter=limiter,
            cleanup_lease=cleanup_lease,
            ticket_id=ticket_id,
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            effective_system=effective_system,
            system_hash=system_hash,
            fingerprints=fingerprints,
            messages=messages,
            allowed_tools=allowed_tools,
            media_dir=media_dir,
            base_url=base_url,
            one_shot=one_shot,
            temporary_chat=temporary_chat,
            telemetry=telemetry,
            telemetry_state=telemetry_state,
            is_disconnected=is_disconnected,
            sticky_hit=sticky_hit,
            fresh_prompt=fresh_prompt,
            prompt_text=prompt_text,
            latest_user_text=latest_user_text,
            latest_user_goal=latest_user_goal,
            tools_bridge=tools_bridge,
            attach_msgs=attach_msgs,
            existing_meta=existing_meta,
            prev_cid=prev_cid,
            cached_tokens=cached_tokens,
            client=client,
            resolve_hook=_resolve_hook,
            can_use_process_session_default=_can_use_process_session,
            upstream_timeout_default=_upstream_timeout,
            total_retry_budget_default=_total_retry_budget_seconds,
            code_1095_backoff_default=_CODE_1095_BACKOFF_SECONDS,
            completed_failure_backoff_default=_COMPLETED_FAILURE_BACKOFF_SECONDS,
            large_tool_result_anchor_bytes=_LARGE_TOOL_RESULT_ANCHOR_BYTES,
            slow_wait_warning_ms=_SLOW_WAIT_WARNING_MS,
            slow_elapsed_warning_ms=_SLOW_ELAPSED_WARNING_MS,
        ):
            yield event

    async def run_stream() -> AsyncIterator[tuple[str, Any]]:
        entered = False
        try:
            async with store.request_scope(
                model=model,
                thinking_level=thinking_level,
                system_hash=system_hash,
                fingerprints=fingerprints,
                is_disconnected=is_disconnected,
            ):
                entered = True
                async with aclosing(run_stream_locked()) as stream:
                    async for event in stream:
                        yield event
        finally:
            if not entered:
                limiter.cancel_reservation(ticket_id)
            await cleanup_lease.release()

    async def _release_unstarted() -> None:
        limiter.cancel_reservation(ticket_id)
        await cleanup_lease.release()

    return (
        sticky_hit,
        prev_cid,
        cached_tokens,
        _StreamLease(
            run_stream(),
            on_unstarted_close=_release_unstarted,
            telemetry_state=telemetry_state,
        ),
    )
