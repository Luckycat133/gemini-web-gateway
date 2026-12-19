"""Lightweight local Anthropic + OpenAI HTTP API with sticky Gemini Web sessions."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager, nullcontext, suppress
import json
import logging
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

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
    schedule_remote_chat_cleanup,
)
from gemini_web_core.constants import (
    GEMINI_GENERIC_FAILURE_REPLY as GEMINI_GENERIC_FAILURE_REPLY,
    is_generation_failure_reply,
    is_research_refusal_reply as is_research_refusal_reply,
)
from gemini_web_core.domain.results import DomainErrorCode, classify_exception
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.remote_chat_cleanup_manager import default_cleanup_guard as default_cleanup_guard
from gemini_web_core.services.cleanup_scope import observe_cleanup_frames
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentError,
    ProcessSessionAttachmentScopeChanged,
    ProcessSessionAuthError,
    ProcessSessionContinuationRejectedError,
    ProcessSessionUncertainError,
    extract_process_session_continuation,
    is_process_session_metadata,
    process_session_enabled,
    process_session_models,
    stream_process_session,
    supports_process_session_files,
)
from gemini_web_core.services.resilience import try_auto_refresh_auth
from gemini_web_core.services.streams import StreamTextAccumulator
from gemini_web_core.services.web_context_transport import delete_task_metadata
from gemini_web_core.services.web_task_approvals import (
    register_active_request_probe,
    watch_web_task_approvals,
    web_task_approvals_enabled,
)
from gemini_web_core.utils import extract_remote_chat_id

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
    _SERIALIZED_PROCESS_SESSION_MODELS,
    _SERIALIZED_STREAM_MODELS,
    _ChatRetriesPaused,
    _ChatUpstreamError,
    _ConcurrencyLimiter,
    _GatewayOverloadedError as _GatewayOverloadedError,
    _LimiterSnapshot as _LimiterSnapshot,
    _StreamGenerateRateLimitedError,
    _api_error_response_parts,
    _api_error_status_and_message as _api_error_status_and_message,
    _await_or_disconnect as _await_or_disconnect,
    _collect_events_with_disconnect as _collect_events_with_disconnect,
    _is_retryable_upstream_error,
    _max_concurrency,
    _max_queue,
    _ps_heavy_pace_seconds as _ps_heavy_pace_seconds,
    _ps_model_concurrency as _ps_model_concurrency,
    _queue_timeout,
    _sleep_or_disconnect,
)
from .protocol import (
    _ADVERTISED_MODELS as _ADVERTISED_MODELS,
    _BILLING_HEADER_LINE_RE as _BILLING_HEADER_LINE_RE,
    _DATA_URI_RE as _DATA_URI_RE,
    _DEFAULT_CONTEXT_FILE_BYTES as _DEFAULT_CONTEXT_FILE_BYTES,
    _DEFAULT_INLINE_PROMPT_MAX_BYTES as _DEFAULT_INLINE_PROMPT_MAX_BYTES,
    _LATEST_INLINE_MAX_BYTES,
    _MAX_BASE64_ATTACHMENT_BYTES as _MAX_BASE64_ATTACHMENT_BYTES,
    _MEDIA_MAX_AGE_SECONDS as _MEDIA_MAX_AGE_SECONDS,
    _MODEL_BASE_ALIASES as _MODEL_BASE_ALIASES,
    _SAFE_MEDIA_NAME as _SAFE_MEDIA_NAME,
    _TOOLS_BRIDGE_INLINE_MAX_BYTES as _TOOLS_BRIDGE_INLINE_MAX_BYTES,
    _PreparedMessage,
    _anthropic_sse as _anthropic_sse,
    _compact_schema as _compact_schema,
    _context_file_bytes as _context_file_bytes,
    _decode_base64_attachment as _decode_base64_attachment,
    _estimate_tokens,
    _extract_chat_cid,
    _extract_latest_user_goal,
    _extract_latest_user_text,
    _extract_nested_attachments as _extract_nested_attachments,
    _extract_system_text as _extract_system_text,
    _extract_tools as _extract_tools,
    _extract_tools_bridge_section,
    _format_images_markdown,
    _format_param_type as _format_param_type,
    _format_sticky_tool_reminder,
    _format_tool_signature as _format_tool_signature,
    _format_tool_use_snippet as _format_tool_use_snippet,
    _format_tools_instructions as _format_tools_instructions,
    _inline_prompt_max_bytes,
    _is_tool_result_text,
    _materialize_attachments,
    _media_dir,
    _normalize_chat_metadata,
    _openai_sse as _openai_sse,
    _parse_message,
    _prepare_conversation as _prepare_conversation,
    _prune_stale_media as _prune_stale_media,
    _resolve_model_and_thinking as _resolve_model_and_thinking,
    _role_label as _role_label,
    _save_generated_images,
    _serialize_delta_prompt,
    _serialize_fresh_prompt,
    _sha256_text,
    _spill_large_prompt_to_file,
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
    _ps_max_prompt_bytes,
    _temporary_chat_enabled,
    build_gateway_routes,
    gateway_runtime_summary as gateway_runtime_summary,
)
from .routes_inference import (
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
    _TOOL_AMNESIA_BUFFER_MAX_CHARS as _TOOL_AMNESIA_BUFFER_MAX_CHARS,
    _TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS as _TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS,
    _TRANSIENT_FAILURE_PHRASES as _TRANSIENT_FAILURE_PHRASES,
    _TRANSIENT_FAILURE_REPEAT_RE as _TRANSIENT_FAILURE_REPEAT_RE,
    _TRANSIENT_FAILURE_SUFFIX_RE as _TRANSIENT_FAILURE_SUFFIX_RE,
    _FieldDeltaAccumulator,
    _StreamLease,
    _StreamTagFilter,
    _is_retryable_canned_refusal,
    _is_tool_amnesia_refusal,
    _is_transient_failure_prefix,
    _is_transient_generation_failure,
    _is_truncated_unclosed_tool_call,
    _iter_with_keepalive as _iter_with_keepalive,
    _should_hold_provisional_buffer,
    _strip_transient_generation_failure_suffix,
)
from .telemetry import GatewayTelemetry, RequestRecord

logger = logging.getLogger(__name__)

_CODE_1095_BACKOFF_SECONDS = (2.0,)
_COMPLETED_FAILURE_BACKOFF_SECONDS = (2.0, 5.0)
_LARGE_TOOL_RESULT_ANCHOR_BYTES = 16_000
_SLOW_WAIT_WARNING_MS = 60_000
_SLOW_ELAPSED_WARNING_MS = 180_000

_stream_process_session = stream_process_session
_delete_task_metadata = delete_task_metadata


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
    if not process_session_enabled():
        return False
    canonical_model = _MODEL_BASE_ALIASES.get((model or "").strip().lower(), model)
    if (canonical_model not in process_session_models() or thinking_level not in {"low", "medium", "high"}
            or not supports_process_session_files(file_paths)):
        return False
    max_bytes = _ps_max_prompt_bytes()
    if max_bytes > 0 and prompt_bytes > max_bytes:
        return False
    if existing_meta is not None and not is_process_session_metadata(existing_meta):
        return False
    return bool(getattr(client, "_running", False) and getattr(client, "build_label", None))


def _upstream_timeout(thinking_level: str = "medium", model: str = "helium") -> float:
    """Leave generation uncapped unless an explicit positive budget is configured."""
    raw = os.environ.get("GEMINI_API_UPSTREAM_TIMEOUT", "").strip()
    if not raw:
        return 0.0
    else:
        try:
            parsed = float(raw)
        except ValueError:
            return 0.0
        else:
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
    if model in _SERIALIZED_STREAM_MODELS and not (process_session_enabled() and model in process_session_models()):
        cooldown_rem = limiter.stream_generate_cooldown_remaining()
        if cooldown_rem > 0:
            raise _StreamGenerateRateLimitedError(retry_after=max(1, int(cooldown_rem + 0.99)))
    ticket_id = limiter.reserve(endpoint=endpoint, model=model, thinking_level=thinking_level)
    cleanup_lease = store.cleanup_lease()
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
        fresh_prompt = _serialize_fresh_prompt(effective_system, messages)
        latest_user_text = _extract_latest_user_text(messages)
        latest_user_goal = _extract_latest_user_goal(messages)
        tools_bridge = _extract_tools_bridge_section(effective_system) if allowed_tools else ""
        if match is not None:
            split_idx, prev_meta, prev_cid = match
            delta_msgs = messages[split_idx:]
            prompt_text = _serialize_delta_prompt(delta_msgs)
            attach_msgs = delta_msgs
            existing_meta: tuple[str, ...] | None = prev_meta
            cached_tokens = _estimate_tokens(effective_system) + sum(
                _estimate_tokens(m.text) for m in messages[:split_idx]
            )
            if allowed_tools:
                anchor_parts = [prompt_text, _format_sticky_tool_reminder(allowed_tools)]
                large_tool_batch = len(prompt_text.encode("utf-8")) >= _LARGE_TOOL_RESULT_ANCHOR_BYTES
                if (
                    _is_tool_result_text(prompt_text)
                    and ((prev_cid and store.was_spilled(prev_cid)) or large_tool_batch)
                    and latest_user_goal
                    and len(latest_user_goal.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES
                ):
                    anchor_parts.append(f"Current user request:\n{latest_user_goal}")
                prompt_text = "\n\n".join(p for p in anchor_parts if p)
        else:
            prompt_text = fresh_prompt
            attach_msgs = messages
            prev_cid = None
            existing_meta = None
            cached_tokens = 0

        client = await initialize_client()
        if cleanup_lease.owner is None and not cleanup_lease.cids:
            cleanup_lease.owner = current_account_key()
    except BaseException:
        limiter.cancel_reservation(ticket_id)
        await cleanup_lease.release()
        raise

    total_input_tokens_est = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
    telemetry_state = {"recorded": False}

    async def run_stream_locked() -> AsyncGenerator[tuple[str, Any], None]:
        nonlocal client, prev_cid, existing_meta, prompt_text, attach_msgs
        started = time.monotonic()
        slot_acquired_at: float | None = None
        upstream_timeout = _upstream_timeout(thinking_level, model=model)
        thought_acc = _FieldDeltaAccumulator("thoughts_delta", "thoughts")
        visible_text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        emitted_blocks: list[dict[str, Any]] = []
        saved_images: list[dict[str, str]] = []
        final_response: Any = None
        observed_meta: list[str] = []
        observed_cids: list[str] = []
        active_chat: Any = None
        recorded = False
        downstream_emitted = False
        auth_refreshed = False
        continuation_retried = False
        stability_retried = False
        code_1095_retries = 0
        used_process_session = False
        used_temporary = False
        used_spilled_file = False
        reservation_consumed = False
        attachment_scope_changed = False
        generation_uncertain = False
        completed_failure_error: str | None = None
        completed_failure_retries = 0
        canned_refusal_retries = 0
        tool_amnesia_retry_count = 0
        canned_refusal_retry_count = 0
        last_retry_reason: str | None = None

        def _total_retry_count() -> int:
            return (
                canned_refusal_retries
                + completed_failure_retries
                + code_1095_retries
                + (1 if continuation_retried else 0)
                + (1 if stability_retried else 0)
                + (1 if auth_refreshed else 0)
            )
        inline_budget = _inline_prompt_max_bytes()
        ps_budget = _ps_max_prompt_bytes()
        if ps_budget > 0 and process_session_enabled() and model in process_session_models():
            inline_budget = min(inline_budget, ps_budget)

        async def _retain_uncertain(error: BaseException) -> None:
            nonlocal generation_uncertain
            generation_uncertain = True
            await store.retain_uncertain_request(
                model=model, thinking_level=thinking_level, system_hash=system_hash,
                fingerprints=fingerprints,
                error=str(error) or "The original accepted Chat turn has no verified outcome.",
            )
            error_cid = getattr(error, "process_session_cid", None)
            if isinstance(error_cid, str) and error_cid.startswith("c_") and error_cid not in observed_cids:
                observed_cids.append(error_cid)
            for uncertain_cid in set(observed_cids) | cleanup_lease.cids:
                try:
                    cleanup_lease.retain(uncertain_cid)
                except ProcessSessionUncertainError:
                    # Failed canonical protection already installed a local
                    # uncertain guard. Fence every other owned CID as well.
                    pass
                with suppress(Exception):
                    schedule_remote_chat_cleanup(uncertain_cid, retain_chat=True, source="http_api:uncertain",
                                                 _owner_account=cleanup_lease.owner)

        def _on_observed_identity(obj: Any) -> None:
            cand = extract_remote_chat_id(obj)
            if not (isinstance(cand, str) and cand.startswith("c_")):
                raw_cid = getattr(obj, "cid", None)
                if isinstance(raw_cid, str) and raw_cid.startswith("c_"):
                    cand = raw_cid
                else:
                    return
            if cand not in observed_cids:
                observed_cids.append(cand)
            cleanup_lease.pin(cand)

        try:
            while True:
                if completed_failure_error is not None and current_account_key() != cleanup_lease.owner:
                    raise ProcessSessionAttachmentScopeChanged("Chat account changed before retrying a completed failure.")
                text_acc = _FieldDeltaAccumulator("text_delta", "text")
                thought_acc = _FieldDeltaAccumulator("thoughts_delta", "thoughts")
                tag_filter = _StreamTagFilter(allowed_tools)
                visible_text_parts.clear()
                tool_calls.clear()
                emitted_blocks.clear()
                saved_images = []

                def _record_emitted_text(piece: str) -> None:
                    if not piece:
                        return
                    if emitted_blocks and emitted_blocks[-1].get("type") == "text":
                        emitted_blocks[-1]["text"] += piece
                    else:
                        emitted_blocks.append({"type": "text", "text": piece})

                def _record_emitted_tool(call: dict[str, Any]) -> None:
                    emitted_blocks.append({
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": call["input"],
                    })
                final_response = None
                observed_meta = []
                active_chat = None
                provisional_mode = not downstream_emitted
                provisional_events: list[tuple[str, Any]] = []

                async def _discard_attempt_chat(chat_obj: Any, resp_obj: Any) -> None:
                    nonlocal prev_cid, existing_meta
                    targets: list[str] = list(observed_cids)
                    observed_cids.clear()
                    fallback_cid = _extract_chat_cid(chat_obj, resp_obj)
                    if fallback_cid and fallback_cid not in targets:
                        targets.append(fallback_cid)
                    if prev_cid:
                        evict_target = prev_cid
                        prev_cid = None
                        existing_meta = None
                        await store.evict_chat(evict_target)
                        if evict_target not in targets:
                            targets.append(evict_target)
                    if targets:
                        for target in targets:
                            cleanup_lease.pin(target)
                        await cleanup_lease.release_cids(targets, cleanup=True)

                def _flush_provisional(*, drop_transient_error_text: bool = False) -> list[tuple[str, Any]]:
                    nonlocal provisional_mode, downstream_emitted
                    if not provisional_events:
                        provisional_mode = False
                        return []
                    flushed = list(provisional_events)
                    provisional_events.clear()
                    provisional_mode = False
                    if drop_transient_error_text:
                        combined_text = "".join(
                            str(payload) for kind, payload in flushed if kind == "text"
                        )
                        if combined_text and _is_transient_failure_prefix(combined_text):
                            flushed = [(kind, payload) for kind, payload in flushed if kind != "text"]
                            visible_text_parts[:] = [
                                part for part in visible_text_parts if not _is_transient_failure_prefix(part)
                            ]
                            emitted_blocks[:] = [
                                blk for blk in emitted_blocks
                                if not (blk.get("type") == "text" and _is_transient_failure_prefix(str(blk.get("text") or "")))
                            ]
                    if flushed:
                        downstream_emitted = True
                    return flushed

                retry_requested = False
                retry_fresh = False
                retry_delay = 0.0

                with tempfile.TemporaryDirectory(prefix="gemini-web-api-in-") as temp_dir:
                    ctx_temp_dir: Path | None = None
                    try:
                        attempt_prompt, ctx_file_path, ctx_temp_dir = _spill_large_prompt_to_file(
                            prompt_text,
                            latest_user_text,
                            max_inline_bytes=inline_budget,
                            latest_user_goal=latest_user_goal,
                            tools_bridge=tools_bridge,
                        )
                        used_spilled_file = ctx_file_path is not None
                        if allowed_tools and (
                            (not used_spilled_file and existing_meta is None)
                            or (used_spilled_file and not tools_bridge)
                        ):
                            reminder = _format_sticky_tool_reminder(allowed_tools)
                            if reminder and reminder not in attempt_prompt:
                                attempt_prompt = f"{attempt_prompt}\n\n{reminder}"
                        file_paths = await _materialize_attachments(temp_dir, attach_msgs)
                        if ctx_file_path is not None:
                            file_paths.append(str(ctx_file_path))

                        # Serialize per-session turns before acquiring a global concurrency slot
                        # so concurrent requests on the same chat never starve other sessions.
                        async with store.acquire_cid_lock(prev_cid, is_disconnected=is_disconnected):
                            # A prior turn may become uncertain after this
                            # continuation matched and queued behind its lock.
                            store.require_verified_previous_turn(cleanup_lease.owner, prev_cid)
                            # An SDK failure in another request can retire our cached client.
                            # Resolve readiness before deciding the transport/cooldown lane.
                            client = await limiter.acquire_slot_client(0)
                            use_reserved = not reservation_consumed
                            reservation_consumed = True
                            attempt_prompt_bytes = len(attempt_prompt.encode("utf-8"))
                            use_ps_hint = _can_use_process_session(
                                client,
                                model,
                                thinking_level,
                                file_paths,
                                existing_meta,
                                prompt_bytes=attempt_prompt_bytes,
                            )
                            if completed_failure_error is not None and not use_ps_hint:
                                raise _ChatUpstreamError(completed_failure_error, completed_failure=True)
                            async with limiter.slot(
                                reserved=use_reserved,
                                ticket_id=ticket_id if use_reserved else None,
                                endpoint=endpoint,
                                model=model,
                                thinking_level=thinking_level,
                                # Native text uploads borrow the shared SDK session.
                                # SG error handling may close it, so uploads must
                                # share its lane even for Helium. Fileless PS
                                # allows Helium and Neon to run concurrently up
                                # to max_concurrency while Carbon remains serialized.
                                serialized=(not use_ps_hint) or bool(file_paths) or (model in _SERIALIZED_PROCESS_SESSION_MODELS),
                                check_sg_cooldown=not use_ps_hint,
                                is_disconnected=is_disconnected,
                            ) as slot_id:
                                if slot_acquired_at is None:
                                    slot_acquired_at = time.monotonic()
                                if not getattr(client, "_running", True):
                                    client = await limiter.acquire_slot_client(slot_id)
                                if completed_failure_error is not None and current_account_key() != cleanup_lease.owner:
                                    raise ProcessSessionAttachmentScopeChanged("Chat account changed before retrying a completed failure.")
                                # Another request can exhaust its retries while we sleep or queue.
                                # Never block a caller's first attempt, even during recovery.
                                if completed_failure_error is not None and limiter.is_process_session_cooling_down(model):
                                    raise _ChatRetriesPaused(completed_failure_error, model, completed_failure_retries)
                                use_ps = _can_use_process_session(
                                    client,
                                    model,
                                    thinking_level,
                                    file_paths,
                                    existing_meta,
                                    prompt_bytes=attempt_prompt_bytes,
                                )
                                if use_ps_hint and not use_ps:
                                    raise _ChatUpstreamError("Native Chat became unavailable before dispatch.")
                                temporary_turn = bool(
                                    temporary_chat if temporary_chat is not None else (one_shot or _temporary_chat_enabled())
                                )
                                used_process_session = use_ps
                                used_temporary = temporary_turn
                                chat = None
                                if not use_ps:
                                    chat = (
                                        client.start_chat(metadata=list(existing_meta), model=model)
                                        if existing_meta is not None
                                        else client.start_chat(model=model)
                                    )
                                    active_chat = chat
                                try:
                                    stream_ctx = (
                                        nullcontext()
                                        if use_ps
                                        else (client.no_hang_scope(enabled=False) if hasattr(client, "no_hang_scope") else nullcontext())
                                    )
                                    cleanup_ctx = observe_cleanup_frames(_on_observed_identity)
                                    with stream_ctx, cleanup_ctx:
                                        attempt_timeout = upstream_timeout
                                        if completed_failure_retries > 0 and slot_acquired_at is not None:
                                            retry_budget = _total_retry_budget_seconds(upstream_timeout)
                                            if retry_budget > 0:
                                                rem_budget = max(30.0, retry_budget - (time.monotonic() - slot_acquired_at))
                                                attempt_timeout = min(upstream_timeout, rem_budget) if upstream_timeout > 0 else rem_budget
                                        if use_ps:
                                            upstream_iter: AsyncIterator[Any] = _stream_process_session(
                                                client=client,
                                                prompt=attempt_prompt,
                                                files=file_paths or None,
                                                model=model,
                                                thinking_level=thinking_level,
                                                temporary=temporary_turn,
                                                continuation=extract_process_session_continuation(existing_meta),
                                                timeout=attempt_timeout,
                                                first_content_timeout=None,
                                            )
                                        else:
                                            upstream_iter = client.generate_content_stream(
                                                prompt=attempt_prompt,
                                                model=model,
                                                thinking_level=thinking_level,
                                                files=file_paths or None,
                                                chat=chat,
                                                temporary=temporary_turn,
                                                timeout=attempt_timeout,
                                            )
                                        ps_last_text = ""
                                        ps_suppress_failures = False
                                        post_emission_failure_reason: str | None = None
                                        async for chunk in upstream_iter:
                                            final_response = chunk
                                            thought_piece = thought_acc.consume(chunk)
                                            if thought_piece:
                                                if provisional_mode:
                                                    provisional_events.append(("thinking", thought_piece))
                                                else:
                                                    downstream_emitted = True
                                                    yield ("thinking", thought_piece)
                                            raw_ps_text = str(getattr(chunk, "text", "") or "") if use_ps else ""
                                            if use_ps and raw_ps_text:
                                                if downstream_emitted and _is_transient_generation_failure(raw_ps_text):
                                                    # Once downstream has already received valid output (e.g. an emitted
                                                    # tool_use), never overwrite ps_last_text with an error replacement
                                                    # or feed subsequent identical error frames into text_acc.
                                                    ps_suppress_failures = True
                                                    post_emission_failure_reason = " ".join(raw_ps_text.split()).strip()[:120]
                                                    continue
                                                if ps_suppress_failures:
                                                    continue
                                                if (
                                                    ps_last_text
                                                    and not raw_ps_text.startswith(ps_last_text)
                                                    and not ps_last_text.startswith(raw_ps_text)
                                                ):
                                                    lcp = StreamTextAccumulator._common_prefix_len(ps_last_text, raw_ps_text)
                                                    if lcp < StreamTextAccumulator._CUMULATIVE_REVISION_MIN_PREFIX:
                                                        if not downstream_emitted:
                                                            text_acc = _FieldDeltaAccumulator("text_delta", "text")
                                                            tag_filter = _StreamTagFilter(allowed_tools)
                                                            visible_text_parts.clear()
                                                            tool_calls.clear()
                                                            emitted_blocks.clear()
                                                            provisional_events = [ev for ev in provisional_events if ev[0] == "thinking"]
                                                            ps_last_text = raw_ps_text
                                                        else:
                                                            ps_last_text = raw_ps_text
                                                    else:
                                                        ps_last_text = raw_ps_text
                                                elif len(raw_ps_text) >= len(ps_last_text):
                                                    ps_last_text = raw_ps_text
                                            text_piece = text_acc.consume(chunk)
                                            if text_piece:
                                                for ev_kind, ev_payload in tag_filter.feed(text_piece):
                                                    if ev_kind == "text":
                                                        piece_str = str(ev_payload)
                                                        if downstream_emitted:
                                                            cleaned_piece, stripped_err = _strip_transient_generation_failure_suffix(piece_str)
                                                            if stripped_err is not None:
                                                                post_emission_failure_reason = stripped_err[:120]
                                                                piece_str = cleaned_piece
                                                                if not piece_str:
                                                                    continue
                                                        visible_text_parts.append(piece_str)
                                                        _record_emitted_text(piece_str)
                                                        if provisional_mode:
                                                            provisional_events.append((ev_kind, piece_str))
                                                            if not _should_hold_provisional_buffer(
                                                                "".join(visible_text_parts),
                                                                has_tools=bool(allowed_tools),
                                                            ):
                                                                for ev in _flush_provisional():
                                                                    yield ev
                                                        else:
                                                            downstream_emitted = True
                                                            yield (ev_kind, piece_str)
                                                    elif ev_kind == "tool_use":
                                                        if provisional_mode:
                                                            for ev in _flush_provisional(drop_transient_error_text=True):
                                                                yield ev
                                                        tool_calls.append(ev_payload)
                                                        _record_emitted_tool(ev_payload)
                                                        downstream_emitted = True
                                                        yield (ev_kind, ev_payload)

                                    for ev_kind, ev_payload in tag_filter.finalize():
                                        if ev_kind == "text":
                                            piece_str = str(ev_payload)
                                            if downstream_emitted:
                                                cleaned_piece, stripped_err = _strip_transient_generation_failure_suffix(piece_str)
                                                if stripped_err is not None:
                                                    post_emission_failure_reason = stripped_err[:120]
                                                    piece_str = cleaned_piece
                                                    if not piece_str:
                                                        continue
                                            visible_text_parts.append(piece_str)
                                            _record_emitted_text(piece_str)
                                            if provisional_mode:
                                                provisional_events.append((ev_kind, piece_str))
                                            else:
                                                downstream_emitted = True
                                                yield (ev_kind, piece_str)
                                        elif ev_kind == "tool_use":
                                            if provisional_mode:
                                                for ev in _flush_provisional(drop_transient_error_text=True):
                                                    yield ev
                                            tool_calls.append(ev_payload)
                                            _record_emitted_tool(ev_payload)
                                            downstream_emitted = True
                                            yield (ev_kind, ev_payload)

                                    saved_images = await _save_generated_images(final_response, client, media_dir, base_url)
                                    img_md = _format_images_markdown(saved_images)
                                    if img_md:
                                        if provisional_mode:
                                            for ev in _flush_provisional():
                                                yield ev
                                        visible_text_parts.append(img_md)
                                        _record_emitted_text(img_md)
                                        downstream_emitted = True
                                        yield ("text", img_md)

                                    candidate_visible = "".join(visible_text_parts).strip()
                                    truncated_tool_failure = (
                                        bool(allowed_tools)
                                        and not tool_calls
                                        and not saved_images
                                        and not downstream_emitted
                                        and _is_truncated_unclosed_tool_call(candidate_visible)
                                    )
                                    is_tool_amnesia = (
                                        bool(allowed_tools)
                                        and not tool_calls
                                        and not saved_images
                                        and not downstream_emitted
                                        and _is_tool_amnesia_refusal(candidate_visible)
                                    )
                                    is_canned_refusal = _is_retryable_canned_refusal(candidate_visible) or is_tool_amnesia
                                    if (
                                        not tool_calls
                                        and not saved_images
                                        and (is_canned_refusal or truncated_tool_failure)
                                    ):
                                        is_transient_or_truncated = (
                                            _is_transient_generation_failure(candidate_visible) or truncated_tool_failure
                                        )
                                        if (use_ps
                                                and getattr(final_response, "is_final", False) is True
                                                and not downstream_emitted
                                                and not getattr(final_response, "images", None)
                                                and is_transient_or_truncated):
                                            attempts = completed_failure_retries + 1
                                            if limiter.is_process_session_cooling_down(model):
                                                raise _ChatRetriesPaused(candidate_visible, model, attempts)
                                            retry_budget = _total_retry_budget_seconds(upstream_timeout)
                                            exec_elapsed = time.monotonic() - (slot_acquired_at or started)
                                            budget_exhausted = (
                                                retry_budget > 0
                                                and (retry_budget - exec_elapsed) < 30.0
                                            )
                                            if completed_failure_retries >= len(_COMPLETED_FAILURE_BACKOFF_SECONDS) or budget_exhausted:
                                                # Exhausted retry count or total retry execution budget; engage cooldown
                                                # instead of hogging the serialized heavy-model lane for 10+ minutes.
                                                cooldown = limiter.note_process_session_failure(model, threshold=1)
                                                fail_reason = (
                                                    "truncated_tool_call"
                                                    if truncated_tool_failure
                                                    else candidate_visible[:80].replace("\n", " ")
                                                )
                                                logger.warning(
                                                    "Chat retries exhausted endpoint=%s model=%s attempts=%d exec_elapsed_s=%.1f budget_exhausted=%s retry_cooldown_s=%.0f reason=%r",
                                                    endpoint, model, attempts, exec_elapsed, budget_exhausted, cooldown, fail_reason,
                                                )
                                                raise _ChatRetriesPaused(candidate_visible, model, attempts)
                                            completed_failure_error = candidate_visible
                                            await _discard_attempt_chat(active_chat, final_response)
                                            retry_requested = retry_fresh = True
                                            retry_delay = _COMPLETED_FAILURE_BACKOFF_SECONDS[completed_failure_retries]
                                            completed_failure_retries += 1
                                            last_retry_reason = (
                                                "truncated_tool_call"
                                                if truncated_tool_failure
                                                else "transient_failure"
                                            )
                                            fail_reason = (
                                                "truncated_tool_call"
                                                if truncated_tool_failure
                                                else candidate_visible[:80].replace("\n", " ")
                                            )
                                            logger.warning(
                                                "Retrying confirmed Chat generation failure attempt=%d backoff=%.0fs endpoint=%s model=%s reason=%r",
                                                completed_failure_retries, retry_delay, endpoint, model, fail_reason,
                                            )
                                        elif (
                                            use_ps
                                            and getattr(final_response, "is_final", False) is True
                                            and not downstream_emitted
                                            and not getattr(final_response, "images", None)
                                            and is_canned_refusal
                                            and canned_refusal_retries < 2
                                        ):
                                            canned_refusal_retries += 1
                                            refusal_kind = "tool_amnesia" if is_tool_amnesia else "canned_refusal"
                                            if is_tool_amnesia:
                                                tool_amnesia_retry_count += 1
                                            else:
                                                canned_refusal_retry_count += 1
                                            last_retry_reason = refusal_kind
                                            retry_delay = (
                                                0.0
                                                if os.environ.get("PYTEST_CURRENT_TEST")
                                                else (1.5 if canned_refusal_retries == 1 else 2.5)
                                            )
                                            await _discard_attempt_chat(active_chat, final_response)
                                            retry_requested = retry_fresh = True
                                            reason = candidate_visible[:80].replace("\n", " ")
                                            logger.warning(
                                                "Retrying %s fresh attempt=%d/2 backoff=%.1fs endpoint=%s model=%s reason=%r",
                                                refusal_kind, canned_refusal_retries, retry_delay, endpoint, model, reason,
                                            )
                                        else:
                                            raise _ChatUpstreamError(candidate_visible, completed_failure=True)
                                    if not retry_requested:
                                        if post_emission_failure_reason is not None:
                                            logger.warning(
                                                "Suppressed post-emission upstream generation failure; evicting sticky chat endpoint=%s model=%s tool_calls=%d reason=%r",
                                                endpoint,
                                                model,
                                                len(tool_calls),
                                                post_emission_failure_reason,
                                            )
                                            await _discard_attempt_chat(active_chat, final_response)
                                            observed_meta = []
                                        else:
                                            if use_ps:
                                                limiter.note_process_session_success(model)
                                                if model in _SERIALIZED_PROCESS_SESSION_MODELS and not os.environ.get("PYTEST_CURRENT_TEST"):
                                                    limiter.note_process_session_heavy_pace()
                                            for ev in _flush_provisional():
                                                yield ev
                                            chat_meta = (
                                                getattr(final_response, "metadata", None)
                                                if use_ps
                                                else (getattr(chat, "metadata", None) or getattr(final_response, "metadata", None))
                                            )
                                            observed_meta = _normalize_chat_metadata(chat_meta)
                                except asyncio.CancelledError as error:
                                    if getattr(error, "process_session_uncertain", False):
                                        await _retain_uncertain(error)
                                    raise
                                except Exception as error:
                                    if isinstance(error, ProcessSessionUncertainError):
                                        await _retain_uncertain(error)
                                        raise
                                    if isinstance(error, ProcessSessionContinuationRejectedError):
                                        if not downstream_emitted and not continuation_retried:
                                            continuation_retried = True
                                            last_retry_reason = "continuation_rejected"
                                            logger.warning(
                                                "processSession continuation rejected; evicting sticky chat and retrying fresh endpoint=%s model=%s expected_cid=%s actual_cid=%s",
                                                endpoint, model, error.expected_cid, error.actual_cid,
                                            )
                                            if error.actual_cid and error.actual_cid not in observed_cids:
                                                observed_cids.append(error.actual_cid)
                                            await _discard_attempt_chat(active_chat, final_response)
                                            active_chat = None
                                            final_response = None
                                            retry_requested = True
                                            retry_fresh = True
                                        else:
                                            raise _ChatUpstreamError(str(error), original_error=error) from error
                                    elif isinstance(error, ProcessSessionAttachmentScopeChanged):
                                        attachment_scope_changed = True
                                        raise
                                    elif isinstance(error, ProcessSessionAttachmentError):
                                        raise
                                    elif isinstance(error, _ChatUpstreamError):
                                        raise
                                    elif isinstance(error, ProcessSessionAuthError):
                                        pass
                                    elif use_ps:
                                        raise _ChatUpstreamError(str(error), original_error=error) from error
                                    if retry_requested:
                                        pass
                                    elif (
                                        not auth_refreshed
                                        and not downstream_emitted
                                        and final_response is None
                                        and (classified := classify_exception(error)).error is not None
                                        and classified.error.code in {DomainErrorCode.AUTH_EXPIRED, DomainErrorCode.AUTH_REQUIRED}
                                        and await try_auto_refresh_auth(error)
                                    ):
                                        client = await initialize_client()
                                        auth_refreshed = True
                                        last_retry_reason = "auth_refresh"
                                        retry_requested = True
                                    elif (
                                        not downstream_emitted
                                        and (
                                            ("code: 1095" in str(error) and code_1095_retries < len(_CODE_1095_BACKOFF_SECONDS))
                                            or (
                                                "code: 1095" not in str(error)
                                                and not stability_retried
                                                and _is_retryable_upstream_error(
                                                    error,
                                                    has_sticky_meta=existing_meta is not None,
                                                    client_closed=not getattr(client, "_running", True),
                                                )
                                            )
                                        )
                                    ):
                                        err_text = str(error)
                                        is_code_1095 = "code: 1095" in err_text
                                        preserve_sticky = False
                                        if is_code_1095:
                                            retry_delay = (
                                                0.0
                                                if os.environ.get("PYTEST_CURRENT_TEST")
                                                else _CODE_1095_BACKOFF_SECONDS[code_1095_retries]
                                            )
                                            code_1095_retries += 1
                                            last_retry_reason = "code_1095"
                                            preserve_sticky = existing_meta is not None and code_1095_retries == 1
                                            if not os.environ.get("PYTEST_CURRENT_TEST"):
                                                limiter.note_stream_generate_pace()
                                        else:
                                            stability_retried = True
                                            last_retry_reason = "upstream_stability"
                                        logger.warning(
                                            "Retrying Gemini Web request before emission reason=%s slot=%d attempt_1095=%d backoff=%.1fs endpoint=%s model=%s detail=%s",
                                            type(error).__name__,
                                            slot_id,
                                            code_1095_retries,
                                            retry_delay,
                                            endpoint,
                                            model,
                                            err_text[:160],
                                        )
                                        if not is_code_1095:
                                            if not getattr(client, "_running", True):
                                                client = await limiter.acquire_slot_client(slot_id, reset=False)
                                            elif any(
                                                t in err_text for t in ("curl: (", "SSL_connect", "Connection closed", "Status: 0")
                                            ):
                                                client = await limiter.acquire_slot_client(slot_id, reset=True)
                                        if not preserve_sticky:
                                            await _discard_attempt_chat(active_chat, final_response)
                                        active_chat = None
                                        final_response = None
                                        retry_requested = True
                                        retry_fresh = not preserve_sticky
                                    else:
                                        err_text = str(error)
                                        if "code: 1095" not in err_text and not getattr(client, "_running", True):
                                            with suppress(Exception):
                                                client = await limiter.acquire_slot_client(slot_id, reset=False)
                                        if prev_cid:
                                            evict_target = prev_cid
                                            prev_cid = None
                                            existing_meta = None
                                            await store.evict_chat(evict_target)
                                        if "code: 1095" in err_text:
                                            if not os.environ.get("PYTEST_CURRENT_TEST"):
                                                limiter.note_stream_generate_1095()
                                            raise _StreamGenerateRateLimitedError(err_text) from error
                                        raise
                    finally:
                        if ctx_temp_dir is not None:
                            shutil.rmtree(ctx_temp_dir, ignore_errors=True)

                if not retry_requested:
                    break
                if is_disconnected is not None and await is_disconnected():
                    raise asyncio.CancelledError("Client disconnected before gateway retry")
                if retry_delay > 0:
                    await _sleep_or_disconnect(retry_delay, is_disconnected=is_disconnected)
                if retry_fresh:
                    prompt_text = fresh_prompt
                    attach_msgs = messages
                    existing_meta = None
                    prev_cid = None

            full_visible = "".join(visible_text_parts).strip()
            if not tool_calls and (
                is_generation_failure_reply(full_visible) or _is_transient_generation_failure(full_visible)
            ):
                if prev_cid:
                    await store.evict_chat(prev_cid)
                raise RuntimeError(full_visible)
            cid = (
                observed_meta[0]
                if observed_meta and observed_meta[0].startswith("c_")
                else (extract_remote_chat_id(final_response) or (observed_cids[-1] if observed_cids else None))
            )
            if one_shot:
                cleanup_targets = list(observed_cids)
                if cid and cid not in cleanup_targets:
                    cleanup_targets.append(cid)
                await cleanup_lease.release(cleanup=cleanup_targets)
                recorded = True
            elif observed_meta and (full_visible or tool_calls):
                if endpoint == "/v1/messages":
                    assistant_blocks: list[dict[str, Any]] = []
                    for blk in emitted_blocks:
                        if blk.get("type") == "text":
                            txt = str(blk.get("text") or "").strip()
                            if txt:
                                assistant_blocks.append({"type": "text", "text": txt})
                        else:
                            assistant_blocks.append(blk)
                else:
                    assistant_blocks = []
                    if full_visible:
                        assistant_blocks.append({"type": "text", "text": full_visible})
                    for call in tool_calls:
                        assistant_blocks.append({
                            "type": "tool_use",
                            "id": call["id"],
                            "name": call["name"],
                            "input": call["input"],
                        })
                assistant_fp = _parse_message({"role": "assistant", "content": assistant_blocks}).fingerprint
                await store.record(
                    model=model,
                    thinking_level=thinking_level,
                    system_hash=system_hash,
                    fingerprints=[*fingerprints, assistant_fp],
                    metadata=observed_meta,
                )
                if used_spilled_file or (prev_cid and store.was_spilled(prev_cid)):
                    store.mark_spilled(cid)
                recorded = True

            elapsed_ms = int((time.monotonic() - started) * 1000)
            wait_ms = int((slot_acquired_at - started) * 1000) if slot_acquired_at is not None else 0
            transport_label = "process_session" if used_process_session else "stream_generate"
            if telemetry is not None and not telemetry_state["recorded"]:
                telemetry_state["recorded"] = True
                out_tokens_est = _estimate_tokens(full_visible) + sum(
                    _estimate_tokens(json.dumps(call.get("input", {}), ensure_ascii=False))
                    for call in tool_calls
                )
                telemetry.record(
                    RequestRecord(
                        id=ticket_id,
                        timestamp=time.time(),
                        endpoint=endpoint,
                        model=model,
                        thinking_level=thinking_level,
                        transport=transport_label,
                        temporary=used_temporary,
                        sticky_hit=sticky_hit,
                        tools_count=len(allowed_tools),
                        tool_calls_count=len(tool_calls),
                        input_tokens_est=total_input_tokens_est,
                        output_tokens_est=out_tokens_est,
                        cached_tokens_est=min(cached_tokens, total_input_tokens_est) if sticky_hit else 0,
                        wait_ms=max(0, wait_ms),
                        elapsed_ms=max(0, elapsed_ms),
                        status="ok",
                        retry_count=_total_retry_count(),
                        retry_reason=last_retry_reason,
                    ),
                    tool_amnesia_retries=tool_amnesia_retry_count,
                    canned_refusal_retries=canned_refusal_retry_count,
                )
            logger.info(
                "gateway_request endpoint=%s model=%s thinking=%s transport=%s temporary=%d sticky=%s tools=%d tool_calls=%d wait_ms=%d elapsed_ms=%d",
                endpoint,
                model,
                thinking_level,
                transport_label,
                1 if used_temporary else 0,
                "hit" if sticky_hit else "miss",
                len(allowed_tools),
                len(tool_calls),
                wait_ms,
                elapsed_ms,
            )
            if wait_ms >= _SLOW_WAIT_WARNING_MS or elapsed_ms >= _SLOW_ELAPSED_WARNING_MS:
                logger.warning(
                    "gateway_slow_request status=ok endpoint=%s model=%s wait_ms=%d elapsed_ms=%d",
                    endpoint,
                    model,
                    wait_ms,
                    elapsed_ms,
                )
            yield (
                "done",
                {
                    "chat_id": cid,
                    "images": saved_images,
                    "text": full_visible,
                    "thinking": thought_acc.text,
                    "tool_calls": tool_calls,
                    "blocks": [
                        ({"type": "text", "text": str(blk.get("text") or "").strip()} if blk.get("type") == "text" else blk)
                        for blk in emitted_blocks
                        if blk.get("type") != "text" or str(blk.get("text") or "").strip()
                    ],
                },
            )
        except asyncio.CancelledError:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            wait_ms = int((slot_acquired_at - started) * 1000) if slot_acquired_at is not None else elapsed_ms
            if telemetry is not None and not telemetry_state["recorded"]:
                telemetry_state["recorded"] = True
                telemetry.record(
                    RequestRecord(
                        id=ticket_id,
                        timestamp=time.time(),
                        endpoint=endpoint,
                        model=model,
                        thinking_level=thinking_level,
                        transport="process_session" if used_process_session else "stream_generate",
                        temporary=used_temporary,
                        sticky_hit=sticky_hit,
                        tools_count=len(allowed_tools),
                        tool_calls_count=len(tool_calls),
                        input_tokens_est=total_input_tokens_est,
                        output_tokens_est=0,
                        cached_tokens_est=min(cached_tokens, total_input_tokens_est) if sticky_hit else 0,
                        wait_ms=max(0, wait_ms),
                        elapsed_ms=max(0, elapsed_ms),
                        status="error",
                        error_type="client_cancelled",
                        error_code="499",
                        retry_count=_total_retry_count(),
                        retry_reason=last_retry_reason,
                    ),
                    tool_amnesia_retries=tool_amnesia_retry_count,
                    canned_refusal_retries=canned_refusal_retry_count,
                )
            logger.warning(
                "gateway_request_cancelled endpoint=%s model=%s stage=%s wait_ms=%d elapsed_ms=%d",
                endpoint,
                model,
                "queued" if slot_acquired_at is None else "running",
                max(0, wait_ms),
                max(0, elapsed_ms),
            )
            raise
        except Exception as err:
            if telemetry is not None and not telemetry_state["recorded"]:
                telemetry_state["recorded"] = True
                elapsed_ms = int((time.monotonic() - started) * 1000)
                wait_ms = int((slot_acquired_at - started) * 1000) if slot_acquired_at is not None else elapsed_ms
                status_code, err_type, _msg, _hdrs = _api_error_response_parts(
                    err, anthropic=(endpoint == "/v1/messages")
                )
                telemetry.record(
                    RequestRecord(
                        id=ticket_id,
                        timestamp=time.time(),
                        endpoint=endpoint,
                        model=model,
                        thinking_level=thinking_level,
                        transport="process_session" if used_process_session else "stream_generate",
                        temporary=used_temporary,
                        sticky_hit=sticky_hit,
                        tools_count=len(allowed_tools),
                        tool_calls_count=len(tool_calls),
                        input_tokens_est=total_input_tokens_est,
                        output_tokens_est=0,
                        cached_tokens_est=min(cached_tokens, total_input_tokens_est) if sticky_hit else 0,
                        wait_ms=max(0, wait_ms),
                        elapsed_ms=max(0, elapsed_ms),
                        status="error",
                        error_type=err_type or type(err).__name__,
                        error_code=str(status_code),
                        retry_count=_total_retry_count(),
                        retry_reason=last_retry_reason,
                    ),
                    tool_amnesia_retries=tool_amnesia_retry_count,
                    canned_refusal_retries=canned_refusal_retry_count,
                )
                logger.warning(
                    "gateway_request_error status=%s err=%s endpoint=%s model=%s wait_ms=%d elapsed_ms=%d detail=%s",
                    status_code,
                    err_type or type(err).__name__,
                    endpoint,
                    model,
                    max(0, wait_ms),
                    max(0, elapsed_ms),
                    str(err)[:240],
                )
                if wait_ms >= _SLOW_WAIT_WARNING_MS or elapsed_ms >= _SLOW_ELAPSED_WARNING_MS:
                    logger.warning(
                        "gateway_slow_request status=error code=%s err=%s endpoint=%s model=%s wait_ms=%d elapsed_ms=%d",
                        status_code,
                        err_type or type(err).__name__,
                        endpoint,
                        model,
                        max(0, wait_ms),
                        max(0, elapsed_ms),
                    )
            raise
        finally:
            if not reservation_consumed:
                limiter.cancel_reservation(ticket_id)
            cleanup_targets = []
            if not recorded and not attachment_scope_changed and not generation_uncertain:
                protected_cid = prev_cid if existing_meta is not None else None
                cleanup_targets = [c for c in observed_cids if c != protected_cid]
                orphan_cid = _extract_chat_cid(active_chat, final_response)
                if orphan_cid and orphan_cid != protected_cid and orphan_cid not in cleanup_targets:
                    cleanup_targets.append(orphan_cid)
                for target in cleanup_targets:
                    cleanup_lease.pin(target)
            if attachment_scope_changed:
                for target in cleanup_lease.cids:
                    cleanup_lease.retain(target)
            await cleanup_lease.release(cleanup=cleanup_targets)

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
                await cleanup_due_remote_chats()
            logger.info("Gemini Web client warmup complete.")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gemini Web client warmup failed: %s", exc)

    async def _cleanup_if_due() -> None:
        pending = list_pending_remote_chat_cleanup()
        if any(item["delete_at"] <= time.time() for item in pending.values()):
            await asyncio.wait_for(cleanup_due_remote_chats(), timeout=30.0)

    async def _sweep_loop(interval: float) -> None:
        await asyncio.sleep(min(5.0, interval))
        with suppress(Exception):
            await _cleanup_if_due()
        while True:
            await asyncio.sleep(interval)
            with suppress(Exception):
                await store.prune_expired()
            with suppress(Exception):
                await _cleanup_if_due()
            if not os.environ.get("PYTEST_CURRENT_TEST"):
                with suppress(Exception):
                    from .cli import rotate_gateway_log_if_needed

                    rotate_gateway_log_if_needed()

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        warmup_task: asyncio.Task[None] | None = None
        sweep_task: asyncio.Task[None] | None = None
        approval_task: asyncio.Task[None] | None = None
        register_active_request_probe(lambda: (snap := limiter.snapshot())["active"] > 0 or snap["queued"] > 0)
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
                    with suppress(asyncio.CancelledError, Exception):
                        await bg_task
            await limiter.close()
            await store.close()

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
