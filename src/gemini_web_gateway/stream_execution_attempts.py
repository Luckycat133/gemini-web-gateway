"""Attempt-level discard, provisional-buffer, and retry/error helpers for stream execution."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
import asyncio
import logging
import os
from typing import Any

from gemini_web_core.domain.results import DomainErrorCode, classify_exception
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentError,
    ProcessSessionAttachmentScopeChanged,
    ProcessSessionAuthError,
    ProcessSessionContinuationRejectedError,
    ProcessSessionUncertainError,
)

from .bard_errors import classify_gateway_bard_error
from .concurrency import (
    _AccountAbusePausedError,
    _ChatUpstreamError,
    _StreamGenerateRateLimitedError,
    _is_retryable_upstream_error,
)
from .protocol import _extract_chat_cid
from .redaction import redact_gateway_text
from .sticky_store import StickyChatStore

from .stream_execution_helpers import (
    AttemptStreamState,
    StreamExecutionState,
    flush_provisional_buffer,
)
from .stream_filter import _strip_transient_generation_failure_suffix
from .stream_helpers import record_emitted_text, record_emitted_tool
from .stream_retry import classify_stream_error

logger = logging.getLogger(__name__)


@dataclass
class RetryDirective:
    """Outcome of handling a completed-attempt failure or stream exception."""

    retry_requested: bool = False
    retry_fresh: bool = False
    retry_delay: float = 0.0
    prev_cid: str | None = None
    existing_meta: tuple[str, ...] | None = None
    active_chat: Any = None
    final_response: Any = None
    client: Any = None
    observed_meta: list[str] | None = None
    attachment_scope_changed: bool = False
    break_loop: bool = False
    suppress_error: bool = False


async def discard_attempt_chat(
    *,
    chat_obj: Any,
    resp_obj: Any,
    observed_cids: list[str],
    prev_cid: str | None,
    existing_meta: tuple[str, ...] | None,
    store: StickyChatStore,
    cleanup_lease: Any,
) -> tuple[str | None, tuple[str, ...] | None]:
    """Evict attempt/previous sticky chats and release their cleanup targets."""
    targets: list[str] = list(observed_cids)
    observed_cids.clear()
    fallback_cid = _extract_chat_cid(chat_obj, resp_obj)
    if fallback_cid and fallback_cid not in targets:
        targets.append(fallback_cid)
    next_prev_cid = prev_cid
    next_existing_meta = existing_meta
    if next_prev_cid:
        evict_target = next_prev_cid
        next_prev_cid = None
        next_existing_meta = None
        await store.evict_chat(evict_target)
        if evict_target not in targets:
            targets.append(evict_target)
    if targets:
        for target in targets:
            cleanup_lease.pin(target)
        await cleanup_lease.release_cids(targets, cleanup=True)
    return next_prev_cid, next_existing_meta


def append_formatted_images_to_attempt(
    attempt: AttemptStreamState,
    img_md: str,
) -> list[tuple[str, Any]]:
    """Flush provisional state if needed and append generated-image markdown."""
    emitted: list[tuple[str, Any]] = []
    if attempt.provisional_mode:
        emitted.extend(flush_provisional_buffer(attempt))
    attempt.visible_text_parts.append(img_md)
    record_emitted_text(attempt.emitted_blocks, img_md)
    attempt.downstream_emitted = True
    emitted.append(("text", img_md))
    return emitted


def strip_post_emission_text_suffix(
    attempt: AttemptStreamState,
    piece_str: str,
) -> str | None:
    """Strip transient generation-failure suffixes after downstream emission."""
    if not attempt.downstream_emitted:
        return piece_str
    cleaned_piece, stripped_err = _strip_transient_generation_failure_suffix(piece_str)
    if stripped_err is not None:
        attempt.post_emission_failure_reason = stripped_err[:120]
        return cleaned_piece or None
    return piece_str


def record_attempt_tool_call(
    attempt: AttemptStreamState,
    tool_payload: dict[str, Any],
) -> None:
    """Record a tool_use payload on the active attempt."""
    attempt.tool_calls.append(tool_payload)
    record_emitted_tool(attempt.emitted_blocks, tool_payload)
    attempt.downstream_emitted = True


async def handle_attempt_exception(
    *,
    error: Exception,
    state: StreamExecutionState,
    attempt: AttemptStreamState,
    endpoint: str,
    model: str,
    slot_id: int,
    client: Any,
    limiter: Any,
    store: StickyChatStore,
    cleanup_lease: Any,
    prev_cid: str | None,
    existing_meta: tuple[str, ...] | None,
    active_chat: Any,
    final_response: Any,
    use_ps: bool,
    code_1095_schedule: tuple[float, ...],
    retain_uncertain_fn: Any,
    try_auto_refresh_auth_fn: Any,
    initialize_client_fn: Any,
) -> RetryDirective:
    """Classify and apply retry/eviction policy for an exception during an attempt."""
    if attempt.tool_calls:
        logger.warning(
            "Suppressing post-tool_use upstream error; evicting sticky chat endpoint=%s model=%s tool_calls=%d err=%s detail=%s",
            endpoint,
            model,
            len(attempt.tool_calls),
            type(error).__name__,
            str(error)[:160],
        )
        attachment_scope_changed = False
        if isinstance(error, ProcessSessionUncertainError):
            await retain_uncertain_fn(error)
            return RetryDirective(
                retry_requested=False,
                retry_fresh=False,
                prev_cid=prev_cid,
                existing_meta=existing_meta,
                active_chat=active_chat,
                final_response=final_response,
                client=client,
                observed_meta=None,
                attachment_scope_changed=False,
                break_loop=True,
                suppress_error=True,
            )
        elif isinstance(error, ProcessSessionAttachmentScopeChanged):
            attachment_scope_changed = True
            state.attachment_scope_changed = True
        else:
            if not getattr(client, "_running", True):
                with suppress(Exception):
                    client = await limiter.acquire_slot_client(slot_id, reset=False)
            prev_cid, existing_meta = await discard_attempt_chat(
                chat_obj=active_chat,
                resp_obj=final_response,
                observed_cids=state.observed_cids,
                prev_cid=prev_cid,
                existing_meta=existing_meta,
                store=store,
                cleanup_lease=cleanup_lease,
            )
        if prev_cid:
            evict_target = prev_cid
            prev_cid = None
            existing_meta = None
            await store.evict_chat(evict_target)
        return RetryDirective(
            retry_requested=False,
            retry_fresh=False,
            prev_cid=prev_cid,
            existing_meta=existing_meta,
            active_chat=active_chat,
            final_response=final_response,
            client=client,
            observed_meta=[],
            attachment_scope_changed=attachment_scope_changed,
            break_loop=True,
            suppress_error=True,
        )

    if isinstance(error, ProcessSessionUncertainError):
        await retain_uncertain_fn(error)
        raise error

    if isinstance(error, ProcessSessionContinuationRejectedError):
        if not attempt.downstream_emitted and not state.continuation_retried:
            state.continuation_retried = True
            state.last_retry_reason = "continuation_rejected"
            logger.warning(
                "processSession continuation rejected; evicting sticky chat and retrying fresh endpoint=%s model=%s expected_cid=%s actual_cid=%s",
                endpoint,
                model,
                error.expected_cid,
                error.actual_cid,
            )
            if error.actual_cid and error.actual_cid not in state.observed_cids:
                state.observed_cids.append(error.actual_cid)
            prev_cid, existing_meta = await discard_attempt_chat(
                chat_obj=active_chat,
                resp_obj=final_response,
                observed_cids=state.observed_cids,
                prev_cid=prev_cid,
                existing_meta=existing_meta,
                store=store,
                cleanup_lease=cleanup_lease,
            )
            return RetryDirective(
                retry_requested=True,
                retry_fresh=True,
                retry_delay=0.0,
                prev_cid=prev_cid,
                existing_meta=existing_meta,
                active_chat=None,
                final_response=None,
                client=client,
            )
        raise _ChatUpstreamError(str(error), original_error=error) from error

    if isinstance(error, ProcessSessionAttachmentScopeChanged):
        state.attachment_scope_changed = True
        raise error
    if isinstance(error, (ProcessSessionAttachmentError, _ChatUpstreamError, _AccountAbusePausedError)):
        raise error
    bard_info = classify_gateway_bard_error(error)
    is_recoverable_bard = bard_info is not None and bard_info.bucket in {
        "throttle_overload",
        "transient_service",
        "session_evict",
        "auth_expired",
    }
    if isinstance(error, ProcessSessionAuthError):
        if getattr(error, "status_code", None) == 403 and hasattr(limiter, "note_upstream_block"):
            limiter.note_upstream_block(status_code=403, reason=str(error))
    elif type(error).__name__ == "TemporarilyBlockedError" or "Status: 429" in str(error):
        if hasattr(limiter, "note_upstream_block"):
            limiter.note_upstream_block(status_code=429, reason=str(error))
        raise _ChatUpstreamError(str(error), original_error=error) from error
    elif use_ps and not is_recoverable_bard:
        is_empty_output = (
            type(error).__name__ == "ProcessSessionEmptyOutputError" or "completed without output" in str(error).lower()
        )
        is_noop_stall = (
            isinstance(error, (asyncio.TimeoutError, TimeoutError))
            and "stalled with noop keepalives" in str(error).lower()
        )
        if (
            (is_empty_output or is_noop_stall)
            and not attempt.downstream_emitted
            and not attempt.tool_calls
            and state.completed_failure_retries < 1
        ):
            state.completed_failure_retries += 1
            retry_reason = "noop_stall" if is_noop_stall else "empty_output"
            state.last_retry_reason = retry_reason
            retry_delay = 0.0 if os.environ.get("PYTEST_CURRENT_TEST") else 1.5
            logger.warning(
                "processSession %s; evicting sticky chat and retrying once fresh endpoint=%s model=%s",
                "stalled with noop keepalives" if is_noop_stall else "completed without output",
                endpoint,
                model,
            )
            prev_cid, existing_meta = await discard_attempt_chat(
                chat_obj=active_chat,
                resp_obj=final_response,
                observed_cids=state.observed_cids,
                prev_cid=prev_cid,
                existing_meta=existing_meta,
                store=store,
                cleanup_lease=cleanup_lease,
            )
            return RetryDirective(
                retry_requested=True,
                retry_fresh=True,
                retry_delay=retry_delay,
                prev_cid=prev_cid,
                existing_meta=existing_meta,
                active_chat=None,
                final_response=None,
                client=client,
            )
        raise _ChatUpstreamError(str(error), original_error=error) from error

    classified = classify_exception(error)
    is_auth_err = (bard_info is not None and bard_info.bucket == "auth_expired") or (
        classified.error is not None
        and classified.error.code in {DomainErrorCode.AUTH_EXPIRED, DomainErrorCode.AUTH_REQUIRED}
    )
    if (
        not state.auth_refreshed
        and not attempt.downstream_emitted
        and final_response is None
        and is_auth_err
        and await try_auto_refresh_auth_fn(error)
    ):
        client = await initialize_client_fn()
        state.auth_refreshed = True
        state.last_retry_reason = "auth_refresh"
        return RetryDirective(
            retry_requested=True,
            retry_fresh=False,
            retry_delay=0.0,
            prev_cid=prev_cid,
            existing_meta=existing_meta,
            active_chat=active_chat,
            final_response=final_response,
            client=client,
        )

    decision = classify_stream_error(
        error,
        downstream_emitted=attempt.downstream_emitted,
        existing_meta=existing_meta,
        prev_cid=prev_cid,
        client_running=bool(getattr(client, "_running", True)),
        code_1095_retries=state.code_1095_retries,
        code_1095_schedule=code_1095_schedule,
        stability_retried=state.stability_retried,
        is_retryable_upstream_error_fn=_is_retryable_upstream_error,
    )
    err_text = redact_gateway_text(str(error))
    if decision.retry_requested:
        if decision.increment_code_1095:
            state.code_1095_retries += 1
            if decision.mark_sg_pace:
                limiter.note_stream_generate_pace()
        if decision.set_stability_retried:
            state.stability_retried = True
        state.last_retry_reason = decision.retry_reason
        logger.warning(
            "Retrying Gemini Web request before emission reason=%s slot=%d attempt_1095=%d backoff=%.1fs endpoint=%s model=%s detail=%s",
            type(error).__name__,
            slot_id,
            state.code_1095_retries,
            decision.retry_delay,
            endpoint,
            model,
            err_text[:160],
        )
        if decision.client_reset_mode == "reset_false":
            client = await limiter.acquire_slot_client(slot_id, reset=False)
        elif decision.client_reset_mode == "reset_true":
            client = await limiter.acquire_slot_client(slot_id, reset=True)
        if not decision.preserve_sticky:
            prev_cid, existing_meta = await discard_attempt_chat(
                chat_obj=active_chat,
                resp_obj=final_response,
                observed_cids=state.observed_cids,
                prev_cid=prev_cid,
                existing_meta=existing_meta,
                store=store,
                cleanup_lease=cleanup_lease,
            )
        return RetryDirective(
            retry_requested=True,
            retry_fresh=decision.retry_fresh,
            retry_delay=decision.retry_delay,
            prev_cid=prev_cid,
            existing_meta=existing_meta,
            active_chat=None,
            final_response=None,
            client=client,
        )

    if decision.client_reset_mode == "reset_false":
        with suppress(Exception):
            client = await limiter.acquire_slot_client(slot_id, reset=False)
    if decision.should_evict_prev_cid and prev_cid:
        evict_target = prev_cid
        prev_cid = None
        existing_meta = None
        await store.evict_chat(evict_target)
    if decision.mark_sg_1095:
        limiter.note_stream_generate_1095()
    if decision.wrap_rate_limited:
        raise _StreamGenerateRateLimitedError(err_text) from error
    if use_ps:
        raise _ChatUpstreamError(str(error), original_error=error) from error
    raise error
