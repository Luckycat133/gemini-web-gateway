"""Top-level helper functions, hook shims, and attempt/stream helpers for stream_runner."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
from typing import Any

from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentError,
    ProcessSessionAttachmentScopeChanged,
    ProcessSessionAuthError,
    ProcessSessionContinuationRejectedError,
    ProcessSessionUncertainError,
    stream_process_session,
)
from gemini_web_core.services.web_context_transport import delete_task_metadata

from .bard_errors import classify_gateway_bard_error
from .concurrency_errors import _AccountAbusePausedError as _AccountAbusePausedErrorAlias
from .concurrency import (
    _SERIALIZED_PROCESS_SESSION_MODELS,
    _ChatRetriesPaused,
    _ChatUpstreamError,
    _StreamGenerateRateLimitedError,
    _is_retryable_upstream_error,
)
from .protocol import _PreparedMessage, _materialize_attachments
from .redaction import redact_gateway_text
from .stream_filter import (
    _FieldDeltaAccumulator,
)
from .stream_retry import classify_stream_error
from .stream_policy import (
    _CODE_1095_BACKOFF_SECONDS,
    _COMPLETED_FAILURE_BACKOFF_SECONDS,
    _LARGE_TOOL_RESULT_ANCHOR_BYTES,
    _SLOW_ELAPSED_WARNING_MS,
    _SLOW_WAIT_WARNING_MS,
    _can_use_process_session,
    _resolve_hook,
    _total_retry_budget_seconds,
    _upstream_timeout,
)

_stream_process_session = stream_process_session
_delete_task_metadata = delete_task_metadata
ProcessSessionAuthErrorAlias = ProcessSessionAuthError


def compute_inline_prompt_budget(
    *,
    inline_budget: int,
    ps_budget: int,
    ps_enabled: bool,
    model: str,
    ps_models: Any,
) -> int:
    """Cap inline prompt size when processSession budget is active for the model."""
    if ps_budget > 0 and ps_enabled and model in ps_models:
        return min(inline_budget, ps_budget)
    return inline_budget


async def materialize_attempt_inputs(
    *,
    prepare_fn: Callable[..., Any],
    prompt_text: str,
    latest_user_text: str,
    latest_user_goal: str,
    tools_bridge: str,
    inline_budget: int,
    allowed_tools: set[str],
    existing_meta: tuple[str, ...] | None,
    temp_dir: str,
    attach_msgs: list[_PreparedMessage],
) -> tuple[str, list[str], bool, Path | None]:
    """Prepare prompt text and materialize attachments for a stream attempt."""
    return await prepare_fn(
        prompt_text=prompt_text,
        latest_user_text=latest_user_text,
        latest_user_goal=latest_user_goal,
        tools_bridge=tools_bridge,
        inline_budget=inline_budget,
        allowed_tools=allowed_tools,
        existing_meta=existing_meta,
        temp_dir=temp_dir,
        attach_msgs=attach_msgs,
        materialize_fn=_resolve_hook("_materialize_attachments", _materialize_attachments),
    )


async def handle_attempt_exception(
    *,
    error: Exception,
    client: Any,
    limiter: Any,
    slot_id: Any,
    model: str,
    endpoint: str,
    use_ps: bool,
    downstream_emitted: bool,
    tool_calls: list[dict[str, Any]],
    existing_meta: tuple[str, ...] | None,
    prev_cid: str | None,
    final_response: Any,
    active_chat: Any,
    observed_cids: list[str],
    store: Any,
    completed_failure_retries: int,
    continuation_retried: bool,
    stability_retried: bool,
    code_1095_retries: int,
    auth_refreshed: bool,
    last_retry_reason: str | None,
    classify_exception_fn: Callable[[BaseException], Any],
    domain_error_codes: tuple[Any, Any],
    try_auto_refresh_fn: Callable[..., Any],
    init_client_fn: Callable[[], Any],
    code_1095_schedule: tuple[float, ...],
    discard_chat_fn: Callable[[Any, Any], Any],
    retain_uncertain_fn: Callable[[BaseException], Any],
    stream_rate_limited_cls: type[Exception],
    logger: Any,
) -> dict[str, Any]:
    """Handle an exception raised during a stream attempt and return state updates."""
    if tool_calls:
        logger.warning(
            "Suppressing post-tool_use upstream error; evicting sticky chat endpoint=%s model=%s tool_calls=%d err=%s detail=%s",
            endpoint,
            model,
            len(tool_calls),
            type(error).__name__,
            str(error)[:160],
        )
        attachment_scope_changed = False
        if isinstance(error, ProcessSessionUncertainError):
            await retain_uncertain_fn(error)
        elif isinstance(error, ProcessSessionAttachmentScopeChanged):
            attachment_scope_changed = True
        else:
            if not getattr(client, "_running", True):
                try:
                    client = await limiter.acquire_slot_client(slot_id, reset=False)
                except Exception:
                    pass
            await discard_chat_fn(active_chat, final_response)
        evicted_prev_cid: str | None = None
        if prev_cid and not isinstance(error, ProcessSessionUncertainError):
            evicted_prev_cid = prev_cid
            await store.evict_chat(prev_cid)
        return {
            "action": "break_post_tool",
            "client": client,
            "attachment_scope_changed": attachment_scope_changed,
            "evicted_prev_cid": evicted_prev_cid,
            "observed_meta": [],
            "retry_requested": False,
        }
    if isinstance(error, ProcessSessionUncertainError):
        await retain_uncertain_fn(error)
        raise error
    if isinstance(error, ProcessSessionContinuationRejectedError):
        if not downstream_emitted and not continuation_retried:
            logger.warning(
                "processSession continuation rejected; evicting sticky chat and retrying fresh endpoint=%s model=%s expected_cid=%s actual_cid=%s",
                endpoint,
                model,
                error.expected_cid,
                error.actual_cid,
            )
            extra_cids = [error.actual_cid] if (error.actual_cid and error.actual_cid not in observed_cids) else []
            await discard_chat_fn(active_chat, final_response)
            return {
                "action": "retry",
                "continuation_retried": True,
                "last_retry_reason": "continuation_rejected",
                "extra_cids": extra_cids,
                "clear_chat_and_resp": True,
                "retry_fresh": True,
                "retry_delay": 0.0,
            }
        raise _ChatUpstreamError(str(error), original_error=error) from error
    if isinstance(error, ProcessSessionAttachmentScopeChanged):
        return {"action": "raise_scope_changed", "error": error}
    if isinstance(error, (ProcessSessionAttachmentError, _ChatUpstreamError, _AccountAbusePausedErrorAlias)):
        raise error
    bard_info = classify_gateway_bard_error(error)
    is_recoverable_bard = bard_info is not None and bard_info.bucket in {
        "throttle_overload",
        "transient_service",
        "session_evict",
        "auth_expired",
    }
    if isinstance(error, ProcessSessionAuthError):
        if getattr(error, "status_code", None) == 403:
            limiter.note_upstream_block(status_code=403, reason=str(error))
    elif type(error).__name__ == "TemporarilyBlockedError" or "Status: 429" in str(error):
        limiter.note_upstream_block(status_code=429, reason=str(error))
        raise _ChatUpstreamError(str(error), original_error=error) from error
    elif use_ps and not is_recoverable_bard:
        is_empty_output = (
            type(error).__name__ == "ProcessSessionEmptyOutputError" or "completed without output" in str(error).lower()
        )
        is_noop_stall = isinstance(error, TimeoutError) and "stalled with noop keepalives" in str(error).lower()
        if (
            (is_empty_output or is_noop_stall)
            and not downstream_emitted
            and not tool_calls
            and completed_failure_retries < 1
        ):
            reason = "noop_stall" if is_noop_stall else "empty_output"
            delay = 0.0 if os.environ.get("PYTEST_CURRENT_TEST") else 1.5
            logger.warning(
                "processSession %s; evicting sticky chat and retrying once fresh endpoint=%s model=%s",
                "stalled with noop keepalives" if is_noop_stall else "completed without output",
                endpoint,
                model,
            )
            await discard_chat_fn(active_chat, final_response)
            return {
                "action": "retry",
                "completed_failure_retries": completed_failure_retries + 1,
                "last_retry_reason": reason,
                "retry_delay": delay,
                "clear_chat_and_resp": True,
                "retry_fresh": True,
            }
        raise _ChatUpstreamError(str(error), original_error=error) from error

    classified = classify_exception_fn(error)
    is_auth_err = (bard_info is not None and bard_info.bucket == "auth_expired") or (
        classified.error is not None and classified.error.code in domain_error_codes
    )
    if (
        not auth_refreshed
        and not downstream_emitted
        and final_response is None
        and is_auth_err
        and await try_auto_refresh_fn(error)
    ):
        client = await init_client_fn()
        return {
            "action": "retry",
            "client": client,
            "auth_refreshed": True,
            "last_retry_reason": "auth_refresh",
            "retry_fresh": False,
            "retry_delay": 0.0,
        }
    decision = classify_stream_error(
        error,
        downstream_emitted=downstream_emitted,
        existing_meta=existing_meta,
        prev_cid=prev_cid,
        client_running=bool(getattr(client, "_running", True)),
        code_1095_retries=code_1095_retries,
        code_1095_schedule=code_1095_schedule,
        stability_retried=stability_retried,
        is_retryable_upstream_error_fn=_is_retryable_upstream_error,
    )
    err_text = redact_gateway_text(str(error))
    if decision.retry_requested:
        next_1095 = code_1095_retries + (1 if decision.increment_code_1095 else 0)
        next_stab = True if decision.set_stability_retried else stability_retried
        if decision.mark_sg_pace:
            limiter.note_stream_generate_pace()
        logger.warning(
            "Retrying Gemini Web request before emission reason=%s retry_reason=%s slot=%d attempt_1095=%d backoff=%.1fs endpoint=%s model=%s detail=%s",
            type(error).__name__,
            decision.retry_reason,
            slot_id,
            next_1095,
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
            await discard_chat_fn(active_chat, final_response)
        return {
            "action": "retry",
            "client": client,
            "code_1095_retries": next_1095,
            "stability_retried": next_stab,
            "last_retry_reason": decision.retry_reason,
            "retry_delay": decision.retry_delay,
            "clear_chat_and_resp": True,
            "retry_fresh": decision.retry_fresh,
        }

    if decision.client_reset_mode == "reset_false":
        try:
            client = await limiter.acquire_slot_client(slot_id, reset=False)
        except Exception:
            pass
    if decision.should_evict_prev_cid and prev_cid:
        await store.evict_chat(prev_cid)
    if decision.mark_sg_1095:
        limiter.note_stream_generate_1095()
    if decision.wrap_rate_limited:
        raise stream_rate_limited_cls(err_text) from error
    if use_ps:
        raise _ChatUpstreamError(str(error), original_error=error) from error
    raise error


__all__ = [
    "_CODE_1095_BACKOFF_SECONDS",
    "_COMPLETED_FAILURE_BACKOFF_SECONDS",
    "_FieldDeltaAccumulator",
    "_LARGE_TOOL_RESULT_ANCHOR_BYTES",
    "_SERIALIZED_PROCESS_SESSION_MODELS",
    "_SLOW_ELAPSED_WARNING_MS",
    "_SLOW_WAIT_WARNING_MS",
    "_can_use_process_session",
    "_ChatRetriesPaused",
    "_ChatUpstreamError",
    "_StreamGenerateRateLimitedError",
    "_delete_task_metadata",
    "_resolve_hook",
    "_stream_process_session",
    "_total_retry_budget_seconds",
    "_upstream_timeout",
    "compute_inline_prompt_budget",
    "handle_attempt_exception",
    "materialize_attempt_inputs",
]
