"""Top-level helper functions, hook shims, and attempt/stream helpers for stream_runner."""

from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import shutil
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

from .concurrency_errors import _AccountAbusePausedError as _AccountAbusePausedErrorAlias
from .concurrency import (
    _SERIALIZED_PROCESS_SESSION_MODELS,
    _ChatRetriesPaused,
    _ChatUpstreamError,
    _StreamGenerateRateLimitedError,
    _is_retryable_upstream_error,
)
from .protocol import _PreparedMessage, _materialize_attachments
from .stream_filter import (
    _FieldDeltaAccumulator,
    _is_transient_generation_failure,
)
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


def compute_ttft_ms(
    *,
    first_token_mono: float | None,
    exec_start_mono: float | None,
    slot_acquired_at: float | None,
    started: float,
) -> int | None:
    """Compute time-to-first-token in milliseconds from the earliest active reference."""
    if first_token_mono is None:
        return None
    ref_start = (
        exec_start_mono
        if exec_start_mono is not None
        else (slot_acquired_at if slot_acquired_at is not None else started)
    )
    return max(0, int((first_token_mono - ref_start) * 1000))


def handle_ps_chunk_text(
    *,
    use_ps: bool,
    raw_ps_text: str,
    downstream_emitted: bool,
    ps_last_text: str,
    ps_suppress_failures: bool,
    post_emission_failure_reason: str | None,
    update_ps_last_text_fn: Callable[..., str],
    reset_callback: Callable[[], None],
) -> tuple[str, bool, str | None, bool]:
    """Track processSession text updates and transient failure suppression."""
    if not (use_ps and raw_ps_text):
        return ps_last_text, ps_suppress_failures, post_emission_failure_reason, False
    if downstream_emitted and _is_transient_generation_failure(raw_ps_text):
        return ps_last_text, True, " ".join(raw_ps_text.split()).strip()[:120], True
    if ps_suppress_failures and not _is_transient_generation_failure(raw_ps_text):
        ps_suppress_failures = False
        post_emission_failure_reason = None
        ps_last_text = ""
    if ps_suppress_failures:
        return ps_last_text, ps_suppress_failures, post_emission_failure_reason, True
    next_last = update_ps_last_text_fn(
        ps_last_text=ps_last_text,
        raw_ps_text=raw_ps_text,
        downstream_emitted=downstream_emitted,
        reset_callback=reset_callback,
    )
    return next_last, ps_suppress_failures, post_emission_failure_reason, False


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


def cleanup_attempt_temp_dir(ctx_temp_dir: Path | None) -> None:
    """Remove temporary context directory created during prompt spilling."""
    if ctx_temp_dir is not None:
        shutil.rmtree(ctx_temp_dir, ignore_errors=True)


async def classify_attempt_exception(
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
    final_response: Any,
    active_chat: Any,
    observed_cids: list[str],
    completed_failure_retries: int,
    continuation_retried: bool,
    stability_retried: bool,
    code_1095_retries: int,
    auth_refreshed: bool,
    classify_exception_fn: Callable[[BaseException], Any],
    domain_error_codes: tuple[Any, Any],
    try_auto_refresh_fn: Callable[..., Any],
    init_client_fn: Callable[[], Any],
    code_1095_schedule: tuple[float, ...],
    discard_chat_fn: Callable[[Any, Any], Any],
    retain_uncertain_fn: Callable[[BaseException], Any],
    logger: Any,
) -> dict[str, Any]:
    """Classify an attempt exception into retry state updates or raise."""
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
        return {
            "action": "break_post_tool",
            "client": client,
            "attachment_scope_changed": attachment_scope_changed,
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
        raise error
    if isinstance(error, (_ChatUpstreamError, _AccountAbusePausedErrorAlias)):
        raise error
    if isinstance(error, ProcessSessionAuthErrorAlias):
        if getattr(error, "status_code", None) == 403:
            limiter.note_upstream_block(status_code=403, reason=str(error))
    elif type(error).__name__ == "TemporarilyBlockedError" or "Status: 429" in str(error):
        limiter.note_upstream_block(status_code=429, reason=str(error))
        raise _ChatUpstreamError(str(error), original_error=error) from error
    elif use_ps:
        is_empty_output = (
            type(error).__name__ == "ProcessSessionEmptyOutputError" or "completed without output" in str(error).lower()
        )
        is_noop_stall = isinstance(error, (TimeoutError)) and "stalled with noop keepalives" in str(error).lower()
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
    if (
        not auth_refreshed
        and not downstream_emitted
        and final_response is None
        and classified.error is not None
        and classified.error.code in domain_error_codes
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
    if not downstream_emitted and (
        ("code: 1095" in str(error) and code_1095_retries < len(code_1095_schedule))
        or (
            "code: 1095" not in str(error)
            and not stability_retried
            and _is_retryable_upstream_error(
                error,
                has_sticky_meta=existing_meta is not None,
                client_closed=not getattr(client, "_running", True),
            )
        )
    ):
        err_text = str(error)
        is_code_1095 = "code: 1095" in err_text
        preserve_sticky = False
        if is_code_1095:
            delay = 0.0 if os.environ.get("PYTEST_CURRENT_TEST") else code_1095_schedule[code_1095_retries]
            next_1095 = code_1095_retries + 1
            reason = "code_1095"
            preserve_sticky = existing_meta is not None and next_1095 == 1
            if not os.environ.get("PYTEST_CURRENT_TEST"):
                limiter.note_stream_generate_pace()
            next_stab = stability_retried
        else:
            delay = 0.0
            next_1095 = code_1095_retries
            next_stab = True
            reason = "upstream_stability"
        logger.warning(
            "Retrying Gemini Web request before emission reason=%s slot=%d attempt_1095=%d backoff=%.1fs endpoint=%s model=%s detail=%s",
            type(error).__name__,
            slot_id,
            next_1095,
            delay,
            endpoint,
            model,
            err_text[:160],
        )
        if not is_code_1095:
            if not getattr(client, "_running", True):
                client = await limiter.acquire_slot_client(slot_id, reset=False)
            elif any(t in err_text for t in ("curl: (", "SSL_connect", "Connection closed", "Status: 0")):
                client = await limiter.acquire_slot_client(slot_id, reset=True)
        if not preserve_sticky:
            await discard_chat_fn(active_chat, final_response)
        return {
            "action": "retry",
            "client": client,
            "code_1095_retries": next_1095,
            "stability_retried": next_stab,
            "last_retry_reason": reason,
            "retry_delay": delay,
            "clear_chat_and_resp": True,
            "retry_fresh": not preserve_sticky,
        }

    err_text = str(error)
    if "code: 1095" not in err_text and not getattr(client, "_running", True):
        try:
            client = await limiter.acquire_slot_client(slot_id, reset=False)
        except Exception:
            pass
    return {
        "action": "fail",
        "evict_prev": True,
        "is_1095": "code: 1095" in err_text,
        "err_text": err_text,
    }



ProcessSessionAuthErrorAlias = ProcessSessionAuthError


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
        evicted_prev_cid = prev_cid
        if prev_cid:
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
    if isinstance(error, ProcessSessionAuthError):
        if getattr(error, "status_code", None) == 403:
            limiter.note_upstream_block(status_code=403, reason=str(error))
    elif type(error).__name__ == "TemporarilyBlockedError" or "Status: 429" in str(error):
        limiter.note_upstream_block(status_code=429, reason=str(error))
        raise _ChatUpstreamError(str(error), original_error=error) from error
    elif use_ps:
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
    if (
        not auth_refreshed
        and not downstream_emitted
        and final_response is None
        and classified.error is not None
        and classified.error.code in domain_error_codes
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
    if not downstream_emitted and (
        ("code: 1095" in str(error) and code_1095_retries < len(code_1095_schedule))
        or (
            "code: 1095" not in str(error)
            and not stability_retried
            and _is_retryable_upstream_error(
                error,
                has_sticky_meta=existing_meta is not None,
                client_closed=not getattr(client, "_running", True),
            )
        )
    ):
        err_text = str(error)
        is_code_1095 = "code: 1095" in err_text
        preserve_sticky = False
        if is_code_1095:
            delay = 0.0 if os.environ.get("PYTEST_CURRENT_TEST") else code_1095_schedule[code_1095_retries]
            next_1095 = code_1095_retries + 1
            reason = "code_1095"
            preserve_sticky = existing_meta is not None and next_1095 == 1
            if not os.environ.get("PYTEST_CURRENT_TEST"):
                limiter.note_stream_generate_pace()
            next_stab = stability_retried
        else:
            delay = 0.0
            next_1095 = code_1095_retries
            next_stab = True
            reason = "upstream_stability"
        logger.warning(
            "Retrying Gemini Web request before emission reason=%s slot=%d attempt_1095=%d backoff=%.1fs endpoint=%s model=%s detail=%s",
            type(error).__name__,
            slot_id,
            next_1095,
            delay,
            endpoint,
            model,
            err_text[:160],
        )
        if not is_code_1095:
            if not getattr(client, "_running", True):
                client = await limiter.acquire_slot_client(slot_id, reset=False)
            elif any(t in err_text for t in ("curl: (", "SSL_connect", "Connection closed", "Status: 0")):
                client = await limiter.acquire_slot_client(slot_id, reset=True)
        if not preserve_sticky:
            await discard_chat_fn(active_chat, final_response)
        return {
            "action": "retry",
            "client": client,
            "code_1095_retries": next_1095,
            "stability_retried": next_stab,
            "last_retry_reason": reason,
            "retry_delay": delay,
            "clear_chat_and_resp": True,
            "retry_fresh": not preserve_sticky,
        }

    err_text = str(error)
    if "code: 1095" not in err_text and not getattr(client, "_running", True):
        try:
            client = await limiter.acquire_slot_client(slot_id, reset=False)
        except Exception:
            pass
    if prev_cid:
        await store.evict_chat(prev_cid)
    if "code: 1095" in err_text:
        if not os.environ.get("PYTEST_CURRENT_TEST"):
            limiter.note_stream_generate_1095()
        raise stream_rate_limited_cls(err_text) from error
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
    "classify_attempt_exception",
    "cleanup_attempt_temp_dir",
    "compute_inline_prompt_budget",
    "compute_ttft_ms",
    "handle_attempt_exception",
    "handle_ps_chunk_text",
    "materialize_attempt_inputs",
]
