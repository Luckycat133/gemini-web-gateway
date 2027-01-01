"""Attempt failure evaluation, sticky session finalization, cleanup collection, and telemetry logging."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import logging
import os
import time
from typing import Any

from gemini_web_core.utils import extract_remote_chat_id

from .concurrency import (
    _ChatRetriesPaused,
    _ChatUpstreamError,
    _api_error_response_parts,
)
from .protocol import (
    _estimate_tokens,
    _extract_chat_cid,
    _parse_message,
)
from .stream_filter import (
    _StreamTagFilter,
    _detect_tool_amnesia_match,
    _is_retryable_canned_refusal,
    _is_transient_generation_failure,
    _is_truncated_unclosed_tool_call,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CompletedFailureDecision:
    """Retry directive for a completed attempt that produced a failure or refusal."""

    retry_kind: str  # "completed_failure" | "tool_amnesia" | "canned_refusal"
    retry_reason: str
    retry_delay: float


def format_tool_amnesia_retry_anchor(allowed_tools: set[str]) -> str:
    """Short corrective anchor appended to fresh retry prompts after tool amnesia."""
    names = ", ".join(sorted(allowed_tools))
    return (
        "\n\n[Protocol Reminder: Do NOT invoke native/built-in function declarations "
        "(`default_api:*`, `google:*`, `notebooklm:*`, `retriever:*`). "
        'Write PLAIN TEXT `<tool_call>{"name":"<tool_name>","arguments":{...}}</tool_call>` '
        f"(1 JSON/block). Available client tools: {names}.]"
    )


def evaluate_completed_attempt_failure(
    *,
    candidate_visible: str,
    allowed_tools: set[str],
    tool_calls: list[dict[str, Any]],
    saved_images: list[dict[str, str]],
    downstream_emitted: bool,
    use_ps: bool,
    final_response: Any,
    limiter: Any,
    endpoint: str,
    model: str,
    upstream_timeout: float,
    started: float,
    slot_acquired_at: float | None,
    completed_failure_retries: int,
    canned_refusal_retries: int,
    backoff_schedule: tuple[float, ...],
    retry_budget_fn: Callable[[float], float],
    early_aborted_tool_amnesia: bool = False,
    require_tool_call: bool = False,
) -> CompletedFailureDecision | None:
    """Classify completed refusal/failure replies into a retry directive or raise terminal error."""
    truncated_tool_failure = (
        bool(allowed_tools)
        and not tool_calls
        and not saved_images
        and not downstream_emitted
        and _is_truncated_unclosed_tool_call(candidate_visible)
    )
    amnesia_match = (
        _detect_tool_amnesia_match(candidate_visible, allowed_tools=allowed_tools)
        if bool(allowed_tools) and not tool_calls and not saved_images and not downstream_emitted
        else None
    )
    is_tool_amnesia = (
        bool(allowed_tools)
        and not tool_calls
        and not saved_images
        and not downstream_emitted
        and (
            require_tool_call
            or early_aborted_tool_amnesia
            or amnesia_match is not None
        )
    )
    is_canned_refusal = _is_retryable_canned_refusal(candidate_visible) or is_tool_amnesia
    has_malformed_batch = (
        bool(allowed_tools)
        and not saved_images
        and _StreamTagFilter(allowed_tools)._has_closed_malformed_tool_call_batch(candidate_visible)
    )
    if has_malformed_batch:
        can_retry_malformed = (
            not downstream_emitted
            and not tool_calls
            and not getattr(final_response, "images", None)
            and (not use_ps or getattr(final_response, "is_final", False) is True)
        )
        if can_retry_malformed and canned_refusal_retries < 2:
            next_attempt = canned_refusal_retries + 1
            retry_delay = 0.0 if os.environ.get("PYTEST_CURRENT_TEST") else (1.5 if next_attempt == 1 else 2.5)
            return CompletedFailureDecision(
                retry_kind="malformed_tool_call_batch",
                retry_reason="malformed_tool_call_batch",
                retry_delay=retry_delay,
            )
        raise _ChatUpstreamError("malformed_tool_call_batch", completed_failure=True)

    if tool_calls or saved_images or not (is_canned_refusal or truncated_tool_failure):
        return None

    is_transient_or_truncated = _is_transient_generation_failure(candidate_visible) or truncated_tool_failure
    can_retry_ps = (
        use_ps
        and getattr(final_response, "is_final", False) is True
        and not downstream_emitted
        and not getattr(final_response, "images", None)
    )
    can_retry_tool_amnesia = (
        is_tool_amnesia
        and not downstream_emitted
        and not getattr(final_response, "images", None)
        and (early_aborted_tool_amnesia or not use_ps or getattr(final_response, "is_final", False) is True)
    )
    if can_retry_ps and is_transient_or_truncated:
        attempts = completed_failure_retries + 1
        if limiter.is_process_session_cooling_down(model):
            raise _ChatRetriesPaused(candidate_visible, model, attempts)
        retry_budget = retry_budget_fn(upstream_timeout)
        exec_elapsed = time.monotonic() - (slot_acquired_at or started)
        budget_exhausted = retry_budget > 0 and (retry_budget - exec_elapsed) < 30.0
        fail_reason = "truncated_tool_call" if truncated_tool_failure else candidate_visible[:80].replace("\n", " ")
        if completed_failure_retries >= len(backoff_schedule) or budget_exhausted:
            cooldown = limiter.note_process_session_failure(model, threshold=1)
            logger.warning(
                "Chat retries exhausted endpoint=%s model=%s attempts=%d exec_elapsed_s=%.1f budget_exhausted=%s retry_cooldown_s=%.0f reason=%r",
                endpoint,
                model,
                attempts,
                exec_elapsed,
                budget_exhausted,
                cooldown,
                fail_reason,
            )
            raise _ChatRetriesPaused(candidate_visible, model, attempts)
        retry_delay = backoff_schedule[completed_failure_retries]
        retry_reason = "truncated_tool_call" if truncated_tool_failure else "transient_failure"
        logger.warning(
            "Retrying confirmed Chat generation failure attempt=%d backoff=%.0fs endpoint=%s model=%s reason=%r",
            attempts,
            retry_delay,
            endpoint,
            model,
            fail_reason,
        )
        return CompletedFailureDecision(
            retry_kind="completed_failure",
            retry_reason=retry_reason,
            retry_delay=retry_delay,
        )
    max_refusal_retries = 2 if is_tool_amnesia else 3
    if (can_retry_ps or can_retry_tool_amnesia) and is_canned_refusal and canned_refusal_retries < max_refusal_retries:
        next_attempt = canned_refusal_retries + 1
        refusal_kind = "tool_amnesia" if is_tool_amnesia else "canned_refusal"
        if refusal_kind == "canned_refusal" and hasattr(limiter, "note_canned_refusal"):
            retry_delay = float(limiter.note_canned_refusal(next_attempt))
        else:
            retry_delay = 0.0 if os.environ.get("PYTEST_CURRENT_TEST") else (1.5 if next_attempt == 1 else 2.5)
        matched_desc = (
            f"{amnesia_match[0]}:{amnesia_match[1]!r}"
            if amnesia_match is not None
            else ("require_tool_call" if require_tool_call and refusal_kind == "tool_amnesia" else refusal_kind)
        )
        logger.warning(
            "Retrying %s fresh attempt=%d/%d backoff=%.1fs endpoint=%s model=%s matched=%s reason=%r",
            refusal_kind,
            next_attempt,
            max_refusal_retries,
            retry_delay,
            endpoint,
            model,
            matched_desc,
            candidate_visible[:80].replace("\n", " "),
        )
        return CompletedFailureDecision(
            retry_kind=refusal_kind,
            retry_reason=refusal_kind,
            retry_delay=retry_delay,
        )
    raise _ChatUpstreamError(candidate_visible, completed_failure=True)


async def finalize_sticky_session(
    *,
    one_shot: bool,
    endpoint: str,
    model: str,
    thinking_level: str,
    system_hash: str,
    fingerprints: list[str],
    observed_meta: list[str],
    observed_cids: list[str],
    final_response: Any,
    full_visible: str,
    tool_calls: list[dict[str, Any]],
    emitted_blocks: list[dict[str, Any]],
    used_spilled_file: bool,
    prev_cid: str | None,
    store: Any,
    cleanup_lease: Any,
    base_system_hash: str = "",
    tool_signatures: dict[str, str] | None = None,
) -> tuple[str | None, bool]:
    """Resolve final chat ID and either release one-shot chats or record the sticky turn."""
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
        return cid, True
    if observed_meta and (full_visible or tool_calls):
        assistant_blocks = build_assistant_blocks(
            endpoint=endpoint,
            emitted_blocks=emitted_blocks,
            full_visible=full_visible,
            tool_calls=tool_calls,
        )
        assistant_fp = _parse_message({"role": "assistant", "content": assistant_blocks}).fingerprint
        await store.record(
            model=model,
            thinking_level=thinking_level,
            system_hash=system_hash,
            fingerprints=[*fingerprints, assistant_fp],
            metadata=observed_meta,
            base_system_hash=base_system_hash,
            tool_signatures=tool_signatures,
        )
        if used_spilled_file or (prev_cid and store.was_spilled(prev_cid)):
            store.mark_spilled(cid)
        return cid, True
    return cid, False


def collect_cleanup_targets(
    *,
    recorded: bool,
    attachment_scope_changed: bool,
    generation_uncertain: bool,
    prev_cid: str | None,
    existing_meta: tuple[str, ...] | None,
    observed_cids: list[str],
    active_chat: Any,
    final_response: Any,
    cleanup_lease: Any,
) -> list[str]:
    """Identify orphaned remote chat IDs to delete on exit and pin them on cleanup_lease."""
    cleanup_targets: list[str] = []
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
    return cleanup_targets


def build_assistant_blocks(
    *,
    endpoint: str,
    emitted_blocks: list[dict[str, Any]],
    full_visible: str,
    tool_calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build normalized assistant content blocks for sticky-chat fingerprint recording."""
    if endpoint == "/v1/messages":
        blocks: list[dict[str, Any]] = []
        for blk in emitted_blocks:
            if blk.get("type") == "text":
                txt = str(blk.get("text") or "").strip()
                if txt:
                    blocks.append({"type": "text", "text": txt})
            else:
                blocks.append(blk)
        return blocks
    blocks = []
    if full_visible:
        blocks.append({"type": "text", "text": full_visible})
    for call in tool_calls:
        blocks.append(
            {
                "type": "tool_use",
                "id": call["id"],
                "name": call["name"],
                "input": call["input"],
            }
        )
    return blocks


def build_done_payload(
    *,
    cid: str | None,
    saved_images: list[dict[str, str]],
    full_visible: str,
    thinking_text: str,
    tool_calls: list[dict[str, Any]],
    emitted_blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build normalized 'done' event payload for streaming consumers."""
    return {
        "chat_id": cid,
        "images": saved_images,
        "text": full_visible,
        "thinking": thinking_text,
        "tool_calls": tool_calls,
        "blocks": [
            ({"type": "text", "text": str(blk.get("text") or "").strip()} if blk.get("type") == "text" else blk)
            for blk in emitted_blocks
            if blk.get("type") != "text" or str(blk.get("text") or "").strip()
        ],
    }


def log_request_outcome(
    *,
    endpoint: str,
    model: str,
    thinking_level: str,
    transport_label: str,
    used_temporary: bool,
    sticky_hit: bool,
    tools_count: int,
    tool_calls_count: int,
    wait_ms: int,
    elapsed_ms: int,
    slow_wait_ms: int,
    slow_elapsed_ms: int,
    status: str = "ok",
    error: BaseException | None = None,
    cancelled: bool = False,
) -> None:
    """Emit structured request and slow-request log lines."""
    if cancelled:
        logger.warning(
            "gateway_request_cancelled endpoint=%s model=%s stage=%s wait_ms=%d elapsed_ms=%d",
            endpoint,
            model,
            "queued" if wait_ms == elapsed_ms else "running",
            wait_ms,
            elapsed_ms,
        )
        return
    if error is not None:
        err_exc = error if isinstance(error, Exception) else Exception(str(error))
        status_code, err_type, _msg, _hdrs = _api_error_response_parts(err_exc, anthropic=(endpoint == "/v1/messages"))
        err_name = err_type or type(error).__name__
        logger.warning(
            "gateway_request_error status=%s err=%s endpoint=%s model=%s wait_ms=%d elapsed_ms=%d detail=%s",
            status_code,
            err_name,
            endpoint,
            model,
            wait_ms,
            elapsed_ms,
            str(error)[:240],
        )
        if wait_ms >= slow_wait_ms or elapsed_ms >= slow_elapsed_ms:
            logger.warning(
                "gateway_slow_request status=error code=%s err=%s endpoint=%s model=%s wait_ms=%d elapsed_ms=%d",
                status_code,
                err_name,
                endpoint,
                model,
                wait_ms,
                elapsed_ms,
            )
        return
    logger.info(
        "gateway_request endpoint=%s model=%s thinking=%s transport=%s temporary=%d sticky=%s tools=%d tool_calls=%d wait_ms=%d elapsed_ms=%d",
        endpoint,
        model,
        thinking_level,
        transport_label,
        1 if used_temporary else 0,
        "hit" if sticky_hit else "miss",
        tools_count,
        tool_calls_count,
        wait_ms,
        elapsed_ms,
    )
    if wait_ms >= slow_wait_ms or elapsed_ms >= slow_elapsed_ms:
        logger.warning(
            "gateway_slow_request status=%s endpoint=%s model=%s wait_ms=%d elapsed_ms=%d",
            status,
            endpoint,
            model,
            wait_ms,
            elapsed_ms,
        )


def record_stream_telemetry(
    *,
    telemetry: Any,
    telemetry_state: dict[str, bool],
    request_record_cls: Any,
    ticket_id: str,
    endpoint: str,
    model: str,
    thinking_level: str,
    used_process_session: bool,
    used_temporary: bool,
    sticky_hit: bool,
    tools_count: int,
    tool_calls: list[dict[str, Any]],
    total_input_tokens_est: int,
    cached_tokens: int,
    estimate_tokens: Any,
    started: float,
    slot_acquired_at: float | None,
    retry_count: int,
    last_retry_reason: str | None,
    tool_amnesia_retries: int,
    canned_refusal_retries: int,
    ttft_ms: int | None = None,
    full_visible: str = "",
    full_thinking: str = "",
    error: BaseException | None = None,
    cancelled: bool = False,
) -> tuple[int, int, str]:
    """Record a terminal stream telemetry entry once and return (wait_ms, elapsed_ms, transport_label)."""
    elapsed_ms = int((time.monotonic() - started) * 1000)
    wait_ms = (
        int((slot_acquired_at - started) * 1000)
        if slot_acquired_at is not None
        else (elapsed_ms if error is not None or cancelled else 0)
    )
    transport_label = "process_session" if used_process_session else "stream_generate"
    if telemetry is None or telemetry_state.get("recorded"):
        return max(0, wait_ms), max(0, elapsed_ms), transport_label

    telemetry_state["recorded"] = True
    cached_est = min(cached_tokens, total_input_tokens_est) if sticky_hit else 0
    if cancelled:
        record = request_record_cls(
            id=ticket_id,
            timestamp=time.time(),
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            transport=transport_label,
            temporary=used_temporary,
            sticky_hit=sticky_hit,
            tools_count=tools_count,
            tool_calls_count=len(tool_calls),
            input_tokens_est=total_input_tokens_est,
            output_tokens_est=0,
            cached_tokens_est=cached_est,
            wait_ms=max(0, wait_ms),
            elapsed_ms=max(0, elapsed_ms),
            status="error",
            ttft_ms=ttft_ms,
            error_type="client_cancelled",
            error_code="499",
            retry_count=retry_count,
            retry_reason=last_retry_reason,
        )
    elif error is not None:
        err_exc = error if isinstance(error, Exception) else Exception(str(error))
        status_code, err_type, _msg, _hdrs = _api_error_response_parts(err_exc, anthropic=(endpoint == "/v1/messages"))
        record = request_record_cls(
            id=ticket_id,
            timestamp=time.time(),
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            transport=transport_label,
            temporary=used_temporary,
            sticky_hit=sticky_hit,
            tools_count=tools_count,
            tool_calls_count=len(tool_calls),
            input_tokens_est=total_input_tokens_est,
            output_tokens_est=0,
            cached_tokens_est=cached_est,
            wait_ms=max(0, wait_ms),
            elapsed_ms=max(0, elapsed_ms),
            status="error",
            ttft_ms=ttft_ms,
            error_type=err_type or type(error).__name__,
            error_code=str(status_code),
            retry_count=retry_count,
            retry_reason=last_retry_reason,
        )
    else:
        out_tokens_est = (
            estimate_tokens(full_visible)
            + estimate_tokens(full_thinking)
            + sum(
                estimate_tokens(str(call.get("name", "")))
                + estimate_tokens(json.dumps(call.get("input", {}), ensure_ascii=False))
                for call in tool_calls
            )
        )
        record = request_record_cls(
            id=ticket_id,
            timestamp=time.time(),
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            transport=transport_label,
            temporary=used_temporary,
            sticky_hit=sticky_hit,
            tools_count=tools_count,
            tool_calls_count=len(tool_calls),
            input_tokens_est=total_input_tokens_est,
            output_tokens_est=out_tokens_est,
            cached_tokens_est=cached_est,
            wait_ms=max(0, wait_ms),
            elapsed_ms=max(0, elapsed_ms),
            status="ok",
            ttft_ms=ttft_ms,
            retry_count=retry_count,
            retry_reason=last_retry_reason,
        )
    telemetry.record(
        record,
        tool_amnesia_retries=tool_amnesia_retries,
        canned_refusal_retries=canned_refusal_retries,
    )
    return max(0, wait_ms), max(0, elapsed_ms), transport_label


def record_and_log_outcome(
    *,
    telemetry: Any,
    telemetry_state: dict[str, bool],
    request_record_cls: Any,
    ticket_id: str,
    endpoint: str,
    model: str,
    thinking_level: str,
    used_process_session: bool,
    used_temporary: bool,
    sticky_hit: bool,
    tools_count: int,
    tool_calls: list[dict[str, Any]],
    total_input_tokens_est: int,
    cached_tokens: int,
    started: float,
    slot_acquired_at: float | None,
    retry_count: int,
    last_retry_reason: str | None,
    tool_amnesia_retries: int,
    canned_refusal_retries: int,
    slow_wait_ms: int,
    slow_elapsed_ms: int,
    ttft_ms: int | None = None,
    full_visible: str = "",
    full_thinking: str = "",
    error: BaseException | None = None,
    cancelled: bool = False,
) -> None:
    """Record terminal telemetry and emit structured request + slow-request logs."""
    wait_ms, elapsed_ms, transport_label = record_stream_telemetry(
        telemetry=telemetry,
        telemetry_state=telemetry_state,
        request_record_cls=request_record_cls,
        ticket_id=ticket_id,
        endpoint=endpoint,
        model=model,
        thinking_level=thinking_level,
        used_process_session=used_process_session,
        used_temporary=used_temporary,
        sticky_hit=sticky_hit,
        tools_count=tools_count,
        tool_calls=tool_calls,
        total_input_tokens_est=total_input_tokens_est,
        cached_tokens=cached_tokens,
        estimate_tokens=_estimate_tokens,
        started=started,
        slot_acquired_at=slot_acquired_at,
        retry_count=retry_count,
        last_retry_reason=last_retry_reason,
        tool_amnesia_retries=tool_amnesia_retries,
        canned_refusal_retries=canned_refusal_retries,
        ttft_ms=ttft_ms,
        full_visible=full_visible,
        full_thinking=full_thinking,
        error=error,
        cancelled=cancelled,
    )
    log_request_outcome(
        endpoint=endpoint,
        model=model,
        thinking_level=thinking_level,
        transport_label=transport_label,
        used_temporary=used_temporary,
        sticky_hit=sticky_hit,
        tools_count=tools_count,
        tool_calls_count=len(tool_calls),
        wait_ms=wait_ms,
        elapsed_ms=elapsed_ms,
        slow_wait_ms=slow_wait_ms,
        slow_elapsed_ms=slow_elapsed_ms,
        status="ok",
        error=error,
        cancelled=cancelled,
    )
