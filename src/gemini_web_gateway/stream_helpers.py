"""Cohesive helpers extracted from stream_runner for prompt assembly, streaming, telemetry, and cleanup."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import time
from typing import Any

from gemini_web_core.utils import extract_remote_chat_id

from .concurrency import (
    _ChatRetriesPaused,
    _ChatUpstreamError,
    _api_error_response_parts,
)
from .protocol import (
    _LATEST_INLINE_MAX_BYTES,
    _PreparedMessage,
    _estimate_tokens,
    _extract_chat_cid,
    _extract_latest_user_goal,
    _extract_latest_user_text,
    _extract_tools_bridge_section,
    _format_sticky_tool_reminder,
    _is_tool_result_text,
    _parse_message,
    _serialize_delta_prompt,
    _serialize_fresh_prompt,
    _spill_large_prompt_to_file,
)
from .stream_filter import (
    StreamTextAccumulator,
    _is_retryable_canned_refusal,
    _is_tool_amnesia_refusal,
    _is_transient_failure_prefix,
    _is_transient_generation_failure,
    _is_truncated_unclosed_tool_call,
)

logger = logging.getLogger(__name__)


def prepare_sticky_prompt(
    *,
    store: Any,
    match: tuple[int, tuple[str, ...], str] | None,
    effective_system: str,
    messages: list[_PreparedMessage],
    allowed_tools: set[str],
    large_tool_result_anchor_bytes: int,
) -> tuple[str, str, str, str, str, list[_PreparedMessage], tuple[str, ...] | None, str | None, int]:
    """Build fresh vs delta sticky prompt, attachment subset, and cached token estimate."""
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
            large_tool_batch = len(prompt_text.encode("utf-8")) >= large_tool_result_anchor_bytes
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
    return (
        fresh_prompt,
        prompt_text,
        latest_user_text,
        latest_user_goal,
        tools_bridge,
        attach_msgs,
        existing_meta,
        prev_cid,
        cached_tokens,
    )


async def prepare_attempt_prompt_and_attachments(
    *,
    prompt_text: str,
    latest_user_text: str,
    latest_user_goal: str,
    tools_bridge: str,
    inline_budget: int,
    allowed_tools: set[str],
    existing_meta: tuple[str, ...] | None,
    temp_dir: str,
    attach_msgs: list[_PreparedMessage],
    materialize_fn: Callable[..., Any],
) -> tuple[str, list[str], bool, Path | None]:
    """Spill oversized prompt context to a temp file and materialize all attachments."""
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
    file_paths = await materialize_fn(temp_dir, attach_msgs)
    if ctx_file_path is not None:
        file_paths.append(str(ctx_file_path))
    return attempt_prompt, file_paths, used_spilled_file, ctx_temp_dir


def build_upstream_stream(
    *,
    use_ps: bool,
    client: Any,
    attempt_prompt: str,
    file_paths: list[str],
    model: str,
    thinking_level: str,
    temporary_turn: bool,
    existing_meta: tuple[str, ...] | None,
    upstream_timeout: float,
    completed_failure_retries: int,
    slot_acquired_at: float | None,
    retry_budget_fn: Callable[[float], float],
    stream_ps_fn: Callable[..., AsyncIterator[Any]],
    extract_continuation_fn: Callable[[tuple[str, ...] | None], Any],
    now: float,
) -> tuple[Any, AsyncIterator[Any]]:
    """Construct the active upstream stream iterator (processSession or StreamGenerate)."""
    chat = None
    if not use_ps:
        chat = (
            client.start_chat(metadata=list(existing_meta), model=model)
            if existing_meta is not None
            else client.start_chat(model=model)
        )
    attempt_timeout = upstream_timeout
    if completed_failure_retries > 0 and slot_acquired_at is not None:
        retry_budget = retry_budget_fn(upstream_timeout)
        if retry_budget > 0:
            rem_budget = max(30.0, retry_budget - (now - slot_acquired_at))
            attempt_timeout = min(upstream_timeout, rem_budget) if upstream_timeout > 0 else rem_budget
    if use_ps:
        upstream_iter: AsyncIterator[Any] = stream_ps_fn(
            client=client,
            prompt=attempt_prompt,
            files=file_paths or None,
            model=model,
            thinking_level=thinking_level,
            temporary=temporary_turn,
            continuation=extract_continuation_fn(existing_meta),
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
    return chat, upstream_iter


def update_ps_last_text(
    *,
    ps_last_text: str,
    raw_ps_text: str,
    downstream_emitted: bool,
    reset_callback: Callable[[], None] | None = None,
) -> str:
    """Update tracked process-session cumulative text and reset pre-emission state on full replacement."""
    if not raw_ps_text:
        return ps_last_text
    if (
        ps_last_text
        and not raw_ps_text.startswith(ps_last_text)
        and not ps_last_text.startswith(raw_ps_text)
    ):
        lcp = StreamTextAccumulator._common_prefix_len(ps_last_text, raw_ps_text)
        if lcp < StreamTextAccumulator._CUMULATIVE_REVISION_MIN_PREFIX and not downstream_emitted:
            if callable(reset_callback):
                reset_callback()
        return raw_ps_text
    if len(raw_ps_text) >= len(ps_last_text):
        return raw_ps_text
    return ps_last_text


def record_emitted_text(emitted_blocks: list[dict[str, Any]], piece: str) -> None:
    """Append visible text to the ordered emitted_blocks list, coalescing adjacent text blocks."""
    if not piece:
        return
    if emitted_blocks and emitted_blocks[-1].get("type") == "text":
        emitted_blocks[-1]["text"] += piece
    else:
        emitted_blocks.append({"type": "text", "text": piece})


def record_emitted_tool(emitted_blocks: list[dict[str, Any]], call: dict[str, Any]) -> None:
    """Append a normalized tool_use block to the ordered emitted_blocks list."""
    emitted_blocks.append({
        "type": "tool_use",
        "id": call["id"],
        "name": call["name"],
        "input": call["input"],
    })


def flush_provisional_events(
    provisional_events: list[tuple[str, Any]],
    visible_text_parts: list[str],
    emitted_blocks: list[dict[str, Any]],
    *,
    drop_transient_error_text: bool = False,
) -> list[tuple[str, Any]]:
    """Drain buffered provisional events, optionally stripping transient error text before a tool_use."""
    if not provisional_events:
        return []
    flushed = list(provisional_events)
    provisional_events.clear()
    if drop_transient_error_text:
        combined_text = "".join(str(payload) for kind, payload in flushed if kind == "text")
        if combined_text and _is_transient_failure_prefix(combined_text):
            flushed = [(kind, payload) for kind, payload in flushed if kind != "text"]
            visible_text_parts[:] = [
                part for part in visible_text_parts if not _is_transient_failure_prefix(part)
            ]
            emitted_blocks[:] = [
                blk
                for blk in emitted_blocks
                if not (blk.get("type") == "text" and _is_transient_failure_prefix(str(blk.get("text") or "")))
            ]
    return flushed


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
        "(`default_api:*`, `google:*`, `notebooklm:*`, `retriever:*`) for client tools—they "
        "are not registered in Gemini's native runtime and will fail with `INVALID_ARGUMENT` / "
        "`agent_error`. Emit client tools right now as plain-text "
        "`<tool_call>{\"name\": \"<tool_name>\", \"arguments\": {...}}</tool_call>` XML blocks "
        f"in your visible reply text. Available client tools: {names}.]"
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
) -> CompletedFailureDecision | None:
    """Classify completed refusal/failure replies into a retry directive or raise terminal error."""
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
        and (
            early_aborted_tool_amnesia
            or _is_tool_amnesia_refusal(candidate_visible, allowed_tools=allowed_tools)
        )
    )
    is_canned_refusal = _is_retryable_canned_refusal(candidate_visible) or is_tool_amnesia
    if tool_calls or saved_images or not (is_canned_refusal or truncated_tool_failure):
        return None

    is_transient_or_truncated = (
        _is_transient_generation_failure(candidate_visible) or truncated_tool_failure
    )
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
        and (
            early_aborted_tool_amnesia
            or not use_ps
            or getattr(final_response, "is_final", False) is True
        )
    )
    if can_retry_ps and is_transient_or_truncated:
        attempts = completed_failure_retries + 1
        if limiter.is_process_session_cooling_down(model):
            raise _ChatRetriesPaused(candidate_visible, model, attempts)
        retry_budget = retry_budget_fn(upstream_timeout)
        exec_elapsed = time.monotonic() - (slot_acquired_at or started)
        budget_exhausted = retry_budget > 0 and (retry_budget - exec_elapsed) < 30.0
        fail_reason = (
            "truncated_tool_call"
            if truncated_tool_failure
            else candidate_visible[:80].replace("\n", " ")
        )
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
    if (can_retry_ps or can_retry_tool_amnesia) and is_canned_refusal and canned_refusal_retries < 2:
        next_attempt = canned_refusal_retries + 1
        refusal_kind = "tool_amnesia" if is_tool_amnesia else "canned_refusal"
        retry_delay = (
            0.0
            if os.environ.get("PYTEST_CURRENT_TEST")
            else (1.5 if next_attempt == 1 else 2.5)
        )
        logger.warning(
            "Retrying %s fresh attempt=%d/2 backoff=%.1fs endpoint=%s model=%s reason=%r",
            refusal_kind,
            next_attempt,
            retry_delay,
            endpoint,
            model,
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
        blocks.append({
            "type": "tool_use",
            "id": call["id"],
            "name": call["name"],
            "input": call["input"],
        })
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
        status_code, err_type, _msg, _hdrs = _api_error_response_parts(
            error, anthropic=(endpoint == "/v1/messages")
        )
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
    full_visible: str = "",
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
            error_type="client_cancelled",
            error_code="499",
            retry_count=retry_count,
            retry_reason=last_retry_reason,
        )
    elif error is not None:
        status_code, err_type, _msg, _hdrs = _api_error_response_parts(
            error, anthropic=(endpoint == "/v1/messages")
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
            output_tokens_est=0,
            cached_tokens_est=cached_est,
            wait_ms=max(0, wait_ms),
            elapsed_ms=max(0, elapsed_ms),
            status="error",
            error_type=err_type or type(error).__name__,
            error_code=str(status_code),
            retry_count=retry_count,
            retry_reason=last_retry_reason,
        )
    else:
        out_tokens_est = estimate_tokens(full_visible) + sum(
            estimate_tokens(json.dumps(call.get("input", {}), ensure_ascii=False))
            for call in tool_calls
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
    full_visible: str = "",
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
        full_visible=full_visible,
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
