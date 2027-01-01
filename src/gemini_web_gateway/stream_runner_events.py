"""Event buffering, identity tracking, and retry/outcome helpers for stream_runner."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Set as AbstractSet
from contextlib import nullcontext, suppress
import inspect
import logging
import os
import time
from typing import Any

from gemini_web_core.services.cleanup_scope import observe_cleanup_frames
from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError
from gemini_web_core.constants import is_generation_failure_reply
from gemini_web_core.utils import extract_remote_chat_id

from .protocol import _extract_chat_cid, _normalize_chat_metadata
from .stream_filter import (
    _FieldDeltaAccumulator,
    _StreamTagFilter,
    _has_unquoted_native_notebook_url,
    _is_native_action_card_reply,
    _is_transient_generation_failure,
    _should_hold_provisional_buffer,
    _strip_transient_generation_failure_suffix,
)
from .stream_helpers import (
    build_done_payload,
    finalize_sticky_session,
    flush_provisional_events,
    record_and_log_outcome,
    record_emitted_text,
    record_emitted_tool,
    update_ps_last_text,
)
from .stream_runner_helpers import _resolve_hook


def compute_total_retry_count(
    *,
    canned_refusal_retries: int,
    completed_failure_retries: int,
    code_1095_retries: int,
    continuation_retried: bool,
    stability_retried: bool,
    auth_refreshed: bool,
) -> int:
    return (
        canned_refusal_retries
        + completed_failure_retries
        + code_1095_retries
        + (1 if continuation_retried else 0)
        + (1 if stability_retried else 0)
        + (1 if auth_refreshed else 0)
    )


def observe_chat_identity(obj: Any, *, observed_cids: list[str], cleanup_lease: Any) -> None:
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


async def retain_uncertain_outcome(
    *,
    error: BaseException,
    store: Any,
    model: str,
    thinking_level: str,
    system_hash: str,
    fingerprints: Any,
    observed_cids: list[str],
    cleanup_lease: Any,
    schedule_remote_chat_cleanup_fn: Callable[..., Any],
) -> None:
    await store.retain_uncertain_request(
        model=model,
        thinking_level=thinking_level,
        system_hash=system_hash,
        fingerprints=fingerprints,
        error=str(error) or "The original accepted Chat turn has no verified outcome.",
    )
    error_cid = getattr(error, "process_session_cid", None)
    if isinstance(error_cid, str) and error_cid.startswith("c_") and error_cid not in observed_cids:
        observed_cids.append(error_cid)
    schedule_fn = _resolve_hook("schedule_remote_chat_cleanup", schedule_remote_chat_cleanup_fn)
    for uncertain_cid in set(observed_cids) | cleanup_lease.cids:
        try:
            cleanup_lease.retain(uncertain_cid)
        except ProcessSessionUncertainError:
            pass
        with suppress(Exception):
            schedule_fn(
                uncertain_cid,
                retain_chat=True,
                source="http_api:uncertain",
                _owner_account=cleanup_lease.owner,
            )


def emit_stream_outcome(
    *,
    telemetry: Any,
    telemetry_state: Any,
    request_record_cls: Any,
    ticket_id: Any,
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
    exec_start_mono: float | None,
    first_token_mono: float | None,
    retry_count: int,
    last_retry_reason: str | None,
    tool_amnesia_retries: int,
    canned_refusal_retries: int,
    slow_wait_ms: float,
    slow_elapsed_ms: float,
    full_visible: str = "",
    full_thinking: str = "",
    error: BaseException | None = None,
    cancelled: bool = False,
) -> None:
    ref_start = (
        exec_start_mono
        if exec_start_mono is not None
        else (slot_acquired_at if slot_acquired_at is not None else started)
    )
    ttft_ms = max(0, int((first_token_mono - ref_start) * 1000)) if first_token_mono is not None else None
    record_and_log_outcome(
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
        started=started,
        slot_acquired_at=slot_acquired_at,
        retry_count=retry_count,
        last_retry_reason=last_retry_reason,
        tool_amnesia_retries=tool_amnesia_retries,
        canned_refusal_retries=canned_refusal_retries,
        slow_wait_ms=int(slow_wait_ms),
        slow_elapsed_ms=int(slow_elapsed_ms),
        ttft_ms=ttft_ms,
        full_visible=full_visible,
        full_thinking=full_thinking,
        error=error,
        cancelled=cancelled,
    )


async def discard_attempt_chat_state(
    *,
    chat_obj: Any,
    resp_obj: Any,
    prev_cid: str | None,
    existing_meta: tuple[str, ...] | None,
    observed_cids: list[str],
    store: Any,
    cleanup_lease: Any,
) -> tuple[str | None, tuple[str, ...] | None]:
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
    return prev_cid, existing_meta


def flush_provisional_state(
    *,
    provisional_events: list[tuple[str, Any]],
    visible_text_parts: list[str],
    emitted_blocks: list[Any],
    drop_transient_error_text: bool = False,
) -> tuple[list[tuple[str, Any]], bool]:
    flushed = flush_provisional_events(
        provisional_events,
        visible_text_parts,
        emitted_blocks,
        drop_transient_error_text=drop_transient_error_text,
    )
    return flushed, bool(flushed)


def reset_pre_emission_state(
    *,
    allowed_tools: set[str],
    visible_text_parts: list[str],
    tool_calls: list[dict[str, Any]],
    emitted_blocks: list[Any],
    provisional_events: list[tuple[str, Any]],
) -> tuple[_FieldDeltaAccumulator, _StreamTagFilter, list[tuple[str, Any]]]:
    text_acc = _FieldDeltaAccumulator("text_delta", "text")
    tag_filter = _StreamTagFilter(allowed_tools)
    visible_text_parts.clear()
    tool_calls.clear()
    emitted_blocks.clear()
    kept = [ev for ev in provisional_events if ev[0] == "thinking"]
    provisional_events[:] = kept
    return text_acc, tag_filter, provisional_events


def handle_tag_events_batch(
    *,
    events: list[tuple[str, Any]],
    check_hold: bool,
    downstream_emitted: bool,
    provisional_mode: bool,
    post_emission_failure_reason: str | None,
    provisional_events: list[tuple[str, Any]],
    visible_text_parts: list[str],
    emitted_blocks: list[Any],
    tool_calls: list[dict[str, Any]],
    allowed_tools: set[str],
    require_tool_call: bool,
    first_token_mono: float | None,
) -> tuple[list[tuple[str, Any]], bool, bool, str | None, float | None]:
    emitted: list[tuple[str, Any]] = []
    for ev_kind, ev_payload in events:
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
            record_emitted_text(emitted_blocks, piece_str)
            if first_token_mono is None:
                first_token_mono = time.monotonic()
            if provisional_mode:
                provisional_events.append((ev_kind, piece_str))
                if check_hold and not _should_hold_provisional_buffer(
                    "".join(visible_text_parts),
                    has_tools=bool(allowed_tools),
                    allowed_tools=allowed_tools,
                    require_tool_call=require_tool_call and not tool_calls,
                ):
                    flushed, did_emit = flush_provisional_state(
                        provisional_events=provisional_events,
                        visible_text_parts=visible_text_parts,
                        emitted_blocks=emitted_blocks,
                    )
                    provisional_mode = False
                    if did_emit:
                        downstream_emitted = True
                    emitted.extend(flushed)
            else:
                downstream_emitted = True
                emitted.append((ev_kind, piece_str))
        elif ev_kind == "tool_use":
            if provisional_mode:
                flushed, did_emit = flush_provisional_state(
                    provisional_events=provisional_events,
                    visible_text_parts=visible_text_parts,
                    emitted_blocks=emitted_blocks,
                    drop_transient_error_text=True,
                )
                provisional_mode = False
                if did_emit:
                    downstream_emitted = True
                emitted.extend(flushed)
            tool_calls.append(ev_payload)
            record_emitted_tool(emitted_blocks, ev_payload)
            if first_token_mono is None:
                first_token_mono = time.monotonic()
            downstream_emitted = True
            emitted.append((ev_kind, ev_payload))
    return emitted, downstream_emitted, provisional_mode, post_emission_failure_reason, first_token_mono


async def finalize_and_cleanup_stream(
    *,
    one_shot: bool,
    endpoint: str,
    model: str,
    thinking_level: str,
    system_hash: str,
    fingerprints: Any,
    observed_meta: Any,
    observed_cids: list[str],
    final_response: Any,
    visible_text_parts: list[str],
    tool_calls: list[dict[str, Any]],
    emitted_blocks: list[Any],
    used_spilled_file: bool,
    prev_cid: str | None,
    store: Any,
    cleanup_lease: Any,
    base_system_hash: str,
    tool_signatures: Any,
    saved_images: list[Any],
    thought_text: str,
    record_outcome_fn: Callable[..., None],
) -> tuple[str | None, bool, dict[str, Any]]:
    full_visible = "".join(visible_text_parts).strip()
    gen_fail_fn = _resolve_hook("is_generation_failure_reply", is_generation_failure_reply)
    if not tool_calls and (gen_fail_fn(full_visible) or _is_transient_generation_failure(full_visible)):
        if prev_cid:
            await store.evict_chat(prev_cid)
        raise RuntimeError(full_visible)
    cid, recorded = await finalize_sticky_session(
        one_shot=one_shot,
        endpoint=endpoint,
        model=model,
        thinking_level=thinking_level,
        system_hash=system_hash,
        fingerprints=fingerprints,
        observed_meta=observed_meta,
        observed_cids=observed_cids,
        final_response=final_response,
        full_visible=full_visible,
        tool_calls=tool_calls,
        emitted_blocks=emitted_blocks,
        used_spilled_file=used_spilled_file,
        prev_cid=prev_cid,
        store=store,
        cleanup_lease=cleanup_lease,
        base_system_hash=base_system_hash,
        tool_signatures=tool_signatures,
    )
    record_outcome_fn(full_visible=full_visible, full_thinking=thought_text)
    return cid, recorded, build_done_payload(
        cid=cid,
        saved_images=saved_images,
        full_visible=full_visible,
        thinking_text=thought_text,
        tool_calls=tool_calls,
        emitted_blocks=emitted_blocks,
    )


async def consume_upstream_stream(
    *,
    upstream_iter: AsyncIterator[Any],
    client: Any,
    use_ps: bool,
    thought_acc: Any,
    text_acc: Any,
    tag_filter: Any,
    visible_text_parts: list[str],
    tool_calls: list[dict[str, Any]],
    provisional_events: list[tuple[str, Any]],
    provisional_mode: bool,
    downstream_emitted: bool,
    post_emission_failure_reason: str | None,
    allowed_tools: set[str],
    canned_refusal_retries: int,
    on_observed_identity: Callable[[Any], None],
    mark_first_token: Callable[[], None],
    reset_pre_emission_state_cb: Callable[[], None],
    handle_tag_events_cb: Callable[..., list[tuple[str, Any]]],
    is_tool_amnesia_refusal_fn: Callable[..., bool],
    get_stream_flags_cb: Callable[[], tuple[bool, bool, str | None]] | None = None,
) -> AsyncIterator[tuple[str, Any]]:
    state: dict[str, Any] = {
        "final_response": None,
        "provisional_mode": provisional_mode,
        "downstream_emitted": downstream_emitted,
        "post_emission_failure_reason": post_emission_failure_reason,
        "ps_last_text": "",
        "ps_suppress_failures": False,
        "early_aborted_tool_amnesia": False,
        "_state": True,
    }
    stream_ctx = (
        nullcontext()
        if use_ps
        else (
            client.no_hang_scope(enabled=False)
            if hasattr(client, "no_hang_scope")
            else nullcontext()
        )
    )
    with stream_ctx, observe_cleanup_frames(on_observed_identity):
        ps_last_text = ""
        ps_suppress_failures = False
        early_aborted_tool_amnesia = False
        try:
            def _reset_acc_and_filter() -> None:
                nonlocal text_acc, tag_filter
                text_acc = _FieldDeltaAccumulator("text_delta", "text")
                tag_filter = _StreamTagFilter(allowed_tools)
                reset_pre_emission_state_cb()

            if inspect.isawaitable(upstream_iter):
                upstream_iter = await upstream_iter
            async for chunk in upstream_iter:
                state["final_response"] = chunk
                thought_piece = thought_acc.consume(chunk)
                if thought_piece:
                    mark_first_token()
                    if state["provisional_mode"]:
                        provisional_events.append(("thinking", thought_piece))
                    else:
                        state["downstream_emitted"] = True
                        yield ("thinking", thought_piece)
                raw_ps_text = str(getattr(chunk, "text", "") or "") if use_ps else ""
                if use_ps and raw_ps_text:
                    if (
                        not state["downstream_emitted"]
                        and _is_transient_generation_failure(raw_ps_text)
                        and hasattr(tag_filter, "has_pending_valid_tool_batch")
                        and tag_filter.has_pending_valid_tool_batch()
                    ):
                        for ev in handle_tag_events_cb(tag_filter.flush_pending_valid_tool_batch(), check_hold=False):
                            if ev[0] in ("text", "thinking", "tool_use"):
                                state["downstream_emitted"] = True
                                state["provisional_mode"] = False
                            yield ev
                        if get_stream_flags_cb is not None:
                            p_mode, d_emit, post_err = get_stream_flags_cb()
                            state["provisional_mode"] = p_mode
                            state["downstream_emitted"] = d_emit
                            if post_err is not None:
                                state["post_emission_failure_reason"] = post_err
                    if state["downstream_emitted"] and _is_transient_generation_failure(raw_ps_text):
                        ps_suppress_failures = True
                        state["post_emission_failure_reason"] = " ".join(raw_ps_text.split()).strip()[:120]
                        continue
                    if ps_suppress_failures and not _is_transient_generation_failure(raw_ps_text):
                        ps_suppress_failures = False
                        state["post_emission_failure_reason"] = None
                        ps_last_text = ""
                    if ps_suppress_failures:
                        continue
                    ps_last_text = update_ps_last_text(
                        ps_last_text=ps_last_text,
                        raw_ps_text=raw_ps_text,
                        downstream_emitted=state["downstream_emitted"],
                        reset_callback=_reset_acc_and_filter,
                    )
                text_piece = text_acc.consume(chunk)
                if text_piece:
                    prev_tools = len(tool_calls)
                    for ev in handle_tag_events_cb(tag_filter.feed(text_piece), check_hold=True):
                        if ev[0] in ("text", "thinking", "tool_use"):
                            state["downstream_emitted"] = True
                            state["provisional_mode"] = False
                        yield ev
                    if get_stream_flags_cb is not None:
                        p_mode, d_emit, post_err = get_stream_flags_cb()
                        state["provisional_mode"] = p_mode
                        state["downstream_emitted"] = d_emit
                        if post_err is not None:
                            state["post_emission_failure_reason"] = post_err
                    if len(tool_calls) > prev_tools:
                        state["downstream_emitted"] = True
                        state["provisional_mode"] = False
                if (
                    state["provisional_mode"]
                    and allowed_tools
                    and not tool_calls
                    and not state["downstream_emitted"]
                    and canned_refusal_retries < 2
                    and not tag_filter.has_pending_tool_call()
                ):
                    raw_lower = text_acc.text.lower()
                    provisional_text = "".join(visible_text_parts)
                    if (
                        "<tool_call" not in raw_lower
                        and "[tool_call" not in raw_lower
                        and is_tool_amnesia_refusal_fn(
                            provisional_text,
                            allowed_tools=allowed_tools,
                        )
                    ):
                        early_aborted_tool_amnesia = True
                        break
        finally:
            if early_aborted_tool_amnesia:
                close_fn = getattr(upstream_iter, "aclose", None)
                if callable(close_fn):
                    with suppress(Exception):
                        await asyncio.wait_for(close_fn(), timeout=2.0)
    state["ps_last_text"] = ps_last_text
    state["ps_suppress_failures"] = ps_suppress_failures
    state["early_aborted_tool_amnesia"] = early_aborted_tool_amnesia
    state["tag_filter"] = tag_filter
    state["text_acc"] = text_acc
    yield ("__stream_state__", state)


async def evaluate_post_stream_sticky_state(
    *,
    post_emission_failure_reason: str | None,
    use_ps: bool,
    limiter: Any,
    serialized_ps_models: AbstractSet[str],
    endpoint: str,
    model: str,
    tool_calls: list[dict[str, Any]],
    candidate_visible: str,
    allowed_tools: set[str],
    is_tool_amnesia_refusal_fn: Callable[..., bool],
    chat: Any,
    active_chat: Any,
    final_response: Any,
    prev_cid: str | None,
    existing_meta: tuple[str, ...] | None,
    observed_cids: list[str],
    store: Any,
    cleanup_lease: Any,
    flush_provisional_fn: Callable[[], list[tuple[str, Any]]],
    discard_chat_fn: Callable[[Any, Any], Any],
    logger: logging.Logger,
) -> tuple[list[tuple[str, Any]], list[str], str | None, tuple[str, ...] | None]:
    if post_emission_failure_reason is not None:
        logger.warning(
            "Suppressed post-emission upstream generation failure; evicting sticky chat endpoint=%s model=%s tool_calls=%d reason=%r",
            endpoint,
            model,
            len(tool_calls),
            post_emission_failure_reason,
        )
        await discard_chat_fn(active_chat, final_response)
        return [], [], None, None
    if use_ps:
        limiter.note_process_session_success(model)
        if model in serialized_ps_models and not os.environ.get("PYTEST_CURRENT_TEST"):
            limiter.note_process_session_heavy_pace()
    flushed_events = list(flush_provisional_fn())
    chat_meta = (
        getattr(final_response, "metadata", None)
        if use_ps
        else (getattr(chat, "metadata", None) or getattr(final_response, "metadata", None))
    )
    late_tool_amnesia = (
        bool(allowed_tools)
        and not tool_calls
        and is_tool_amnesia_refusal_fn(
            candidate_visible,
            allowed_tools=allowed_tools,
            scan_full=True,
        )
    )
    if (
        _has_unquoted_native_notebook_url(candidate_visible)
        or _is_native_action_card_reply(candidate_visible)
        or late_tool_amnesia
    ):
        logger.warning(
            "Evicting sticky chat after native Gemini leak or late tool amnesia endpoint=%s model=%s late_amnesia=%s",
            endpoint,
            model,
            late_tool_amnesia,
        )
        await discard_chat_fn(active_chat, final_response)
        if prev_cid:
            evict_target = prev_cid
            prev_cid = None
            existing_meta = None
            await store.evict_chat(evict_target)
        return flushed_events, [], prev_cid, existing_meta
    return flushed_events, _normalize_chat_metadata(chat_meta), prev_cid, existing_meta


def apply_exception_outcome(
    *,
    outcome: dict[str, Any],
    client: Any,
    prev_cid: str | None,
    existing_meta: tuple[str, ...] | None,
    observed_cids: list[str],
    active_chat: Any,
    final_response: Any,
    completed_failure_retries: int,
    continuation_retried: bool,
    stability_retried: bool,
    code_1095_retries: int,
    auth_refreshed: bool,
    last_retry_reason: str | None,
) -> dict[str, Any]:
    action = outcome["action"]
    if action == "raise_scope_changed":
        return {
            "action": "raise_scope_changed",
            "attachment_scope_changed": True,
            "error": outcome["error"],
        }
    if action == "break_post_tool":
        if outcome.get("evicted_prev_cid"):
            prev_cid = None
            existing_meta = None
        return {
            "action": "break_post_tool",
            "client": outcome["client"],
            "attachment_scope_changed": outcome["attachment_scope_changed"],
            "prev_cid": prev_cid,
            "existing_meta": existing_meta,
            "observed_meta": outcome["observed_meta"],
            "retry_requested": outcome["retry_requested"],
        }
    if action == "retry":
        if "client" in outcome:
            client = outcome["client"]
        if outcome.get("continuation_retried"):
            continuation_retried = True
        if "completed_failure_retries" in outcome:
            completed_failure_retries = outcome["completed_failure_retries"]
        if "code_1095_retries" in outcome:
            code_1095_retries = outcome["code_1095_retries"]
        if "stability_retried" in outcome:
            stability_retried = outcome["stability_retried"]
        if outcome.get("auth_refreshed"):
            auth_refreshed = True
        if "last_retry_reason" in outcome:
            last_retry_reason = outcome["last_retry_reason"]
        for cid_item in outcome.get("extra_cids", ()):
            if cid_item not in observed_cids:
                observed_cids.append(cid_item)
        if outcome.get("clear_chat_and_resp"):
            active_chat = None
            final_response = None
        return {
            "action": "retry",
            "client": client,
            "active_chat": active_chat,
            "final_response": final_response,
            "completed_failure_retries": completed_failure_retries,
            "continuation_retried": continuation_retried,
            "stability_retried": stability_retried,
            "code_1095_retries": code_1095_retries,
            "auth_refreshed": auth_refreshed,
            "last_retry_reason": last_retry_reason,
            "retry_delay": outcome.get("retry_delay", 0.0),
            "retry_requested": True,
            "retry_fresh": outcome.get("retry_fresh", False),
        }
    return {"action": action}


