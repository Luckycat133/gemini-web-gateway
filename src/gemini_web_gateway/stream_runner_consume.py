"""Upstream stream consumption, post-stream sticky evaluation, and exception outcome application."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Set as AbstractSet
from contextlib import nullcontext, suppress
import inspect
import logging
import os
import re
from typing import Any

from gemini_web_core.services.cleanup_scope import observe_cleanup_frames

from .bard_errors import extract_stream_abort_ids, schedule_abort_generation
from .protocol import _normalize_chat_metadata
from .stream_filter import (
    _FieldDeltaAccumulator,
    _StreamTagFilter,
    _has_unquoted_native_notebook_url,
    _is_native_action_card_reply,
    _is_transient_generation_failure,
)
from .stream_helpers import update_ps_last_text

_FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_UNCLOSED_FENCE_RE = re.compile(r"```.*\Z", re.DOTALL)


def _strip_inline_code_spans(text: str) -> str:
    """Remove properly paired single-line inline backtick spans from left to right."""
    if "`" not in text:
        return text
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] != "`":
            next_tick = text.find("`", i)
            if next_tick < 0:
                out.append(text[i:])
                break
            out.append(text[i:next_tick])
            i = next_tick
            continue
        j = i
        while j < n and text[j] == "`":
            j += 1
        tick_len = j - i
        line_end = text.find("\n", j)
        search_end = n if line_end < 0 else line_end
        k, closed_at = j, -1
        while k < search_end:
            pos = text.find("`", k, search_end)
            if pos < 0:
                break
            end_run = pos
            while end_run < search_end and text[end_run] == "`":
                end_run += 1
            if end_run - pos == tick_len:
                closed_at = end_run
                break
            k = end_run
        if closed_at >= 0:
            out.append(" ")
            i = closed_at
        else:
            out.append(text[i:j])
            i = j
    return "".join(out)


def _has_unquoted_tool_call_marker(text: str) -> bool:
    """Return True when text contains an unquoted, unfenced <tool_call / [tool_call marker."""
    if not text:
        return False
    lower = text.lower()
    if "<tool_call" not in lower and "[tool_call" not in lower:
        return False
    cleaned = _FENCED_BLOCK_RE.sub(" ", text)
    cleaned = _UNCLOSED_FENCE_RE.sub(" ", cleaned)
    cleaned = _strip_inline_code_spans(cleaned)
    cleaned_lower = cleaned.lower()
    return "<tool_call" in cleaned_lower or "[tool_call" in cleaned_lower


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
        else (client.no_hang_scope(enabled=False) if hasattr(client, "no_hang_scope") else nullcontext())
    )
    with stream_ctx, observe_cleanup_frames(on_observed_identity):
        ps_last_text = ""
        ps_suppress_failures = False
        early_aborted_tool_amnesia = False
        cancelled_mid_stream = False
        try:

            def _reset_acc_and_filter() -> None:
                nonlocal text_acc, tag_filter
                text_acc = _FieldDeltaAccumulator("text_delta", "text")
                tag_filter = _StreamTagFilter(allowed_tools)
                reset_pre_emission_state_cb()

            def _sync_flags() -> None:
                if get_stream_flags_cb is not None:
                    p_mode, d_emit, post_err = get_stream_flags_cb()
                    state["provisional_mode"] = p_mode
                    state["downstream_emitted"] = d_emit
                    if post_err is not None:
                        state["post_emission_failure_reason"] = post_err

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
                        _sync_flags()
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
                    _sync_flags()
                    if len(tool_calls) > prev_tools:
                        state["downstream_emitted"] = True
                        state["provisional_mode"] = False
                if (
                    state["provisional_mode"]
                    and allowed_tools
                    and not tool_calls
                    and not state["downstream_emitted"]
                    and canned_refusal_retries < 3
                    and not tag_filter.has_pending_tool_call()
                ):
                    provisional_text = "".join(visible_text_parts)
                    if not _has_unquoted_tool_call_marker(text_acc.text) and is_tool_amnesia_refusal_fn(
                        provisional_text,
                        allowed_tools=allowed_tools,
                    ):
                        early_aborted_tool_amnesia = True
                        break
        except asyncio.CancelledError:
            cancelled_mid_stream = True
            raise
        finally:
            if early_aborted_tool_amnesia or cancelled_mid_stream:
                abort_cid, abort_rid = extract_stream_abort_ids(state.get("final_response"))
                schedule_abort_generation(client, chat_id=abort_cid, response_id=abort_rid)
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
