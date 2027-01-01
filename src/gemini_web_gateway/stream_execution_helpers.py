"""Attempt-state, provisional-buffer, tag-event, and post-stream helpers for stream execution."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
import logging
from typing import Any

from gemini_web_core.client_wrapper import schedule_remote_chat_cleanup
from gemini_web_core.constants import is_generation_failure_reply
from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError
from gemini_web_core.utils import extract_remote_chat_id

from .protocol import _normalize_chat_metadata
from .refusal_detector import (
    _has_unquoted_native_notebook_url,
    _is_native_action_card_reply,
)
from .stream_filter import (
    _FieldDeltaAccumulator,
    _StreamTagFilter,
    _is_transient_generation_failure,
    _should_hold_provisional_buffer,
    _strip_transient_generation_failure_suffix,
)
from .stream_helpers import (
    build_done_payload,
    finalize_sticky_session,
    flush_provisional_events,
    record_emitted_text,
    record_emitted_tool,
)

logger = logging.getLogger(__name__)


@dataclass
class StreamExecutionState:
    """Execution-wide counters and flags across retry attempts."""

    slot_acquired_at: float | None = None
    observed_cids: list[str] = field(default_factory=list)
    active_chat: Any = None
    final_response: Any = None
    observed_meta: list[str] = field(default_factory=list)
    recorded: bool = False
    downstream_emitted: bool = False
    auth_refreshed: bool = False
    continuation_retried: bool = False
    stability_retried: bool = False
    code_1095_retries: int = 0
    used_process_session: bool = False
    used_temporary: bool = False
    used_spilled_file: bool = False
    reservation_consumed: bool = False
    attachment_scope_changed: bool = False
    generation_uncertain: bool = False
    completed_failure_error: str | None = None
    completed_failure_retries: int = 0
    canned_refusal_retries: int = 0
    tool_amnesia_retry_count: int = 0
    last_retry_reason: str | None = None

    def total_retry_count(self) -> int:
        """Return total retries performed across all retry categories."""
        return (
            self.canned_refusal_retries
            + self.tool_amnesia_retry_count
            + self.completed_failure_retries
            + self.code_1095_retries
            + (1 if self.continuation_retried else 0)
            + (1 if self.stability_retried else 0)
            + (1 if self.auth_refreshed else 0)
        )


@dataclass
class AttemptStreamState:
    """Per-attempt stream accumulators and provisional-emission state."""

    allowed_tools: set[str]
    downstream_emitted: bool
    text_acc: _FieldDeltaAccumulator = field(default_factory=lambda: _FieldDeltaAccumulator("text_delta", "text"))
    thought_acc: _FieldDeltaAccumulator = field(
        default_factory=lambda: _FieldDeltaAccumulator("thoughts_delta", "thoughts")
    )
    tag_filter: _StreamTagFilter = field(init=False)
    visible_text_parts: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    emitted_blocks: list[dict[str, Any]] = field(default_factory=list)
    saved_images: list[dict[str, str]] = field(default_factory=list)
    provisional_mode: bool = field(init=False)
    provisional_events: list[tuple[str, Any]] = field(default_factory=list)
    post_emission_failure_reason: str | None = None

    def __post_init__(self) -> None:
        self.tag_filter = _StreamTagFilter(self.allowed_tools)
        self.provisional_mode = not self.downstream_emitted

    def reset_pre_emission_state(self) -> None:
        """Reset pre-emission buffers while keeping any provisional thinking frames."""
        self.text_acc = _FieldDeltaAccumulator("text_delta", "text")
        self.tag_filter = _StreamTagFilter(self.allowed_tools)
        self.visible_text_parts.clear()
        self.tool_calls.clear()
        self.emitted_blocks.clear()
        self.provisional_events = [ev for ev in self.provisional_events if ev[0] == "thinking"]


def flush_provisional_buffer(
    attempt: AttemptStreamState,
    *,
    drop_transient_error_text: bool = False,
) -> list[tuple[str, Any]]:
    """Flush buffered provisional events and mark downstream emission."""
    attempt.provisional_mode = False
    flushed = flush_provisional_events(
        attempt.provisional_events,
        attempt.visible_text_parts,
        attempt.emitted_blocks,
        drop_transient_error_text=drop_transient_error_text,
    )
    if flushed:
        attempt.downstream_emitted = True
    return flushed


def handle_tag_events(
    attempt: AttemptStreamState,
    events: list[tuple[str, Any]],
    *,
    check_hold: bool,
) -> list[tuple[str, Any]]:
    """Process parsed tag events into emitted stream tuples and updated attempt state."""
    emitted: list[tuple[str, Any]] = []
    for ev_kind, ev_payload in events:
        if ev_kind == "text":
            piece_str = str(ev_payload)
            if attempt.downstream_emitted:
                cleaned_piece, stripped_err = _strip_transient_generation_failure_suffix(piece_str)
                if stripped_err is not None:
                    attempt.post_emission_failure_reason = stripped_err[:120]
                    piece_str = cleaned_piece
                    if not piece_str:
                        continue
            attempt.visible_text_parts.append(piece_str)
            record_emitted_text(attempt.emitted_blocks, piece_str)
            if attempt.provisional_mode:
                attempt.provisional_events.append((ev_kind, piece_str))
                if check_hold and not _should_hold_provisional_buffer(
                    "".join(attempt.visible_text_parts),
                    has_tools=bool(attempt.allowed_tools),
                    allowed_tools=attempt.allowed_tools,
                ):
                    emitted.extend(flush_provisional_buffer(attempt))
            else:
                attempt.downstream_emitted = True
                emitted.append((ev_kind, piece_str))
        elif ev_kind == "tool_use":
            if attempt.provisional_mode:
                emitted.extend(flush_provisional_buffer(attempt, drop_transient_error_text=True))
            attempt.tool_calls.append(ev_payload)
            record_emitted_tool(attempt.emitted_blocks, ev_payload)
            attempt.downstream_emitted = True
            emitted.append((ev_kind, ev_payload))
    return emitted


async def retain_uncertain_execution(
    *,
    error: BaseException,
    exec_state: StreamExecutionState,
    store: Any,
    model: str,
    thinking_level: str,
    system_hash: str,
    fingerprints: list[str],
    cleanup_lease: Any,
    resolve_hook: Callable[[str, Any], Any],
) -> None:
    """Fence uncertain requests and retain observed/leased chat IDs."""
    exec_state.generation_uncertain = True
    await store.retain_uncertain_request(
        model=model,
        thinking_level=thinking_level,
        system_hash=system_hash,
        fingerprints=fingerprints,
        error=str(error) or "The original accepted Chat turn has no verified outcome.",
    )
    error_cid = getattr(error, "process_session_cid", None)
    if isinstance(error_cid, str) and error_cid.startswith("c_") and error_cid not in exec_state.observed_cids:
        exec_state.observed_cids.append(error_cid)
    schedule_fn = resolve_hook("schedule_remote_chat_cleanup", schedule_remote_chat_cleanup)
    for uncertain_cid in set(exec_state.observed_cids) | cleanup_lease.cids:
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


def observe_execution_identity(
    obj: Any,
    *,
    exec_state: StreamExecutionState,
    observed_cids: list[str],
    cleanup_lease: Any,
) -> None:
    """Record observed chat IDs onto execution state and pin on the cleanup lease."""
    cand = extract_remote_chat_id(obj)
    if not (isinstance(cand, str) and cand.startswith("c_")):
        raw_cid = getattr(obj, "cid", None)
        if isinstance(raw_cid, str) and raw_cid.startswith("c_"):
            cand = raw_cid
        else:
            return
    if cand not in exec_state.observed_cids:
        exec_state.observed_cids.append(cand)
    if cand not in observed_cids:
        observed_cids.append(cand)
    cleanup_lease.pin(cand)


async def evaluate_post_stream_execution(
    *,
    attempt_state: AttemptStreamState,
    use_ps: bool,
    limiter: Any,
    endpoint: str,
    model: str,
    candidate_visible: str,
    chat: Any,
    active_chat: Any,
    final_response: Any,
    observed_cids: list[str],
    prev_cid: str | None,
    existing_meta: tuple[str, ...] | None,
    store: Any,
    cleanup_lease: Any,
    discard_fn: Callable[..., Any],
) -> tuple[list[tuple[str, Any]], list[str], str | None, tuple[str, ...] | None]:
    """Flush provisional events and decide sticky metadata retention or eviction."""
    if attempt_state.post_emission_failure_reason is not None:
        logger.warning(
            "Suppressed post-emission upstream generation failure; evicting sticky chat endpoint=%s model=%s tool_calls=%d reason=%r",
            endpoint,
            model,
            len(attempt_state.tool_calls),
            attempt_state.post_emission_failure_reason,
        )
        prev_cid, existing_meta = await discard_fn(
            chat_obj=active_chat,
            resp_obj=final_response,
            observed_cids=observed_cids,
            prev_cid=prev_cid,
            existing_meta=existing_meta,
            store=store,
            cleanup_lease=cleanup_lease,
        )
        return [], [], prev_cid, existing_meta
    if use_ps:
        limiter.note_process_session_success(model)
    flushed = flush_provisional_buffer(attempt_state)
    chat_meta = (
        getattr(final_response, "metadata", None)
        if use_ps
        else (getattr(chat, "metadata", None) or getattr(final_response, "metadata", None))
    )
    if _has_unquoted_native_notebook_url(candidate_visible) or _is_native_action_card_reply(candidate_visible):
        logger.warning(
            "Evicting sticky chat after native Gemini extension/NotebookLM leak endpoint=%s model=%s",
            endpoint,
            model,
        )
        prev_cid, existing_meta = await discard_fn(
            chat_obj=active_chat,
            resp_obj=final_response,
            observed_cids=observed_cids,
            prev_cid=prev_cid,
            existing_meta=existing_meta,
            store=store,
            cleanup_lease=cleanup_lease,
        )
        return flushed, [], prev_cid, existing_meta
    return flushed, _normalize_chat_metadata(chat_meta), prev_cid, existing_meta


async def finalize_execution_stream(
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
    visible_text_parts: list[str],
    tool_calls: list[dict[str, Any]],
    emitted_blocks: list[dict[str, Any]],
    saved_images: list[dict[str, str]],
    thought_text: str,
    used_spilled_file: bool,
    prev_cid: str | None,
    store: Any,
    cleanup_lease: Any,
    resolve_hook: Callable[[str, Any], Any],
    record_outcome_fn: Callable[..., None],
) -> tuple[str | None, bool, dict[str, Any]]:
    """Finalize sticky state, record telemetry, and build the 'done' event payload."""
    full_visible = "".join(visible_text_parts).strip()
    gen_fail_fn = resolve_hook("is_generation_failure_reply", is_generation_failure_reply)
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
    )
    record_outcome_fn(full_visible=full_visible)
    return (
        cid,
        recorded,
        build_done_payload(
            cid=cid,
            saved_images=saved_images,
            full_visible=full_visible,
            thinking_text=thought_text,
            tool_calls=tool_calls,
            emitted_blocks=emitted_blocks,
        ),
    )
