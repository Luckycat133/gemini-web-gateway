"""Attempt-state, provisional-buffer, and tag-event helpers for stream execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .stream_filter import (
    _FieldDeltaAccumulator,
    _StreamTagFilter,
    _should_hold_provisional_buffer,
    _strip_transient_generation_failure_suffix,
)
from .stream_helpers import (
    flush_provisional_events,
    record_emitted_text,
    record_emitted_tool,
)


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
    # Mirror of canned_refusal_retries kept for telemetry/record_and_log_outcome reporting.
    canned_refusal_retry_count: int = 0
    last_retry_reason: str | None = None

    def total_retry_count(self) -> int:
        """Return total retries performed across all retry categories."""
        return (
            self.canned_refusal_retries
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
    text_acc: _FieldDeltaAccumulator = field(
        default_factory=lambda: _FieldDeltaAccumulator("text_delta", "text")
    )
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
