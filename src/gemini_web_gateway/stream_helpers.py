"""Cohesive helpers extracted from stream_runner for prompt assembly, streaming, telemetry, and cleanup."""

from __future__ import annotations

from .stream_outcome import (
    CompletedFailureDecision,
    apply_tool_amnesia_retry_anchor,
    build_assistant_blocks,
    build_done_payload,
    collect_cleanup_targets,
    evaluate_completed_attempt_failure,
    finalize_sticky_session,
    format_tool_amnesia_retry_anchor,
    log_request_outcome,
    record_and_log_outcome,
    record_stream_telemetry,
)
from .stream_prompt_prep import (
    build_upstream_stream,
    flush_provisional_events,
    prepare_attempt_prompt_and_attachments,
    prepare_sticky_prompt,
    record_emitted_text,
    record_emitted_tool,
    update_ps_last_text,
)

__all__ = [
    "CompletedFailureDecision",
    "apply_tool_amnesia_retry_anchor",
    "build_assistant_blocks",
    "build_done_payload",
    "build_upstream_stream",
    "collect_cleanup_targets",
    "evaluate_completed_attempt_failure",
    "finalize_sticky_session",
    "flush_provisional_events",
    "format_tool_amnesia_retry_anchor",
    "log_request_outcome",
    "prepare_attempt_prompt_and_attachments",
    "prepare_sticky_prompt",
    "record_and_log_outcome",
    "record_emitted_text",
    "record_emitted_tool",
    "record_stream_telemetry",
    "update_ps_last_text",
]
