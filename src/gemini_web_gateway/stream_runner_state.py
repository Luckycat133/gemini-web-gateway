"""Mutable run-state container and outcome applicators for stream_runner."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import inspect
from pathlib import Path
import time
from typing import Any

from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentScopeChanged,
    extract_process_session_continuation,
)

from .concurrency import (
    _ChatRetriesPaused,
    _ChatUpstreamError,
)
from .protocol import (
    _PreparedMessage,
    _format_images_markdown,
    _save_generated_images,
)
from .routes_gateway import _temporary_chat_enabled
from .stream_helpers import record_emitted_text
from .stream_runner_helpers import (
    _FieldDeltaAccumulator,
    _resolve_hook,
    _stream_process_session,
    _total_retry_budget_seconds,
)


@dataclass
class _StreamRunState:
    """Mutable state shared across retry attempts within one locked stream execution."""

    client: Any
    prev_cid: str | None
    existing_meta: tuple[str, ...] | None
    prompt_text: str
    attach_msgs: list[_PreparedMessage]
    fresh_prompt: str | None
    started: float
    upstream_timeout: float
    inline_budget: int
    slot_acquired_at: float | None = None
    exec_start_mono: float | None = None
    first_token_mono: float | None = None
    thought_acc: _FieldDeltaAccumulator = field(
        default_factory=lambda: _FieldDeltaAccumulator("thoughts_delta", "thoughts")
    )
    visible_text_parts: list[str] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    emitted_blocks: list[dict[str, Any]] = field(default_factory=list)
    saved_images: list[dict[str, str]] = field(default_factory=list)
    final_response: Any = None
    observed_meta: list[str] = field(default_factory=list)
    observed_cids: list[str] = field(default_factory=list)
    active_chat: Any = None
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
    canned_refusal_retry_count: int = 0
    last_retry_reason: str | None = None

    def reset_for_attempt(self) -> None:
        """Reset per-attempt accumulators before launching a new upstream attempt."""
        self.thought_acc = _FieldDeltaAccumulator("thoughts_delta", "thoughts")
        self.visible_text_parts.clear()
        self.tool_calls.clear()
        self.emitted_blocks.clear()
        self.saved_images = []
        self.final_response = None
        self.observed_meta = []
        self.active_chat = None


async def prepare_runner_slot_stream(
    *,
    run: _StreamRunState,
    slot_id: int,
    limiter: Any,
    cleanup_lease: Any,
    acct_key_fn: Callable[[], Any],
    can_ps_fn: Callable[..., bool],
    use_ps_hint: bool,
    attempt_prompt: str,
    attempt_prompt_bytes: int,
    file_paths: list[Any],
    model: str,
    thinking_level: str,
    one_shot: bool,
    temporary_chat: bool | None,
    build_stream_fn: Callable[..., Any],
) -> tuple[bool, Any, Any]:
    """Verify slot readiness/account scope and build the upstream stream iterator for stream_runner."""
    if run.slot_acquired_at is None:
        run.slot_acquired_at = time.monotonic()
    if run.exec_start_mono is None:
        run.exec_start_mono = time.monotonic()
    if not getattr(run.client, "_running", True):
        run.client = await limiter.acquire_slot_client(slot_id)
    if run.completed_failure_error is not None and acct_key_fn() != cleanup_lease.owner:
        raise ProcessSessionAttachmentScopeChanged("Chat account changed before retrying a completed failure.")
    if run.completed_failure_error is not None and limiter.is_process_session_cooling_down(model):
        raise _ChatRetriesPaused(run.completed_failure_error, model, run.completed_failure_retries)
    use_ps = can_ps_fn(
        run.client, model, thinking_level, file_paths, run.existing_meta, prompt_bytes=attempt_prompt_bytes
    )
    if use_ps_hint and not use_ps:
        raise _ChatUpstreamError("Native Chat became unavailable before dispatch.")
    temp_enabled = _resolve_hook("_temporary_chat_enabled", _temporary_chat_enabled)
    temporary_turn = bool(temporary_chat if temporary_chat is not None else (one_shot or temp_enabled()))
    run.used_process_session = use_ps
    run.used_temporary = temporary_turn
    chat, upstream_iter = build_stream_fn(
        use_ps=use_ps,
        client=run.client,
        attempt_prompt=attempt_prompt,
        file_paths=file_paths,
        model=model,
        thinking_level=thinking_level,
        temporary_turn=temporary_turn,
        existing_meta=run.existing_meta,
        upstream_timeout=run.upstream_timeout,
        completed_failure_retries=run.completed_failure_retries,
        slot_acquired_at=run.slot_acquired_at,
        retry_budget_fn=_resolve_hook("_total_retry_budget_seconds", _total_retry_budget_seconds),
        stream_ps_fn=_resolve_hook("_stream_process_session", _stream_process_session),
        extract_continuation_fn=extract_process_session_continuation,
        now=time.monotonic(),
    )
    if inspect.isawaitable(upstream_iter):
        upstream_iter = await upstream_iter
    run.active_chat = chat
    return use_ps, chat, upstream_iter


def sync_consumed_stream_state(
    run: _StreamRunState,
    stream_state: dict[str, Any],
    *,
    provisional_mode: bool,
    tag_filter: Any,
    text_acc: Any,
) -> tuple[bool, str | None, bool, Any, Any]:
    """Copy terminal consume_upstream_stream state back into run and local attempt state."""
    run.final_response = stream_state.get("final_response")
    provisional_mode = bool(stream_state.get("provisional_mode", provisional_mode))
    run.downstream_emitted = bool(stream_state.get("downstream_emitted", run.downstream_emitted))
    post_emission_failure_reason = stream_state.get("post_emission_failure_reason")
    early_aborted_tool_amnesia = bool(stream_state.get("early_aborted_tool_amnesia", False))
    tag_filter = stream_state.get("tag_filter", tag_filter)
    text_acc = stream_state.get("text_acc", text_acc)
    return provisional_mode, post_emission_failure_reason, early_aborted_tool_amnesia, tag_filter, text_acc


async def finalize_runner_attempt_output(
    *,
    run: _StreamRunState,
    tag_filter: Any,
    provisional_mode: bool,
    media_dir: Path,
    base_url: str,
    handle_tag_events_fn: Callable[..., list[tuple[str, Any]]],
    flush_provisional_fn: Callable[[], list[tuple[str, Any]]],
) -> list[tuple[str, Any]]:
    """Finalize remaining buffered tags and materialize generated image markdown events."""
    emitted: list[tuple[str, Any]] = list(handle_tag_events_fn(tag_filter.finalize(), check_hold=False))
    save_images_fn = _resolve_hook("_save_generated_images", _save_generated_images)
    run.saved_images = await save_images_fn(run.final_response, run.client, media_dir, base_url)
    img_md = _format_images_markdown(run.saved_images)
    if img_md:
        if provisional_mode:
            emitted.extend(flush_provisional_fn())
        run.visible_text_parts.append(img_md)
        record_emitted_text(run.emitted_blocks, img_md)
        run.downstream_emitted = True
        emitted.append(("text", img_md))
    return emitted


def apply_failure_decision_to_run(
    run: _StreamRunState,
    failure_decision: Any,
    *,
    candidate_visible: str,
) -> float:
    """Update run retry counters for a completed-attempt failure decision and return backoff delay."""
    if failure_decision.retry_kind == "completed_failure":
        run.completed_failure_error = candidate_visible
        run.completed_failure_retries += 1
    else:
        run.canned_refusal_retries += 1
        if failure_decision.retry_kind == "tool_amnesia":
            run.tool_amnesia_retry_count += 1
        else:
            run.canned_refusal_retry_count += 1
    run.last_retry_reason = failure_decision.retry_reason
    return float(failure_decision.retry_delay)


def apply_exception_outcome_to_run(
    run: _StreamRunState,
    applied: dict[str, Any],
) -> tuple[bool, bool, float]:
    """Apply an evaluated exception outcome dict onto run state; return (retry_requested, retry_fresh, retry_delay)."""
    action = applied["action"]
    if action == "raise_scope_changed":
        run.attachment_scope_changed = applied["attachment_scope_changed"]
        raise applied["error"]
    if action == "break_post_tool":
        run.client = applied["client"]
        run.attachment_scope_changed = applied["attachment_scope_changed"]
        run.prev_cid = applied["prev_cid"]
        run.existing_meta = applied["existing_meta"]
        run.observed_meta = applied["observed_meta"]
        return bool(applied["retry_requested"]), False, 0.0
    if action == "retry":
        run.client = applied["client"]
        run.active_chat = applied["active_chat"]
        run.final_response = applied["final_response"]
        run.completed_failure_retries = applied["completed_failure_retries"]
        run.continuation_retried = applied["continuation_retried"]
        run.stability_retried = applied["stability_retried"]
        run.code_1095_retries = applied["code_1095_retries"]
        run.auth_refreshed = applied["auth_refreshed"]
        run.last_retry_reason = applied["last_retry_reason"]
        return (
            bool(applied["retry_requested"]),
            bool(applied["retry_fresh"]),
            float(applied["retry_delay"]),
        )
    return False, False, 0.0
