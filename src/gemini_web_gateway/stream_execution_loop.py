"""Chunk consumption and post-chunk image/failure helpers for stream_execution."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import nullcontext, suppress
from pathlib import Path
from typing import Any

from gemini_web_core.services.cleanup_scope import observe_cleanup_frames
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentScopeChanged,
    extract_process_session_continuation,
)

from .bard_errors import extract_stream_abort_ids, schedule_abort_generation
from .concurrency import (
    _ChatRetriesPaused,
    _ChatUpstreamError,
)
from .protocol import (
    _format_images_markdown,
    _inline_prompt_max_bytes,
    _materialize_attachments,
    _save_generated_images,
)
from .routes_gateway import _ps_max_prompt_bytes, _temporary_chat_enabled
from .stream_execution_attempts import (
    append_formatted_images_to_attempt,
    discard_attempt_chat,
)
from .stream_execution_helpers import (
    AttemptStreamState,
    StreamExecutionState,
    handle_tag_events,
)
from .stream_filter import (
    _is_tool_amnesia_refusal,
    _is_transient_generation_failure,
)
from .stream_helpers import (
    apply_tool_amnesia_retry_anchor,
    build_upstream_stream,
    collect_cleanup_targets,
    prepare_attempt_prompt_and_attachments,
    record_and_log_outcome,
    update_ps_last_text,
)
from .stream_runner_consume import _has_unquoted_tool_call_marker
from .telemetry import GatewayTelemetry, RequestRecord
import time


def compute_execution_inline_budget(
    *,
    model: str,
    resolve_hook: Callable[[str, Any], Any],
) -> int:
    """Compute inline prompt byte budget for stream_execution."""
    ps_enabled_fn = resolve_hook("process_session_enabled", lambda: False)
    ps_models_fn = resolve_hook("process_session_models", frozenset)
    inline_budget = _inline_prompt_max_bytes()
    ps_budget = _ps_max_prompt_bytes()
    if ps_budget > 0 and ps_enabled_fn() and model in ps_models_fn():
        inline_budget = min(inline_budget, ps_budget)
    return inline_budget


async def prepare_execution_attempt_inputs(
    *,
    prompt_text: str,
    latest_user_text: str,
    latest_user_goal: str,
    tools_bridge: str,
    inline_budget: int,
    allowed_tools: set[str],
    existing_meta: tuple[str, ...] | None,
    temp_dir: str,
    attach_msgs: list[Any],
    last_retry_reason: str | None,
    resolve_hook: Callable[[str, Any], Any],
    retry_attempt: int = 1,
) -> tuple[str, list[Any], bool, Path | None]:
    """Materialize attempt prompt/attachments and append tool-amnesia anchor when retrying."""
    attempt_prompt, file_paths, used_spilled_file, ctx_temp_dir = await prepare_attempt_prompt_and_attachments(
        prompt_text=prompt_text,
        latest_user_text=latest_user_text,
        latest_user_goal=latest_user_goal,
        tools_bridge=tools_bridge,
        inline_budget=inline_budget,
        allowed_tools=allowed_tools,
        existing_meta=existing_meta,
        temp_dir=temp_dir,
        attach_msgs=attach_msgs,
        materialize_fn=resolve_hook("_materialize_attachments", _materialize_attachments),
    )
    if last_retry_reason == "tool_amnesia" and allowed_tools:
        attempt_prompt = apply_tool_amnesia_retry_anchor(attempt_prompt, allowed_tools, attempt=retry_attempt)
    return attempt_prompt, file_paths, used_spilled_file, ctx_temp_dir


async def prepare_slot_upstream_stream(
    *,
    slot_id: int,
    client: Any,
    limiter: Any,
    exec_state: StreamExecutionState,
    cleanup_lease: Any,
    acct_key_fn: Callable[[], Any],
    can_ps_fn: Callable[..., bool],
    use_ps_hint: bool,
    attempt_prompt: str,
    attempt_prompt_bytes: int,
    file_paths: list[Any],
    model: str,
    thinking_level: str,
    existing_meta: tuple[str, ...] | None,
    one_shot: bool,
    temporary_chat: bool | None,
    upstream_timeout: float,
    total_retry_budget_default: Callable[[float], float],
    resolve_hook: Callable[[str, Any], Any],
) -> tuple[Any, bool, bool, Any, Any]:
    """Verify slot readiness/account scope and build the upstream stream iterator."""
    if exec_state.slot_acquired_at is None:
        exec_state.slot_acquired_at = time.monotonic()
    if not getattr(client, "_running", True):
        client = await limiter.acquire_slot_client(slot_id)
    if exec_state.completed_failure_error is not None and acct_key_fn() != cleanup_lease.owner:
        raise ProcessSessionAttachmentScopeChanged("Chat account changed before retrying a completed failure.")
    if exec_state.completed_failure_error is not None and limiter.is_process_session_cooling_down(model):
        raise _ChatRetriesPaused(exec_state.completed_failure_error, model, exec_state.completed_failure_retries)
    use_ps = can_ps_fn(client, model, thinking_level, file_paths, existing_meta, prompt_bytes=attempt_prompt_bytes)
    if use_ps_hint and not use_ps:
        raise _ChatUpstreamError("Native Chat became unavailable before dispatch.")
    temp_enabled = resolve_hook("_temporary_chat_enabled", _temporary_chat_enabled)
    temporary_turn = bool(temporary_chat if temporary_chat is not None else (one_shot or temp_enabled()))
    chat, upstream_iter = build_upstream_stream(
        use_ps=use_ps,
        client=client,
        attempt_prompt=attempt_prompt,
        file_paths=file_paths,
        model=model,
        thinking_level=thinking_level,
        temporary_turn=temporary_turn,
        existing_meta=existing_meta,
        upstream_timeout=upstream_timeout,
        completed_failure_retries=exec_state.completed_failure_retries,
        slot_acquired_at=exec_state.slot_acquired_at,
        retry_budget_fn=resolve_hook("_total_retry_budget_seconds", total_retry_budget_default),
        stream_ps_fn=resolve_hook("_stream_process_session", None),
        extract_continuation_fn=extract_process_session_continuation,
        now=time.monotonic(),
    )
    return client, use_ps, temporary_turn, chat, upstream_iter


def emit_execution_outcome(
    *,
    telemetry: GatewayTelemetry | None,
    telemetry_state: dict[str, Any],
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
    exec_state: StreamExecutionState,
    slow_wait_ms: int,
    slow_elapsed_ms: int,
    full_visible: str = "",
    error: BaseException | None = None,
    cancelled: bool = False,
) -> None:
    """Delegate telemetry recording and structured logging for stream_execution."""
    record_and_log_outcome(
        telemetry=telemetry,
        telemetry_state=telemetry_state,
        request_record_cls=RequestRecord,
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
        slot_acquired_at=exec_state.slot_acquired_at,
        retry_count=exec_state.total_retry_count(),
        last_retry_reason=exec_state.last_retry_reason,
        tool_amnesia_retries=exec_state.tool_amnesia_retry_count,
        canned_refusal_retries=exec_state.canned_refusal_retries,
        slow_wait_ms=slow_wait_ms,
        slow_elapsed_ms=slow_elapsed_ms,
        full_visible=full_visible,
        error=error,
        cancelled=cancelled,
    )


async def consume_execution_chunks(
    *,
    upstream_iter: Any,
    client: Any,
    use_ps: bool,
    attempt_state: AttemptStreamState,
    allowed_tools: set[str],
    allow_early_abort: bool,
    on_observed_identity: Callable[[Any], None],
) -> AsyncGenerator[tuple[str, Any], None]:
    """Consume upstream_iter chunks, yielding normalized stream events and a final '__consumed__' state."""
    final_response: Any = None
    early_aborted_tool_amnesia = False
    stream_ctx = (
        nullcontext()
        if use_ps
        else (client.no_hang_scope(enabled=False) if hasattr(client, "no_hang_scope") else nullcontext())
    )
    with stream_ctx, observe_cleanup_frames(on_observed_identity):
        ps_last_text = ""
        ps_suppress_failures = False
        cancelled_mid_stream = False
        try:
            async for chunk in upstream_iter:
                final_response = chunk
                thought_piece = attempt_state.thought_acc.consume(chunk)
                if thought_piece:
                    if attempt_state.provisional_mode:
                        attempt_state.provisional_events.append(("thinking", thought_piece))
                    else:
                        attempt_state.downstream_emitted = True
                        yield ("thinking", thought_piece)
                raw_ps_text = str(getattr(chunk, "text", "") or "") if use_ps else ""
                if use_ps and raw_ps_text:
                    if attempt_state.downstream_emitted and _is_transient_generation_failure(raw_ps_text):
                        ps_suppress_failures = True
                        attempt_state.post_emission_failure_reason = " ".join(raw_ps_text.split()).strip()[:120]
                        continue
                    if ps_suppress_failures and not _is_transient_generation_failure(raw_ps_text):
                        ps_suppress_failures = False
                        attempt_state.post_emission_failure_reason = None
                        ps_last_text = ""
                    if ps_suppress_failures:
                        continue
                    ps_last_text = update_ps_last_text(
                        ps_last_text=ps_last_text,
                        raw_ps_text=raw_ps_text,
                        downstream_emitted=attempt_state.downstream_emitted,
                        reset_callback=attempt_state.reset_pre_emission_state,
                    )
                text_piece = attempt_state.text_acc.consume(chunk)
                if text_piece:
                    for ev in handle_tag_events(
                        attempt_state, attempt_state.tag_filter.feed(text_piece), check_hold=True
                    ):
                        yield ev
                if (
                    attempt_state.provisional_mode
                    and allowed_tools
                    and not attempt_state.tool_calls
                    and not attempt_state.downstream_emitted
                    and allow_early_abort
                    and not attempt_state.tag_filter.has_pending_tool_call()
                ):
                    provisional_text = "".join(attempt_state.visible_text_parts)
                    if not _has_unquoted_tool_call_marker(attempt_state.text_acc.text) and _is_tool_amnesia_refusal(
                        provisional_text, allowed_tools=allowed_tools
                    ):
                        early_aborted_tool_amnesia = True
                        break
        except asyncio.CancelledError:
            cancelled_mid_stream = True
            raise
        finally:
            if early_aborted_tool_amnesia or cancelled_mid_stream:
                abort_cid, abort_rid = extract_stream_abort_ids(final_response)
                schedule_abort_generation(client, chat_id=abort_cid, response_id=abort_rid)
            if early_aborted_tool_amnesia:
                close_fn = getattr(upstream_iter, "aclose", None)
                if callable(close_fn):
                    with suppress(Exception):
                        await asyncio.wait_for(close_fn(), timeout=2.0)

    yield ("__consumed__", (final_response, early_aborted_tool_amnesia))


async def finalize_attempt_output(
    *,
    attempt_state: AttemptStreamState,
    final_response: Any,
    client: Any,
    media_dir: Path,
    base_url: str,
    resolve_hook: Callable[[str, Any], Any],
) -> tuple[list[tuple[str, Any]], list[dict[str, str]]]:
    """Finalize remaining buffered tags and materialize generated image markdown events."""
    events: list[tuple[str, Any]] = list(
        handle_tag_events(attempt_state, attempt_state.tag_filter.finalize(), check_hold=False)
    )
    save_images_fn = resolve_hook("_save_generated_images", _save_generated_images)
    saved_images = await save_images_fn(final_response, client, media_dir, base_url)
    attempt_state.saved_images = saved_images
    img_md = _format_images_markdown(saved_images)
    if img_md:
        events.extend(append_formatted_images_to_attempt(attempt_state, img_md))
    return events, saved_images


async def apply_execution_failure_retry(
    *,
    exec_state: StreamExecutionState,
    failure_decision: Any,
    candidate_visible: str,
    active_chat: Any,
    final_response: Any,
    observed_cids: list[str],
    prev_cid: str | None,
    existing_meta: tuple[str, ...] | None,
    store: Any,
    cleanup_lease: Any,
) -> tuple[float, str | None, tuple[str, ...] | None]:
    """Record completed-attempt failure retry counters and discard attempt chat state."""
    if failure_decision.retry_kind == "completed_failure":
        exec_state.completed_failure_error = candidate_visible
        exec_state.completed_failure_retries += 1
    elif failure_decision.retry_kind == "tool_amnesia":
        exec_state.tool_amnesia_retry_count += 1
    else:
        exec_state.canned_refusal_retries += 1
    exec_state.last_retry_reason = failure_decision.retry_reason
    retry_delay = float(failure_decision.retry_delay)
    prev_cid, existing_meta = await discard_attempt_chat(
        chat_obj=active_chat,
        resp_obj=final_response,
        observed_cids=observed_cids,
        prev_cid=prev_cid,
        existing_meta=existing_meta,
        store=store,
        cleanup_lease=cleanup_lease,
    )
    return retry_delay, prev_cid, existing_meta


async def release_execution_resources(
    *,
    reservation_consumed: bool,
    limiter: Any,
    ticket_id: Any,
    recorded: bool,
    exec_state: StreamExecutionState,
    prev_cid: str | None,
    existing_meta: tuple[str, ...] | None,
    observed_cids: list[str],
    active_chat: Any,
    final_response: Any,
    cleanup_lease: Any,
) -> None:
    """Cancel unused slot reservation and release cleanup lease targets."""
    if not reservation_consumed:
        limiter.cancel_reservation(ticket_id)
    cleanup_targets = collect_cleanup_targets(
        recorded=recorded,
        attachment_scope_changed=exec_state.attachment_scope_changed,
        generation_uncertain=exec_state.generation_uncertain,
        prev_cid=prev_cid,
        existing_meta=existing_meta,
        observed_cids=observed_cids,
        active_chat=active_chat,
        final_response=final_response,
        cleanup_lease=cleanup_lease,
    )
    await cleanup_lease.release(cleanup=cleanup_targets)
