"""Attempt-loop, sticky-recovery, and cleanup orchestration for Gemini streams."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from contextlib import nullcontext, suppress
import logging
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

from gemini_web_core.client_wrapper import (
    initialize_client,
    schedule_remote_chat_cleanup,
)
from gemini_web_core.constants import is_generation_failure_reply
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.services.cleanup_scope import observe_cleanup_frames
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentScopeChanged,
    ProcessSessionUncertainError,
    extract_process_session_continuation,
)
from gemini_web_core.services.resilience import try_auto_refresh_auth
from gemini_web_core.utils import extract_remote_chat_id

from .concurrency import (
    _ChatRetriesPaused,
    _ChatUpstreamError,
    _ConcurrencyLimiter,
    _sleep_or_disconnect,
)
from .protocol import (
    _estimate_tokens,
    _format_images_markdown,
    _inline_prompt_max_bytes,
    _materialize_attachments,
    _normalize_chat_metadata,
    _save_generated_images,
)
from .refusal_detector import (
    _has_unquoted_native_notebook_url,
    _is_native_action_card_reply,
)
from .routes_gateway import _ps_max_prompt_bytes, _temporary_chat_enabled
from .sticky_store import StickyChatStore
from .stream_execution_attempts import (
    append_formatted_images_to_attempt,
    discard_attempt_chat,
    handle_attempt_exception,
)
from .stream_execution_helpers import (
    AttemptStreamState,
    StreamExecutionState,
    flush_provisional_buffer,
    handle_tag_events,
)
from .stream_filter import (
    _FieldDeltaAccumulator,
    _is_tool_amnesia_refusal,
    _is_transient_generation_failure,
)
from .stream_helpers import (
    build_done_payload,
    build_upstream_stream,
    collect_cleanup_targets,
    evaluate_completed_attempt_failure,
    finalize_sticky_session,
    format_tool_amnesia_retry_anchor,
    prepare_attempt_prompt_and_attachments,
    record_and_log_outcome,
    update_ps_last_text,
)
from .telemetry import GatewayTelemetry, RequestRecord

logger = logging.getLogger(__name__)


async def run_locked_stream_execution(
    *,
    store: StickyChatStore,
    limiter: _ConcurrencyLimiter,
    cleanup_lease: Any,
    ticket_id: Any,
    endpoint: str,
    model: str,
    thinking_level: str,
    effective_system: str,
    system_hash: str,
    fingerprints: list[str],
    messages: list[Any],
    allowed_tools: set[str],
    media_dir: Path,
    base_url: str,
    one_shot: bool,
    temporary_chat: bool | None,
    telemetry: GatewayTelemetry | None,
    telemetry_state: dict[str, Any],
    is_disconnected: Callable[[], Any] | None,
    sticky_hit: bool,
    fresh_prompt: str,
    prompt_text: str,
    latest_user_text: str,
    latest_user_goal: str,
    tools_bridge: str,
    attach_msgs: list[Any],
    existing_meta: tuple[str, ...] | None,
    prev_cid: str | None,
    cached_tokens: int,
    client: Any,
    resolve_hook: Callable[[str, Any], Any],
    can_use_process_session_default: Callable[..., bool],
    upstream_timeout_default: Callable[..., float],
    total_retry_budget_default: Callable[[float], float],
    code_1095_backoff_default: tuple[float, ...],
    completed_failure_backoff_default: tuple[float, ...],
    large_tool_result_anchor_bytes: int,
    slow_wait_warning_ms: int,
    slow_elapsed_warning_ms: int,
) -> AsyncGenerator[tuple[str, Any], None]:
    """Execute the retryable Gemini stream attempt loop, recovery, finalization, and cleanup."""
    started = time.monotonic()
    upstream_timeout = resolve_hook("_upstream_timeout", upstream_timeout_default)(thinking_level, model=model)
    exec_state = StreamExecutionState()
    thought_acc = _FieldDeltaAccumulator("thoughts_delta", "thoughts")
    visible_text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    emitted_blocks: list[dict[str, Any]] = []
    saved_images: list[dict[str, str]] = []
    final_response: Any = None
    observed_meta: list[str] = []
    observed_cids: list[str] = []
    active_chat: Any = None
    recorded = False
    downstream_emitted = False
    used_process_session = False
    used_temporary = False
    used_spilled_file = False
    reservation_consumed = False

    total_input_tokens_est = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)

    def _acct_key() -> Any:
        return resolve_hook("current_account_key", current_account_key)()

    ps_enabled_fn = resolve_hook("process_session_enabled", lambda: False)
    ps_models_fn = resolve_hook("process_session_models", frozenset)
    inline_budget = _inline_prompt_max_bytes()
    ps_budget = _ps_max_prompt_bytes()
    if ps_budget > 0 and ps_enabled_fn() and model in ps_models_fn():
        inline_budget = min(inline_budget, ps_budget)

    async def _retain_uncertain(error: BaseException) -> None:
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

    def _on_observed_identity(obj: Any) -> None:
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

    def _record_outcome(
        *,
        full_visible: str = "",
        error: BaseException | None = None,
        cancelled: bool = False,
    ) -> None:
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
            tools_count=len(allowed_tools),
            tool_calls=tool_calls,
            total_input_tokens_est=total_input_tokens_est,
            cached_tokens=cached_tokens,
            started=started,
            slot_acquired_at=exec_state.slot_acquired_at,
            retry_count=exec_state.total_retry_count(),
            last_retry_reason=exec_state.last_retry_reason,
            tool_amnesia_retries=exec_state.tool_amnesia_retry_count,
            canned_refusal_retries=exec_state.canned_refusal_retries,
            slow_wait_ms=slow_wait_warning_ms,
            slow_elapsed_ms=slow_elapsed_warning_ms,
            full_visible=full_visible,
            error=error,
            cancelled=cancelled,
        )

    try:
        while True:
            if exec_state.completed_failure_error is not None and _acct_key() != cleanup_lease.owner:
                raise ProcessSessionAttachmentScopeChanged("Chat account changed before retrying a completed failure.")
            exec_state.observed_cids.clear()
            observed_cids.clear()
            attempt_state = AttemptStreamState(allowed_tools=allowed_tools, downstream_emitted=downstream_emitted)
            text_acc = attempt_state.text_acc
            thought_acc = attempt_state.thought_acc
            tag_filter = attempt_state.tag_filter
            visible_text_parts = attempt_state.visible_text_parts
            tool_calls = attempt_state.tool_calls
            emitted_blocks = attempt_state.emitted_blocks
            saved_images = attempt_state.saved_images
            final_response = None
            observed_meta = []
            active_chat = None
            used_temporary = False
            used_spilled_file = False

            retry_requested = False
            retry_fresh = False
            retry_delay = 0.0

            with tempfile.TemporaryDirectory(prefix="gemini-web-api-in-") as temp_dir:
                ctx_temp_dir: Path | None = None
                try:
                    (
                        attempt_prompt,
                        file_paths,
                        used_spilled_file,
                        ctx_temp_dir,
                    ) = await prepare_attempt_prompt_and_attachments(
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
                    if exec_state.last_retry_reason == "tool_amnesia" and allowed_tools:
                        anchor = format_tool_amnesia_retry_anchor(allowed_tools)
                        if anchor not in attempt_prompt:
                            attempt_prompt += anchor

                    async with store.acquire_cid_lock(prev_cid, is_disconnected=is_disconnected):
                        store.require_verified_previous_turn(cleanup_lease.owner, prev_cid)
                        client = await limiter.acquire_slot_client(0)
                        if hasattr(limiter, "note_client_abuse_status"):
                            limiter.note_client_abuse_status(getattr(client, "_abuse_status", None))
                            limiter.check_abuse_guard()
                        use_reserved = not reservation_consumed
                        reservation_consumed = True
                        attempt_prompt_bytes = len(attempt_prompt.encode("utf-8"))
                        can_ps_fn = resolve_hook("_can_use_process_session", can_use_process_session_default)
                        use_ps_hint = can_ps_fn(
                            client,
                            model,
                            thinking_level,
                            file_paths,
                            existing_meta,
                            prompt_bytes=attempt_prompt_bytes,
                        )
                        if exec_state.completed_failure_error is not None and not use_ps_hint:
                            raise _ChatUpstreamError(exec_state.completed_failure_error, completed_failure=True)
                        async with limiter.slot(
                            reserved=use_reserved,
                            ticket_id=ticket_id if use_reserved else None,
                            endpoint=endpoint,
                            model=model,
                            thinking_level=thinking_level,
                            serialized=(not use_ps_hint) or bool(file_paths),
                            check_sg_cooldown=not use_ps_hint,
                            is_disconnected=is_disconnected,
                        ) as slot_id:
                            if exec_state.slot_acquired_at is None:
                                exec_state.slot_acquired_at = time.monotonic()
                            if not getattr(client, "_running", True):
                                client = await limiter.acquire_slot_client(slot_id)
                            if exec_state.completed_failure_error is not None and _acct_key() != cleanup_lease.owner:
                                raise ProcessSessionAttachmentScopeChanged(
                                    "Chat account changed before retrying a completed failure."
                                )
                            if (
                                exec_state.completed_failure_error is not None
                                and limiter.is_process_session_cooling_down(model)
                            ):
                                raise _ChatRetriesPaused(
                                    exec_state.completed_failure_error, model, exec_state.completed_failure_retries
                                )
                            use_ps = can_ps_fn(
                                client,
                                model,
                                thinking_level,
                                file_paths,
                                existing_meta,
                                prompt_bytes=attempt_prompt_bytes,
                            )
                            if use_ps_hint and not use_ps:
                                raise _ChatUpstreamError("Native Chat became unavailable before dispatch.")
                            temp_enabled = resolve_hook("_temporary_chat_enabled", _temporary_chat_enabled)
                            temporary_turn = bool(
                                temporary_chat if temporary_chat is not None else (one_shot or temp_enabled())
                            )
                            used_process_session = use_ps
                            used_temporary = temporary_turn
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
                            active_chat = chat
                            try:
                                stream_ctx = (
                                    nullcontext()
                                    if use_ps
                                    else (
                                        client.no_hang_scope(enabled=False)
                                        if hasattr(client, "no_hang_scope")
                                        else nullcontext()
                                    )
                                )
                                with stream_ctx, observe_cleanup_frames(_on_observed_identity):
                                    ps_last_text = ""
                                    ps_suppress_failures = False
                                    early_aborted_tool_amnesia = False
                                    try:
                                        async for chunk in upstream_iter:
                                            final_response = chunk
                                            thought_piece = thought_acc.consume(chunk)
                                            if thought_piece:
                                                if attempt_state.provisional_mode:
                                                    attempt_state.provisional_events.append(("thinking", thought_piece))
                                                else:
                                                    attempt_state.downstream_emitted = True
                                                    downstream_emitted = True
                                                    yield ("thinking", thought_piece)
                                            raw_ps_text = str(getattr(chunk, "text", "") or "") if use_ps else ""
                                            if use_ps and raw_ps_text:
                                                if (
                                                    attempt_state.downstream_emitted
                                                    and _is_transient_generation_failure(raw_ps_text)
                                                ):
                                                    ps_suppress_failures = True
                                                    attempt_state.post_emission_failure_reason = " ".join(
                                                        raw_ps_text.split()
                                                    ).strip()[:120]
                                                    continue
                                                if ps_suppress_failures and not _is_transient_generation_failure(
                                                    raw_ps_text
                                                ):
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
                                                text_acc = attempt_state.text_acc
                                                tag_filter = attempt_state.tag_filter
                                            text_piece = text_acc.consume(chunk)
                                            if text_piece:
                                                for ev in handle_tag_events(
                                                    attempt_state, tag_filter.feed(text_piece), check_hold=True
                                                ):
                                                    downstream_emitted = attempt_state.downstream_emitted
                                                    yield ev
                                            if (
                                                attempt_state.provisional_mode
                                                and allowed_tools
                                                and not tool_calls
                                                and not attempt_state.downstream_emitted
                                                and (
                                                    exec_state.canned_refusal_retries
                                                    + exec_state.tool_amnesia_retry_count
                                                )
                                                < 2
                                                and not tag_filter.has_pending_tool_call()
                                            ):
                                                raw_lower = text_acc.text.lower()
                                                provisional_text = "".join(visible_text_parts)
                                                if (
                                                    "<tool_call" not in raw_lower
                                                    and "[tool_call" not in raw_lower
                                                    and _is_tool_amnesia_refusal(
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

                                if not early_aborted_tool_amnesia:
                                    for ev in handle_tag_events(attempt_state, tag_filter.finalize(), check_hold=False):
                                        downstream_emitted = attempt_state.downstream_emitted
                                        yield ev

                                    save_images_fn = resolve_hook("_save_generated_images", _save_generated_images)
                                    saved_images = await save_images_fn(final_response, client, media_dir, base_url)
                                    attempt_state.saved_images = saved_images
                                    img_md = _format_images_markdown(saved_images)
                                    if img_md:
                                        for ev in append_formatted_images_to_attempt(attempt_state, img_md):
                                            downstream_emitted = attempt_state.downstream_emitted
                                            yield ev

                                candidate_visible = "".join(visible_text_parts).strip()
                                failure_decision = evaluate_completed_attempt_failure(
                                    candidate_visible=candidate_visible,
                                    allowed_tools=allowed_tools,
                                    tool_calls=tool_calls,
                                    saved_images=saved_images,
                                    downstream_emitted=attempt_state.downstream_emitted,
                                    use_ps=use_ps,
                                    final_response=final_response,
                                    limiter=limiter,
                                    endpoint=endpoint,
                                    model=model,
                                    upstream_timeout=upstream_timeout,
                                    started=started,
                                    slot_acquired_at=exec_state.slot_acquired_at,
                                    completed_failure_retries=exec_state.completed_failure_retries,
                                    canned_refusal_retries=exec_state.canned_refusal_retries
                                    + exec_state.tool_amnesia_retry_count,
                                    backoff_schedule=resolve_hook(
                                        "_COMPLETED_FAILURE_BACKOFF_SECONDS", completed_failure_backoff_default
                                    ),
                                    retry_budget_fn=resolve_hook(
                                        "_total_retry_budget_seconds", total_retry_budget_default
                                    ),
                                    early_aborted_tool_amnesia=early_aborted_tool_amnesia,
                                )
                                if failure_decision is not None:
                                    if failure_decision.retry_kind == "completed_failure":
                                        exec_state.completed_failure_error = candidate_visible
                                        exec_state.completed_failure_retries += 1
                                    elif failure_decision.retry_kind == "tool_amnesia":
                                        exec_state.tool_amnesia_retry_count += 1
                                    else:
                                        exec_state.canned_refusal_retries += 1
                                    exec_state.last_retry_reason = failure_decision.retry_reason
                                    retry_delay = failure_decision.retry_delay
                                    prev_cid, existing_meta = await discard_attempt_chat(
                                        chat_obj=active_chat,
                                        resp_obj=final_response,
                                        observed_cids=observed_cids,
                                        prev_cid=prev_cid,
                                        existing_meta=existing_meta,
                                        store=store,
                                        cleanup_lease=cleanup_lease,
                                    )
                                    retry_requested = retry_fresh = True
                                if not retry_requested:
                                    if attempt_state.post_emission_failure_reason is not None:
                                        logger.warning(
                                            "Suppressed post-emission upstream generation failure; evicting sticky chat endpoint=%s model=%s tool_calls=%d reason=%r",
                                            endpoint,
                                            model,
                                            len(tool_calls),
                                            attempt_state.post_emission_failure_reason,
                                        )
                                        prev_cid, existing_meta = await discard_attempt_chat(
                                            chat_obj=active_chat,
                                            resp_obj=final_response,
                                            observed_cids=observed_cids,
                                            prev_cid=prev_cid,
                                            existing_meta=existing_meta,
                                            store=store,
                                            cleanup_lease=cleanup_lease,
                                        )
                                        observed_meta = []
                                    else:
                                        if use_ps:
                                            limiter.note_process_session_success(model)
                                        for ev in flush_provisional_buffer(attempt_state):
                                            downstream_emitted = attempt_state.downstream_emitted
                                            yield ev
                                        chat_meta = (
                                            getattr(final_response, "metadata", None)
                                            if use_ps
                                            else (
                                                getattr(chat, "metadata", None)
                                                or getattr(final_response, "metadata", None)
                                            )
                                        )
                                        if _has_unquoted_native_notebook_url(
                                            candidate_visible
                                        ) or _is_native_action_card_reply(candidate_visible):
                                            logger.warning(
                                                "Evicting sticky chat after native Gemini extension/NotebookLM leak endpoint=%s model=%s",
                                                endpoint,
                                                model,
                                            )
                                            prev_cid, existing_meta = await discard_attempt_chat(
                                                chat_obj=active_chat,
                                                resp_obj=final_response,
                                                observed_cids=observed_cids,
                                                prev_cid=prev_cid,
                                                existing_meta=existing_meta,
                                                store=store,
                                                cleanup_lease=cleanup_lease,
                                            )
                                            observed_meta = []
                                        else:
                                            observed_meta = _normalize_chat_metadata(chat_meta)
                            except asyncio.CancelledError as error:
                                if getattr(error, "process_session_uncertain", False):
                                    await _retain_uncertain(error)
                                raise
                            except Exception as error:
                                directive = await handle_attempt_exception(
                                    error=error,
                                    state=exec_state,
                                    attempt=attempt_state,
                                    endpoint=endpoint,
                                    model=model,
                                    slot_id=slot_id,
                                    client=client,
                                    limiter=limiter,
                                    store=store,
                                    cleanup_lease=cleanup_lease,
                                    prev_cid=prev_cid,
                                    existing_meta=existing_meta,
                                    active_chat=active_chat,
                                    final_response=final_response,
                                    use_ps=use_ps,
                                    code_1095_schedule=resolve_hook(
                                        "_CODE_1095_BACKOFF_SECONDS", code_1095_backoff_default
                                    ),
                                    retain_uncertain_fn=_retain_uncertain,
                                    try_auto_refresh_auth_fn=resolve_hook(
                                        "try_auto_refresh_auth", try_auto_refresh_auth
                                    ),
                                    initialize_client_fn=resolve_hook("initialize_client", initialize_client),
                                )
                                prev_cid = directive.prev_cid
                                existing_meta = directive.existing_meta
                                active_chat = directive.active_chat
                                final_response = directive.final_response
                                client = directive.client
                                if directive.observed_meta is not None:
                                    observed_meta = directive.observed_meta
                                retry_requested = directive.retry_requested
                                retry_fresh = directive.retry_fresh
                                retry_delay = directive.retry_delay
                                if directive.break_loop:
                                    break
                finally:
                    if ctx_temp_dir is not None:
                        await asyncio.to_thread(shutil.rmtree, ctx_temp_dir, True)

            if not retry_requested:
                break
            if is_disconnected is not None and await is_disconnected():
                raise asyncio.CancelledError("Client disconnected before gateway retry")
            if retry_delay > 0:
                await resolve_hook("_sleep_or_disconnect", _sleep_or_disconnect)(
                    retry_delay, is_disconnected=is_disconnected
                )
            if retry_fresh:
                prompt_text = fresh_prompt
                attach_msgs = messages
                existing_meta = None
                prev_cid = None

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

        _record_outcome(full_visible=full_visible)
        yield (
            "done",
            build_done_payload(
                cid=cid,
                saved_images=saved_images,
                full_visible=full_visible,
                thinking_text=thought_acc.text,
                tool_calls=tool_calls,
                emitted_blocks=emitted_blocks,
            ),
        )
    except asyncio.CancelledError:
        _record_outcome(cancelled=True)
        raise
    except Exception as err:
        _record_outcome(error=err)
        raise
    finally:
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
