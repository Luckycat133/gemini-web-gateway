"""Mutable run-state container and single-attempt executor for stream_runner."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
import logging
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

from gemini_web_core.client_wrapper import initialize_client
from gemini_web_core.domain.results import DomainErrorCode, classify_exception
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentScopeChanged,
)
from gemini_web_core.services.resilience import try_auto_refresh_auth

from .concurrency import (
    _SERIALIZED_PROCESS_SESSION_MODELS,
    _ChatUpstreamError,
    _ConcurrencyLimiter,
    _StreamGenerateRateLimitedError,
)
from .sticky_store import StickyChatStore
from .stream_filter import (
    _StreamTagFilter,
    _is_tool_amnesia_refusal,
)
from .stream_helpers import (
    apply_tool_amnesia_retry_anchor,
    build_upstream_stream,
    evaluate_completed_attempt_failure,
    prepare_attempt_prompt_and_attachments,
)
from .stream_runner_events import (
    apply_exception_outcome,
    consume_upstream_stream,
    discard_attempt_chat_state,
    evaluate_post_stream_sticky_state,
    flush_provisional_state,
    handle_tag_events_batch,
    reset_pre_emission_state,
)
from .stream_runner_helpers import (
    _CODE_1095_BACKOFF_SECONDS,
    _COMPLETED_FAILURE_BACKOFF_SECONDS,
    _FieldDeltaAccumulator,
    _can_use_process_session,
    _resolve_hook,
    _total_retry_budget_seconds,
    handle_attempt_exception,
    materialize_attempt_inputs,
)
from .stream_runner_state import (
    _StreamRunState as _StreamRunState,
    apply_exception_outcome_to_run,
    apply_failure_decision_to_run,
    finalize_runner_attempt_output,
    prepare_runner_slot_stream,
    sync_consumed_stream_state,
)

logger = logging.getLogger(__name__)


def _sr_attr(name: str, default: Any) -> Any:
    sr = sys.modules.get("gemini_web_gateway.stream_runner")
    if sr is not None and hasattr(sr, name):
        return getattr(sr, name)
    return default


async def execute_single_stream_attempt(
    *,
    run: _StreamRunState,
    store: StickyChatStore,
    limiter: _ConcurrencyLimiter,
    cleanup_lease: Any,
    ticket_id: str,
    endpoint: str,
    model: str,
    thinking_level: str,
    allowed_tools: set[str],
    latest_user_text: str,
    latest_user_goal: str,
    tools_bridge: str,
    media_dir: Path,
    base_url: str,
    one_shot: bool,
    temporary_chat: bool | None,
    is_disconnected: Callable[[], Awaitable[bool]] | None,
    require_tool_call: bool,
    on_observed_identity: Callable[[Any], None],
    mark_first_token: Callable[[], None],
    retain_uncertain: Callable[[BaseException], Awaitable[None]],
) -> AsyncGenerator[tuple[str, Any], None]:
    """Run one attempt inside the locked stream loop, yielding events and a final '__attempt__' directive."""
    acct_key = lambda: _resolve_hook("current_account_key", current_account_key)()  # noqa: E731
    if run.completed_failure_error is not None and acct_key() != cleanup_lease.owner:
        raise ProcessSessionAttachmentScopeChanged("Chat account changed before retrying a completed failure.")

    text_acc = _FieldDeltaAccumulator("text_delta", "text")
    tag_filter = _StreamTagFilter(allowed_tools)
    run.reset_for_attempt()
    provisional_mode = not run.downstream_emitted
    provisional_events: list[tuple[str, Any]] = []
    post_emission_failure_reason: str | None = None

    async def _discard_attempt_chat(chat_obj: Any, resp_obj: Any) -> None:
        run.prev_cid, run.existing_meta = await discard_attempt_chat_state(
            chat_obj=chat_obj,
            resp_obj=resp_obj,
            prev_cid=run.prev_cid,
            existing_meta=run.existing_meta,
            observed_cids=run.observed_cids,
            store=store,
            cleanup_lease=cleanup_lease,
        )

    def _flush_provisional(*, drop_transient_error_text: bool = False) -> list[tuple[str, Any]]:
        nonlocal provisional_mode
        flushed, did_emit = flush_provisional_state(
            provisional_events=provisional_events,
            visible_text_parts=run.visible_text_parts,
            emitted_blocks=run.emitted_blocks,
            drop_transient_error_text=drop_transient_error_text,
        )
        provisional_mode = False
        if did_emit:
            run.downstream_emitted = True
        return flushed

    def _reset_pre_emission_state() -> None:
        nonlocal text_acc, tag_filter
        text_acc, tag_filter, _ = reset_pre_emission_state(
            allowed_tools=allowed_tools,
            visible_text_parts=run.visible_text_parts,
            tool_calls=run.tool_calls,
            emitted_blocks=run.emitted_blocks,
            provisional_events=provisional_events,
        )

    def _handle_tag_events(events: list[tuple[str, Any]], *, check_hold: bool) -> list[tuple[str, Any]]:
        nonlocal provisional_mode, post_emission_failure_reason
        emitted, run.downstream_emitted, provisional_mode, post_emission_failure_reason, run.first_token_mono = (
            handle_tag_events_batch(
                events=events,
                check_hold=check_hold,
                downstream_emitted=run.downstream_emitted,
                provisional_mode=provisional_mode,
                post_emission_failure_reason=post_emission_failure_reason,
                provisional_events=provisional_events,
                visible_text_parts=run.visible_text_parts,
                emitted_blocks=run.emitted_blocks,
                tool_calls=run.tool_calls,
                allowed_tools=allowed_tools,
                require_tool_call=require_tool_call,
                first_token_mono=run.first_token_mono,
            )
        )
        return emitted

    retry_requested = False
    retry_fresh = False
    retry_delay = 0.0

    with tempfile.TemporaryDirectory(prefix="gemini-web-api-in-") as temp_dir:
        ctx_temp_dir: Path | None = None
        try:
            attempt_prompt, file_paths, run.used_spilled_file, ctx_temp_dir = await materialize_attempt_inputs(
                prepare_fn=prepare_attempt_prompt_and_attachments,
                prompt_text=run.prompt_text,
                latest_user_text=latest_user_text,
                latest_user_goal=latest_user_goal,
                tools_bridge=tools_bridge,
                inline_budget=run.inline_budget,
                allowed_tools=allowed_tools,
                existing_meta=run.existing_meta,
                temp_dir=temp_dir,
                attach_msgs=run.attach_msgs,
            )
            if run.last_retry_reason == "tool_amnesia" and allowed_tools:
                attempt_prompt = apply_tool_amnesia_retry_anchor(
                    attempt_prompt, allowed_tools, attempt=run.canned_refusal_retries
                )

            async with store.acquire_cid_lock(run.prev_cid, is_disconnected=is_disconnected):
                store.require_verified_previous_turn(cleanup_lease.owner, run.prev_cid)
                run.client = await limiter.acquire_slot_client(0)
                limiter.note_client_abuse_status(getattr(run.client, "_abuse_status", None))
                limiter.check_abuse_guard()
                use_reserved = not run.reservation_consumed
                run.reservation_consumed = True
                attempt_prompt_bytes = len(attempt_prompt.encode("utf-8"))
                can_ps_fn = _resolve_hook("_can_use_process_session", _can_use_process_session)
                use_ps_hint = can_ps_fn(
                    run.client, model, thinking_level, file_paths, run.existing_meta, prompt_bytes=attempt_prompt_bytes
                )
                if run.completed_failure_error is not None and not use_ps_hint:
                    raise _ChatUpstreamError(run.completed_failure_error, completed_failure=True)
                async with limiter.slot(
                    reserved=use_reserved,
                    ticket_id=ticket_id if use_reserved else None,
                    endpoint=endpoint,
                    model=model,
                    thinking_level=thinking_level,
                    serialized=(not use_ps_hint) or bool(file_paths) or (model in _SERIALIZED_PROCESS_SESSION_MODELS),
                    check_sg_cooldown=not use_ps_hint,
                    is_disconnected=is_disconnected,
                ) as slot_id:
                    use_ps, chat, upstream_iter = await prepare_runner_slot_stream(
                        run=run,
                        slot_id=slot_id,
                        limiter=limiter,
                        cleanup_lease=cleanup_lease,
                        acct_key_fn=acct_key,
                        can_ps_fn=can_ps_fn,
                        use_ps_hint=use_ps_hint,
                        attempt_prompt=attempt_prompt,
                        attempt_prompt_bytes=attempt_prompt_bytes,
                        file_paths=file_paths,
                        model=model,
                        thinking_level=thinking_level,
                        one_shot=one_shot,
                        temporary_chat=temporary_chat,
                        build_stream_fn=_sr_attr("build_upstream_stream", build_upstream_stream),
                    )
                    try:
                        stream_state: dict[str, Any] = {}
                        async for ev_kind, ev_payload in consume_upstream_stream(
                            upstream_iter=upstream_iter,
                            client=run.client,
                            use_ps=use_ps,
                            thought_acc=run.thought_acc,
                            text_acc=text_acc,
                            tag_filter=tag_filter,
                            visible_text_parts=run.visible_text_parts,
                            tool_calls=run.tool_calls,
                            provisional_events=provisional_events,
                            provisional_mode=provisional_mode,
                            downstream_emitted=run.downstream_emitted,
                            post_emission_failure_reason=post_emission_failure_reason,
                            allowed_tools=allowed_tools,
                            canned_refusal_retries=run.canned_refusal_retries,
                            on_observed_identity=on_observed_identity,
                            mark_first_token=mark_first_token,
                            reset_pre_emission_state_cb=_reset_pre_emission_state,
                            handle_tag_events_cb=_handle_tag_events,
                            is_tool_amnesia_refusal_fn=_is_tool_amnesia_refusal,
                            get_stream_flags_cb=lambda: (
                                provisional_mode,
                                run.downstream_emitted,
                                post_emission_failure_reason,
                            ),
                        ):
                            if ev_kind == "__stream_state__":
                                stream_state = ev_payload
                            else:
                                if ev_kind in ("text", "thinking", "tool_use"):
                                    run.downstream_emitted = True
                                    provisional_mode = False
                                yield (ev_kind, ev_payload)
                        (
                            provisional_mode,
                            post_emission_failure_reason,
                            early_aborted_tool_amnesia,
                            tag_filter,
                            text_acc,
                        ) = sync_consumed_stream_state(
                            run,
                            stream_state,
                            provisional_mode=provisional_mode,
                            tag_filter=tag_filter,
                            text_acc=text_acc,
                        )
                        if not early_aborted_tool_amnesia:
                            for ev in await finalize_runner_attempt_output(
                                run=run,
                                tag_filter=tag_filter,
                                provisional_mode=provisional_mode,
                                media_dir=media_dir,
                                base_url=base_url,
                                handle_tag_events_fn=_handle_tag_events,
                                flush_provisional_fn=_flush_provisional,
                            ):
                                yield ev

                        candidate_visible = "".join(run.visible_text_parts).strip()
                        failure_decision = evaluate_completed_attempt_failure(
                            candidate_visible=candidate_visible,
                            allowed_tools=allowed_tools,
                            tool_calls=run.tool_calls,
                            saved_images=run.saved_images,
                            downstream_emitted=run.downstream_emitted,
                            use_ps=use_ps,
                            final_response=run.final_response,
                            limiter=limiter,
                            endpoint=endpoint,
                            model=model,
                            upstream_timeout=run.upstream_timeout,
                            started=run.started,
                            slot_acquired_at=run.slot_acquired_at,
                            completed_failure_retries=run.completed_failure_retries,
                            canned_refusal_retries=run.canned_refusal_retries,
                            backoff_schedule=_resolve_hook(
                                "_COMPLETED_FAILURE_BACKOFF_SECONDS", _COMPLETED_FAILURE_BACKOFF_SECONDS
                            ),
                            retry_budget_fn=_resolve_hook("_total_retry_budget_seconds", _total_retry_budget_seconds),
                            early_aborted_tool_amnesia=early_aborted_tool_amnesia,
                            require_tool_call=require_tool_call,
                        )
                        if failure_decision is not None:
                            retry_delay = apply_failure_decision_to_run(
                                run, failure_decision, candidate_visible=candidate_visible
                            )
                            await _discard_attempt_chat(run.active_chat, run.final_response)
                            retry_requested = retry_fresh = True
                        if not retry_requested:
                            flushed_events, run.observed_meta, run.prev_cid, run.existing_meta = (
                                await evaluate_post_stream_sticky_state(
                                    post_emission_failure_reason=post_emission_failure_reason,
                                    use_ps=use_ps,
                                    limiter=limiter,
                                    serialized_ps_models=_SERIALIZED_PROCESS_SESSION_MODELS,
                                    endpoint=endpoint,
                                    model=model,
                                    tool_calls=run.tool_calls,
                                    candidate_visible=candidate_visible,
                                    allowed_tools=allowed_tools,
                                    is_tool_amnesia_refusal_fn=_is_tool_amnesia_refusal,
                                    chat=chat,
                                    active_chat=run.active_chat,
                                    final_response=run.final_response,
                                    prev_cid=run.prev_cid,
                                    existing_meta=run.existing_meta,
                                    observed_cids=run.observed_cids,
                                    store=store,
                                    cleanup_lease=cleanup_lease,
                                    flush_provisional_fn=_flush_provisional,
                                    discard_chat_fn=_discard_attempt_chat,
                                    logger=logger,
                                )
                            )
                            for ev in flushed_events:
                                yield ev
                    except asyncio.CancelledError as error:
                        if getattr(error, "process_session_uncertain", False):
                            await retain_uncertain(error)
                        raise
                    except Exception as error:
                        if (
                            hasattr(tag_filter, "has_pending_valid_tool_batch")
                            and tag_filter.has_pending_valid_tool_batch()
                        ):
                            for ev in _handle_tag_events(tag_filter.flush_pending_valid_tool_batch(), check_hold=False):
                                yield ev
                        outcome = await handle_attempt_exception(
                            error=error,
                            client=run.client,
                            limiter=limiter,
                            slot_id=slot_id,
                            model=model,
                            endpoint=endpoint,
                            use_ps=use_ps,
                            downstream_emitted=run.downstream_emitted,
                            tool_calls=run.tool_calls,
                            existing_meta=run.existing_meta,
                            prev_cid=run.prev_cid,
                            final_response=run.final_response,
                            active_chat=run.active_chat,
                            observed_cids=run.observed_cids,
                            store=store,
                            completed_failure_retries=run.completed_failure_retries,
                            continuation_retried=run.continuation_retried,
                            stability_retried=run.stability_retried,
                            code_1095_retries=run.code_1095_retries,
                            auth_refreshed=run.auth_refreshed,
                            last_retry_reason=run.last_retry_reason,
                            classify_exception_fn=classify_exception,
                            domain_error_codes=(DomainErrorCode.AUTH_EXPIRED, DomainErrorCode.AUTH_REQUIRED),
                            try_auto_refresh_fn=_resolve_hook("try_auto_refresh_auth", try_auto_refresh_auth),
                            init_client_fn=_resolve_hook(
                                "initialize_client", _sr_attr("initialize_client", initialize_client)
                            ),
                            code_1095_schedule=_resolve_hook("_CODE_1095_BACKOFF_SECONDS", _CODE_1095_BACKOFF_SECONDS),
                            discard_chat_fn=_discard_attempt_chat,
                            retain_uncertain_fn=retain_uncertain,
                            stream_rate_limited_cls=_StreamGenerateRateLimitedError,
                            logger=logger,
                        )
                        applied = apply_exception_outcome(
                            outcome=outcome,
                            client=run.client,
                            prev_cid=run.prev_cid,
                            existing_meta=run.existing_meta,
                            observed_cids=run.observed_cids,
                            active_chat=run.active_chat,
                            final_response=run.final_response,
                            completed_failure_retries=run.completed_failure_retries,
                            continuation_retried=run.continuation_retried,
                            stability_retried=run.stability_retried,
                            code_1095_retries=run.code_1095_retries,
                            auth_refreshed=run.auth_refreshed,
                            last_retry_reason=run.last_retry_reason,
                        )
                        retry_requested, retry_fresh, retry_delay = apply_exception_outcome_to_run(run, applied)
        finally:
            if ctx_temp_dir is not None:
                await asyncio.to_thread(shutil.rmtree, ctx_temp_dir, True)

    yield ("__attempt__", (retry_requested, retry_fresh, retry_delay))
