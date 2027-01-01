"""Attempt-loop, sticky-recovery, and cleanup orchestration for Gemini streams."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
import logging
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any

from gemini_web_core.client_wrapper import initialize_client
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentScopeChanged,
)
from gemini_web_core.services.resilience import try_auto_refresh_auth

from .concurrency import (
    _ChatUpstreamError,
    _ConcurrencyLimiter,
    _sleep_or_disconnect,
)
from .protocol import _estimate_tokens
from .sticky_store import StickyChatStore
from .stream_execution_attempts import (
    discard_attempt_chat,
    handle_attempt_exception,
)
from .stream_execution_helpers import (
    AttemptStreamState,
    StreamExecutionState,
    evaluate_post_stream_execution,
    finalize_execution_stream,
    observe_execution_identity,
    retain_uncertain_execution,
)
from .stream_execution_loop import (
    apply_execution_failure_retry,
    compute_execution_inline_budget,
    consume_execution_chunks,
    emit_execution_outcome,
    finalize_attempt_output,
    prepare_execution_attempt_inputs,
    prepare_slot_upstream_stream,
    release_execution_resources,
)
from .stream_helpers import evaluate_completed_attempt_failure
from .telemetry import GatewayTelemetry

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
    attempt_state = AttemptStreamState(allowed_tools=allowed_tools, downstream_emitted=False)
    final_response: Any = None
    observed_meta: list[str] = []
    observed_cids: list[str] = []
    active_chat: Any = None
    recorded = downstream_emitted = used_process_session = used_temporary = False
    used_spilled_file = reservation_consumed = False

    total_input_tokens_est = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)

    def _acct_key() -> Any:
        return resolve_hook("current_account_key", current_account_key)()

    inline_budget = compute_execution_inline_budget(model=model, resolve_hook=resolve_hook)

    async def _retain_uncertain(error: BaseException) -> None:
        await retain_uncertain_execution(
            error=error,
            exec_state=exec_state,
            store=store,
            model=model,
            thinking_level=thinking_level,
            system_hash=system_hash,
            fingerprints=fingerprints,
            cleanup_lease=cleanup_lease,
            resolve_hook=resolve_hook,
        )

    def _on_observed_identity(obj: Any) -> None:
        observe_execution_identity(obj, exec_state=exec_state, observed_cids=observed_cids, cleanup_lease=cleanup_lease)

    def _record_outcome(
        *,
        full_visible: str = "",
        error: BaseException | None = None,
        cancelled: bool = False,
    ) -> None:
        emit_execution_outcome(
            telemetry=telemetry,
            telemetry_state=telemetry_state,
            ticket_id=ticket_id,
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            used_process_session=used_process_session,
            used_temporary=used_temporary,
            sticky_hit=sticky_hit,
            tools_count=len(allowed_tools),
            tool_calls=attempt_state.tool_calls,
            total_input_tokens_est=total_input_tokens_est,
            cached_tokens=cached_tokens,
            started=started,
            exec_state=exec_state,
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
            final_response = active_chat = None
            observed_meta = []
            used_temporary = used_spilled_file = retry_requested = retry_fresh = False
            retry_delay = 0.0

            with tempfile.TemporaryDirectory(prefix="gemini-web-api-in-") as temp_dir:
                ctx_temp_dir: Path | None = None
                try:
                    attempt_prompt, file_paths, used_spilled_file, ctx_temp_dir = (
                        await prepare_execution_attempt_inputs(
                            prompt_text=prompt_text,
                            latest_user_text=latest_user_text,
                            latest_user_goal=latest_user_goal,
                            tools_bridge=tools_bridge,
                            inline_budget=inline_budget,
                            allowed_tools=allowed_tools,
                            existing_meta=existing_meta,
                            temp_dir=temp_dir,
                            attach_msgs=attach_msgs,
                            last_retry_reason=exec_state.last_retry_reason,
                            retry_attempt=exec_state.canned_refusal_retries + exec_state.tool_amnesia_retry_count,
                            resolve_hook=resolve_hook,
                        )
                    )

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
                            client, model, thinking_level, file_paths, existing_meta, prompt_bytes=attempt_prompt_bytes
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
                            client, use_ps, temporary_turn, chat, upstream_iter = await prepare_slot_upstream_stream(
                                slot_id=slot_id,
                                client=client,
                                limiter=limiter,
                                exec_state=exec_state,
                                cleanup_lease=cleanup_lease,
                                acct_key_fn=_acct_key,
                                can_ps_fn=can_ps_fn,
                                use_ps_hint=use_ps_hint,
                                attempt_prompt=attempt_prompt,
                                attempt_prompt_bytes=attempt_prompt_bytes,
                                file_paths=file_paths,
                                model=model,
                                thinking_level=thinking_level,
                                existing_meta=existing_meta,
                                one_shot=one_shot,
                                temporary_chat=temporary_chat,
                                upstream_timeout=upstream_timeout,
                                total_retry_budget_default=total_retry_budget_default,
                                resolve_hook=resolve_hook,
                            )
                            used_process_session = use_ps
                            used_temporary = temporary_turn
                            active_chat = chat
                            try:
                                allow_early_abort = (
                                    exec_state.canned_refusal_retries + exec_state.tool_amnesia_retry_count
                                ) < 3
                                early_aborted_tool_amnesia = False
                                async for ev_kind, ev_payload in consume_execution_chunks(
                                    upstream_iter=upstream_iter,
                                    client=client,
                                    use_ps=use_ps,
                                    attempt_state=attempt_state,
                                    allowed_tools=allowed_tools,
                                    allow_early_abort=allow_early_abort,
                                    on_observed_identity=_on_observed_identity,
                                ):
                                    if ev_kind == "__consumed__":
                                        final_response, early_aborted_tool_amnesia = ev_payload
                                    else:
                                        downstream_emitted = attempt_state.downstream_emitted
                                        yield (ev_kind, ev_payload)

                                if not early_aborted_tool_amnesia:
                                    final_events, _ = await finalize_attempt_output(
                                        attempt_state=attempt_state,
                                        final_response=final_response,
                                        client=client,
                                        media_dir=media_dir,
                                        base_url=base_url,
                                        resolve_hook=resolve_hook,
                                    )
                                    for ev in final_events:
                                        downstream_emitted = attempt_state.downstream_emitted
                                        yield ev

                                candidate_visible = "".join(attempt_state.visible_text_parts).strip()
                                failure_decision = evaluate_completed_attempt_failure(
                                    candidate_visible=candidate_visible,
                                    allowed_tools=allowed_tools,
                                    tool_calls=attempt_state.tool_calls,
                                    saved_images=attempt_state.saved_images,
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
                                    retry_delay, prev_cid, existing_meta = await apply_execution_failure_retry(
                                        exec_state=exec_state,
                                        failure_decision=failure_decision,
                                        candidate_visible=candidate_visible,
                                        active_chat=active_chat,
                                        final_response=final_response,
                                        observed_cids=observed_cids,
                                        prev_cid=prev_cid,
                                        existing_meta=existing_meta,
                                        store=store,
                                        cleanup_lease=cleanup_lease,
                                    )
                                    retry_requested = retry_fresh = True
                                if not retry_requested:
                                    flushed, observed_meta, prev_cid, existing_meta = (
                                        await evaluate_post_stream_execution(
                                            attempt_state=attempt_state,
                                            use_ps=use_ps,
                                            limiter=limiter,
                                            endpoint=endpoint,
                                            model=model,
                                            candidate_visible=candidate_visible,
                                            chat=chat,
                                            active_chat=active_chat,
                                            final_response=final_response,
                                            observed_cids=observed_cids,
                                            prev_cid=prev_cid,
                                            existing_meta=existing_meta,
                                            store=store,
                                            cleanup_lease=cleanup_lease,
                                            discard_fn=discard_attempt_chat,
                                        )
                                    )
                                    for ev in flushed:
                                        downstream_emitted = attempt_state.downstream_emitted
                                        yield ev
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
                                prev_cid, existing_meta = directive.prev_cid, directive.existing_meta
                                active_chat, final_response = directive.active_chat, directive.final_response
                                client = directive.client
                                if directive.observed_meta is not None:
                                    observed_meta = directive.observed_meta
                                retry_requested, retry_fresh, retry_delay = (
                                    directive.retry_requested,
                                    directive.retry_fresh,
                                    directive.retry_delay,
                                )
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
                sticky_hit, cached_tokens = False, 0
                prompt_text, attach_msgs, existing_meta, prev_cid = fresh_prompt, messages, None, None

        _cid, recorded, done_payload = await finalize_execution_stream(
            one_shot=one_shot,
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            system_hash=system_hash,
            fingerprints=fingerprints,
            observed_meta=observed_meta,
            observed_cids=observed_cids,
            final_response=final_response,
            visible_text_parts=attempt_state.visible_text_parts,
            tool_calls=attempt_state.tool_calls,
            emitted_blocks=attempt_state.emitted_blocks,
            saved_images=attempt_state.saved_images,
            thought_text=attempt_state.thought_acc.text,
            used_spilled_file=used_spilled_file,
            prev_cid=prev_cid,
            store=store,
            cleanup_lease=cleanup_lease,
            resolve_hook=resolve_hook,
            record_outcome_fn=_record_outcome,
        )
        yield ("done", done_payload)
    except asyncio.CancelledError:
        _record_outcome(cancelled=True)
        raise
    except Exception as err:
        _record_outcome(error=err)
        raise
    finally:
        await release_execution_resources(
            reservation_consumed=reservation_consumed,
            limiter=limiter,
            ticket_id=ticket_id,
            recorded=recorded,
            exec_state=exec_state,
            prev_cid=prev_cid,
            existing_meta=existing_meta,
            observed_cids=observed_cids,
            active_chat=active_chat,
            final_response=final_response,
            cleanup_lease=cleanup_lease,
        )
