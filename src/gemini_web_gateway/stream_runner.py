"""Stream execution engine extracted from http_api.py."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing
import logging
from pathlib import Path
import time
from typing import Any

from gemini_web_core.client_wrapper import (
    initialize_client as initialize_client,
    schedule_remote_chat_cleanup,
)
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.services.process_session_transport import (
    process_session_enabled,
    process_session_models,
)

from .concurrency import (
    _SERIALIZED_STREAM_MODELS,
    _ConcurrencyLimiter,
    _StreamGenerateRateLimitedError,
    _sleep_or_disconnect,
)
from .protocol import (
    _PreparedMessage,
    _estimate_tokens,
    _extract_sticky_system_parts,
    _inline_prompt_max_bytes,
    _serialize_fresh_prompt,
)
from .quota_reserve import check_quota_reserve
from .routes_gateway import _ps_max_prompt_bytes
from .sticky_store import StickyChatStore
from .stream_filter import _StreamLease
from .stream_helpers import (
    build_upstream_stream as build_upstream_stream,
    collect_cleanup_targets,
    prepare_sticky_prompt,
)
from .stream_runner_attempt import _StreamRunState, execute_single_stream_attempt
from .stream_runner_events import (
    compute_total_retry_count,
    emit_stream_outcome,
    finalize_and_cleanup_stream,
    observe_chat_identity,
    retain_uncertain_outcome,
)
from .stream_runner_helpers import (
    _CODE_1095_BACKOFF_SECONDS as _CODE_1095_BACKOFF_SECONDS,
    _COMPLETED_FAILURE_BACKOFF_SECONDS as _COMPLETED_FAILURE_BACKOFF_SECONDS,
    _FieldDeltaAccumulator as _FieldDeltaAccumulator,
    _LARGE_TOOL_RESULT_ANCHOR_BYTES as _LARGE_TOOL_RESULT_ANCHOR_BYTES,
    _SLOW_ELAPSED_WARNING_MS as _SLOW_ELAPSED_WARNING_MS,
    _SLOW_WAIT_WARNING_MS as _SLOW_WAIT_WARNING_MS,
    _can_use_process_session as _can_use_process_session,
    _delete_task_metadata as _delete_task_metadata,
    _resolve_hook as _resolve_hook,
    _stream_process_session as _stream_process_session,
    _total_retry_budget_seconds as _total_retry_budget_seconds,
    _upstream_timeout as _upstream_timeout,
    compute_inline_prompt_budget,
)
from .telemetry import GatewayTelemetry, RequestRecord

logger = logging.getLogger(__name__)


async def _execute_gemini_stream(
    *,
    store: StickyChatStore,
    limiter: _ConcurrencyLimiter,
    endpoint: str,
    model: str,
    thinking_level: str,
    effective_system: str,
    messages: list[_PreparedMessage],
    allowed_tools: set[str],
    media_dir: Path,
    base_url: str,
    one_shot: bool = False,
    temporary_chat: bool | None = None,
    telemetry: GatewayTelemetry | None = None,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    require_tool_call: bool = False,
) -> tuple[bool, str | None, int, AsyncIterator[tuple[str, Any]]]:
    """Resolve sticky session + reserve concurrency slot, then yield normalized stream events."""
    ps_enabled_fn = _resolve_hook("process_session_enabled", process_session_enabled)
    ps_models_fn = _resolve_hook("process_session_models", process_session_models)
    if model in _SERIALIZED_STREAM_MODELS and not (ps_enabled_fn() and model in ps_models_fn()):
        cooldown_rem = limiter.stream_generate_cooldown_remaining()
        if cooldown_rem > 0:
            raise _StreamGenerateRateLimitedError(retry_after=max(1, int(cooldown_rem + 0.99)))
    ticket_id = limiter.reserve(endpoint=endpoint, model=model, thinking_level=thinking_level)
    cleanup_lease = store.cleanup_lease()
    try:
        system_hash, base_system_hash, tool_signatures = _extract_sticky_system_parts(effective_system)
        fingerprints = [m.fingerprint for m in messages]
        match = await store.match_prefix_additive(
            model=model,
            thinking_level=thinking_level,
            system_hash=system_hash,
            fingerprints=fingerprints,
            cleanup_lease=cleanup_lease,
            base_system_hash=base_system_hash,
            tool_signatures=tool_signatures,
        )
        sticky_hit = match is not None
        (
            fresh_prompt,
            prompt_text,
            latest_user_text,
            latest_user_goal,
            tools_bridge,
            attach_msgs,
            existing_meta,
            prev_cid,
            cached_tokens,
        ) = prepare_sticky_prompt(
            store=store,
            match=match,
            effective_system=effective_system,
            messages=messages,
            allowed_tools=allowed_tools,
            large_tool_result_anchor_bytes=_LARGE_TOOL_RESULT_ANCHOR_BYTES,
        )
        client = await _resolve_hook("initialize_client", initialize_client)()
        check_quota_reserve(client)
        if cleanup_lease.owner is None and not cleanup_lease.cids:
            cleanup_lease.owner = _resolve_hook("current_account_key", current_account_key)()
    except BaseException:
        limiter.cancel_reservation(ticket_id)
        await cleanup_lease.release()
        raise

    total_input_tokens_est = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
    telemetry_state = {"recorded": False}

    async def run_stream_locked() -> AsyncGenerator[tuple[str, Any], None]:
        effective_sticky_hit = sticky_hit
        effective_cached_tokens = cached_tokens
        run = _StreamRunState(
            client=client,
            prev_cid=prev_cid,
            existing_meta=existing_meta,
            prompt_text=prompt_text,
            attach_msgs=attach_msgs,
            fresh_prompt=fresh_prompt,
            started=time.monotonic(),
            upstream_timeout=_resolve_hook("_upstream_timeout", _upstream_timeout)(thinking_level, model=model),
            inline_budget=compute_inline_prompt_budget(
                inline_budget=_inline_prompt_max_bytes(),
                ps_budget=_ps_max_prompt_bytes(),
                ps_enabled=ps_enabled_fn(),
                model=model,
                ps_models=ps_models_fn(),
            ),
        )

        async def _retain_uncertain(error: BaseException) -> None:
            run.generation_uncertain = True
            await retain_uncertain_outcome(
                error=error,
                store=store,
                model=model,
                thinking_level=thinking_level,
                system_hash=system_hash,
                fingerprints=fingerprints,
                observed_cids=run.observed_cids,
                cleanup_lease=cleanup_lease,
                schedule_remote_chat_cleanup_fn=schedule_remote_chat_cleanup,
            )

        def _on_observed_identity(obj: Any) -> None:
            observe_chat_identity(obj, observed_cids=run.observed_cids, cleanup_lease=cleanup_lease)

        def _mark_first_token() -> None:
            if run.first_token_mono is None:
                run.first_token_mono = time.monotonic()

        def _record_outcome(
            *,
            full_visible: str = "",
            full_thinking: str = "",
            error: BaseException | None = None,
            cancelled: bool = False,
        ) -> None:
            emit_stream_outcome(
                telemetry=telemetry,
                telemetry_state=telemetry_state,
                request_record_cls=RequestRecord,
                ticket_id=ticket_id,
                endpoint=endpoint,
                model=model,
                thinking_level=thinking_level,
                used_process_session=run.used_process_session,
                used_temporary=run.used_temporary,
                sticky_hit=effective_sticky_hit,
                tools_count=len(allowed_tools),
                tool_calls=run.tool_calls,
                total_input_tokens_est=total_input_tokens_est,
                cached_tokens=effective_cached_tokens,
                started=run.started,
                slot_acquired_at=run.slot_acquired_at,
                exec_start_mono=run.exec_start_mono,
                first_token_mono=run.first_token_mono,
                retry_count=compute_total_retry_count(
                    canned_refusal_retries=run.canned_refusal_retries,
                    completed_failure_retries=run.completed_failure_retries,
                    code_1095_retries=run.code_1095_retries,
                    continuation_retried=run.continuation_retried,
                    stability_retried=run.stability_retried,
                    auth_refreshed=run.auth_refreshed,
                ),
                last_retry_reason=run.last_retry_reason,
                tool_amnesia_retries=run.tool_amnesia_retry_count,
                canned_refusal_retries=run.canned_refusal_retry_count,
                slow_wait_ms=_SLOW_WAIT_WARNING_MS,
                slow_elapsed_ms=_SLOW_ELAPSED_WARNING_MS,
                full_visible=full_visible,
                full_thinking=full_thinking,
                error=error,
                cancelled=cancelled,
            )

        try:
            while True:
                retry_requested = False
                retry_fresh = False
                retry_delay = 0.0
                async for ev_kind, ev_payload in execute_single_stream_attempt(
                    run=run,
                    store=store,
                    limiter=limiter,
                    cleanup_lease=cleanup_lease,
                    ticket_id=ticket_id,
                    endpoint=endpoint,
                    model=model,
                    thinking_level=thinking_level,
                    allowed_tools=allowed_tools,
                    latest_user_text=latest_user_text,
                    latest_user_goal=latest_user_goal,
                    tools_bridge=tools_bridge,
                    media_dir=media_dir,
                    base_url=base_url,
                    one_shot=one_shot,
                    temporary_chat=temporary_chat,
                    is_disconnected=is_disconnected,
                    require_tool_call=require_tool_call,
                    on_observed_identity=_on_observed_identity,
                    mark_first_token=_mark_first_token,
                    retain_uncertain=_retain_uncertain,
                ):
                    if ev_kind == "__attempt__":
                        retry_requested, retry_fresh, retry_delay = ev_payload
                    else:
                        yield (ev_kind, ev_payload)

                if not retry_requested:
                    break
                if is_disconnected is not None and await is_disconnected():
                    raise asyncio.CancelledError("Client disconnected before gateway retry")
                if retry_delay > 0:
                    await _resolve_hook("_sleep_or_disconnect", _sleep_or_disconnect)(
                        retry_delay, is_disconnected=is_disconnected
                    )
                if retry_fresh:
                    effective_sticky_hit = False
                    effective_cached_tokens = 0
                    if run.fresh_prompt is None:
                        run.fresh_prompt = _serialize_fresh_prompt(effective_system, messages)
                    run.prompt_text = run.fresh_prompt
                    run.attach_msgs = messages
                    run.existing_meta = None
                    run.prev_cid = None

            def _record_final_outcome(*, full_visible: str = "", full_thinking: str = "") -> None:
                _record_outcome(full_visible=full_visible, full_thinking=full_thinking)

            _cid, run.recorded, done_payload = await finalize_and_cleanup_stream(
                one_shot=one_shot,
                endpoint=endpoint,
                model=model,
                thinking_level=thinking_level,
                system_hash=system_hash,
                fingerprints=fingerprints,
                observed_meta=run.observed_meta,
                observed_cids=run.observed_cids,
                final_response=run.final_response,
                visible_text_parts=run.visible_text_parts,
                tool_calls=run.tool_calls,
                emitted_blocks=run.emitted_blocks,
                used_spilled_file=run.used_spilled_file,
                prev_cid=run.prev_cid,
                store=store,
                cleanup_lease=cleanup_lease,
                base_system_hash=base_system_hash,
                tool_signatures=tool_signatures,
                saved_images=run.saved_images,
                thought_text=run.thought_acc.text,
                record_outcome_fn=_record_final_outcome,
            )
            yield ("done", done_payload)

        except asyncio.CancelledError:
            _record_outcome(cancelled=True)
            raise
        except Exception as err:
            _record_outcome(error=err)
            raise
        finally:
            if not run.reservation_consumed:
                limiter.cancel_reservation(ticket_id)
            cleanup_targets = collect_cleanup_targets(
                recorded=run.recorded,
                attachment_scope_changed=run.attachment_scope_changed,
                generation_uncertain=run.generation_uncertain,
                prev_cid=run.prev_cid,
                existing_meta=run.existing_meta,
                observed_cids=run.observed_cids,
                active_chat=run.active_chat,
                final_response=run.final_response,
                cleanup_lease=cleanup_lease,
            )
            await cleanup_lease.release(cleanup=cleanup_targets)

    async def run_stream() -> AsyncIterator[tuple[str, Any]]:
        entered = False
        try:
            async with store.request_scope(
                model=model,
                thinking_level=thinking_level,
                system_hash=system_hash,
                fingerprints=fingerprints,
                is_disconnected=is_disconnected,
            ):
                entered = True
                async with aclosing(run_stream_locked()) as stream:
                    async for event in stream:
                        yield event
        finally:
            if not entered:
                limiter.cancel_reservation(ticket_id)
            await cleanup_lease.release()

    async def _release_unstarted() -> None:
        limiter.cancel_reservation(ticket_id)
        await cleanup_lease.release()

    return (
        sticky_hit,
        prev_cid,
        cached_tokens,
        _StreamLease(
            run_stream(),
            on_unstarted_close=_release_unstarted,
            telemetry_state=telemetry_state,
        ),
    )
