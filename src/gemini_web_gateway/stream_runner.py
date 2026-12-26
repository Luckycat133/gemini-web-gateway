"""Stream execution engine extracted from http_api.py."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import aclosing, nullcontext, suppress
import logging
import os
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
from gemini_web_core.domain.results import DomainErrorCode, classify_exception
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.services.cleanup_scope import observe_cleanup_frames
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentError,
    ProcessSessionAttachmentScopeChanged,
    ProcessSessionAuthError,
    ProcessSessionContinuationRejectedError,
    ProcessSessionUncertainError,
    extract_process_session_continuation,
    process_session_enabled,
    process_session_models,
    stream_process_session,
)
from gemini_web_core.services.resilience import try_auto_refresh_auth
from gemini_web_core.services.web_context_transport import delete_task_metadata
from gemini_web_core.utils import extract_remote_chat_id

from .concurrency import (
    _SERIALIZED_PROCESS_SESSION_MODELS,
    _SERIALIZED_STREAM_MODELS,
    _AccountAbusePausedError,
    _ChatRetriesPaused,
    _ChatUpstreamError,
    _ConcurrencyLimiter,
    _StreamGenerateRateLimitedError,
    _is_retryable_upstream_error,
    _sleep_or_disconnect,
)
from .protocol import (
    _PreparedMessage,
    _estimate_tokens,
    _extract_chat_cid,
    _extract_sticky_system_parts,
    _format_images_markdown,
    _inline_prompt_max_bytes,
    _materialize_attachments,
    _normalize_chat_metadata,
    _save_generated_images,
    _serialize_fresh_prompt,
)
from .routes_gateway import _ps_max_prompt_bytes, _temporary_chat_enabled
from .sticky_store import StickyChatStore
from .stream_filter import (
    _FieldDeltaAccumulator,
    _StreamLease,
    _StreamTagFilter,
    _has_unquoted_native_notebook_url,
    _is_native_action_card_reply,
    _is_tool_amnesia_refusal,
    _is_transient_generation_failure,
    _should_hold_provisional_buffer,
    _strip_transient_generation_failure_suffix,
)
from .stream_helpers import (
    build_done_payload,
    build_upstream_stream,
    collect_cleanup_targets,
    evaluate_completed_attempt_failure,
    finalize_sticky_session,
    flush_provisional_events,
    format_tool_amnesia_retry_anchor,
    prepare_attempt_prompt_and_attachments,
    prepare_sticky_prompt,
    record_and_log_outcome,
    record_emitted_text,
    record_emitted_tool,
    update_ps_last_text,
)
from .telemetry import GatewayTelemetry, RequestRecord

from .stream_policy import (  # noqa: F401
    _CODE_1095_BACKOFF_SECONDS as _CODE_1095_BACKOFF_SECONDS,
    _COMPLETED_FAILURE_BACKOFF_SECONDS as _COMPLETED_FAILURE_BACKOFF_SECONDS,
    _LARGE_TOOL_RESULT_ANCHOR_BYTES as _LARGE_TOOL_RESULT_ANCHOR_BYTES,
    _SLOW_ELAPSED_WARNING_MS as _SLOW_ELAPSED_WARNING_MS,
    _SLOW_WAIT_WARNING_MS as _SLOW_WAIT_WARNING_MS,
    _can_use_process_session as _can_use_process_session,
    _resolve_hook as _resolve_hook,
    _total_retry_budget_seconds as _total_retry_budget_seconds,
    _upstream_timeout as _upstream_timeout,
)

logger = logging.getLogger(__name__)

_stream_process_session = stream_process_session
_delete_task_metadata = delete_task_metadata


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
        if cleanup_lease.owner is None and not cleanup_lease.cids:
            cleanup_lease.owner = _resolve_hook("current_account_key", current_account_key)()
    except BaseException:
        limiter.cancel_reservation(ticket_id)
        await cleanup_lease.release()
        raise

    total_input_tokens_est = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
    telemetry_state = {"recorded": False}

    async def run_stream_locked() -> AsyncGenerator[tuple[str, Any], None]:
        nonlocal client, prev_cid, existing_meta, prompt_text, attach_msgs, fresh_prompt
        started = time.monotonic()
        slot_acquired_at: float | None = None
        exec_start_mono: float | None = None
        first_token_mono: float | None = None
        upstream_timeout = _resolve_hook("_upstream_timeout", _upstream_timeout)(thinking_level, model=model)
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
        auth_refreshed = False
        continuation_retried = False
        stability_retried = False
        code_1095_retries = 0
        used_process_session = False
        used_temporary = False
        used_spilled_file = False
        reservation_consumed = False
        attachment_scope_changed = False
        generation_uncertain = False
        completed_failure_error: str | None = None
        completed_failure_retries = 0
        canned_refusal_retries = 0
        tool_amnesia_retry_count = 0
        canned_refusal_retry_count = 0
        last_retry_reason: str | None = None

        def _total_retry_count() -> int:
            return (
                canned_refusal_retries
                + completed_failure_retries
                + code_1095_retries
                + (1 if continuation_retried else 0)
                + (1 if stability_retried else 0)
                + (1 if auth_refreshed else 0)
            )

        def _acct_key() -> Any:
            return _resolve_hook("current_account_key", current_account_key)()

        inline_budget = _inline_prompt_max_bytes()
        ps_budget = _ps_max_prompt_bytes()
        if ps_budget > 0 and ps_enabled_fn() and model in ps_models_fn():
            inline_budget = min(inline_budget, ps_budget)

        async def _retain_uncertain(error: BaseException) -> None:
            nonlocal generation_uncertain
            generation_uncertain = True
            await store.retain_uncertain_request(
                model=model,
                thinking_level=thinking_level,
                system_hash=system_hash,
                fingerprints=fingerprints,
                error=str(error) or "The original accepted Chat turn has no verified outcome.",
            )
            error_cid = getattr(error, "process_session_cid", None)
            if isinstance(error_cid, str) and error_cid.startswith("c_") and error_cid not in observed_cids:
                observed_cids.append(error_cid)
            schedule_fn = _resolve_hook("schedule_remote_chat_cleanup", schedule_remote_chat_cleanup)
            for uncertain_cid in set(observed_cids) | cleanup_lease.cids:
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
            if cand not in observed_cids:
                observed_cids.append(cand)
            cleanup_lease.pin(cand)

        def _mark_first_token() -> None:
            nonlocal first_token_mono
            if first_token_mono is None:
                first_token_mono = time.monotonic()

        def _record_outcome(*, full_visible: str = "", full_thinking: str = "", error: BaseException | None = None, cancelled: bool = False) -> None:
            ref_start = exec_start_mono if exec_start_mono is not None else (slot_acquired_at if slot_acquired_at is not None else started)
            ttft_ms = (
                max(0, int((first_token_mono - ref_start) * 1000))
                if first_token_mono is not None
                else None
            )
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
                slot_acquired_at=slot_acquired_at,
                retry_count=_total_retry_count(),
                last_retry_reason=last_retry_reason,
                tool_amnesia_retries=tool_amnesia_retry_count,
                canned_refusal_retries=canned_refusal_retry_count,
                slow_wait_ms=_SLOW_WAIT_WARNING_MS,
                slow_elapsed_ms=_SLOW_ELAPSED_WARNING_MS,
                ttft_ms=ttft_ms,
                full_visible=full_visible,
                full_thinking=full_thinking,
                error=error,
                cancelled=cancelled,
            )

        try:
            while True:
                if completed_failure_error is not None and _acct_key() != cleanup_lease.owner:
                    raise ProcessSessionAttachmentScopeChanged("Chat account changed before retrying a completed failure.")
                text_acc = _FieldDeltaAccumulator("text_delta", "text")
                thought_acc = _FieldDeltaAccumulator("thoughts_delta", "thoughts")
                tag_filter = _StreamTagFilter(allowed_tools)
                visible_text_parts.clear()
                tool_calls.clear()
                emitted_blocks.clear()
                saved_images = []
                final_response = None
                observed_meta = []
                active_chat = None
                provisional_mode = not downstream_emitted
                provisional_events: list[tuple[str, Any]] = []
                post_emission_failure_reason: str | None = None

                async def _discard_attempt_chat(chat_obj: Any, resp_obj: Any) -> None:
                    nonlocal prev_cid, existing_meta
                    targets: list[str] = list(observed_cids)
                    observed_cids.clear()
                    fallback_cid = _extract_chat_cid(chat_obj, resp_obj)
                    if fallback_cid and fallback_cid not in targets:
                        targets.append(fallback_cid)
                    if prev_cid:
                        evict_target = prev_cid
                        prev_cid = None
                        existing_meta = None
                        await store.evict_chat(evict_target)
                        if evict_target not in targets:
                            targets.append(evict_target)
                    if targets:
                        for target in targets:
                            cleanup_lease.pin(target)
                        await cleanup_lease.release_cids(targets, cleanup=True)

                def _flush_provisional(*, drop_transient_error_text: bool = False) -> list[tuple[str, Any]]:
                    nonlocal provisional_mode, downstream_emitted
                    provisional_mode = False
                    flushed = flush_provisional_events(
                        provisional_events,
                        visible_text_parts,
                        emitted_blocks,
                        drop_transient_error_text=drop_transient_error_text,
                    )
                    if flushed:
                        downstream_emitted = True
                    return flushed

                def _reset_pre_emission_state() -> None:
                    nonlocal text_acc, tag_filter, provisional_events
                    text_acc = _FieldDeltaAccumulator("text_delta", "text")
                    tag_filter = _StreamTagFilter(allowed_tools)
                    visible_text_parts.clear()
                    tool_calls.clear()
                    emitted_blocks.clear()
                    provisional_events = [ev for ev in provisional_events if ev[0] == "thinking"]

                def _handle_tag_events(
                    events: list[tuple[str, Any]], *, check_hold: bool
                ) -> list[tuple[str, Any]]:
                    nonlocal downstream_emitted, post_emission_failure_reason
                    emitted: list[tuple[str, Any]] = []
                    for ev_kind, ev_payload in events:
                        if ev_kind == "text":
                            piece_str = str(ev_payload)
                            if downstream_emitted:
                                cleaned_piece, stripped_err = _strip_transient_generation_failure_suffix(piece_str)
                                if stripped_err is not None:
                                    post_emission_failure_reason = stripped_err[:120]
                                    piece_str = cleaned_piece
                                    if not piece_str:
                                        continue
                            visible_text_parts.append(piece_str)
                            record_emitted_text(emitted_blocks, piece_str)
                            _mark_first_token()
                            if provisional_mode:
                                provisional_events.append((ev_kind, piece_str))
                                if check_hold and not _should_hold_provisional_buffer(
                                    "".join(visible_text_parts),
                                    has_tools=bool(allowed_tools),
                                    allowed_tools=allowed_tools,
                                    require_tool_call=require_tool_call and not tool_calls,
                                ):
                                    emitted.extend(_flush_provisional())
                            else:
                                downstream_emitted = True
                                emitted.append((ev_kind, piece_str))
                        elif ev_kind == "tool_use":
                            if provisional_mode:
                                emitted.extend(_flush_provisional(drop_transient_error_text=True))
                            tool_calls.append(ev_payload)
                            record_emitted_tool(emitted_blocks, ev_payload)
                            _mark_first_token()
                            downstream_emitted = True
                            emitted.append((ev_kind, ev_payload))
                    return emitted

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
                            materialize_fn=_resolve_hook("_materialize_attachments", _materialize_attachments),
                        )
                        if last_retry_reason == "tool_amnesia" and allowed_tools:
                            anchor = format_tool_amnesia_retry_anchor(allowed_tools)
                            if anchor not in attempt_prompt:
                                attempt_prompt += anchor

                        async with store.acquire_cid_lock(prev_cid, is_disconnected=is_disconnected):
                            store.require_verified_previous_turn(cleanup_lease.owner, prev_cid)
                            client = await limiter.acquire_slot_client(0)
                            limiter.note_client_abuse_status(getattr(client, "_abuse_status", None))
                            limiter.check_abuse_guard()
                            use_reserved = not reservation_consumed
                            reservation_consumed = True
                            attempt_prompt_bytes = len(attempt_prompt.encode("utf-8"))
                            can_ps_fn = _resolve_hook("_can_use_process_session", _can_use_process_session)
                            use_ps_hint = can_ps_fn(
                                client,
                                model,
                                thinking_level,
                                file_paths,
                                existing_meta,
                                prompt_bytes=attempt_prompt_bytes,
                            )
                            if completed_failure_error is not None and not use_ps_hint:
                                raise _ChatUpstreamError(completed_failure_error, completed_failure=True)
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
                                if slot_acquired_at is None:
                                    slot_acquired_at = time.monotonic()
                                if exec_start_mono is None:
                                    exec_start_mono = time.monotonic()
                                if not getattr(client, "_running", True):
                                    client = await limiter.acquire_slot_client(slot_id)
                                if completed_failure_error is not None and _acct_key() != cleanup_lease.owner:
                                    raise ProcessSessionAttachmentScopeChanged("Chat account changed before retrying a completed failure.")
                                if completed_failure_error is not None and limiter.is_process_session_cooling_down(model):
                                    raise _ChatRetriesPaused(completed_failure_error, model, completed_failure_retries)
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
                                temp_enabled = _resolve_hook("_temporary_chat_enabled", _temporary_chat_enabled)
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
                                    completed_failure_retries=completed_failure_retries,
                                    slot_acquired_at=slot_acquired_at,
                                    retry_budget_fn=_resolve_hook("_total_retry_budget_seconds", _total_retry_budget_seconds),
                                    stream_ps_fn=_resolve_hook("_stream_process_session", _stream_process_session),
                                    extract_continuation_fn=extract_process_session_continuation,
                                    now=time.monotonic(),
                                )
                                active_chat = chat
                                try:
                                    stream_ctx = (
                                        nullcontext()
                                        if use_ps
                                        else (client.no_hang_scope(enabled=False) if hasattr(client, "no_hang_scope") else nullcontext())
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
                                                    _mark_first_token()
                                                    if provisional_mode:
                                                        provisional_events.append(("thinking", thought_piece))
                                                    else:
                                                        downstream_emitted = True
                                                        yield ("thinking", thought_piece)
                                                raw_ps_text = str(getattr(chunk, "text", "") or "") if use_ps else ""
                                                if use_ps and raw_ps_text:
                                                    if downstream_emitted and _is_transient_generation_failure(raw_ps_text):
                                                        # Once downstream has already received valid output (e.g. an emitted
                                                        # tool_use), never overwrite ps_last_text with an error replacement
                                                        # or feed subsequent identical error frames into text_acc.
                                                        ps_suppress_failures = True
                                                        post_emission_failure_reason = " ".join(raw_ps_text.split()).strip()[:120]
                                                        continue
                                                    if ps_suppress_failures and not _is_transient_generation_failure(raw_ps_text):
                                                        ps_suppress_failures = False
                                                        post_emission_failure_reason = None
                                                        ps_last_text = ""
                                                    if ps_suppress_failures:
                                                        continue
                                                    ps_last_text = update_ps_last_text(
                                                        ps_last_text=ps_last_text,
                                                        raw_ps_text=raw_ps_text,
                                                        downstream_emitted=downstream_emitted,
                                                        reset_callback=_reset_pre_emission_state,
                                                    )
                                                text_piece = text_acc.consume(chunk)
                                                if text_piece:
                                                    for ev in _handle_tag_events(tag_filter.feed(text_piece), check_hold=True):
                                                        yield ev
                                                if (
                                                    provisional_mode
                                                    and allowed_tools
                                                    and not tool_calls
                                                    and not downstream_emitted
                                                    and canned_refusal_retries < 3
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
                                                        await close_fn()

                                    if not early_aborted_tool_amnesia:
                                        for ev in _handle_tag_events(tag_filter.finalize(), check_hold=False):
                                            yield ev

                                        save_images_fn = _resolve_hook("_save_generated_images", _save_generated_images)
                                        saved_images = await save_images_fn(final_response, client, media_dir, base_url)
                                        img_md = _format_images_markdown(saved_images)
                                        if img_md:
                                            if provisional_mode:
                                                for ev in _flush_provisional():
                                                    yield ev
                                            visible_text_parts.append(img_md)
                                            record_emitted_text(emitted_blocks, img_md)
                                            downstream_emitted = True
                                            yield ("text", img_md)

                                    candidate_visible = "".join(visible_text_parts).strip()
                                    failure_decision = evaluate_completed_attempt_failure(
                                        candidate_visible=candidate_visible,
                                        allowed_tools=allowed_tools,
                                        tool_calls=tool_calls,
                                        saved_images=saved_images,
                                        downstream_emitted=downstream_emitted,
                                        use_ps=use_ps,
                                        final_response=final_response,
                                        limiter=limiter,
                                        endpoint=endpoint,
                                        model=model,
                                        upstream_timeout=upstream_timeout,
                                        started=started,
                                        slot_acquired_at=slot_acquired_at,
                                        completed_failure_retries=completed_failure_retries,
                                        canned_refusal_retries=canned_refusal_retries,
                                        backoff_schedule=_resolve_hook(
                                            "_COMPLETED_FAILURE_BACKOFF_SECONDS", _COMPLETED_FAILURE_BACKOFF_SECONDS
                                        ),
                                        retry_budget_fn=_resolve_hook("_total_retry_budget_seconds", _total_retry_budget_seconds),
                                        early_aborted_tool_amnesia=early_aborted_tool_amnesia,
                                        require_tool_call=require_tool_call,
                                    )
                                    if failure_decision is not None:
                                        if failure_decision.retry_kind == "completed_failure":
                                            completed_failure_error = candidate_visible
                                            completed_failure_retries += 1
                                        else:
                                            canned_refusal_retries += 1
                                            if failure_decision.retry_kind == "tool_amnesia":
                                                tool_amnesia_retry_count += 1
                                            else:
                                                canned_refusal_retry_count += 1
                                        last_retry_reason = failure_decision.retry_reason
                                        retry_delay = failure_decision.retry_delay
                                        await _discard_attempt_chat(active_chat, final_response)
                                        retry_requested = retry_fresh = True
                                    if not retry_requested:
                                        if post_emission_failure_reason is not None:
                                            logger.warning(
                                                "Suppressed post-emission upstream generation failure; evicting sticky chat endpoint=%s model=%s tool_calls=%d reason=%r",
                                                endpoint, model, len(tool_calls), post_emission_failure_reason,
                                            )
                                            await _discard_attempt_chat(active_chat, final_response)
                                            observed_meta = []
                                        else:
                                            if use_ps:
                                                limiter.note_process_session_success(model)
                                                if model in _SERIALIZED_PROCESS_SESSION_MODELS and not os.environ.get("PYTEST_CURRENT_TEST"):
                                                    limiter.note_process_session_heavy_pace()
                                            for ev in _flush_provisional():
                                                yield ev
                                            chat_meta = (
                                                getattr(final_response, "metadata", None)
                                                if use_ps
                                                else (getattr(chat, "metadata", None) or getattr(final_response, "metadata", None))
                                            )
                                            late_tool_amnesia = (
                                                bool(allowed_tools)
                                                and not tool_calls
                                                and _is_tool_amnesia_refusal(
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
                                                    endpoint, model, late_tool_amnesia,
                                                )
                                                await _discard_attempt_chat(active_chat, final_response)
                                                if prev_cid:
                                                    evict_target = prev_cid
                                                    prev_cid = None
                                                    existing_meta = None
                                                    await store.evict_chat(evict_target)
                                                observed_meta = []
                                            else:
                                                observed_meta = _normalize_chat_metadata(chat_meta)
                                except asyncio.CancelledError as error:
                                    if getattr(error, "process_session_uncertain", False):
                                        await _retain_uncertain(error)
                                    raise
                                except Exception as error:
                                    if tool_calls:
                                        logger.warning(
                                            "Suppressing post-tool_use upstream error; evicting sticky chat endpoint=%s model=%s tool_calls=%d err=%s detail=%s",
                                            endpoint,
                                            model,
                                            len(tool_calls),
                                            type(error).__name__,
                                            str(error)[:160],
                                        )
                                        if isinstance(error, ProcessSessionUncertainError):
                                            await _retain_uncertain(error)
                                        elif isinstance(error, ProcessSessionAttachmentScopeChanged):
                                            attachment_scope_changed = True
                                        else:
                                            if not getattr(client, "_running", True):
                                                with suppress(Exception):
                                                    client = await limiter.acquire_slot_client(slot_id, reset=False)
                                            await _discard_attempt_chat(active_chat, final_response)
                                        if prev_cid:
                                            evict_target = prev_cid
                                            prev_cid = None
                                            existing_meta = None
                                            await store.evict_chat(evict_target)
                                        observed_meta = []
                                        retry_requested = False
                                        break
                                    if isinstance(error, ProcessSessionUncertainError):
                                        await _retain_uncertain(error)
                                        raise
                                    if isinstance(error, ProcessSessionContinuationRejectedError):
                                        if not downstream_emitted and not continuation_retried:
                                            continuation_retried = True
                                            last_retry_reason = "continuation_rejected"
                                            logger.warning(
                                                "processSession continuation rejected; evicting sticky chat and retrying fresh endpoint=%s model=%s expected_cid=%s actual_cid=%s",
                                                endpoint, model, error.expected_cid, error.actual_cid,
                                            )
                                            if error.actual_cid and error.actual_cid not in observed_cids:
                                                observed_cids.append(error.actual_cid)
                                            await _discard_attempt_chat(active_chat, final_response)
                                            active_chat = None
                                            final_response = None
                                            retry_requested = retry_fresh = True
                                        else:
                                            raise _ChatUpstreamError(str(error), original_error=error) from error
                                    elif isinstance(error, ProcessSessionAttachmentScopeChanged):
                                        attachment_scope_changed = True
                                        raise
                                    elif isinstance(error, (ProcessSessionAttachmentError, _ChatUpstreamError, _AccountAbusePausedError)):
                                        raise
                                    elif isinstance(error, ProcessSessionAuthError):
                                        if getattr(error, "status_code", None) == 403:
                                            limiter.note_upstream_block(status_code=403, reason=str(error))
                                    elif type(error).__name__ == "TemporarilyBlockedError" or "Status: 429" in str(error):
                                        limiter.note_upstream_block(status_code=429, reason=str(error))
                                        raise _ChatUpstreamError(str(error), original_error=error) from error
                                    elif use_ps:
                                        is_empty_output = (
                                            type(error).__name__ == "ProcessSessionEmptyOutputError"
                                            or "completed without output" in str(error).lower()
                                        )
                                        is_noop_stall = (
                                            isinstance(error, (asyncio.TimeoutError, TimeoutError))
                                            and "stalled with noop keepalives" in str(error).lower()
                                        )
                                        if (
                                            (is_empty_output or is_noop_stall)
                                            and not downstream_emitted
                                            and not tool_calls
                                            and completed_failure_retries < 1
                                        ):
                                            completed_failure_retries += 1
                                            last_retry_reason = "noop_stall" if is_noop_stall else "empty_output"
                                            retry_delay = 0.0 if os.environ.get("PYTEST_CURRENT_TEST") else 1.5
                                            logger.warning(
                                                "processSession %s; evicting sticky chat and retrying once fresh endpoint=%s model=%s",
                                                "stalled with noop keepalives" if is_noop_stall else "completed without output",
                                                endpoint,
                                                model,
                                            )
                                            await _discard_attempt_chat(active_chat, final_response)
                                            active_chat = None
                                            final_response = None
                                            retry_requested = retry_fresh = True
                                        else:
                                            raise _ChatUpstreamError(str(error), original_error=error) from error
                                    code_1095_schedule = _resolve_hook("_CODE_1095_BACKOFF_SECONDS", _CODE_1095_BACKOFF_SECONDS)
                                    if retry_requested:
                                        pass
                                    elif (
                                        not auth_refreshed
                                        and not downstream_emitted
                                        and final_response is None
                                        and (classified := classify_exception(error)).error is not None
                                        and classified.error.code in {DomainErrorCode.AUTH_EXPIRED, DomainErrorCode.AUTH_REQUIRED}
                                        and await _resolve_hook("try_auto_refresh_auth", try_auto_refresh_auth)(error)
                                    ):
                                        client = await _resolve_hook("initialize_client", initialize_client)()
                                        auth_refreshed = True
                                        last_retry_reason = "auth_refresh"
                                        retry_requested = True
                                    elif not downstream_emitted and (
                                        ("code: 1095" in str(error) and code_1095_retries < len(code_1095_schedule))
                                        or (
                                            "code: 1095" not in str(error)
                                            and not stability_retried
                                            and _is_retryable_upstream_error(
                                                error,
                                                has_sticky_meta=existing_meta is not None,
                                                client_closed=not getattr(client, "_running", True),
                                            )
                                        )
                                    ):
                                        err_text = str(error)
                                        is_code_1095 = "code: 1095" in err_text
                                        preserve_sticky = False
                                        if is_code_1095:
                                            retry_delay = (
                                                0.0
                                                if os.environ.get("PYTEST_CURRENT_TEST")
                                                else code_1095_schedule[code_1095_retries]
                                            )
                                            code_1095_retries += 1
                                            last_retry_reason = "code_1095"
                                            preserve_sticky = existing_meta is not None and code_1095_retries == 1
                                            if not os.environ.get("PYTEST_CURRENT_TEST"):
                                                limiter.note_stream_generate_pace()
                                        else:
                                            stability_retried = True
                                            last_retry_reason = "upstream_stability"
                                        logger.warning(
                                            "Retrying Gemini Web request before emission reason=%s slot=%d attempt_1095=%d backoff=%.1fs endpoint=%s model=%s detail=%s",
                                            type(error).__name__, slot_id, code_1095_retries, retry_delay,
                                            endpoint, model, err_text[:160],
                                        )
                                        if not is_code_1095:
                                            if not getattr(client, "_running", True):
                                                client = await limiter.acquire_slot_client(slot_id, reset=False)
                                            elif any(
                                                t in err_text for t in ("curl: (", "SSL_connect", "Connection closed", "Status: 0")
                                            ):
                                                client = await limiter.acquire_slot_client(slot_id, reset=True)
                                        if not preserve_sticky:
                                            await _discard_attempt_chat(active_chat, final_response)
                                        active_chat = None
                                        final_response = None
                                        retry_requested = True
                                        retry_fresh = not preserve_sticky
                                    else:
                                        err_text = str(error)
                                        if "code: 1095" not in err_text and not getattr(client, "_running", True):
                                            with suppress(Exception):
                                                client = await limiter.acquire_slot_client(slot_id, reset=False)
                                        if prev_cid:
                                            evict_target = prev_cid
                                            prev_cid = None
                                            existing_meta = None
                                            await store.evict_chat(evict_target)
                                        if "code: 1095" in err_text:
                                            if not os.environ.get("PYTEST_CURRENT_TEST"):
                                                limiter.note_stream_generate_1095()
                                            raise _StreamGenerateRateLimitedError(err_text) from error
                                        raise
                    finally:
                        if ctx_temp_dir is not None:
                            shutil.rmtree(ctx_temp_dir, ignore_errors=True)

                if not retry_requested:
                    break
                if is_disconnected is not None and await is_disconnected():
                    raise asyncio.CancelledError("Client disconnected before gateway retry")
                if retry_delay > 0:
                    await _resolve_hook("_sleep_or_disconnect", _sleep_or_disconnect)(
                        retry_delay, is_disconnected=is_disconnected
                    )
                if retry_fresh:
                    if fresh_prompt is None:
                        fresh_prompt = _serialize_fresh_prompt(effective_system, messages)
                    prompt_text = fresh_prompt
                    attach_msgs = messages
                    existing_meta = None
                    prev_cid = None

            full_visible = "".join(visible_text_parts).strip()
            gen_fail_fn = _resolve_hook("is_generation_failure_reply", is_generation_failure_reply)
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
                base_system_hash=base_system_hash,
                tool_signatures=tool_signatures,
            )

            _record_outcome(full_visible=full_visible, full_thinking=thought_acc.text)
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
                attachment_scope_changed=attachment_scope_changed,
                generation_uncertain=generation_uncertain,
                prev_cid=prev_cid,
                existing_meta=existing_meta,
                observed_cids=observed_cids,
                active_chat=active_chat,
                final_response=final_response,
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
