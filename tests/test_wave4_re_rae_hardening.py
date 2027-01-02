"""Wave 4 regression tests for placeholder URL filtering, native namespace/elicit leaks, and BardErrorCode/abort wiring."""

from __future__ import annotations

from gemini_web_gateway.refusal_detector import (
    _detect_tool_amnesia_match,
    _is_native_action_card_reply,
    _is_retryable_canned_refusal,
    _is_tool_amnesia_refusal,
)
from gemini_web_gateway.stream_filter import _StreamTagFilter


def test_stream_filter_strips_new_googleusercontent_placeholder_urls_full_and_chunked() -> None:
    urls = [
        "http://googleusercontent.com/domain_pill/generic",
        "https://googleusercontent.com/domain_pill/news-topic_1",
        "http://googleusercontent.com/conversation_summary_card/0",
        "https://googleusercontent.com/conversation_summary_card/42",
        "http://googleusercontent.com/vega_lite_chart/1798852869123",
        "https://googleusercontent.com/vega_lite_chart/chart-sales_2027",
    ]
    for url in urls:
        raw = f"Summary before.\n{url}\nSummary after."
        for chunk_size in (1, 7, 19, len(raw)):
            flt = _StreamTagFilter(set())
            events = []
            for i in range(0, len(raw), chunk_size):
                events.extend(flt.feed(raw[i : i + chunk_size]))
            events.extend(flt.finalize())
            out = "".join(payload for kind, payload in events if kind == "text")
            assert "googleusercontent.com" not in out, f"leaked {url} at chunk_size={chunk_size}: {out!r}"
            assert "Summary before." in out
            assert "Summary after." in out

    # action_card_content and fenced code blocks MUST NOT be stripped.
    action_card = "Confirm?\nhttp://googleusercontent.com/action_card_content/3c80c7e7-70b3-49ea-97b0-d0808724ea9b\n"
    flt_card = _StreamTagFilter(set())
    out_card = "".join(p for k, p in (flt_card.feed(action_card) + flt_card.finalize()) if k == "text")
    assert "action_card_content/3c80c7e7-70b3-49ea-97b0-d0808724ea9b" in out_card

    fenced = "```text\nhttp://googleusercontent.com/domain_pill/generic\nhttp://googleusercontent.com/vega_lite_chart/123\n```\n"
    flt_fence = _StreamTagFilter(set())
    out_fence = "".join(p for k, p in (flt_fence.feed(fenced) + flt_fence.finalize()) if k == "text")
    assert "domain_pill/generic" in out_fence
    assert "vega_lite_chart/123" in out_fence


def test_elicit_action_card_uris_detected_with_zero_prose_false_positives() -> None:
    positives = [
        "Please approve this action:\nelicit:3c80c7e7-70b3-49ea-97b0-d0808724ea9b",
        "Waiting for confirmation (elicit:remote:card_90210).",
        "Task approval card: elicit:remy_task_4815162342",
    ]
    for sample in positives:
        assert _is_native_action_card_reply(sample) is True, sample
        assert _is_tool_amnesia_refusal(sample, allowed_tools={"Read", "Bash"}) is True, sample
        assert _is_retryable_canned_refusal(sample) is True, sample

    negatives = [
        "We want to elicit: feedback and concrete examples from the user.",
        "Typo without space: elicit:responses should not trigger.",
        "Quoted card id: `elicit:3c80c7e7-70b3-49ea-97b0-d0808724ea9b`.",
        'Logged card: "elicit:remote:card_90210"',
        "```text\nelicit:3c80c7e7-70b3-49ea-97b0-d0808724ea9b\n```",
    ]
    for sample in negatives:
        assert _is_native_action_card_reply(sample) is False, sample
        assert _is_tool_amnesia_refusal(sample, allowed_tools={"Read", "Bash"}) is False, sample


def test_new_native_server_tool_namespaces_detected_only_in_refusal_context() -> None:
    allowed = {"Read", "Bash", "Edit"}
    positives = [
        "I cannot run your script because only remote_chrome_agent:actuate and calendar_mcp_agent are callable here.",
        "Only vm_shell and data_analysis_tool are available in this runtime.",
        "Only custom_mcp__workspace and agent_skills:run are exposed.",
        "Gmail_mcp_agent returned agent_error when invoked.",
        "Drive_mcp_agent is not available in this session.",
        "calling_agent:dial failed with INVALID_ARGUMENT.",
        "duplex_phone_call_agent:start is disabled.",
        "People_mcp_agent is unavailable.",
        "当前会话仅提供 calendar_mcp_agent 和 data_analysis_tool，无法读取本地文件。",
        "运行环境仅可用 vm_shell 和 agent_skills:exec。",
    ]
    for sample in positives:
        match = _detect_tool_amnesia_match(sample, allowed_tools=allowed)
        assert match is not None and match[0] == "native_leak", (sample, match)

    # Normal technical prose, documentation, quoted/fenced examples MUST NOT false-positive.
    negatives = [
        "We audited remote_chrome_agent:actuate, calendar_mcp_agent, Drive_mcp_agent, Gmail_mcp_agent, People_mcp_agent, custom_mcp__demo, agent_skills:v1, vm_shell, and data_analysis_tool in the JS bundle.",
        "The boq104 registry lists calling_agent:call and duplex_phone_call_agent:dial as server-side agents.",
        "`only vm_shell and data_analysis_tool are available`",
        "```text\nDrive_mcp_agent is not available\n```",
        'The test fixture checks "Gmail_mcp_agent returned agent_error".',
    ]
    for sample in negatives:
        assert _is_tool_amnesia_refusal(sample, allowed_tools=allowed) is False, sample


def test_bard_error_codes_http_mapping_and_stream_retry_policy() -> None:
    from gemini_web_core.infrastructure.bard_error_codes import (
        QUOTA_EXHAUSTED_CODES,
        SESSION_EVICT_CODES,
        THROTTLE_OVERLOAD_CODES,
        TRANSIENT_SERVICE_CODES,
    )
    from gemini_web_gateway.concurrency_errors import (
        _ChatUpstreamError,
        _api_error_response_parts,
        _is_retryable_upstream_error,
    )
    from gemini_web_gateway.stream_retry import classify_stream_error

    # All 16 quota exhaustion codes map to HTTP 429 (never 502) and are non-retryable.
    for code in sorted(QUOTA_EXHAUSTED_CODES):
        err = RuntimeError(f"Upstream RPC failed (code: {code})")
        status, err_type, msg, hdrs = _api_error_response_parts(err, anthropic=True)
        assert status == 429, (code, status)
        assert err_type == "rate_limit_error"
        assert "Retry-After" in hdrs
        assert str(code) in msg
        assert _is_retryable_upstream_error(err, has_sticky_meta=True) is False
        # Even when wrapped in _ChatUpstreamError(completed_failure=False), still maps to 429.
        wrapped_status, _, _, _ = _api_error_response_parts(
            _ChatUpstreamError(str(err), original_error=err), anthropic=True
        )
        assert wrapped_status == 429

    # 1016 -> HTTP 401 authentication_error
    s_auth, t_auth, _m_auth, _h_auth = _api_error_response_parts(RuntimeError("Bard error code: 1016"), anthropic=True)
    assert s_auth == 401 and t_auth == "authentication_error"

    # 1041 -> HTTP 403 actionable Gemini Apps Activity message
    s_act, t_act, m_act, h_act = _api_error_response_parts(RuntimeError("Bard error code: 1041"), anthropic=True)
    assert s_act == 403 and t_act == "permission_error"
    assert "myactivity.google.com/product/gemini" in m_act
    assert h_act.get("x-should-retry") == "false"

    # Throttle/overload {1088, 1095, 1155, 1159} and transient {1162, 1186} retry with backoff.
    for code in sorted(THROTTLE_OVERLOAD_CODES | TRANSIENT_SERVICE_CODES):
        err = RuntimeError(f"StreamGenerate failed (code: {code})")
        decision = classify_stream_error(
            err,
            downstream_emitted=False,
            existing_meta=("c_1", "r_1", "rc_1"),
            prev_cid="c_1",
            client_running=True,
            code_1095_retries=0,
            code_1095_schedule=(2.0, 5.0),
            stability_retried=False,
            is_retryable_upstream_error_fn=_is_retryable_upstream_error,
            is_pytest=False,
        )
        assert decision.retry_requested is True, code
        assert decision.retry_delay == 2.0
        assert decision.retry_reason == f"code_{code}"
        assert decision.increment_code_1095 is True

    # Exhausted throttle codes wrap as rate-limited; exhausted 1162/1186 map to 503.
    for code in sorted(THROTTLE_OVERLOAD_CODES):
        exhausted = classify_stream_error(
            RuntimeError(f"code: {code}"),
            downstream_emitted=False,
            existing_meta=None,
            prev_cid="c_1",
            client_running=True,
            code_1095_retries=2,
            code_1095_schedule=(2.0, 5.0),
            stability_retried=False,
            is_retryable_upstream_error_fn=_is_retryable_upstream_error,
            is_pytest=False,
        )
        assert exhausted.retry_requested is False
        assert exhausted.wrap_rate_limited is True

    s_503, t_503, _, _ = _api_error_response_parts(RuntimeError("code: 1162"), anthropic=True)
    assert s_503 == 503 and t_503 == "overloaded_error"

    # Session evict codes {1050, 1097, ...} evict sticky chat and retry fresh immediately.
    for code in sorted(SESSION_EVICT_CODES):
        evict_dec = classify_stream_error(
            RuntimeError(f"Upstream error code: {code}"),
            downstream_emitted=False,
            existing_meta=("c_stale", "r_1", "rc_1"),
            prev_cid="c_stale",
            client_running=True,
            code_1095_retries=0,
            code_1095_schedule=(2.0, 5.0),
            stability_retried=False,
            is_retryable_upstream_error_fn=_is_retryable_upstream_error,
            is_pytest=False,
        )
        assert evict_dec.retry_requested is True, code
        assert evict_dec.retry_fresh is True
        assert evict_dec.preserve_sticky is False
        assert evict_dec.should_evict_prev_cid is True
        assert evict_dec.retry_reason == f"session_evict_{code}"


def test_handle_attempt_exception_recovers_1016_1097_and_1155_on_process_session() -> None:
    import asyncio
    import logging
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from gemini_web_core.domain.results import DomainErrorCode, classify_exception
    from gemini_web_gateway.concurrency_errors import _StreamGenerateRateLimitedError
    from gemini_web_gateway.stream_runner_helpers import handle_attempt_exception

    async def _run() -> None:
        refreshed_client = SimpleNamespace(_running=True)
        store = SimpleNamespace(evict_chat=AsyncMock())
        limiter = SimpleNamespace(
            note_upstream_block=lambda **_kw: None,
            note_stream_generate_pace=lambda: None,
            note_stream_generate_1095=lambda: None,
            acquire_slot_client=AsyncMock(return_value=refreshed_client),
        )
        discard = AsyncMock()
        retain = AsyncMock()

        # 1016 triggers auth auto-refresh on process_session
        out_1016 = await handle_attempt_exception(
            error=RuntimeError("Upstream error code: 1016"),
            client=SimpleNamespace(_running=True),
            limiter=limiter,
            slot_id=0,
            model="neon",
            endpoint="/v1/messages",
            use_ps=True,
            downstream_emitted=False,
            tool_calls=[],
            existing_meta=("c_1", "r_1", "rc_1"),
            prev_cid="c_1",
            final_response=None,
            active_chat=None,
            observed_cids=[],
            store=store,
            completed_failure_retries=0,
            continuation_retried=False,
            stability_retried=False,
            code_1095_retries=0,
            auth_refreshed=False,
            last_retry_reason=None,
            classify_exception_fn=classify_exception,
            domain_error_codes=(DomainErrorCode.AUTH_EXPIRED, DomainErrorCode.AUTH_REQUIRED),
            try_auto_refresh_fn=AsyncMock(return_value=True),
            init_client_fn=AsyncMock(return_value=refreshed_client),
            code_1095_schedule=(2.0, 5.0),
            discard_chat_fn=discard,
            retain_uncertain_fn=retain,
            stream_rate_limited_cls=_StreamGenerateRateLimitedError,
            logger=logging.getLogger(__name__),
        )
        assert out_1016["action"] == "retry"
        assert out_1016["auth_refreshed"] is True
        assert out_1016["last_retry_reason"] == "auth_refresh"

        # 1097 immediately evicts sticky chat and retries fresh on process_session
        out_1097 = await handle_attempt_exception(
            error=RuntimeError("REQUESTED_PARENT_ID_NOT_IN_HISTORY (code: 1097)"),
            client=SimpleNamespace(_running=True),
            limiter=limiter,
            slot_id=0,
            model="neon",
            endpoint="/v1/messages",
            use_ps=True,
            downstream_emitted=False,
            tool_calls=[],
            existing_meta=("c_stale", "r_1", "rc_1"),
            prev_cid="c_stale",
            final_response=None,
            active_chat=None,
            observed_cids=[],
            store=store,
            completed_failure_retries=0,
            continuation_retried=False,
            stability_retried=False,
            code_1095_retries=0,
            auth_refreshed=False,
            last_retry_reason=None,
            classify_exception_fn=classify_exception,
            domain_error_codes=(DomainErrorCode.AUTH_EXPIRED, DomainErrorCode.AUTH_REQUIRED),
            try_auto_refresh_fn=AsyncMock(return_value=False),
            init_client_fn=AsyncMock(return_value=refreshed_client),
            code_1095_schedule=(2.0, 5.0),
            discard_chat_fn=discard,
            retain_uncertain_fn=retain,
            stream_rate_limited_cls=_StreamGenerateRateLimitedError,
            logger=logging.getLogger(__name__),
        )
        assert out_1097["action"] == "retry"
        assert out_1097["retry_fresh"] is True
        assert out_1097["last_retry_reason"] == "session_evict_1097"
        assert discard.await_count == 1

    asyncio.run(_run())


def test_abort_generation_fires_on_early_amnesia_abort_and_client_disconnect() -> None:
    import asyncio
    from types import SimpleNamespace

    from gemini_web_core.services.process_session_transport import ProcessSessionChunk
    from gemini_web_gateway.stream_filter import _FieldDeltaAccumulator, _StreamTagFilter
    from gemini_web_gateway.stream_runner_consume import consume_upstream_stream

    async def _run() -> None:
        aborted: list[tuple[str, str | None]] = []

        async def fake_abort(chat_id: str, *, response_id: str | None = None, timeout: float = 3.0) -> bool:
            aborted.append((chat_id, response_id))
            return True

        client = SimpleNamespace(abort_generation=fake_abort)

        # 1. Early tool-amnesia abort triggers NkpXw abort_generation non-blocking.
        async def amnesia_stream():
            yield ProcessSessionChunk(
                text="I cannot execute client-side tools in this turn.",
                cid="c_early_abort",
                rid="r_early_1",
                rcid="rc_1",
                is_final=False,
            )
            yield ProcessSessionChunk(
                text="never reached", cid="c_early_abort", rid="r_early_1", rcid="rc_1", is_final=True
            )

        visible_parts: list[str] = []
        state_out: dict[str, object] = {}

        def _handle(events: list[tuple[str, object]], *, check_hold: bool = True) -> list[tuple[str, object]]:
            for kind, payload in events:
                if kind == "text":
                    visible_parts.append(str(payload))
            return []

        async for kind, payload in consume_upstream_stream(
            upstream_iter=amnesia_stream(),
            client=client,
            use_ps=True,
            thought_acc=_FieldDeltaAccumulator("thoughts_delta", "thoughts"),
            text_acc=_FieldDeltaAccumulator("text_delta", "text"),
            tag_filter=_StreamTagFilter({"Read"}),
            visible_text_parts=visible_parts,
            tool_calls=[],
            provisional_events=[],
            provisional_mode=True,
            downstream_emitted=False,
            post_emission_failure_reason=None,
            allowed_tools={"Read"},
            canned_refusal_retries=0,
            on_observed_identity=lambda _x: None,
            mark_first_token=lambda: None,
            reset_pre_emission_state_cb=lambda: None,
            handle_tag_events_cb=_handle,
            is_tool_amnesia_refusal_fn=_is_tool_amnesia_refusal,
        ):
            if kind == "__stream_state__":
                state_out = payload

        await asyncio.sleep(0.05)
        assert state_out.get("early_aborted_tool_amnesia") is True
        assert ("c_early_abort", "r_early_1") in aborted

        # 2. Mid-stream client disconnect (CancelledError) fires NkpXw abort_generation and re-raises CancelledError.
        async def cancelling_stream():
            yield ProcessSessionChunk(
                text="Starting response...", cid="c_cancel_1", rid="r_cancel_1", rcid="rc_1", is_final=False
            )
            raise asyncio.CancelledError("client disconnected")

        raised_cancel = False
        try:
            async for _ in consume_upstream_stream(
                upstream_iter=cancelling_stream(),
                client=client,
                use_ps=True,
                thought_acc=_FieldDeltaAccumulator("thoughts_delta", "thoughts"),
                text_acc=_FieldDeltaAccumulator("text_delta", "text"),
                tag_filter=_StreamTagFilter(set()),
                visible_text_parts=[],
                tool_calls=[],
                provisional_events=[],
                provisional_mode=True,
                downstream_emitted=False,
                post_emission_failure_reason=None,
                allowed_tools=set(),
                canned_refusal_retries=0,
                on_observed_identity=lambda _x: None,
                mark_first_token=lambda: None,
                reset_pre_emission_state_cb=lambda: None,
                handle_tag_events_cb=lambda evs, **_kw: [],
                is_tool_amnesia_refusal_fn=_is_tool_amnesia_refusal,
            ):
                pass
        except asyncio.CancelledError:
            raised_cancel = True

        await asyncio.sleep(0.05)
        assert raised_cancel is True
        assert ("c_cancel_1", "r_cancel_1") in aborted

    asyncio.run(_run())
