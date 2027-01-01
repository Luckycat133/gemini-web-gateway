"""Unit tests for consolidated route helpers and stream_retry classification."""

from __future__ import annotations

import asyncio
import json

from starlette.requests import Request

from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError
from gemini_web_gateway.concurrency import (
    _ChatUpstreamError,
    _GatewayOverloadedError,
    _StreamGenerateRateLimitedError,
    _api_error_response_parts,
    _is_retryable_upstream_error,
)
from gemini_web_gateway.routes_inference import (
    _contains_lone_surrogate,
    _error_envelope,
    _error_response,
    _read_json_body_with_limit,
)
from gemini_web_gateway.stream_retry import classify_stream_error
from gemini_web_gateway.telemetry import GatewayTelemetry, RequestRecord


def _make_request(body: bytes, *, content_length: str | None = None) -> Request:
    headers: list[tuple[bytes, bytes]] = []
    if content_length is not None:
        headers.append((b"content-length", content_length.encode("latin-1")))
    sent = False

    async def receive() -> dict[str, object]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/chat/completions",
        "headers": headers,
    }
    return Request(scope, receive)


def test_error_envelope_openai_and_anthropic() -> None:
    oai = _error_envelope("invalid_request_error", "bad input", anthropic=False)
    assert oai == {"error": {"type": "invalid_request_error", "message": "bad input"}}

    anth = _error_envelope("invalid_request_error", "bad input", anthropic=True, extra={"attempts": 2})
    assert anth == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "bad input", "attempts": 2},
    }

    resp = _error_response(429, "rate_limit_error", "slow down", anthropic=True, headers={"Retry-After": "5"})
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "5"
    assert json.loads(resp.body) == {
        "type": "error",
        "error": {"type": "rate_limit_error", "message": "slow down"},
    }


def test_contains_lone_surrogate() -> None:
    assert _contains_lone_surrogate({"a": "hello"}) is False
    assert _contains_lone_surrogate({"a": ["ok", {"b": "\ud800"}]}) is True


def test_read_json_body_with_limit_cases() -> None:
    req_ok = _make_request(b'{"prompt": "hi"}')
    body, code, err_type, msg = asyncio.run(_read_json_body_with_limit(req_ok, max_bytes=1024))
    assert (code, err_type, msg) == (None, None, None)
    assert body == {"prompt": "hi"}

    req_413 = _make_request(b'{"prompt": "hi"}', content_length="2048")
    body, code, err_type, msg = asyncio.run(_read_json_body_with_limit(req_413, max_bytes=1024))
    assert body is None and code == 413 and err_type == "request_too_large"

    req_surr = _make_request(b'{"prompt": "\\ud800"}')
    body, code, err_type, msg = asyncio.run(_read_json_body_with_limit(req_surr, max_bytes=1024))
    assert body is None and code == 400 and "surrogate" in (msg or "").lower()

    req_list = _make_request(b"[1, 2, 3]")
    body, code, err_type, msg = asyncio.run(_read_json_body_with_limit(req_list, max_bytes=1024))
    assert body is None and code == 400 and msg == "Expected JSON object"


def test_classify_stream_error_1095_and_stability() -> None:
    dec_1095 = classify_stream_error(
        RuntimeError("upstream code: 1095"),
        downstream_emitted=False,
        existing_meta=("c_123",),
        prev_cid="c_123",
        client_running=True,
        code_1095_retries=0,
        code_1095_schedule=(2.0,),
        stability_retried=False,
        is_retryable_upstream_error_fn=lambda *a, **kw: False,
        is_pytest=True,
    )
    assert dec_1095.retry_requested is True
    assert dec_1095.preserve_sticky is True
    assert dec_1095.retry_fresh is False
    assert dec_1095.retry_reason == "code_1095"

    dec_stab = classify_stream_error(
        RuntimeError("curl: (56) Connection closed"),
        downstream_emitted=False,
        existing_meta=None,
        prev_cid=None,
        client_running=True,
        code_1095_retries=0,
        code_1095_schedule=(2.0,),
        stability_retried=False,
        is_retryable_upstream_error_fn=lambda *a, **kw: True,
        is_pytest=True,
    )
    assert dec_stab.retry_requested is True
    assert dec_stab.retry_reason == "upstream_stability"
    assert dec_stab.client_reset_mode == "reset_true"

    dec_exhausted = classify_stream_error(
        RuntimeError("upstream code: 1095"),
        downstream_emitted=False,
        existing_meta=None,
        prev_cid="c_999",
        client_running=True,
        code_1095_retries=1,
        code_1095_schedule=(2.0,),
        stability_retried=False,
        is_retryable_upstream_error_fn=lambda *a, **kw: False,
        is_pytest=True,
    )
    assert dec_exhausted.retry_requested is False
    assert dec_exhausted.should_evict_prev_cid is True
    assert dec_exhausted.wrap_rate_limited is True


def test_classify_stream_error_backoff_schedules_and_downstream_guard() -> None:
    schedule = (1.5, 4.0, 9.0)

    first_1095 = classify_stream_error(
        RuntimeError("upstream code: 1095"),
        downstream_emitted=False,
        existing_meta=("c_1",),
        prev_cid="c_1",
        client_running=True,
        code_1095_retries=0,
        code_1095_schedule=schedule,
        stability_retried=False,
        is_retryable_upstream_error_fn=lambda *a, **kw: False,
        is_pytest=False,
    )
    assert first_1095.retry_requested is True
    assert first_1095.retry_delay == 1.5
    assert first_1095.preserve_sticky is True
    assert first_1095.retry_fresh is False
    assert first_1095.increment_code_1095 is True
    assert first_1095.mark_sg_pace is True

    second_1095 = classify_stream_error(
        RuntimeError("upstream code: 1095"),
        downstream_emitted=False,
        existing_meta=("c_1",),
        prev_cid="c_1",
        client_running=True,
        code_1095_retries=1,
        code_1095_schedule=schedule,
        stability_retried=False,
        is_retryable_upstream_error_fn=lambda *a, **kw: False,
        is_pytest=False,
    )
    assert second_1095.retry_requested is True
    assert second_1095.retry_delay == 4.0
    assert second_1095.preserve_sticky is False
    assert second_1095.retry_fresh is True

    after_emit = classify_stream_error(
        RuntimeError("curl: (56) Connection closed"),
        downstream_emitted=True,
        existing_meta=None,
        prev_cid="c_2",
        client_running=False,
        code_1095_retries=0,
        code_1095_schedule=schedule,
        stability_retried=False,
        is_retryable_upstream_error_fn=lambda *a, **kw: True,
        is_pytest=False,
    )
    assert after_emit.retry_requested is False
    assert after_emit.client_reset_mode == "reset_false"
    assert after_emit.should_evict_prev_cid is True
    assert after_emit.wrap_rate_limited is False

    stab_no_reset = classify_stream_error(
        RuntimeError("temporary error"),
        downstream_emitted=False,
        existing_meta=None,
        prev_cid=None,
        client_running=True,
        code_1095_retries=0,
        code_1095_schedule=schedule,
        stability_retried=False,
        is_retryable_upstream_error_fn=_is_retryable_upstream_error,
        is_pytest=False,
    )
    assert stab_no_reset.retry_requested is True
    assert stab_no_reset.retry_reason == "upstream_stability"
    assert stab_no_reset.set_stability_retried is True
    assert stab_no_reset.client_reset_mode is None
    assert stab_no_reset.retry_delay == 0.0


def test_concurrency_error_envelope_mapping() -> None:
    overloaded = _GatewayOverloadedError("busy", retry_after=0)
    status, err_type, msg, headers = _api_error_response_parts(overloaded, anthropic=True)
    assert (status, err_type, msg) == (529, "overloaded_error", "busy")
    assert headers == {"Retry-After": "1"}

    status_oai, err_type_oai, _, headers_oai = _api_error_response_parts(overloaded, anthropic=False)
    assert (status_oai, err_type_oai) == (429, "rate_limit_error")
    assert headers_oai == {"Retry-After": "1"}

    rate_limited = _StreamGenerateRateLimitedError("1095 cooldown", retry_after=12)
    status_rl, err_type_rl, msg_rl, headers_rl = _api_error_response_parts(rate_limited, anthropic=True)
    assert (status_rl, err_type_rl, msg_rl) == (429, "rate_limit_error", "1095 cooldown")
    assert headers_rl == {"Retry-After": "12"}

    completed_fail = _ChatUpstreamError("upstream boom", completed_failure=True)
    status_cf, err_type_cf, msg_cf, headers_cf = _api_error_response_parts(completed_fail, anthropic=False)
    assert (status_cf, err_type_cf, msg_cf) == (502, "api_error", "upstream boom")
    assert headers_cf == {"x-should-retry": "false"}

    uncertain = ProcessSessionUncertainError("uncertain state")
    status_u, err_type_u, msg_u, headers_u = _api_error_response_parts(uncertain, anthropic=True)
    assert (status_u, err_type_u, msg_u) == (502, "api_error", "uncertain state")
    assert headers_u == {"x-should-retry": "false"}


def _make_record(rec_id: str, model: str, status: str, elapsed_ms: int = 100) -> RequestRecord:
    return RequestRecord(
        id=rec_id,
        timestamp=1700000000.0,
        endpoint="/v1/chat/completions",
        model=model,
        thinking_level="low",
        transport="web",
        temporary=False,
        sticky_hit=False,
        tools_count=0,
        tool_calls_count=0,
        input_tokens_est=10,
        output_tokens_est=20,
        cached_tokens_est=0,
        wait_ms=5,
        elapsed_ms=elapsed_ms,
        status=status,
    )


def test_telemetry_recent_requests_snapshot_and_filters() -> None:
    telemetry = GatewayTelemetry(max_recent=3)
    telemetry.record(_make_record("r1", "gemini-4-flash", "ok", 100))
    telemetry.record(_make_record("r2", "flash", "error", 200))
    telemetry.record(_make_record("r3", "neon", "ok", 300))
    telemetry.record(_make_record("r4", "gemini-4-flash", "ok", 400))

    all_recent = telemetry.recent_requests(limit=10)
    assert [r["id"] for r in all_recent] == ["r4", "r3", "r2"]

    all_recent[0]["status"] = "mutated"
    assert telemetry.recent_requests(limit=1)[0]["status"] == "ok"

    flash_only = telemetry.recent_requests(model="flash")
    assert [r["id"] for r in flash_only] == ["r4", "r2"]

    errors_only = telemetry.recent_requests(status="ERROR")
    assert [r["id"] for r in errors_only] == ["r2"]

    stats = telemetry.stats_snapshot()
    assert stats["totals"]["requests_total"] == 4
    assert stats["totals"]["requests_ok"] == 3
    assert stats["totals"]["requests_failed"] == 1


def test_record_stream_telemetry_single_shot_and_states() -> None:
    from gemini_web_gateway.protocol import _estimate_tokens
    from gemini_web_gateway.stream_telemetry import record_stream_telemetry

    telemetry = GatewayTelemetry(max_recent=10)
    state: dict[str, bool] = {}
    now = 1000.0

    wait_ms, elapsed_ms, transport = record_stream_telemetry(
        telemetry=telemetry,
        telemetry_state=state,
        request_record_cls=RequestRecord,
        ticket_id="t-1",
        endpoint="/v1/chat/completions",
        model="gemini-4-helium",
        thinking_level="low",
        used_process_session=True,
        used_temporary=False,
        sticky_hit=True,
        tools_count=1,
        tool_calls=[{"name": "bash"}],
        total_input_tokens_est=100,
        cached_tokens=40,
        estimate_tokens=_estimate_tokens,
        started=now - 0.5,
        slot_acquired_at=now - 0.4,
        retry_count=0,
        last_retry_reason=None,
        tool_amnesia_retries=0,
        canned_refusal_retries=0,
        full_visible="hello world",
    )
    assert state["recorded"] is True
    assert transport == "process_session"
    assert wait_ms >= 0 and elapsed_ms >= 0
    assert telemetry.stats_snapshot()["totals"]["requests_total"] == 1

    # Second call with same telemetry_state must be a no-op (single-shot guard).
    record_stream_telemetry(
        telemetry=telemetry,
        telemetry_state=state,
        request_record_cls=RequestRecord,
        ticket_id="t-1-dup",
        endpoint="/v1/chat/completions",
        model="gemini-4-helium",
        thinking_level="low",
        used_process_session=True,
        used_temporary=False,
        sticky_hit=True,
        tools_count=1,
        tool_calls=[],
        total_input_tokens_est=100,
        cached_tokens=40,
        estimate_tokens=_estimate_tokens,
        started=now - 0.5,
        slot_acquired_at=now - 0.4,
        retry_count=0,
        last_retry_reason=None,
        tool_amnesia_retries=0,
        canned_refusal_retries=0,
        cancelled=True,
    )
    assert telemetry.stats_snapshot()["totals"]["requests_total"] == 1


def test_gateway_patch_config_400_envelopes() -> None:
    import asyncio
    from pathlib import Path
    from types import SimpleNamespace

    from gemini_web_gateway.concurrency import _ConcurrencyLimiter
    from gemini_web_gateway.routes_gateway import build_gateway_routes
    from gemini_web_gateway.sticky_store import StickyChatStore

    routes = build_gateway_routes(
        store=StickyChatStore(idle_ttl_seconds=60.0),
        limiter=_ConcurrencyLimiter(max_concurrent=2),
        telemetry=GatewayTelemetry(max_recent=10),
        media_dir=Path("/tmp"),
    )
    patch_route = next(
        r
        for r in routes
        if getattr(r, "path", None) == "/v1/gateway/config" and "PATCH" in getattr(r, "methods", set())
    )

    async def _call(raw_body: bytes) -> tuple[int, dict[str, object]]:
        sent = False

        async def receive() -> dict[str, object]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw_body, "more_body": False}
            return {"type": "http.request", "body": b"", "more_body": False}

        scope = {
            "type": "http",
            "method": "PATCH",
            "path": "/v1/gateway/config",
            "headers": [],
            "app": SimpleNamespace(state=SimpleNamespace()),
        }
        resp = await patch_route.endpoint(Request(scope, receive))
        return resp.status_code, json.loads(resp.body)

    for bad_body in (
        b"not-json",
        b'{"max_concurrency": 0}',
        b'{"max_concurrency": true}',
        b'{"max_queue": 1001}',
        b'{"queue_timeout_seconds": -1}',
        b'{"web_task_approvals_enabled": "yes"}',
        b'{"task_prefer_conversation_allow": 1}',
    ):
        status, payload = asyncio.run(_call(bad_body))
        assert status == 400
        assert payload["error"]["type"] == "invalid_request_error"
        assert isinstance(payload["error"]["message"], str) and payload["error"]["message"]


def test_stream_execution_helper_contracts() -> None:
    from gemini_web_gateway.stream_helpers import (
        build_done_payload,
        record_emitted_text,
        record_emitted_tool,
    )

    emitted_blocks: list[dict[str, object]] = []
    tool_calls: list[dict[str, object]] = []

    record_emitted_text(emitted_blocks, "hi ")
    record_emitted_text(emitted_blocks, "there")
    assert emitted_blocks == [{"type": "text", "text": "hi there"}]

    tool_call = {"id": "call_1", "name": "read", "input": {"path": "README.md"}}
    tool_calls.append(tool_call)
    record_emitted_tool(emitted_blocks, tool_call)
    assert emitted_blocks[-1] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "read",
        "input": {"path": "README.md"},
    }

    done = build_done_payload(
        cid="c_1",
        saved_images=[],
        full_visible="hi there",
        thinking_text="",
        tool_calls=tool_calls,
        emitted_blocks=emitted_blocks,
    )
    assert isinstance(done, dict)
    assert done.get("chat_id") == "c_1"
    assert done.get("text") == "hi there"


def test_per_attempt_observed_cids_reset_and_uncertain_retains_sticky() -> None:
    import inspect
    from gemini_web_gateway import stream_execution, stream_execution_attempts

    exec_src = inspect.getsource(stream_execution.run_locked_stream_execution)
    assert "exec_state.observed_cids.clear()" in exec_src
    assert "observed_cids.clear()" in exec_src

    attempts_src = inspect.getsource(stream_execution_attempts.handle_attempt_exception)
    uncertain_branch = attempts_src.split("if isinstance(error, ProcessSessionUncertainError):", 1)[1]
    uncertain_return = uncertain_branch.split("return RetryDirective(", 1)[1].split(")", 1)[0]
    assert "suppress_error=True" in uncertain_return
    assert (
        "store.evict_chat"
        not in uncertain_branch.split("elif isinstance(error, ProcessSessionAttachmentScopeChanged):", 1)[0]
    )


def test_refusal_retry_budget_combines_canned_and_tool_amnesia() -> None:
    import inspect
    import re
    from gemini_web_gateway import stream_execution

    src = inspect.getsource(stream_execution.run_locked_stream_execution)
    compact = re.sub(r"\s+", "", src)
    assert "(exec_state.canned_refusal_retries+exec_state.tool_amnesia_retry_count)<3" in compact
    assert (
        "canned_refusal_retries=exec_state.canned_refusal_retries+exec_state.tool_amnesia_retry_count,"
        in compact
    )


def test_concurrency_limiter_reserve_duplicate_ticket_raises() -> None:
    from gemini_web_gateway.concurrency import _ConcurrencyLimiter
    import pytest

    limiter = _ConcurrencyLimiter(max_concurrent=1, max_queued=2)
    tid = limiter.reserve(request_id="dup-ticket-1")
    assert tid == "dup-ticket-1"
    with pytest.raises(ValueError, match="Duplicate reservation ticket_id"):
        limiter.reserve(request_id="dup-ticket-1")
    limiter.cancel_reservation(tid)


def test_refusal_budget_boundary_canned_plus_amnesia_equals_two() -> None:
    from types import SimpleNamespace
    from gemini_web_gateway.concurrency import _ChatUpstreamError
    from gemini_web_gateway.stream_helpers import evaluate_completed_attempt_failure
    import pytest

    limiter = SimpleNamespace(is_process_session_cooling_down=lambda _m: False)
    final_resp = SimpleNamespace(is_final=True, images=[])
    with pytest.raises(_ChatUpstreamError):
        evaluate_completed_attempt_failure(
            candidate_visible="I cannot assist with that.",
            allowed_tools={"Bash"},
            tool_calls=[],
            saved_images=[],
            downstream_emitted=False,
            use_ps=True,
            final_response=final_resp,
            limiter=limiter,
            endpoint="/v1/chat/completions",
            model="neon",
            upstream_timeout=30.0,
            started=0.0,
            slot_acquired_at=0.0,
            completed_failure_retries=0,
            canned_refusal_retries=3,
            backoff_schedule=(1.0,),
            retry_budget_fn=lambda _t: 60.0,
            early_aborted_tool_amnesia=False,
        )


def test_modular_submodules_concurrency_filter_protocol_and_runner() -> None:
    import inspect
    from gemini_web_gateway import (
        concurrency_errors,
        concurrency_limiter,
        sticky_store,
        sticky_store_helpers,
        stream_filter,
        stream_filter_scanner,
        stream_filter_tools,
        stream_runner,
        stream_runner_helpers,
        tool_protocol,
        tool_protocol_media,
        tool_protocol_schemas,
    )

    assert hasattr(concurrency_errors, "_GatewayOverloadedError")
    assert hasattr(concurrency_limiter, "_ConcurrencyLimiter")
    assert hasattr(sticky_store, "StickyChatStore")
    assert hasattr(sticky_store_helpers, "_cleanup_chat_ids")
    assert hasattr(stream_filter, "_FieldDeltaAccumulator")
    assert hasattr(stream_filter_scanner, "_StreamTagFilter")
    assert hasattr(stream_filter_tools, "_ToolCallParserMixin")
    assert hasattr(tool_protocol, "_parse_message")
    assert hasattr(tool_protocol_media, "_estimate_tokens")
    assert hasattr(tool_protocol_schemas, "_compact_schema")
    assert hasattr(stream_runner, "_execute_gemini_stream")
    assert hasattr(stream_runner_helpers, "materialize_attempt_inputs")
    assert inspect.iscoroutinefunction(stream_runner._execute_gemini_stream)

    filt = stream_filter_scanner._StreamTagFilter({"read"})
    events = filt.feed('hello <tool_call>{"name": "read", "arguments": {}}</tool_call>')
    assert any(kind == "text" for kind, _ in events)
    assert any(kind == "tool_use" for kind, _ in events)

    compact = tool_protocol_schemas._compact_schema(
        {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}
    )
    assert compact["type"] == "object"

    assert tool_protocol_media._estimate_tokens("abcd") >= 1


def test_http_api_warmup_non_blocking_and_cleanup_backoff(monkeypatch) -> None:
    import asyncio
    import time
    from types import SimpleNamespace
    from starlette.testclient import TestClient
    from gemini_web_gateway import http_api

    warmup_started = asyncio.Event()
    release_warmup = asyncio.Event()
    cleanup_calls: list[int] = []
    rate_limited = False

    async def _slow_init() -> None:
        warmup_started.set()
        await release_warmup.wait()

    async def _fake_cleanup() -> None:
        cleanup_calls.append(1)
        if rate_limited:
            raise RuntimeError("429 clientratelimited")

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "0")
    monkeypatch.setattr(http_api, "initialize_client", _slow_init)
    monkeypatch.setattr(http_api, "cleanup_due_remote_chats", _fake_cleanup)
    monkeypatch.setattr(
        http_api,
        "list_pending_remote_chat_cleanup",
        lambda: {"c1": {"delete_at": time.time() - 10.0}},
    )
    monkeypatch.setattr(
        http_api,
        "get_gemini_client",
        lambda: SimpleNamespace(is_rate_limited=lambda: rate_limited),
    )

    app = http_api.create_app()
    t0 = time.monotonic()
    with TestClient(app) as client:
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0
        resp = client.get("/health")
        assert resp.status_code in (200, 503)

        # _call_cleanup_due_remote_chats propagates errors; _cleanup_if_due catches rate-limit errors.
        import pytest

        rate_limited = True
        with pytest.raises(RuntimeError, match="429 clientratelimited"):
            asyncio.run(http_api._call_cleanup_due_remote_chats())
        assert len(cleanup_calls) == 1

        release_warmup.set()
