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

    req_list = _make_request(b'[1, 2, 3]')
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
