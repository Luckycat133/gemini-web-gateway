"""Unit tests for consolidated route helpers and stream_retry classification."""

from __future__ import annotations

import asyncio
import json

from starlette.requests import Request

from gemini_web_gateway.routes_inference import (
    _contains_lone_surrogate,
    _error_envelope,
    _error_response,
    _read_json_body_with_limit,
)
from gemini_web_gateway.stream_retry import classify_stream_error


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
