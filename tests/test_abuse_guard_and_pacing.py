"""Unit tests for abuse-status hard circuit-breaker, launch jitter, and soft-refusal pacing."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api
from gemini_web_gateway.concurrency import (
    _AccountAbusePausedError,
    _ConcurrencyLimiter,
    _api_error_response_parts,
    _request_jitter_seconds,
)


def test_abuse_status_non_clean_trips_hard_circuit_breaker_and_health_degraded() -> None:
    limiter = _ConcurrencyLimiter(max_concurrent=6)
    limiter.note_client_abuse_status({"is_clean": True, "status_code": None, "signal": None})
    assert limiter.abuse_guard_snapshot()["paused"] is False
    assert limiter.abuse_guard_snapshot()["is_clean"] is True

    # Non-clean status must trip hard pause immediately and surface in health signals.
    limiter.note_client_abuse_status({"is_clean": False, "status_code": 7, "signal": "RESTRICTED"})
    snap = limiter.abuse_guard_snapshot()
    assert snap["paused"] is True
    assert snap["is_clean"] is False
    assert snap["pause_reason"] == "account_abuse_flagged"
    assert snap["pause_remaining_seconds"] > 0
    assert "account_abuse_flagged" in limiter.health_signals()["degraded_reasons"]

    with pytest.raises(_AccountAbusePausedError) as exc_info:
        limiter.reserve(endpoint="/v1/messages", model="neon")
    status, err_type, _msg, headers = _api_error_response_parts(exc_info.value, anthropic=True)
    assert status == 503
    assert err_type == "overloaded_error"
    assert headers.get("x-should-retry") == "false"
    assert int(headers["Retry-After"]) > 0

    # Clean re-check clears the abuse pause.
    limiter.note_client_abuse_status({"is_clean": True, "status_code": None, "signal": None})
    assert limiter.abuse_guard_snapshot()["paused"] is False


def test_consecutive_upstream_blocks_trip_cooldown_and_reset_on_success() -> None:
    limiter = _ConcurrencyLimiter(max_concurrent=6)
    assert limiter.note_upstream_block(status_code=403, reason="forbidden") == 0.0
    assert limiter.note_upstream_block(status_code=429, reason="rate limited") == 0.0
    assert limiter.abuse_guard_snapshot()["paused"] is False

    # 3rd consecutive block trips protective cooldown.
    pause = limiter.note_upstream_block(status_code=429, reason="rate limited")
    assert pause > 0.0
    assert limiter.abuse_guard_snapshot()["paused"] is True
    assert limiter.abuse_guard_snapshot()["pause_reason"] == "upstream_block_cooldown"

    limiter.note_process_session_success("neon")
    assert limiter.abuse_guard_snapshot()["upstream_block_streak"] == 0


def test_request_jitter_and_soft_refusal_burst_backoff(monkeypatch: Any) -> None:
    # Under pytest, jitter defaults to 0.0 for fast deterministic tests.
    assert _request_jitter_seconds() == 0.0

    # Outside pytest, jitter respects configured bounds and soft-refusal scales up under bursts.
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("GEMINI_API_REQUEST_JITTER_MS", "200,400")
    val = _request_jitter_seconds()
    assert 0.2 <= val <= 0.4

    monkeypatch.setenv("GEMINI_API_REQUEST_JITTER_MS", "0")
    assert _request_jitter_seconds() == 0.0

    limiter = _ConcurrencyLimiter(max_concurrent=6)
    d1 = limiter.note_canned_refusal(1)
    assert 2.0 <= d1 <= 3.5
    limiter.note_canned_refusal(1)
    limiter.note_canned_refusal(1)
    # 4th refusal within 120s triggers burst scaling + brief global pace.
    d_burst = limiter.note_canned_refusal(2)
    assert d_burst >= 8.0
    assert limiter._soft_refusal_pace_until > 0.0


def test_messages_returns_503_immediately_when_client_abuse_status_flagged(monkeypatch: Any) -> None:
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    stub = SimpleNamespace(
        _running=True,
        build_label="boq_test",
        _abuse_status={"is_clean": False, "status_code": 9, "signal": "FLAGGED"},
        start_chat=lambda **_kw: SimpleNamespace(metadata=[]),
        generate_content_stream=None,
    )
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))
    called_stream = [0]

    async def _never_called(**_kwargs: Any):
        called_stream[0] += 1
        yield  # pragma: no cover

    monkeypatch.setattr(http_api, "_stream_process_session", _never_called)

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert resp.status_code == 503
        assert resp.headers.get("x-should-retry") == "false"
        assert called_stream[0] == 0

        health = tc.get("/health").json()
        assert health["status"] == "degraded"
        assert "account_abuse_flagged" in health["degraded_reasons"]
        assert health["account_abuse_guard"]["paused"] is True
