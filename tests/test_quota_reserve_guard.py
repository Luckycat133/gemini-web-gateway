"""Unit tests for the low-quota reserve guard across endpoints, config, and /health."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from gemini_web_gateway import http_api, quota_reserve, routes_gateway, stream_runner


def _request(app, method: str, path: str, *, json_body: dict | None = None) -> httpx.Response:
    async def _call() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, json=json_body)

    return asyncio.run(_call())


def _patch_gateway_runtime(monkeypatch: pytest.MonkeyPatch, fake_client: object, *, stream_text: str = "ok") -> None:
    async def _init_client():
        return fake_client

    async def _fake_stream(*_args, **_kwargs):
        yield SimpleNamespace(text=stream_text, thoughts="", is_final=True)

    monkeypatch.setattr(http_api, "initialize_client", _init_client)
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(stream_runner, "initialize_client", _init_client)
    monkeypatch.setattr(stream_runner, "build_upstream_stream", lambda **_kwargs: (None, _fake_stream()))
    monkeypatch.setattr(routes_gateway, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(routes_gateway, "initialize_client", _init_client)
    monkeypatch.setattr(routes_gateway, "account_model_tier", lambda _client: "carbon")
    monkeypatch.setattr(routes_gateway, "_latest_quota_snapshot", None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_GATEWAY_API_KEY", raising=False)
    try:
        from gemini_web_core import client_wrapper

        cm = getattr(client_wrapper, "_client_manager", None)
        if cm is not None and hasattr(cm, "_client"):
            monkeypatch.setattr(cm, "_client", fake_client)
    except Exception:
        pass


def test_quota_reserve_config_parsing_and_clamping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_QUOTA_RESERVE_PERCENT", raising=False)
    assert quota_reserve.quota_reserve_percent_config() == (True, 10.0)

    for disabled in ("0", "off", "false", "no", "none", "OFF"):
        monkeypatch.setenv("GEMINI_API_QUOTA_RESERVE_PERCENT", disabled)
        assert quota_reserve.quota_reserve_percent_config() == (False, 0.0)

    for invalid in ("nan", "inf", "-inf", "abc"):
        monkeypatch.setenv("GEMINI_API_QUOTA_RESERVE_PERCENT", invalid)
        assert quota_reserve.quota_reserve_percent_config() == (True, 10.0)

    monkeypatch.setenv("GEMINI_API_QUOTA_RESERVE_PERCENT", "85")
    assert quota_reserve.quota_reserve_percent_config() == (True, 50.0)

    monkeypatch.setenv("GEMINI_API_QUOTA_RESERVE_PERCENT", "-3")
    assert quota_reserve.quota_reserve_percent_config() == (False, 0.0)


def test_evaluate_quota_reserve_fail_open_missing_and_past_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_QUOTA_RESERVE_PERCENT", "10")
    monkeypatch.setattr(routes_gateway, "_latest_quota_snapshot", None)

    empty_client = SimpleNamespace(_running=True)
    status_empty = quota_reserve.evaluate_quota_reserve(empty_client)
    assert status_empty.enabled is True
    assert status_empty.protected is False
    assert status_empty.remaining_percent is None

    past_reset = (datetime.now(timezone.utc) - timedelta(minutes=5)).timestamp()
    stale_client = SimpleNamespace(
        _running=True,
        usage_info={
            "current_5h": {
                "remaining_credits": 0,
                "total_credits": 48000,
                "reset_timestamp": past_reset,
            }
        },
    )
    status_stale = quota_reserve.evaluate_quota_reserve(stale_client)
    assert status_stale.protected is False


def test_endpoints_reject_429_when_at_or_below_reserve_and_pass_when_above(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_QUOTA_RESERVE_PERCENT", "10")
    future_reset = (datetime.now(timezone.utc) + timedelta(minutes=2)).timestamp()

    low_client = SimpleNamespace(
        _running=True,
        usage_info={
            "current_5h": {
                "remaining_credits": 3840,  # 8% of 48000
                "total_credits": 48000,
                "reset_timestamp": future_reset,
            }
        },
    )
    _patch_gateway_runtime(monkeypatch, low_client)
    app = http_api.create_app()

    # OpenAI /v1/chat/completions
    r_oai = _request(
        app,
        "POST",
        "/v1/chat/completions",
        json_body={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_oai.status_code == 429
    assert "Retry-After" in r_oai.headers
    assert r_oai.json()["error"]["type"] == "rate_limit_error"
    assert "Gemini.app" in r_oai.json()["error"]["message"]

    # Anthropic /v1/messages
    r_ant = _request(
        app,
        "POST",
        "/v1/messages",
        json_body={"model": "claude-3-5-sonnet", "max_tokens": 16, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_ant.status_code == 429
    assert "Retry-After" in r_ant.headers
    assert r_ant.json()["error"]["type"] == "rate_limit_error"

    # Responses /v1/responses with 0/48000
    low_client.usage_info["current_5h"]["remaining_credits"] = 0
    r_resp = _request(
        app,
        "POST",
        "/v1/responses",
        json_body={"model": "gpt-4.1", "input": "hi"},
    )
    assert r_resp.status_code == 429
    assert "Retry-After" in r_resp.headers
    assert r_resp.json()["error"]["type"] == "rate_limit_error"

    # Disabling via GEMINI_API_QUOTA_RESERVE_PERCENT=0 allows pass-through
    monkeypatch.setenv("GEMINI_API_QUOTA_RESERVE_PERCENT", "0")
    r_disabled = _request(
        app,
        "POST",
        "/v1/chat/completions",
        json_body={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_disabled.status_code == 200

    # Above reserve floor (50% remaining) passes through with default 10% reserve
    monkeypatch.setenv("GEMINI_API_QUOTA_RESERVE_PERCENT", "10")
    low_client.usage_info["current_5h"]["remaining_credits"] = 24000
    r_ok = _request(
        app,
        "POST",
        "/v1/chat/completions",
        json_body={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert r_ok.status_code == 200


def test_health_reports_quota_reserve_and_snapshot_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_QUOTA_RESERVE_PERCENT", "10")
    future_reset = (datetime.now(timezone.utc) + timedelta(minutes=10)).timestamp()
    client = SimpleNamespace(
        _running=True,
        usage_info={
            "current_5h": {
                "remaining_credits": 2400,  # 5% of 48000
                "total_credits": 48000,
                "reset_timestamp": future_reset,
            }
        },
    )
    _patch_gateway_runtime(monkeypatch, client)
    app = http_api.create_app()

    r = _request(app, "GET", "/health")
    assert r.status_code == 200
    qr = r.json()["quota_reserve"]
    assert qr["enabled"] is True
    assert qr["reserve_percent"] == 10.0
    assert qr["protected"] is True
    assert qr["remaining_percent"] == 5.0
    assert qr["reset_at"] is not None

    # Snapshot fallback when client has no quota attributes
    client_no_quota = SimpleNamespace(_running=True)
    _patch_gateway_runtime(monkeypatch, client_no_quota)
    monkeypatch.setattr(
        routes_gateway,
        "_latest_quota_snapshot",
        {"current_5h": {"remaining_credits": 1000, "total_credits": 48000, "reset_timestamp": future_reset}},
    )
    monkeypatch.setattr(routes_gateway, "_latest_quota_captured_at", quota_reserve.time.monotonic())
    snap_status = quota_reserve.evaluate_quota_reserve(client_no_quota)
    assert snap_status.protected is True
    assert snap_status.source == "quota_snapshot"


def test_snapshot_fallback_account_and_ttl_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_QUOTA_RESERVE_PERCENT", "10")
    future_reset = (datetime.now(timezone.utc) + timedelta(minutes=10)).timestamp()
    low_snapshot = {"current_5h": {"remaining_credits": 1000, "total_credits": 48000, "reset_timestamp": future_reset}}
    monkeypatch.setattr(routes_gateway, "_latest_quota_snapshot", low_snapshot)
    monkeypatch.setattr(routes_gateway, "_latest_quota_captured_at", 1000.0)
    monkeypatch.setattr(quota_reserve.time, "monotonic", lambda: 1010.0)
    monkeypatch.setattr(routes_gateway, "_latest_quota_account", "acct-a")

    # Account A low-quota snapshot does NOT 429 Account B
    client_b = SimpleNamespace(_running=True, account_key="acct-b")
    status_b = quota_reserve.evaluate_quota_reserve(client_b)
    assert status_b.protected is False

    # Account A low-quota snapshot with unknown/None current account is skipped (fail-closed)
    client_unknown = SimpleNamespace(_running=True)
    status_unknown = quota_reserve.evaluate_quota_reserve(client_unknown)
    assert status_unknown.protected is False

    # Same-account low-quota snapshot with fresh monotonic() STILL 429s
    client_a = SimpleNamespace(_running=True, account_key="acct-a")
    status_a = quota_reserve.evaluate_quota_reserve(client_a)
    assert status_a.protected is True
    assert status_a.source == "quota_snapshot"
    with pytest.raises(quota_reserve.QuotaReserveExceededError):
        quota_reserve.check_quota_reserve(client_a)

    # Stale snapshot past cache TTL (age > ttl) is ignored
    monkeypatch.setattr(routes_gateway, "_latest_quota_captured_at", 900.0)
    status_stale = quota_reserve.evaluate_quota_reserve(client_a)
    assert status_stale.protected is False

    # Future-dated / negative-age snapshot (age < 0) is ignored
    monkeypatch.setattr(routes_gateway, "_latest_quota_captured_at", 2000.0)
    status_future = quota_reserve.evaluate_quota_reserve(client_a)
    assert status_future.protected is False

