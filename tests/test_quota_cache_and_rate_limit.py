"""Tests for /v1/quota TTL caching, single-flight coalescing, and cooldown shielding."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from gemini_web_gateway import http_api, routes_gateway
from gemini_web_gateway.routes_gateway import _quota_cache_ttl_seconds


def _request(app, method: str, path: str) -> httpx.Response:
    async def _call() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path)

    return asyncio.run(_call())


def _make_app(monkeypatch: pytest.MonkeyPatch, quota_fn):
    monkeypatch.setattr(routes_gateway, "fetch_initialized_quota_summary", quota_fn)
    monkeypatch.setattr(routes_gateway, "get_gemini_client", lambda: object())

    async def _noop_init():
        return object()

    monkeypatch.setattr(routes_gateway, "initialize_client", _noop_init)
    return http_api.create_app()


def test_quota_cache_ttl_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_QUOTA_CACHE_SECONDS", raising=False)
    assert _quota_cache_ttl_seconds() == 60.0

    monkeypatch.setenv("GEMINI_API_QUOTA_CACHE_SECONDS", "0")
    assert _quota_cache_ttl_seconds() == 0.0

    monkeypatch.setenv("GEMINI_API_QUOTA_CACHE_SECONDS", "invalid")
    assert _quota_cache_ttl_seconds() == 60.0

    monkeypatch.setenv("GEMINI_API_QUOTA_CACHE_SECONDS", "-5")
    assert _quota_cache_ttl_seconds() == 60.0


def test_quota_cache_hit_and_refresh_bypass(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict] = []

    async def _fetch(get_fn, init_fn, *, wait_on_cooldown=True):
        calls.append({"wait_on_cooldown": wait_on_cooldown})
        return SimpleNamespace(ok=True, data={"remaining": 100 - len(calls)}, error=None)

    app = _make_app(monkeypatch, _fetch)
    r1 = _request(app, "GET", "/v1/quota")
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["ok"] is True
    assert body1["cached"] is False
    assert body1["data"] == {"remaining": 99}
    assert calls == [{"wait_on_cooldown": False}]

    r2 = _request(app, "GET", "/v1/quota")
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2["cached"] is True
    assert body2["data"] == {"remaining": 99}
    assert len(calls) == 1

    r3 = _request(app, "GET", "/v1/quota?refresh=1")
    assert r3.status_code == 200
    body3 = r3.json()
    assert body3["cached"] is False
    assert body3["data"] == {"remaining": 98}
    assert len(calls) == 2


def test_quota_cache_disabled_when_ttl_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_QUOTA_CACHE_SECONDS", "0")
    counter = {"n": 0}

    async def _fetch(get_fn, init_fn):
        counter["n"] += 1
        return SimpleNamespace(ok=True, data={"n": counter["n"]}, error=None)

    app = _make_app(monkeypatch, _fetch)
    r1 = _request(app, "GET", "/v1/quota")
    r2 = _request(app, "GET", "/v1/quota")
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json()["data"] == {"n": 1}
    assert r2.json()["data"] == {"n": 2}
    assert counter["n"] == 2


def test_quota_single_flight_coalescing(monkeypatch: pytest.MonkeyPatch) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    calls = {"n": 0}

    async def _fetch(get_fn, init_fn, *, wait_on_cooldown=True):
        calls["n"] += 1
        started.set()
        await release.wait()
        return SimpleNamespace(ok=True, data={"shared": True}, error=None)

    async def _run():
        app = _make_app(monkeypatch, _fetch)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            t1 = asyncio.create_task(ac.get("/v1/quota"))
            await started.wait()
            t2 = asyncio.create_task(ac.get("/v1/quota"))
            t3 = asyncio.create_task(ac.get("/v1/quota"))
            await asyncio.sleep(0.02)
            release.set()
            responses = await asyncio.gather(t1, t2, t3)
            assert calls["n"] == 1
            for resp in responses:
                assert resp.status_code == 200
                assert resp.json()["ok"] is True
                assert resp.json()["data"] == {"shared": True}

    asyncio.run(_run())


def test_quota_cooldown_shield_abuse_pause_and_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    async def _fetch(get_fn, init_fn, *, wait_on_cooldown=True):
        calls["n"] += 1
        return SimpleNamespace(ok=True, data={"quota": 50}, error=None)

    from gemini_web_gateway import routes_gateway

    app = _make_app(monkeypatch, _fetch)
    r0 = _request(app, "GET", "/v1/quota")
    assert r0.status_code == 200
    assert calls["n"] == 1

    monkeypatch.setattr(routes_gateway, "_is_quota_rate_limited", lambda *a, **kw: True)
    r1 = _request(app, "GET", "/v1/quota?refresh=1")
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["cached"] is True
    assert b1["stale"] is True
    assert b1["rate_limited"] is True
    assert calls["n"] == 1

    cold_app = _make_app(monkeypatch, _fetch)
    r2 = _request(cold_app, "GET", "/v1/quota?refresh=1")
    assert r2.status_code == 503
    b2 = r2.json()
    assert b2["ok"] is False
    assert b2["rate_limited"] is True
    assert calls["n"] == 1


def test_quota_upstream_rate_limit_error_falls_back_to_stale_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    seq = {"n": 0}

    async def _fetch(get_fn, init_fn, *, wait_on_cooldown=True):
        seq["n"] += 1
        if seq["n"] == 1:
            return SimpleNamespace(ok=True, data={"quota": 80}, error=None)
        return SimpleNamespace(
            ok=False,
            data=None,
            error=SimpleNamespace(code="rate_limited", message="rate limit exceeded"),
        )

    monkeypatch.setenv("GEMINI_API_QUOTA_CACHE_SECONDS", "0")
    app = _make_app(monkeypatch, _fetch)
    r1 = _request(app, "GET", "/v1/quota")
    assert r1.status_code == 200
    assert r1.json()["data"] == {"quota": 80}

    r2 = _request(app, "GET", "/v1/quota")
    assert r2.status_code == 200
    b2 = r2.json()
    assert b2["cached"] is True
    assert b2["stale"] is True
    assert b2["rate_limited"] is True
    assert b2["data"] == {"quota": 80}
