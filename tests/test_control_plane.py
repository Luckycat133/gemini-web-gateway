"""Tests for gateway Control Plane APIs (queue, runtime config, stats, requests)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from starlette.testclient import TestClient

from gemini_web_gateway import http_api


def test_limiter_configure_grow_and_shrink_while_busy():
    async def run():
        limiter = http_api._ConcurrencyLimiter(max_concurrent=2, max_queued=5)
        assert limiter._slot_queue.qsize() == 2

        # Grow from 2 -> 4 while idle
        cfg = limiter.configure(max_concurrent=4, max_queued=None, update_max_queued=True)
        assert cfg["max_concurrency"] == 4
        assert cfg["max_queue"] is None
        assert limiter._slot_queue.qsize() == 4

        # Hold 2 slots active, then shrink 4 -> 1
        async with limiter.slot(model="hydrogen"):
            async with limiter.slot(model="hydrogen"):
                snap = limiter.queue_snapshot()
                assert snap["concurrency"]["active"] == 2
                assert len(snap["running"]) == 2
                limiter.configure(max_concurrent=1)
                # 2 idle drained immediately, 1 active slot marked for retirement
                assert limiter._slot_queue.qsize() == 0
                assert limiter._retired_slots == 1

        # After both active slots release, exactly 1 slot remains in the queue
        assert limiter.snapshot()["active"] == 0
        assert limiter._retired_slots == 0
        assert limiter._slot_queue.qsize() == 1
        assert limiter.queue_snapshot()["running"] == []

    asyncio.run(run())


def test_control_plane_config_and_validation(monkeypatch):
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.delenv("GEMINI_GATEWAY_API_KEY", raising=False)
    app = http_api.create_app()
    with TestClient(app) as client:
        r = client.get("/v1/gateway/config")
        assert r.status_code == 200
        data = r.json()
        assert data["max_concurrency"] >= 1
        assert "max_queue" in data

        # Valid patch
        r = client.patch(
            "/v1/gateway/config",
            json={"max_concurrency": 4, "max_queue": 25, "queue_timeout_seconds": 120},
        )
        assert r.status_code == 200
        patched = r.json()
        assert patched["max_concurrency"] == 4
        assert patched["max_queue"] == 25
        assert patched["queue_timeout_seconds"] == 120.0

        # Reset max_queue back to unbounded (null)
        r = client.patch("/v1/gateway/config", json={"max_queue": None})
        assert r.status_code == 200
        assert r.json()["max_queue"] is None

        # Invalid values rejected with 400
        for bad in (
            {"max_concurrency": 0},
            {"max_concurrency": 99},
            {"max_concurrency": True},
            {"max_queue": -1},
            {"max_queue": "10"},
            {"queue_timeout_seconds": -5},
        ):
            resp = client.patch("/v1/gateway/config", json=bad)
            assert resp.status_code == 400


def test_control_plane_stats_and_requests_record_telemetry_without_leaking_text(monkeypatch):
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.delenv("GEMINI_GATEWAY_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_USE_PROCESS_SESSION", "0")

    class _FakeChat:
        def __init__(self) -> None:
            self.metadata = ["c_test123", "r_test123", "rc_test123"]

    class _FakeClient:
        _running = True

        def start_chat(self, **_kwargs):
            return _FakeChat()

        async def generate_content_stream(self, **_kwargs):
            yield SimpleNamespace(
                text="SECRET_RESPONSE_BODY",
                thoughts="",
                images=[],
                metadata=["c_test123", "r_test123", "rc_test123"],
            )

    fake_client = _FakeClient()
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "current_account_key", lambda: "acct_test")
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *a, **kw: None)

    app = http_api.create_app()
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "SECRET_USER_PROMPT"}],
                "stream": False,
            },
        )
        assert resp.status_code == 200

        q = client.get("/v1/gateway/queue")
        assert q.status_code == 200
        assert q.json()["running"] == []
        assert q.json()["queued"] == []

        stats = client.get("/v1/gateway/stats").json()
        assert stats["totals"]["requests_total"] == 1
        assert stats["totals"]["requests_ok"] == 1
        assert stats["totals"]["requests_failed"] == 0
        assert "hydrogen" in stats["by_model"]
        assert stats["by_model"]["hydrogen"]["requests_ok"] == 1

        reqs = client.get("/v1/gateway/requests?limit=10&model=hydrogen&status=ok")
        assert reqs.status_code == 200
        payload = reqs.json()
        assert payload["count"] == 1
        row = payload["requests"][0]
        assert row["model"] == "hydrogen"
        assert row["status"] == "ok"
        assert row["endpoint"] == "/v1/chat/completions"
        assert "SECRET_USER_PROMPT" not in reqs.text
        assert "SECRET_RESPONSE_BODY" not in reqs.text


def test_control_plane_requires_api_key_when_configured(monkeypatch):
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_GATEWAY_API_KEY", "secret-token")
    app = http_api.create_app()
    with TestClient(app) as client:
        for path in ("/v1/gateway/queue", "/v1/gateway/config", "/v1/gateway/stats", "/v1/gateway/requests"):
            assert client.get(path).status_code == 401
            assert client.get(path, headers={"Authorization": "Bearer secret-token"}).status_code == 200
        assert client.patch("/v1/gateway/config", json={"max_concurrency": 3}).status_code == 401
        assert (
            client.patch(
                "/v1/gateway/config",
                json={"max_concurrency": 3},
                headers={"x-api-key": "secret-token"},
            ).status_code
            == 200
        )
