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


def test_limiter_slot_cancels_when_client_disconnects_in_queue(monkeypatch):
    monkeypatch.setattr(http_api, "_DISCONNECT_POLL_SECONDS", 0.02)

    async def scenario():
        limiter = http_api._ConcurrencyLimiter(max_concurrent=2, max_queued=None)
        disconnected = False

        async def is_disconnected():
            return disconnected

        async def disconnect_soon():
            nonlocal disconnected
            await asyncio.sleep(0.05)
            disconnected = True

        async with limiter.slot(endpoint="/v1/messages", model="neon"):
            trigger = asyncio.create_task(disconnect_soon())
            try:
                async with limiter.slot(
                    endpoint="/v1/messages",
                    model="carbon",
                    is_disconnected=is_disconnected,
                ):
                    raise AssertionError("Disconnected queued caller should not acquire heavy semaphore")
            except asyncio.CancelledError:
                pass
            await trigger
            snap = limiter.snapshot()
            assert snap["active"] == 1
            assert snap["queued"] == 0

        final_snap = limiter.snapshot()
        assert final_snap["active"] == 0
        assert final_snap["queued"] == 0

    asyncio.run(scenario())


def test_cancelled_request_is_recorded_in_telemetry_and_logged(monkeypatch, caplog):
    from gemini_web_gateway.telemetry import GatewayTelemetry

    monkeypatch.setattr(http_api, "_DISCONNECT_POLL_SECONDS", 0.02)
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    store = http_api.StickyChatStore()
    limiter = http_api._ConcurrencyLimiter(max_concurrent=1, max_queued=None)
    telemetry = GatewayTelemetry()

    class DummyClient:
        _running = True
        build_label = "boq_ready"

    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=DummyClient()))

    async def scenario():
        disconnected = False

        async def is_disconnected():
            return disconnected

        async def disconnect_soon():
            nonlocal disconnected
            await asyncio.sleep(0.05)
            disconnected = True

        async with limiter.slot(endpoint="/v1/messages", model="neon"):
            _, _, _, events = await http_api._execute_gemini_stream(
                store=store,
                limiter=limiter,
                endpoint="/v1/messages",
                model="carbon",
                thinking_level="medium",
                effective_system="",
                messages=[http_api._PreparedMessage(role="user", text="hello", fingerprint="fp1")],
                allowed_tools=set(),
                media_dir=http_api.Path("/tmp"),
                base_url="http://127.0.0.1:18090",
                one_shot=True,
                temporary_chat=True,
                telemetry=telemetry,
                is_disconnected=is_disconnected,
            )
            trigger = asyncio.create_task(disconnect_soon())
            with caplog.at_level("WARNING", logger=http_api.logger.name):
                try:
                    async for _ in events:
                        pass
                except asyncio.CancelledError:
                    pass
            await trigger

    asyncio.run(scenario())
    stats = telemetry.stats_snapshot()
    assert stats["totals"]["requests_total"] == 1
    assert stats["totals"]["requests_failed"] == 1
    recent = telemetry.recent_requests(limit=5)
    assert len(recent) == 1
    assert recent[0]["error_type"] == "client_cancelled"
    assert recent[0]["error_code"] == "499"
    assert any("gateway_request_cancelled" in rec.getMessage() for rec in caplog.records)


def test_total_retry_budget_stops_long_retry_cascade(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_TOTAL_RETRY_BUDGET_SECONDS", "40")
    monkeypatch.setattr(http_api, "_DISCONNECT_POLL_SECONDS", 0.01)

    class Client:
        _running = True
        build_label = "boq_ready"

    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=Client()))
    fake_now = [1000.0]
    monkeypatch.setattr(http_api.time, "monotonic", lambda: fake_now[0])
    calls = []

    async def slow_refusal(**kwargs):
        calls.append(kwargs)
        # First attempt burns 25s -> remaining budget is 15s < 30s -> must NOT start retry #2!
        fake_now[0] += 25.0
        yield ProcessSessionChunk(
            text="I'm having a hard time fulfilling your request. Can I help you with something else instead?",
            is_final=True,
        )

    monkeypatch.setattr(http_api, "_stream_process_session", slow_refusal)
    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/chat/completions",
            json={"model": "gemini-4-carbon", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 502
    assert len(calls) == 1


def test_health_reports_degraded_when_queue_wait_or_runtime_high(monkeypatch):
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    limiter = http_api._ConcurrencyLimiter(max_concurrent=2, max_queued=None)
    monkeypatch.setattr(http_api, "_ConcurrencyLimiter", lambda **_kwargs: limiter)
    ticket = limiter.reserve(endpoint="/v1/messages", model="carbon", thinking_level="high")
    # Simulate a request stuck in queue for 150s
    limiter._entries[ticket].enqueued_mono -= 150.0

    with TestClient(http_api.create_app()) as tc:
        health = tc.get("/health").json()
        assert health["status"] == "degraded"
        assert "queue_wait_high" in health["degraded_reasons"]
        assert health["oldest_queued_ms"] >= 150_000
        q = tc.get("/v1/gateway/queue").json()
        assert "queue_wait_high" in q["degraded_reasons"]
    limiter.cancel_reservation(ticket)


def test_collect_events_with_disconnect_aborts_non_streaming_consumer(monkeypatch):
    monkeypatch.setattr(http_api, "_DISCONNECT_POLL_SECONDS", 0.02)

    async def scenario():
        cancelled = False
        disconnected = False

        async def slow_events():
            nonlocal cancelled
            try:
                await asyncio.sleep(10)
                yield ("done", {"text": "late"})
            except asyncio.CancelledError:
                cancelled = True
                raise

        async def is_disconnected():
            return disconnected

        async def drop():
            nonlocal disconnected
            await asyncio.sleep(0.05)
            disconnected = True

        t = asyncio.create_task(drop())
        try:
            await http_api._collect_events_with_disconnect(slow_events(), is_disconnected=is_disconnected)
            raise AssertionError("Expected CancelledError on client disconnect")
        except asyncio.CancelledError:
            pass
        await t
        assert cancelled is True

    asyncio.run(scenario())


def test_patch_config_toggles_web_task_approvals_and_surfaces_telemetry(monkeypatch, tmp_path):
    from gemini_web_core.services import web_task_approvals as wta

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    try:
        with TestClient(http_api.create_app()) as tc:
            bad = tc.patch("/v1/gateway/config", json={"web_task_approvals_enabled": "yes"})
            assert bad.status_code == 400
            bad2 = tc.patch("/v1/gateway/config", json={"task_prefer_conversation_allow": 1})
            assert bad2.status_code == 400

            off = tc.patch(
                "/v1/gateway/config",
                json={"web_task_approvals_enabled": False, "task_prefer_conversation_allow": False},
            )
            assert off.status_code == 200
            body_off = off.json()
            assert body_off["web_task_approvals_enabled"] is False
            assert body_off["task_prefer_conversation_allow"] is False

            on = tc.patch(
                "/v1/gateway/config",
                json={"web_task_approvals_enabled": True, "task_prefer_conversation_allow": True},
            )
            assert on.status_code == 200
            body_on = on.json()
            assert body_on["web_task_approvals_enabled"] is True
            assert body_on["task_prefer_conversation_allow"] is True

            health = tc.get("/health").json()
            assert "web_task_approvals" in health
            assert health["web_task_approvals"]["enabled"] is True
            stats = tc.get("/v1/gateway/stats").json()
            assert "web_task_approvals" in stats
            assert stats["web_task_approvals"]["prefer_conversation_allow"] is True
    finally:
        wta.set_web_task_approvals_enabled(None)
