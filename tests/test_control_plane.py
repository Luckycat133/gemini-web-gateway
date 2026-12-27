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
        assert "helium" in stats["by_model"]
        assert stats["by_model"]["helium"]["requests_ok"] == 1

        reqs = client.get("/v1/gateway/requests?limit=10&model=helium&status=ok")
        assert reqs.status_code == 200
        payload = reqs.json()
        assert payload["count"] == 1
        row = payload["requests"][0]
        assert row["model"] == "helium"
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


def test_control_plane_retry_telemetry_and_refusal_counters(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk
    from gemini_web_gateway.telemetry import GatewayTelemetry, RequestRecord

    # Direct RequestRecord defaults preserve backwards compatibility
    bare = RequestRecord(
        id="req_bare",
        timestamp=1.0,
        endpoint="/v1/messages",
        model="helium",
        thinking_level="medium",
        transport="process_session",
        temporary=True,
        sticky_hit=False,
        tools_count=0,
        tool_calls_count=0,
        input_tokens_est=10,
        output_tokens_est=5,
        cached_tokens_est=0,
        wait_ms=1,
        elapsed_ms=20,
        status="ok",
    )
    assert bare.retry_count == 0
    assert bare.retry_reason is None
    bare_dict = bare.to_dict()
    assert bare_dict["retry_count"] == 0
    assert bare_dict["retry_reason"] is None

    # End-to-end self-healed tool_amnesia and canned_refusal retries surface in /stats and /requests
    mode = "tool_amnesia"
    attempts = 0
    amnesia_text = (
        "I apologize, but I do not have access to your local file system or any tools to read, edit, "
        "or execute commands on your machine. Please paste the file contents or apply the patch manually."
    )

    async def fake_process_session(**kwargs):
        nonlocal attempts
        attempts += 1
        if mode == "tool_amnesia" and attempts == 1:
            yield ProcessSessionChunk(text=amnesia_text, is_final=True)
        elif mode == "tool_amnesia":
            yield ProcessSessionChunk(
                text='<tool_call>{"name": "Read", "arguments": {"file_path": "a.py"}}</tool_call>',
                is_final=True,
            )
        elif mode == "canned_refusal" and attempts == 1:
            yield ProcessSessionChunk(text="我是一个文本 AI，这超出了我的能力范围。", is_final=True)
        else:
            yield ProcessSessionChunk(text="CLEAN_OK", is_final=True)

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon,carbon")
    stub_client = SimpleNamespace(
        _running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[])
    )
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 128,
                "tools": [{"name": "Read", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Read a.py"}],
            },
        )
        assert r1.status_code == 200
        assert attempts == 2

        mode = "canned_refusal"
        attempts = 0
        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-carbon",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Say hi"}],
            },
        )
        assert r2.status_code == 200
        assert attempts == 2

        stats = tc.get("/v1/gateway/stats").json()
        assert stats["totals"]["tool_amnesia_retries"] == 1
        assert stats["totals"]["canned_refusal_retries"] == 1
        assert stats["by_model"]["neon"]["tool_amnesia_retries"] == 1
        assert stats["by_model"]["neon"]["canned_refusal_retries"] == 0
        assert stats["by_model"]["carbon"]["canned_refusal_retries"] == 1
        assert stats["by_model"]["carbon"]["tool_amnesia_retries"] == 0

        reqs = tc.get("/v1/gateway/requests?limit=10").json()["requests"]
        by_model = {row["model"]: row for row in reqs}
        assert by_model["neon"]["status"] == "ok"
        assert by_model["neon"]["retry_count"] == 1
        assert by_model["neon"]["retry_reason"] == "tool_amnesia"
        assert by_model["carbon"]["status"] == "ok"
        assert by_model["carbon"]["retry_count"] == 1
        assert by_model["carbon"]["retry_reason"] == "canned_refusal"

    # Unit check: GatewayTelemetry infers retry counters when passed RequestRecord alone
    tel = GatewayTelemetry()
    tel.record(
        RequestRecord(
            id="req_ta",
            timestamp=2.0,
            endpoint="/v1/messages",
            model="neon",
            thinking_level="medium",
            transport="process_session",
            temporary=True,
            sticky_hit=True,
            tools_count=2,
            tool_calls_count=1,
            input_tokens_est=100,
            output_tokens_est=20,
            cached_tokens_est=80,
            wait_ms=0,
            elapsed_ms=100,
            status="ok",
            retry_count=2,
            retry_reason="tool_amnesia",
        )
    )
    snap = tel.stats_snapshot()
    assert snap["totals"]["tool_amnesia_retries"] == 2
    assert snap["by_model"]["neon"]["tool_amnesia_retries"] == 2


def test_health_auth_degradation_and_closed_degraded_reasons_enum(monkeypatch):
    from gemini_web_core import client_wrapper
    from gemini_web_gateway.routes_gateway import _HEALTH_DEGRADED_REASONS

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    limiter = http_api._ConcurrencyLimiter(max_concurrent=4)
    monkeypatch.setattr(http_api, "_ConcurrencyLimiter", lambda **_kwargs: limiter)

    auth_state = {"auth_status": "ready", "auth_reason": None}
    fake_cm = SimpleNamespace(
        _client=SimpleNamespace(_running=True),
        auth_status_snapshot=lambda: dict(auth_state),
    )
    monkeypatch.setattr(client_wrapper, "_client_manager", fake_cm)

    with TestClient(http_api.create_app()) as tc:
        h_ok = tc.get("/health").json()
        assert h_ok["status"] == "ok"
        assert h_ok["degraded_reasons"] == []

        auth_state.update(auth_status="expired", auth_reason="BROWSER_COOKIE_EXPIRED")
        h_exp = tc.get("/health").json()
        assert h_exp["status"] == "degraded"
        assert h_exp["degraded_reasons"] == ["auth_expired"]
        assert set(h_exp["degraded_reasons"]).issubset(_HEALTH_DEGRADED_REASONS)

        auth_state.update(auth_status="uninitialized", auth_reason=None)
        h_miss = tc.get("/health").json()
        assert h_miss["status"] == "degraded"
        assert h_miss["degraded_reasons"] == ["auth_missing"]
        assert set(h_miss["degraded_reasons"]).issubset(_HEALTH_DEGRADED_REASONS)

        from gemini_web_gateway.routes_gateway import _auth_degraded_reason

        assert _auth_degraded_reason("rate_limited", "BROWSER_COOKIE_RATE_LIMITED") == "rate_limited"
        assert _auth_degraded_reason("expired", "BROWSER_COOKIE_RATE_LIMITED") == "rate_limited"
        assert "rate_limited" in _HEALTH_DEGRADED_REASONS

        # Combine auth_expired + queue_wait_high
        auth_state.update(auth_status="expired", auth_reason="HTTP_401")
        ticket = limiter.reserve(endpoint="/v1/messages", model="neon", thinking_level="medium")
        limiter._entries[ticket].enqueued_mono -= 150.0
        try:
            h_both = tc.get("/health").json()
            assert h_both["status"] == "degraded"
            assert set(h_both["degraded_reasons"]) == {"queue_wait_high", "auth_expired"}
            assert set(h_both["degraded_reasons"]).issubset(_HEALTH_DEGRADED_REASONS)
        finally:
            limiter.cancel_reservation(ticket)


def test_requests_canonical_model_alias_filtering_and_config_model_concurrency_limits(monkeypatch):
    from gemini_web_gateway.telemetry import GatewayTelemetry, RequestRecord

    tel = GatewayTelemetry()
    for idx, model_name in enumerate(("helium", "hydrogen", "neon", "carbon", "argon")):
        tel.record(
            RequestRecord(
                id=f"req_{idx}",
                timestamp=float(idx + 1),
                endpoint="/v1/messages",
                model=model_name,
                thinking_level="medium",
                transport="process_session",
                temporary=True,
                sticky_hit=False,
                tools_count=0,
                tool_calls_count=0,
                input_tokens_est=10,
                output_tokens_est=5,
                cached_tokens_est=0,
                wait_ms=0,
                elapsed_ms=50,
                status="ok",
            )
        )

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.delenv("GEMINI_GATEWAY_API_KEY", raising=False)
    monkeypatch.setattr(http_api, "GatewayTelemetry", lambda **_kwargs: tel)

    with TestClient(http_api.create_app()) as tc:
        for query in ("helium", "gemini-4-helium", "hydrogen", "gemini-4-hydrogen", "flash"):
            res = tc.get(f"/v1/gateway/requests?model={query}").json()
            assert res["count"] == 2, query
            assert {r["model"] for r in res["requests"]} == {"helium", "hydrogen"}

        for query in ("carbon", "gemini-4-carbon", "argon", "gemini-4-argon"):
            res = tc.get(f"/v1/gateway/requests?model={query}").json()
            assert res["count"] == 2, query
            assert {r["model"] for r in res["requests"]} == {"carbon", "argon"}

        neon_res = tc.get("/v1/gateway/requests?model=gemini-4-neon").json()
        assert neon_res["count"] == 1
        assert neon_res["requests"][0]["model"] == "neon"

        cfg = tc.get("/v1/gateway/config").json()
        assert cfg["model_concurrency_limits"] == {"neon": 3, "carbon": 2}

        patched_2 = tc.patch("/v1/gateway/config", json={"max_concurrency": 2}).json()
        assert patched_2["model_concurrency_limits"] == {"neon": 2, "carbon": 2}

        patched_1 = tc.patch("/v1/gateway/config", json={"max_concurrency": 1}).json()
        assert patched_1["model_concurrency_limits"] == {"neon": 1, "carbon": 1}

        # Bounds clamping on /v1/gateway/requests limit query parameter
        huge = tc.get("/v1/gateway/requests?limit=999999").json()
        assert huge["count"] <= 500
        neg = tc.get("/v1/gateway/requests?limit=-5").json()
        assert 1 <= neg["count"] <= 500
