"""Unit tests for the lightweight Gemini Web HTTP API with sticky sessions."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api


from tests._http_api_helpers import _make_fake_client  # noqa: F401


def test_concurrency_limiter_assigns_distinct_isolated_slots():
    async def _run():
        limiter = http_api._ConcurrencyLimiter(max_concurrent=2, max_queued=2, queue_timeout=2.0)
        got: list[int] = []
        entered = asyncio.Event()
        release = asyncio.Event()

        async def worker():
            async with limiter.slot() as slot_id:
                got.append(slot_id)
                if len(got) == 2:
                    entered.set()
                await release.wait()

        t1 = asyncio.create_task(worker())
        t2 = asyncio.create_task(worker())
        await asyncio.wait_for(entered.wait(), timeout=2.0)
        assert sorted(got) == [0, 1]
        assert limiter.snapshot()["active"] == 2
        release.set()
        await asyncio.gather(t1, t2)
        assert limiter.snapshot()["active"] == 0
        assert limiter.snapshot()["queued"] == 0
        await limiter.close()

    asyncio.run(_run())


def test_running_timeout_preserves_another_queued_request_and_original_error():
    async def run():
        limiter = http_api._ConcurrencyLimiter(max_concurrent=1, max_queued=1, queue_timeout=2)
        waiting = asyncio.Event()
        entered = asyncio.Event()

        async def waiter():
            waiting.set()
            async with limiter.slot(serialized=False):
                entered.set()

        other = None
        failure = asyncio.TimeoutError("accepted upstream observation timed out")
        try:
            with pytest.raises(asyncio.TimeoutError) as caught:
                async with limiter.slot(serialized=False):
                    other = asyncio.create_task(waiter())
                    await waiting.wait()
                    assert limiter.snapshot()["queued"] == 1
                    raise failure
            assert caught.value is failure
            assert limiter.snapshot()["queued"] == 1
            assert limiter.snapshot()["rejected"] == 0
            await asyncio.wait_for(other, timeout=2)
            assert entered.is_set()
            assert limiter.snapshot()["active"] == limiter.snapshot()["queued"] == 0
        finally:
            if other is not None and not other.done():
                other.cancel()
                await asyncio.gather(other, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize("sg_cooling", [False, True])
def test_hydrogen_stays_native_when_cooldown_changes_while_queued(monkeypatch, tmp_path, sg_cooling):
    from contextlib import asynccontextmanager
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen")
    monkeypatch.delenv("GEMINI_API_UPSTREAM_TIMEOUT", raising=False)

    async def run():
        first_lane = asyncio.Event()
        requested_lanes = []
        calls = []

        class Limiter(http_api._ConcurrencyLimiter):
            @asynccontextmanager
            async def slot(self, **kwargs):
                if kwargs.get("model") == "hydrogen":
                    requested_lanes.append(kwargs)
                    first_lane.set()
                async with super().slot(**kwargs) as slot_id:
                    yield slot_id

        limiter = Limiter(max_concurrent=2, max_queued=1, queue_timeout=2)

        class Client:
            _running = True
            build_label = "boq_ready"

            def start_chat(self, **_kwargs):
                return SimpleNamespace(metadata=[])

            async def generate_content_stream(self, **kwargs):
                assert limiter._heavy_model_sem.locked()
                calls.append(kwargs)
                yield SimpleNamespace(text="SERIALIZED_SG", thoughts="", images=[])

        client = Client()
        monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
        native_calls = []

        async def native(**kwargs):
            native_calls.append(kwargs)
            yield ProcessSessionChunk(text="NATIVE_CHAT", is_final=True)

        monkeypatch.setattr(http_api, "_stream_process_session", native)

        async def consume():
            _, _, _, stream = await http_api._execute_gemini_stream(
                store=http_api.StickyChatStore(),
                limiter=limiter,
                endpoint="/v1/messages",
                model="hydrogen",
                thinking_level="medium",
                effective_system="",
                messages=[http_api._PreparedMessage(role="user", fingerprint="u", text="Hello")],
                allowed_tools=set(),
                media_dir=tmp_path,
                base_url="http://testserver",
            )
            return [event async for event in stream]

        worker = None
        try:
            # Occupy both slots. The first occupant also holds the SG semaphore.
            async with limiter.slot(serialized=True, check_sg_cooldown=False):
                async with limiter.slot(serialized=False):
                    worker = asyncio.create_task(consume())
                    await asyncio.wait_for(first_lane.wait(), timeout=2)
                    limiter.note_process_session_failure("hydrogen", threshold=1, cooldown_seconds=60)
                    if sg_cooling:
                        limiter.note_stream_generate_1095(cooldown_seconds=60)
                # Native fileless Chat still completes while the SDK lane is held.
                events = await asyncio.wait_for(worker, timeout=2)
                assert ("text", "NATIVE_CHAT") in events
            assert calls == [] and len(native_calls) == 1
            assert native_calls[0]["model"] == "hydrogen" and native_calls[0]["timeout"] == 0.0
            assert len(requested_lanes) == 1
            assert requested_lanes[0]["reserved"] is True
            assert requested_lanes[0]["serialized"] is False
            assert requested_lanes[0]["check_sg_cooldown"] is False
            assert limiter.snapshot()["active"] == limiter.snapshot()["queued"] == 0
            assert limiter.snapshot()["rejected"] == 0
        finally:
            if worker is not None and not worker.done():
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

    asyncio.run(run())


def test_concurrency_limiter_serializes_neon_while_allowing_parallel_hydrogen():
    async def _run():
        limiter = http_api._ConcurrencyLimiter(max_concurrent=2, max_queued=4, queue_timeout=2.0)
        neon1_entered = asyncio.Event()
        neon1_release = asyncio.Event()
        neon2_entered = asyncio.Event()
        hydrogen_done = asyncio.Event()
        overlap_neon = False
        neon_in_flight = 0

        async def neon_worker(entered_ev: asyncio.Event, wait_ev: asyncio.Event | None):
            nonlocal neon_in_flight, overlap_neon
            async with limiter.slot(model="neon"):
                neon_in_flight += 1
                if neon_in_flight > 1:
                    overlap_neon = True
                entered_ev.set()
                if wait_ev is not None:
                    await wait_ev.wait()
                neon_in_flight -= 1

        async def hydrogen_worker():
            async with limiter.slot(model="hydrogen"):
                hydrogen_done.set()

        t_n1 = asyncio.create_task(neon_worker(neon1_entered, neon1_release))
        await asyncio.wait_for(neon1_entered.wait(), timeout=2.0)

        # Queue a 2nd neon request (must wait on heavy lane, NOT consume slot 2)
        t_n2 = asyncio.create_task(neon_worker(neon2_entered, None))
        await asyncio.sleep(0.05)
        assert not neon2_entered.is_set()

        # Hydrogen runs immediately in parallel with neon #1 even while neon #2 is queued!
        t_h = asyncio.create_task(hydrogen_worker())
        await asyncio.wait_for(hydrogen_done.wait(), timeout=2.0)
        await t_h

        neon1_release.set()
        await asyncio.gather(t_n1, t_n2)
        assert not overlap_neon
        assert limiter.snapshot()["active"] == 0
        assert limiter.snapshot()["queued"] == 0
        await limiter.close()

    asyncio.run(_run())


@pytest.mark.parametrize("has_attachment", [False, True])
def test_hydrogen_upload_waits_for_shared_sdk_generation(monkeypatch, tmp_path, has_attachment):
    from contextlib import asynccontextmanager
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")

    async def run():
        lane_requested = asyncio.Event()
        upload_entered = asyncio.Event()
        client = SimpleNamespace(_running=True, build_label="boq_ready")

        class Limiter(http_api._ConcurrencyLimiter):
            @asynccontextmanager
            async def slot(self, **kwargs):
                if kwargs.get("model") == "hydrogen":
                    lane_requested.set()
                async with super().slot(**kwargs) as slot_id:
                    yield slot_id

        limiter = Limiter(max_concurrent=2, max_queued=2)

        async def initialize():
            client._running = True
            return client

        async def native(**kwargs):
            assert client._running, "another SDK generation must not close an active upload"
            assert bool(kwargs["files"]) is has_attachment
            upload_entered.set()
            yield ProcessSessionChunk(text="UPLOAD_SAFE", is_final=True)

        monkeypatch.setattr(http_api, "initialize_client", initialize)
        monkeypatch.setattr(
            http_api,
            "_materialize_attachments",
            AsyncMock(return_value=[str(tmp_path / "message.txt")] if has_attachment else []),
        )
        monkeypatch.setattr(http_api, "_stream_process_session", native)

        async def consume():
            _, _, _, stream = await http_api._execute_gemini_stream(
                store=http_api.StickyChatStore(),
                limiter=limiter,
                endpoint="/v1/messages",
                model="hydrogen",
                thinking_level="medium",
                effective_system="",
                messages=[http_api._PreparedMessage(role="user", fingerprint="upload", text="Read the attachment")],
                allowed_tools=set(),
                media_dir=tmp_path,
                base_url="http://testserver",
            )
            return [event async for event in stream]

        worker = None
        try:
            async with limiter.slot(serialized=True, check_sg_cooldown=False):
                worker = asyncio.create_task(consume())
                await asyncio.wait_for(lane_requested.wait(), timeout=2)
                for _ in range(3):
                    await asyncio.sleep(0)
                assert upload_entered.is_set() is not has_attachment
                # SDK error handling closes its shared session before releasing the lane.
                client._running = False
            events = await asyncio.wait_for(worker, timeout=2)
            assert ("text", "UPLOAD_SAFE") in events
            assert upload_entered.is_set()
        finally:
            if worker is not None and not worker.done():
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

    asyncio.run(run())


def test_code_1095_retries_once_and_preserves_sticky_on_first_hit(monkeypatch, tmp_path):
    """Single transient 1095 retries once while preserving sticky metadata."""
    from gemini_webapi.exceptions import APIError

    calls: list[list[str]] = []

    class Flaky1095Client:
        client = object()
        _running = True

        def start_chat(self, **kwargs):
            return SimpleNamespace(metadata=list(kwargs.get("metadata") or []))

        async def generate_content_stream(self, **kwargs):
            meta_in = list(kwargs["chat"].metadata)
            calls.append(meta_in)
            if len(calls) == 1:
                kwargs["chat"].metadata = ["c_sticky_1095", "r_1", "rc_1"]
                yield SimpleNamespace(
                    thoughts_delta="",
                    thoughts="",
                    text_delta="TURN1_OK",
                    text="TURN1_OK",
                    metadata=kwargs["chat"].metadata,
                    images=[],
                )
                return
            if len(calls) == 2:
                raise APIError("Failed to generate contents (stream). Unknown API error code: 1095.")
            kwargs["chat"].metadata = ["c_sticky_1095", "r_2", "rc_2"]
            yield SimpleNamespace(
                thoughts_delta="",
                thoughts="",
                text_delta="TURN2_RECOVERED",
                text="TURN2_RECOVERED",
                metadata=kwargs["chat"].metadata,
                images=[],
            )

    fake_client = Flaky1095Client()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert r1.status_code == 200
        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "TURN1_OK"},
                    {"role": "user", "content": "Next"},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.json()["content"][0]["text"] == "TURN2_RECOVERED"
        assert calls[1][:1] == ["c_sticky_1095"]
        assert calls[2][:1] == ["c_sticky_1095"]


def test_code_1095_exhausted_returns_429_and_cleans_orphan_chat(monkeypatch, tmp_path):
    """Persistent 1095 (gRPC 8 RESOURCE_EXHAUSTED) returns HTTP 429 + Retry-After and cleans orphan chats."""
    from gemini_webapi.exceptions import APIError

    deleted: list[str] = []

    class Always1095Client:
        client = object()
        _running = True

        def start_chat(self, **kwargs):
            return SimpleNamespace(metadata=["c_orphan_1095"])

        async def generate_content_stream(self, **kwargs):
            self._running = False
            raise APIError("Failed to generate contents (stream). Unknown API error code: 1095.")
            yield  # pragma: no cover

    fake_client = Always1095Client()

    async def fake_init():
        fake_client._running = True
        return fake_client

    async def fake_delete(cid):
        assert fake_client._running is True
        deleted.append(cid)
        return True

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", fake_init)
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", fake_delete)

    with TestClient(http_api.create_app()) as tc:
        r = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert r.status_code == 429
        assert r.headers.get("retry-after") == "20"
        assert r.json()["error"]["type"] == "rate_limit_error"
        assert r.json()["error"]["message"] == "Failed to generate contents (stream). Unknown API error code: 1095."
        assert "c_orphan_1095" in deleted

        # Streaming SSE also emits proper rate_limit_error (not generic api_error)
        r_sse = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert r_sse.status_code == 200
        assert '"type": "rate_limit_error"' in r_sse.text
        error_events = [json.loads(line[6:]) for line in r_sse.text.splitlines() if line.startswith("data: ")]
        assert (
            next(event["error"]["message"] for event in error_events if event.get("type") == "error")
            == r.json()["error"]["message"]
        )


def test_hydrogen_high_uses_process_session_and_serialized_lane_enforces_cooldown(monkeypatch):
    fake_client = SimpleNamespace(_running=True, build_label="boq_test")
    monkeypatch.delenv("GEMINI_API_PROCESS_SESSION_MODELS", raising=False)
    assert http_api._can_use_process_session(fake_client, "hydrogen", "high", [], None) is True
    assert http_api._can_use_process_session(fake_client, "neon", "high", [], None) is True
    assert http_api._can_use_process_session(fake_client, "carbon", "high", [], None) is True
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen,neon")
    assert http_api._can_use_process_session(fake_client, "neon", "high", [], None) is True
    assert http_api._can_use_process_session(fake_client, "carbon", "high", [], None) is False
    monkeypatch.delenv("GEMINI_API_PROCESS_SESSION_MODELS", raising=False)

    async def _run():
        import pytest

        limiter = http_api._ConcurrencyLimiter(max_concurrent=2, max_queued=4, queue_timeout=2.0)
        limiter.note_stream_generate_1095(cooldown_seconds=5.0)
        with pytest.raises(http_api._StreamGenerateRateLimitedError):
            async with limiter.slot(model="hydrogen", serialized=True):
                pass
        # Non-serialized processSession slot is unaffected by StreamGenerate cooldown!
        async with limiter.slot(model="hydrogen", serialized=False) as sid:
            assert sid in (0, 1)
        assert limiter.snapshot()["active"] == 0
        assert limiter.snapshot()["queued"] == 0

    asyncio.run(_run())


def test_carbon_timeout_and_per_request_temporary_override(monkeypatch, tmp_path):
    """Explicit positive budgets retain model floors and per-request temporary overrides."""
    monkeypatch.setenv("GEMINI_API_UPSTREAM_TIMEOUT", "45")
    assert http_api._upstream_timeout("medium", model="carbon") == 90.0
    assert http_api._upstream_timeout("high", model="carbon") == 180.0
    assert http_api._upstream_timeout("low", model="neon") == 60.0
    assert http_api._upstream_timeout("medium", model="neon") == 90.0
    assert http_api._upstream_timeout("high", model="neon") == 120.0
    assert http_api._upstream_timeout("medium", model="hydrogen") == 45.0

    seen: list[dict] = []

    class CarbonClient:
        client = object()
        _running = True

        def start_chat(self, **kwargs):
            return SimpleNamespace(metadata=list(kwargs.get("metadata") or []))

        async def generate_content_stream(self, **kwargs):
            seen.append(
                {"model": kwargs.get("model"), "temporary": kwargs.get("temporary"), "timeout": kwargs.get("timeout")}
            )
            kwargs["chat"].metadata = ["c_carbon_1", "r_1", "rc_1"]
            yield SimpleNamespace(
                thoughts_delta="plan",
                thoughts="plan",
                text_delta="CARBON_OK",
                text="CARBON_OK",
                metadata=kwargs["chat"].metadata,
                images=[],
            )

    fake_client = CarbonClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r_default = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-carbon",
                "max_tokens": 256,
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": "Think hard"}],
            },
        )
        assert r_default.status_code == 200
        assert r_default.headers["X-Gemini-Temporary-Chat"] == "1"
        assert seen[-1] == {"model": "carbon", "temporary": True, "timeout": 180.0}

        r_opt_out = tc.post(
            "/v1/messages",
            headers={"X-Gemini-Temporary": "0"},
            json={
                "model": "gemini-4-carbon",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Persist this one"}],
            },
        )
        assert r_opt_out.status_code == 200
        assert r_opt_out.headers["X-Gemini-Temporary-Chat"] == "0"
        assert seen[-1] == {"model": "carbon", "temporary": False, "timeout": 90.0}


def test_cleanup_chat_ids_also_deletes_task_metadata(monkeypatch):
    """Immediate http_api cleanup calls delete_task_metadata before delete_remote_chat so Tasks tab stays clean."""
    order: list[tuple[str, str]] = []
    fake_client = SimpleNamespace(_running=True, client=object())

    async def fake_del_task(client, cid):
        assert client is fake_client
        order.append(("task", cid))

    async def fake_del_chat(cid):
        order.append(("chat", cid))
        return True

    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_delete_task_metadata", fake_del_task)
    monkeypatch.setattr(http_api, "delete_remote_chat", fake_del_chat)

    asyncio.run(http_api._cleanup_chat_ids(["c_neon_task_1"]))
    assert order == [("task", "c_neon_task_1"), ("chat", "c_neon_task_1")]


def test_canned_refusal_catches_observed_google_error_variants():
    samples = [
        "I'm having a hard time fulfilling your request. Can I help you with something else instead?",
        "I seem to be encountering an error. Can I try something else for you?",
        "I encountered an error doing what you asked. Could you try again?",
        "我只是一个语言模型，无法提供这方面的帮助。",
        "我只会生成文本，你提出的问题超出了我的程序逻辑范畴。",
    ]
    for sample in samples:
        assert http_api._is_retryable_canned_refusal(sample) is True, sample


def test_process_session_prompt_bytes_cap(monkeypatch):
    fake_client = SimpleNamespace(_running=True, build_label="boq_test_bl")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.delenv("GEMINI_API_PROCESS_SESSION_MODELS", raising=False)
    monkeypatch.setenv("GEMINI_API_PS_MAX_PROMPT_BYTES", "64000")

    assert http_api._can_use_process_session(fake_client, "hydrogen", "medium", [], None, prompt_bytes=64000) is True
    assert http_api._can_use_process_session(fake_client, "hydrogen", "medium", [], None, prompt_bytes=64001) is False

    monkeypatch.setenv("GEMINI_API_PS_MAX_PROMPT_BYTES", "0")
    assert http_api._can_use_process_session(fake_client, "hydrogen", "medium", [], None, prompt_bytes=250000) is True


def test_gateway_cors_model_lookup_and_optional_api_key(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.delenv("GEMINI_GATEWAY_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_CORS_ORIGINS", raising=False)

    with TestClient(http_api.create_app()) as tc:
        # Default CORS allows localhost browser UIs while blocking arbitrary third-party websites
        local_preflight = tc.options(
            "/v1/chat/completions",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert local_preflight.status_code == 200
        assert local_preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"

        foreign_preflight = tc.options(
            "/v1/chat/completions",
            headers={
                "Origin": "https://chat.example.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert foreign_preflight.headers.get("access-control-allow-origin") is None

        # Single-model retrieval resolves canonical IDs and short aliases, 404 on unknown
        m_canon = tc.get("/v1/models/gemini-4-neon")
        assert m_canon.status_code == 200
        assert m_canon.json()["id"] == "gemini-4-neon"

        m_alias = tc.get("/v1/models/carbon")
        assert m_alias.status_code == 200
        assert m_alias.json()["id"] == "gemini-4-carbon"

        m_missing = tc.get("/v1/models/does-not-exist")
        assert m_missing.status_code == 404
        assert m_missing.json()["error"]["code"] == "model_not_found"

        h = tc.get("/health").json()
        assert h["auth_required"] is False
        assert h["cors_origins"] == ["http://127.0.0.1:*", "http://localhost:*"]
        assert h["auth_status"] in {"ready", "expired", "uninitialized"}
        assert "auth_reason" in h
        assert h["mac_app_ax_backend"] in {"native", "cua-driver", "unavailable", "unsupported", "disabled"}

    # Explicit GEMINI_API_CORS_ORIGINS="*" opt-in restores wildcard CORS
    monkeypatch.setenv("GEMINI_API_CORS_ORIGINS", "*")
    with TestClient(http_api.create_app()) as tc:
        preflight = tc.options(
            "/v1/chat/completions",
            headers={
                "Origin": "https://chat.example.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "*"
        assert tc.get("/health").json()["cors_origins"] == ["*"]
    monkeypatch.delenv("GEMINI_API_CORS_ORIGINS", raising=False)

    # Optional GEMINI_GATEWAY_API_KEY enforces Bearer or x-api-key while keeping /health & OPTIONS open
    monkeypatch.setenv("GEMINI_GATEWAY_API_KEY", "secret-key-1, secret-key-2")
    with TestClient(http_api.create_app()) as tc:
        assert tc.get("/health").status_code == 200
        assert tc.get("/health").json()["auth_required"] is True
        assert tc.get("/api/hello").status_code == 200
        assert tc.get("/v1/models").status_code == 401
        assert tc.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert tc.get("/v1/models", headers={"Authorization": "Bearer secret-key-1"}).status_code == 200
        assert tc.get("/v1/models", headers={"x-api-key": "secret-key-2"}).status_code == 200
