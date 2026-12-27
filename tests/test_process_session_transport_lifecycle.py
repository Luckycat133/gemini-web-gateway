"""Offline unit tests for /v1/processSession transport and HTTP API routing."""

from __future__ import annotations

import base64
import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from starlette.testclient import TestClient

from gemini_web_gateway import http_api
from gemini_web_core.services import process_session_transport as ps


def test_webchannel_batch_draining_and_frame_parsing():
    # Build synthetic candidate protobuf with text + thoughts + continuation token
    cand = (
        ps.pb_str(1, "rc_abc123")
        + ps.pb_bytes(2, ps.pb_str(1, "Answer is 391."))
        + ps.pb_bytes(38, ps.pb_bytes(1, ps.pb_str(1, "17 * 23 = 391")))
    )
    ids = ps.pb_str(1, "c_deadbeef12345678") + ps.pb_str(2, "r_feedface12345678")
    m4_4 = ps.pb_bytes(2, ids) + ps.pb_bytes(5, cand) + ps.pb_str(26, "AwAAA_CONT_TOKEN")
    m7_1 = ps.pb_varint(1, 1) + ps.pb_bytes(4, ps.pb_bytes(4, m4_4))
    raw_pb = ps.pb_bytes(2, ps.pb_bytes(7, ps.pb_bytes(1, m7_1)))

    frame = ps.parse_process_session_frame(raw_pb)
    assert frame.cid == "c_deadbeef12345678"
    assert frame.rid == "r_feedface12345678"
    assert frame.rcid == "rc_abc123"
    assert frame.text == "Answer is 391."
    assert frame.thoughts == "17 * 23 = 391"
    assert frame.continuation_token == "AwAAA_CONT_TOKEN"
    assert frame.is_final_candidate is True

    b64 = base64.b64encode(raw_pb).decode("ascii")
    payload = f'[[1,["{b64}"]]]'
    framed = f"{len(payload)}\n{payload}\n"
    # Split mid-payload to verify incremental buffering
    b1, rem = ps.drain_webchannel_batches(framed[:12])
    assert b1 == [] and rem == framed[:12]
    b2, rem2 = ps.drain_webchannel_batches(rem + framed[12:])
    assert len(b2) == 1 and rem2 == ""
    assert b2[0][0][1][0] == b64


def test_http_api_defaults_all_chat_models_to_process_session_and_returns_native_errors(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.delenv("GEMINI_API_PROCESS_SESSION_MODELS", raising=False)

    ps_calls: list[dict[str, Any]] = []
    sg_calls: list[dict[str, Any]] = []
    deleted: list[str] = []
    scheduled: list[tuple[str, dict[str, Any]]] = []
    fail_next_ps = False

    async def fake_ps(**kwargs):
        ps_calls.append(kwargs)
        if fail_next_ps:
            raise RuntimeError("transient processSession error")
        if kwargs.get("continuation"):
            cont_cid, cont_tok = kwargs["continuation"]
            assert cont_cid == "c_mt_ps" and cont_tok == "TOK_T1"
            yield ps.ProcessSessionChunk(
                text="REMEMBERED_8842",
                cid="c_mt_ps",
                rid="r_t2",
                rcid="rc_t2",
                continuation_token="TOK_T2",
                is_final=True,
            )
            return
        if "TEMP_PONG" in kwargs.get("prompt", ""):
            yield ps.ProcessSessionChunk(
                text="TEMP_PONG",
                cid="c_temp_ps",
                rid="r_temp_ps",
                rcid="rc_temp_ps",
                continuation_token="TOK_TEMP",
                is_final=True,
            )
            return
        yield ps.ProcessSessionChunk(
            text="OK_T1",
            cid="c_mt_ps",
            rid="r_t1",
            rcid="rc_t1",
            continuation_token="TOK_T1",
            is_final=True,
        )

    class FakeClient:
        _running = True
        build_label = "boq_test_bl"

        def start_chat(self, metadata=None, model=None):
            return SimpleNamespace(metadata=list(metadata) if metadata else [], model=model)

        async def generate_content_stream(self, **kwargs):
            sg_calls.append(kwargs)
            chat = kwargs["chat"]
            chat.metadata = ["c_sg_fallback", "r_sg", "rc_sg"]
            yield SimpleNamespace(
                text="SG_FALLBACK_OK",
                thoughts="",
                metadata=list(chat.metadata),
                images=[],
            )

    fake_client = FakeClient()

    async def fake_init():
        return fake_client

    async def fake_delete(cid: str) -> bool:
        deleted.append(cid)
        return True

    monkeypatch.setattr(http_api, "initialize_client", fake_init)
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", fake_ps)
    monkeypatch.setattr(http_api, "delete_remote_chat", fake_delete)
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda cid, **kw: scheduled.append((cid, kw)))

    app = http_api.create_app()
    with TestClient(app) as tc:
        # 1. One-shot Hydrogen -> processSession temporary=True STILL actively deletes any server-assigned c_... ID!
        r1 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-hydrogen",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Say TEMP_PONG"}],
            },
        )
        assert r1.status_code == 200
        assert r1.json()["choices"][0]["message"]["content"] == "TEMP_PONG"
        assert ps_calls[-1]["temporary"] is True
        assert "c_temp_ps" in deleted
        temp_policies = [options for cid, options in scheduled if cid == "c_temp_ps"]
        assert temp_policies[0]["retain_chat"] is True
        assert temp_policies[-1]["retain_chat"] is False
        assert temp_policies[-1]["delete_after_seconds"] == 0

        # 2. Multi-turn Hydrogen -> Turn 1 + Turn 2 sticky continuation via ps: token (native temporary=True by default)
        r2a = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Remember 8842"}],
            },
        )
        assert r2a.status_code == 200
        assert r2a.json()["content"][0]["text"] == "OK_T1"
        assert r2a.headers["X-Gemini-Temporary-Chat"] == "1"
        assert ps_calls[-1]["temporary"] is True

        r2b = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "max_tokens": 256,
                "messages": [
                    {"role": "user", "content": "Remember 8842"},
                    {"role": "assistant", "content": "OK_T1"},
                    {"role": "user", "content": "What was the code?"},
                ],
            },
        )
        assert r2b.status_code == 200
        assert r2b.headers["X-Gemini-Sticky-Session"] == "hit"
        assert r2b.json()["content"][0]["text"] == "REMEMBERED_8842"
        assert ps_calls[-1]["temporary"] is True

        # 2b. Neon defaults to native Chat without requiring a model allowlist override.
        r2n_default = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Neon default native chat"}],
            },
        )
        assert r2n_default.status_code == 200
        assert r2n_default.json()["content"][0]["text"] == "OK_T1"
        assert r2n_default.headers["X-Gemini-Temporary-Chat"] == "1"
        assert ps_calls[-1]["model"] == "neon"
        assert ps_calls[-1]["temporary"] is True
        assert sg_calls == []

        monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen,neon")
        r2n = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Neon opt-in non-task chat"}],
            },
        )
        assert r2n.status_code == 200
        assert r2n.json()["content"][0]["text"] == "OK_T1"
        assert r2n.headers["X-Gemini-Temporary-Chat"] == "1"
        assert ps_calls[-1]["model"] == "neon"
        assert ps_calls[-1]["temporary"] is True
        monkeypatch.delenv("GEMINI_API_PROCESS_SESSION_MODELS", raising=False)

        # 3. Carbon also defaults to native Chat with native temporary=True.
        r3 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-carbon",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Carbon check"}],
            },
        )
        assert r3.status_code == 200
        assert r3.json()["choices"][0]["message"]["content"] == "OK_T1"
        assert ps_calls[-1]["model"] == "carbon"
        assert ps_calls[-1]["temporary"] is True
        assert sg_calls == []

        # /health reports process_session_models and process_session_cooldowns
        r_health = tc.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["process_session_models"] == ["auto", "carbon", "helium", "neon"]
        assert r_health.json()["chat_only"] is True
        assert r_health.json()["automatic_transport_fallback"] is False
        assert r_health.json()["process_session_cooldowns"] == {}
        assert r_health.json()["process_session_max_prompt_bytes"] == http_api._DEFAULT_PS_MAX_PROMPT_BYTES

        # 4. A native Chat failure preserves the original error and transport.
        fail_next_ps = True
        r4 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-hydrogen",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Fallback check"}],
            },
        )
        assert r4.status_code == 502
        assert r4.json()["error"]["message"] == "transient processSession error"
        assert sg_calls == []


def test_process_session_health_cooldowns_and_refusal_preserve_native_chat(monkeypatch, tmp_path):
    limiter = http_api._ConcurrencyLimiter(max_concurrent=2, max_queued=4, queue_timeout=2.0)
    # 1st failure does not trip cooldown yet
    assert limiter.note_process_session_failure("neon", threshold=2, cooldown_seconds=60.0) == 0.0
    assert limiter.is_process_session_cooling_down("neon") is False
    # 2nd consecutive failure opens per-model cooldown without affecting hydrogen
    rem = limiter.note_process_session_failure("neon", threshold=2, cooldown_seconds=60.0)
    assert rem > 0.0
    assert limiter.is_process_session_cooling_down("neon") is True
    assert limiter.is_process_session_cooling_down("hydrogen") is False
    assert "neon" in limiter.process_session_cooldowns()
    # Success resets streak and clears cooldown
    limiter.note_process_session_success("neon")
    assert limiter.is_process_session_cooling_down("neon") is False
    assert limiter.process_session_cooldowns() == {}

    # A completed native refusal is returned directly without SDK generation.
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen,neon")
    ps_attempts = 0
    sg_attempts = 0

    async def refusing_ps(**kwargs):
        nonlocal ps_attempts
        ps_attempts += 1
        assert kwargs.get("first_content_timeout") is None
        yield ps.ProcessSessionChunk(
            text="I can't help with that.",
            cid="c_refused_ps",
            rid="r_ref",
            rcid="rc_ref",
            continuation_token="TOK_REF",
            is_final=True,
        )

    class FakeClient:
        _running = True
        build_label = "boq_test_bl"

        def start_chat(self, metadata=None, model=None):
            return SimpleNamespace(metadata=list(metadata) if metadata else [], model=model)

        async def generate_content_stream(self, **kwargs):
            nonlocal sg_attempts
            sg_attempts += 1
            chat = kwargs["chat"]
            chat.metadata = ["c_sg_after_refusal", "r_sg", "rc_sg"]
            yield SimpleNamespace(text="TASK_FALLBACK_OK", thoughts="", metadata=list(chat.metadata), images=[])

    fake_client = FakeClient()

    async def fake_init():
        return fake_client

    async def fake_delete(_cid: str) -> bool:
        return True

    monkeypatch.setattr(http_api, "initialize_client", fake_init)
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", refusing_ps)
    monkeypatch.setattr(http_api, "delete_remote_chat", fake_delete)
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *a, **kw: None)

    with TestClient(http_api.create_app()) as tc:
        r = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Hello neon"}],
            },
        )
        assert r.status_code == 502
        assert r.json()["error"]["message"] == "I can't help with that."
        assert ps_attempts == 4
        assert sg_attempts == 0


def test_mid_stream_disconnect_cancels_and_cleans_up(monkeypatch: Any, tmp_path: Path) -> None:
    """Disconnecting mid-stream propagates cancellation and cleans up without zombie tasks."""
    from gemini_web_gateway.stream_runner import _execute_gemini_stream
    from gemini_web_gateway.sticky_store import StickyChatStore
    from gemini_web_gateway.concurrency import _ConcurrencyLimiter
    from gemini_web_gateway.protocol import _PreparedMessage

    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    stub = SimpleNamespace(_running=True, build_label="boq_test")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub))

    closed = False

    async def fake_ps(**_kwargs: Any):
        nonlocal closed
        try:
            yield ps.ProcessSessionChunk(text="partial", cid="c_disc_1", rid="r_1", rcid="rc_1", is_final=False)
            await asyncio.sleep(10)
        finally:
            closed = True

    monkeypatch.setattr(http_api, "_stream_process_session", fake_ps)

    async def run() -> None:
        store = StickyChatStore()
        limiter = _ConcurrencyLimiter(max_concurrent=1, max_queued=1, queue_timeout=1.0)
        _hit, _cid, _cached, lease = await _execute_gemini_stream(
            store=store,
            limiter=limiter,
            endpoint="/v1/messages",
            model="neon",
            thinking_level="low",
            effective_system="",
            messages=[_PreparedMessage(role="user", fingerprint="u1", text="hi")],
            allowed_tools=set(),
            media_dir=tmp_path / "media",
            base_url="http://127.0.0.1:18090",
        )
        try:
            item = await lease.__anext__()
            assert item[0] == "text"
        finally:
            await lease.aclose()

    asyncio.run(run())
    assert closed is True


def test_release_cids_partial_ownership_and_cleanup_tracking() -> None:
    from types import SimpleNamespace
    from gemini_web_gateway.sticky_store import StickyChatStore

    store = StickyChatStore()
    cleaned: list[tuple[list[str], str | None]] = []

    async def fake_cleanup(cids: list[str], *, retry_delay: float = 1.5, owner_account: str | None = None) -> None:
        cleaned.append((list(cids), owner_account))

    async def run() -> None:
        lease = store.cleanup_lease()
        lease.owner = "acct-a"
        lease.pin("c_owned_1")
        lease.pin("c_owned_2")
        # Simulate another owner pinning c_shared as well.
        store._cid_pins[("acct-b", "c_shared")] = (SimpleNamespace(), 1)
        lease.cids.add("c_shared")

        orig_cleanup = http_api._cleanup_chat_ids
        http_api._cleanup_chat_ids = fake_cleanup
        try:
            await lease.release_cids(["c_owned_1", "c_foreign", "c_owned_1"], cleanup=True)
        finally:
            http_api._cleanup_chat_ids = orig_cleanup

        assert "c_owned_1" not in lease.cids
        assert "c_owned_2" in lease.cids
        assert cleaned == [(["c_owned_1"], "acct-a")]
        assert ("acct-a", "c_foreign") not in store._pending_cid_cleanup

    asyncio.run(run())
