"""Unit tests for the lightweight Gemini Web HTTP API with sticky sessions."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api


from tests._http_api_helpers import _make_fake_client  # noqa: F401


def test_fileless_neon_process_session_runs_concurrently_while_carbon_serializes(monkeypatch, tmp_path):
    """Fileless Neon and Carbon /v1/processSession run concurrently via per-model lanes instead of global Semaphore(1)."""
    requested_lanes: list[tuple[str, bool]] = []
    orig_slot = http_api._ConcurrencyLimiter.slot

    def tracking_slot(self, *args, **kwargs):
        requested_lanes.append((str(kwargs.get("model") or ""), bool(kwargs.get("serialized"))))
        return orig_slot(self, *args, **kwargs)

    async def fake_stream_ps(**kwargs):
        yield SimpleNamespace(
            text=f"ok:{kwargs['model']}",
            thoughts="",
            metadata=["c_lane000000000001", "r_1", "rc_1", "ps:tok_1"],
            images=[],
            is_final=True,
        )

    fake_client = SimpleNamespace(_running=True, build_label="boq_test", cookies={"SAPISID": "x"})
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api._ConcurrencyLimiter, "slot", tracking_slot)
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r_neon = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-neon",
                "messages": [{"role": "user", "content": "hi neon"}],
            },
        )
        r_carbon = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-carbon",
                "messages": [{"role": "user", "content": "hi carbon"}],
            },
        )
        assert r_neon.status_code == 200
        assert r_carbon.status_code == 200
        assert ("neon", False) in requested_lanes
        assert ("carbon", False) in requested_lanes


def test_await_or_disconnect_releases_acquired_permit_on_disconnect_race():
    async def scenario():
        sem = asyncio.Semaphore(1)
        await sem.acquire()
        released_on_cancel = []

        async def is_disconnected():
            # Simulate permit becoming available right as disconnect triggers.
            sem.release()
            await asyncio.sleep(0)
            return True

        with pytest.raises(asyncio.CancelledError):
            await http_api._await_or_disconnect(
                sem.acquire(),
                is_disconnected=is_disconnected,
                on_cancel_result=lambda _res: (released_on_cancel.append(True), sem.release()),
            )
        # Semaphore must not be permanently deadlocked!
        await asyncio.wait_for(sem.acquire(), timeout=0.5)
        sem.release()

    asyncio.run(scenario())


def test_sticky_store_record_same_cid_does_not_delete_active_chat(monkeypatch):
    deleted: list[str] = []

    async def fake_cleanup(cids, **_kwargs):
        deleted.extend(cids)

    monkeypatch.setattr(http_api, "_cleanup_chat_ids", fake_cleanup)
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *a, **k: None)

    async def scenario():
        store = http_api.StickyChatStore()
        await store.record(
            model="neon",
            thinking_level="medium",
            system_hash="sys",
            fingerprints=["fp1"],
            metadata=["c_same000000000001", "r_1", "rc_1", "ps:tok1"],
        )
        await store.record(
            model="neon",
            thinking_level="medium",
            system_hash="sys",
            fingerprints=["fp1"],
            metadata=["c_same000000000001", "r_2", "rc_2", "ps:tok2"],
        )
        assert "c_same000000000001" not in deleted

    asyncio.run(scenario())


def test_malformed_json_returns_400_instead_of_500(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    with TestClient(http_api.create_app()) as tc:
        for path in ("/v1/messages", "/v1/messages/count_tokens", "/v1/chat/completions", "/v1/images/generations"):
            resp = tc.post(path, content=b"{invalid json", headers={"Content-Type": "application/json"})
            assert resp.status_code == 400, f"{path} returned {resp.status_code}"


def test_continuation_rejection_retries_fresh_without_auth_refresh(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionContinuationRejectedError

    auth_refresh_calls = 0

    async def fake_refresh(*_args, **_kwargs):
        nonlocal auth_refresh_calls
        auth_refresh_calls += 1
        return True

    attempts = 0

    async def fake_stream_ps(**kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1 and kwargs.get("continuation") is not None:
            raise ProcessSessionContinuationRejectedError(
                "rejected",
                expected_cid="c_old0000000000001",
                actual_cid="c_orphan0000000001",
            )
        yield SimpleNamespace(
            text="fresh-ok",
            thoughts="",
            metadata=["c_new0000000000002", "r_2", "rc_2", "ps:tok2"],
            images=[],
            is_final=True,
        )

    fake_client = SimpleNamespace(_running=True, build_label="boq_test", cookies={"SAPISID": "x"})
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)
    monkeypatch.setattr(http_api, "try_auto_refresh_auth", fake_refresh)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *a, **k: None)

    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-neon",
                "messages": [{"role": "user", "content": "turn 1"}],
            },
        )
        assert r1.status_code == 200
        attempts = 0
        r2 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-neon",
                "messages": [
                    {"role": "user", "content": "turn 1"},
                    {"role": "assistant", "content": "fresh-ok"},
                    {"role": "user", "content": "turn 2"},
                ],
            },
        )
        assert r2.status_code == 200
        assert attempts == 2
        assert auth_refresh_calls == 0


def test_canned_refusal_regex_catches_text_ai_variant():
    assert http_api._CANNED_REFUSAL_RE.match("我是一个文本 AI，这超出了我的能力范围。")
    assert http_api._CANNED_REFUSAL_RE.match("我只是一个语言模型，无法提供这方面的帮助。")
    assert http_api._is_retryable_canned_refusal("我是一个文本 AI，这超出了我的能力范围。")


@pytest.mark.parametrize(
    "sample",
    [
        "<followup_notes>hi</followup_notes>",
        "<followup",
        "prefix <followup_item>ok",
        "<tool_call_id>123</tool_call_id>",
        "<tool_call",
        "before <tool_call_meta>after",
    ],
)
def test_stream_tag_filter_never_loops_on_similar_tag_prefixes(sample):
    flt = http_api._StreamTagFilter({"Read", "Bash"})
    events = flt.feed(sample) + flt.finalize()
    reconstructed = "".join(str(payload) for kind, payload in events if kind == "text")
    assert reconstructed == sample


def test_uncertain_fence_expires_after_ttl_and_unblocks_retries(monkeypatch):
    from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError

    fake_now = [1000.0]
    monkeypatch.setattr(http_api.time, "monotonic", lambda: fake_now[0])
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *a, **k: None)
    store = http_api.StickyChatStore(uncertain_fence_ttl_seconds=60.0)

    async def run():
        await store.record(
            model="carbon",
            thinking_level="high",
            system_hash="sys",
            fingerprints=["u1", "a1"],
            metadata=["c_0000000000000099", "r_1", "rc_1", "ps:tok"],
        )
        await store.retain_uncertain_request(
            model="carbon",
            thinking_level="high",
            system_hash="sys",
            fingerprints=["u1", "a1", "u2"],
            error="noop stall",
        )
        store._mark_uncertain_cid_locked((None, "c_0000000000000099"))

        # Within 60s TTL: both exact retry and continuation are blocked
        with pytest.raises(ProcessSessionUncertainError):
            await store.match_prefix(
                model="carbon",
                thinking_level="high",
                system_hash="sys",
                fingerprints=["u1", "a1", "u2"],
            )
        with pytest.raises(ProcessSessionUncertainError):
            await store.match_prefix(
                model="carbon",
                thinking_level="high",
                system_hash="sys",
                fingerprints=["u1", "a1", "u3"],
            )

        # After 60s TTL: retry is unblocked and poisoned CID checkpoints were evicted
        fake_now[0] += 61.0
        matched = await store.match_prefix(
            model="carbon",
            thinking_level="high",
            system_hash="sys",
            fingerprints=["u1", "a1", "u2"],
        )
        assert matched is None
        assert store.active_count == 0

    asyncio.run(run())


def test_unstarted_stream_lease_aclose_releases_ticket_and_cleanup_pin(monkeypatch, tmp_path):
    fake_client = SimpleNamespace(_running=True, build_label="boq_test", cookies={"SAPISID": "x"})
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *a, **k: None)

    store = http_api.StickyChatStore()
    limiter = http_api._ConcurrencyLimiter(max_concurrent=2, max_queued=4, queue_timeout=5.0)

    async def run():
        await store.record(
            model="hydrogen",
            thinking_level="medium",
            system_hash=http_api._sha256_text(""),
            fingerprints=[
                http_api._prepare_conversation({"messages": [{"role": "user", "content": "hi"}]})[1][0].fingerprint
            ],
            metadata=["c_00000000000000aa", "r_1", "rc_1", "ps:tok"],
        )
        _sys, msgs = http_api._prepare_conversation(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "follow-up"},
                ]
            }
        )
        _hit, _cid, _cached, events = await http_api._execute_gemini_stream(
            store=store,
            limiter=limiter,
            endpoint="/v1/messages",
            model="hydrogen",
            thinking_level="medium",
            effective_system="",
            messages=msgs,
            allowed_tools=set(),
            media_dir=tmp_path,
            base_url="http://127.0.0.1:18090",
        )
        assert limiter.snapshot()["queued"] == 1
        # Close WITHOUT ever calling __anext__()
        await events.aclose()
        assert limiter.snapshot()["queued"] == 0
        assert not store._cid_pins

    asyncio.run(run())


def test_non_streaming_failure_records_telemetry_exactly_once(monkeypatch, tmp_path):
    async def failing_stream_ps(**_kwargs):
        raise RuntimeError("boom upstream")
        yield  # pragma: no cover

    fake_client = SimpleNamespace(_running=True, build_label="boq_test", cookies={"SAPISID": "x"})
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", failing_stream_ps)
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *a, **k: None)

    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert r1.status_code == 502
        r2 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "hello 2"}],
            },
        )
        assert r2.status_code == 502
        stats = tc.get("/v1/gateway/stats").json()
        assert stats["totals"]["requests_total"] == 2
        assert stats["totals"]["requests_failed"] == 2


def test_gateway_input_validation_hardening(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))

    with TestClient(http_api.create_app()) as tc:
        # 1. NaN / Inf queue_timeout_seconds rejected with 400
        bad_nan = tc.patch(
            "/v1/gateway/config",
            content=b'{"queue_timeout_seconds": NaN}',
            headers={"content-type": "application/json"},
        )
        assert bad_nan.status_code == 400
        bad_inf = tc.patch(
            "/v1/gateway/config",
            content=b'{"queue_timeout_seconds": Infinity}',
            headers={"content-type": "application/json"},
        )
        assert bad_inf.status_code == 400

        # 2. Lone UTF-16 surrogate rejected with 400 (never 500 UnicodeEncodeError)
        bad_surr = tc.post(
            "/v1/messages",
            content=b'{"model":"gemini-4-hydrogen","messages":[{"role":"user","content":"\\ud800"}]}',
            headers={"content-type": "application/json"},
        )
        assert bad_surr.status_code == 400
        assert bad_surr.json()["type"] == "error"

        # 3. Anthropic empty messages returns {"type": "error", "error": ...}
        empty_msg = tc.post("/v1/messages", json={"model": "gemini-4-hydrogen", "messages": []})
        assert empty_msg.status_code == 400
        assert empty_msg.json()["type"] == "error"

        # 4. Oversized base64 attachment rejected with 400 before decoding
        with pytest.raises(ValueError, match="50 MiB"):
            http_api._decode_base64_attachment("image/png", "A" * (70 * 1024 * 1024))


def test_auto_and_argon_model_aliases_and_auto_process_session(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    # Alias resolution for Auto and Dec 15, 2026 Argon -> Carbon migration
    for raw_auto in ("auto", "自动", "gemini-auto", "gemini-4-auto", "gemini-自动", "gemini-4-auto[1m]"):
        assert http_api._resolve_model_and_thinking(raw_auto) == ("auto", "low")
    assert http_api._resolve_model_and_thinking("gemini-4-auto", effort="high") == ("auto", "low")

    for raw_argon in ("argon", "4 argon", "gemini-argon", "gemini-4-argon"):
        assert http_api._resolve_model_and_thinking(raw_argon) == ("carbon", "medium")
    assert http_api._resolve_model_and_thinking("gemini-4-argon-high") == ("carbon", "high")
    for raw_helium in (
        "helium",
        "4 helium",
        "gemini-helium",
        "gemini-4-helium",
        "氦",
        "gemini-氦",
        "hydrogen",
        "4 hydrogen",
        "gemini-hydrogen",
        "gemini-4-hydrogen",
        "氢",
    ):
        assert http_api._resolve_model_and_thinking(raw_helium) == ("helium", "medium")
    assert http_api._resolve_model_and_thinking("gemini-4-helium-high") == ("helium", "high")
    assert http_api._resolve_model_and_thinking("gemini-4-hydrogen-high") == ("helium", "high")
    assert http_api._resolve_model_and_thinking("gemini-neon") == ("neon", "medium")
    assert http_api._resolve_model_and_thinking("4 neon") == ("neon", "medium")
    assert http_api._resolve_model_and_thinking("gemini-carbon") == ("carbon", "medium")
    assert http_api._resolve_model_and_thinking("4 carbon") == ("carbon", "medium")

    ps_calls: list[dict] = []

    async def fake_ps(**kwargs):
        ps_calls.append(kwargs)
        yield ProcessSessionChunk(
            text="AUTO_PS_OK", cid="c_auto_1", rid="r_1", rcid="rc_1", continuation_token="T1", is_final=True
        )

    fake_client = SimpleNamespace(_running=True, build_label="boq_test", list_models=lambda: [])
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.delenv("GEMINI_API_PROCESS_SESSION_MODELS", raising=False)
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", fake_ps)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *a, **k: None)

    assert http_api._can_use_process_session(fake_client, "auto", "low", [], None) is True

    with TestClient(http_api.create_app()) as tc:
        m_auto = tc.get("/v1/models/auto")
        assert m_auto.status_code == 200
        assert m_auto.json()["id"] == "gemini-4-auto"
        assert m_auto.json()["effort_levels"] == ["low"]

        m_argon = tc.get("/v1/models/argon")
        assert m_argon.status_code == 200
        assert m_argon.json()["id"] == "gemini-4-carbon"

        m_argon_full = tc.get("/v1/models/gemini-4-argon")
        assert m_argon_full.status_code == 200
        assert m_argon_full.json()["id"] == "gemini-4-carbon"

        for legacy_h in ("helium", "gemini-4-helium", "hydrogen", "gemini-4-hydrogen"):
            m_h = tc.get(f"/v1/models/{legacy_h}")
            assert m_h.status_code == 200
            assert m_h.json()["id"] == "gemini-4-helium"

        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-auto",
                "max_tokens": 256,
                "messages": [{"role": "user", "content": "Hello auto"}],
            },
        )
        assert resp.status_code == 200
        assert resp.json()["content"][0]["text"] == "AUTO_PS_OK"
        assert ps_calls[-1]["model"] == "auto"
        assert ps_calls[-1]["thinking_level"] == "low"


def test_dynamic_live_models_discovery_and_nonblocking_fallback(monkeypatch, tmp_path):
    init_mock = AsyncMock(side_effect=AssertionError("initialize_client must never be called by /v1/models"))
    discovered = [
        SimpleNamespace(model_id="1d44b34bcaa1c04d", model_name="gemini-自动", display_name="自动", is_available=True),
        SimpleNamespace(model_id="56fdd199312815e2", model_name="gemini-氦", display_name="氦", is_available=True),
        SimpleNamespace(
            model_id="797f3d0293f288ad", model_name="gemini-neon", display_name="4 Neon", is_available=True
        ),
        SimpleNamespace(
            model_id="95a4c0abcba24364", model_name="gemini-carbon", display_name="4 Carbon", is_available=True
        ),
        SimpleNamespace(
            model_id="1174000000000005",
            model_name="gemini-lithium",
            display_name="4 Lithium",
            description="Hypothetical 5th Gemini 4 model",
            is_available=True,
        ),
    ]
    live_client = SimpleNamespace(_running=True, list_models=lambda: discovered)

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", init_mock)
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: live_client)

    with TestClient(http_api.create_app()) as tc:
        resp = tc.get("/v1/models")
        assert resp.status_code == 200
        items = resp.json()["data"]
        assert [m["id"] for m in items] == [
            "gemini-4-auto",
            "gemini-4-helium",
            "gemini-4-neon",
            "gemini-4-carbon",
            "gemini-4-lithium",
        ]
        by_id = {m["id"]: m for m in items}
        assert by_id["gemini-4-auto"]["upstream_model_id"] == "1d44b34bcaa1c04d"
        assert by_id["gemini-4-auto"]["effort_levels"] == ["low"]
        assert by_id["gemini-4-auto"]["channel"] == "gemini-web"
        assert by_id["gemini-4-helium"]["upstream_model_id"] == "56fdd199312815e2"
        assert by_id["gemini-4-helium"]["channel"] == "gemini-web"
        assert by_id["gemini-4-lithium"]["upstream_model_id"] == "1174000000000005"
        assert by_id["gemini-4-lithium"]["channel"] == "gemini-web"
        assert by_id["gemini-4-lithium"]["context_length"] == 1048576
        assert by_id["gemini-4-lithium"]["effort_levels"] == ["low", "medium", "high"]

        single_lithium = tc.get("/v1/models/gemini-4-lithium")
        assert single_lithium.status_code == 200
        assert single_lithium.json()["upstream_model_id"] == "1174000000000005"

    # Uninitialized / empty client falls back cleanly without calling initialize_client()
    empty_client = SimpleNamespace(_running=False, list_models=lambda: None)
    assert [m["id"] for m in http_api.build_live_advertised_models(None)] == [
        "gemini-4-auto",
        "gemini-4-helium",
        "gemini-4-neon",
        "gemini-4-carbon",
    ]
    assert [m["id"] for m in http_api.build_live_advertised_models(empty_client)] == [
        "gemini-4-auto",
        "gemini-4-helium",
        "gemini-4-neon",
        "gemini-4-carbon",
    ]
    assert init_mock.await_count == 0


def test_gateway_catalog_exposes_only_web_models_and_migrations(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: None)

    with TestClient(http_api.create_app()) as tc:
        # /v1/models and /v1/models/{id} strictly serve reverse-engineered Gemini Web models only
        default_ids = [m["id"] for m in tc.get("/v1/models").json()["data"]]
        assert default_ids == [
            "gemini-4-auto",
            "gemini-4-helium",
            "gemini-4-neon",
            "gemini-4-carbon",
        ]
        assert tc.get("/v1/models/gemini-nano-banana-3").status_code == 404
        assert tc.get("/v1/models/lyria-4").status_code == 404

        cat = tc.get("/v1/gateway/catalog")
        assert cat.status_code == 200
        cat_json = cat.json()
        assert "api_models" not in cat_json
        assert [m["id"] for m in cat_json["web_models"]] == [
            "gemini-4-auto",
            "gemini-4-helium",
            "gemini-4-neon",
            "gemini-4-carbon",
        ]
        assert cat_json["deprecated_migrations"]["gemini-4-argon"] == "gemini-4-carbon"
        assert cat_json["deprecated_migrations"]["argon"] == "carbon"
        assert cat_json["deprecated_migrations"]["gemini-4-hydrogen"] == "gemini-4-helium"
        assert cat_json["deprecated_migrations"]["hydrogen"] == "helium"


def test_stream_tag_filter_recovers_unclosed_tool_call_and_bracket_tag():
    from gemini_web_gateway.stream_filter import _StreamTagFilter, _is_transient_generation_failure

    flt = _StreamTagFilter({"Edit", "Bash"})
    raw = (
        '<tool_call>\n{"name": "Edit", "arguments": {"file_path": "/tmp/a.swift"}}\n'
        '[tool_call]\n{"name": "Bash", "arguments": {"command": "swift test"}}\n</tool_call>'
    )
    events = flt.feed(raw) + flt.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]
    assert [t["name"] for t in tool_events] == ["Edit", "Bash"]
    assert all(kind == "tool_use" for kind, _ in events)

    # Repeated transient failure phrase truncated mid-sentence on the final repeat must still be caught
    garbled = (
        "I'm having a hard time fulfilling your request. Can I help you with something else instead?"
        "I'm having a hard time fulfilling your request. Can I help you with something else instead?"
        "I'm having a hard"
    )
    assert _is_transient_generation_failure(garbled) is True

    # Half-bracketed and full self-links inside tool arguments must be unwrapped cleanly
    link_raw = (
        '<tool_call>{"name": "Edit", "arguments": {'
        '"new_string": "http://127.0.0.1:18090](http://127.0.0.1:18090)", '
        '"old_string": "[https://example.com/a](https://example.com/a)"}}</tool_call>'
    )
    link_events = flt.feed(link_raw) + flt.finalize()
    link_tools = [payload for kind, payload in link_events if kind == "tool_use"]
    assert len(link_tools) == 1
    assert link_tools[0]["input"]["new_string"] == "http://127.0.0.1:18090"
    assert link_tools[0]["input"]["old_string"] == "https://example.com/a"
