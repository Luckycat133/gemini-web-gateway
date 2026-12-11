"""Offline unit tests for /v1/processSession transport and HTTP API routing."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from typing import Any

from starlette.testclient import TestClient

from gemini_web_gateway import http_api
from gemini_web_core.services import process_session_transport as ps


def test_sapisidhash_and_api_key_extraction():
    auth = ps.compute_sapisidhash_header(
        {
            "SAPISID": "secret-a",
            "__Secure-1PAPISID": "secret-b",
            "__Secure-3PAPISID": "secret-c",
        },
        origin="https://gemini.google.com",
        timestamp=1700000000,
    )
    parts = auth.split(" ")
    assert parts[0] == "SAPISIDHASH"
    assert parts[1].startswith("1700000000_")
    assert parts[2] == "SAPISID1PHASH"
    assert parts[4] == "SAPISID3PHASH"

    html = '{"other":"123","d2zJAe":"AIzaSyAPW83vTESTKEY1234567890abcdefg","PI9WOb":"CAMS0gYV_TEST_SERVER_TOKEN_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ","x":1}'
    assert ps.extract_process_session_api_key(html) == "AIzaSyAPW83vTESTKEY1234567890abcdefg"
    assert ps.extract_process_session_api_key("<html></html>") is None
    assert ps.extract_process_session_server_token(html) == "CAMS0gYV_TEST_SERVER_TOKEN_0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert ps.extract_process_session_server_token("<html></html>") is None


def test_process_session_models_default_and_override(monkeypatch):
    monkeypatch.delenv("GEMINI_API_PROCESS_SESSION_MODELS", raising=False)
    assert ps.process_session_models() == frozenset({"hydrogen"})

    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen,neon,carbon,unknown")
    assert ps.process_session_models() == frozenset({"hydrogen", "neon", "carbon"})

    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen,neon")
    assert ps.process_session_models() == frozenset({"hydrogen", "neon"})


def test_init_frame_temporary_and_continuation_encoding():
    temp_pb = ps.build_init_frame(
        model_id="56fdd199312815e2",
        model_number=1,
        thinking_level_id=4,
        req_uuid="REQ-UUID-1",
        temporary=True,
    )
    # Extract inner message: outer[1] -> field 8 -> field 5 -> field 1
    m1 = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(temp_pb) if wt == 2)
    m8 = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(m1[1]) if wt == 2)
    m5 = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(m8[8]) if wt == 2)
    m_in = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(m5[5]) if wt == 2)
    inner_fields = {fn: val for fn, _, val in ps.iter_pb_fields(m_in[1])}
    assert inner_fields[46] == 1
    assert inner_fields[80] == 1
    assert inner_fields[81] == 4
    assert inner_fields[97] == 1
    assert 72 not in inner_fields

    cont_pb = ps.build_init_frame(
        model_id="56fdd199312815e2",
        model_number=1,
        thinking_level_id=4,
        req_uuid="REQ-UUID-2",
        temporary=False,
        continuation=("c_1122334455667788", "AwAAAAAAAAAQANM7mBjXKZQp46NCJBo"),
    )
    cm1 = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(cont_pb) if wt == 2)
    cm8 = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(cm1[1]) if wt == 2)
    cm5 = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(cm8[8]) if wt == 2)
    cm_in = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(cm5[5]) if wt == 2)
    c_fields = {fn: val for fn, _, val in ps.iter_pb_fields(cm_in[1])}
    assert 46 not in c_fields
    assert c_fields[97] == 0
    f72 = {fn: val.decode("utf-8") for fn, wt, val in ps.iter_pb_fields(c_fields[72]) if wt == 2}
    assert f72 == {1: "c_1122334455667788", 8: "AwAAAAAAAAAQANM7mBjXKZQp46NCJBo"}

    # Temporary multi-turn continuation keeps field 46 == 1 alongside field 72
    temp_cont_pb = ps.build_init_frame(
        model_id="56fdd199312815e2",
        model_number=1,
        thinking_level_id=4,
        req_uuid="REQ-UUID-3",
        temporary=True,
        continuation=("c_1122334455667788", "AwAAAAAAAAAQANM7mBjXKZQp46NCJBo"),
    )
    tcm1 = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(temp_cont_pb) if wt == 2)
    tcm8 = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(tcm1[1]) if wt == 2)
    tcm5 = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(tcm8[8]) if wt == 2)
    tcm_in = dict((fn, val) for fn, wt, val in ps.iter_pb_fields(tcm5[5]) if wt == 2)
    tc_fields = {fn: val for fn, _, val in ps.iter_pb_fields(tcm_in[1])}
    assert tc_fields[46] == 1
    assert tc_fields[97] == 0
    assert 72 in tc_fields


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


def test_http_api_routes_hydrogen_to_process_session_and_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")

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
        r1 = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-hydrogen",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Say TEMP_PONG"}],
        })
        assert r1.status_code == 200
        assert r1.json()["choices"][0]["message"]["content"] == "TEMP_PONG"
        assert ps_calls[-1]["temporary"] is True
        assert "c_temp_ps" in deleted
        assert scheduled == []

        # 2. Multi-turn Hydrogen -> Turn 1 + Turn 2 sticky continuation via ps: token (native temporary=True by default)
        r2a = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Remember 8842"}],
        })
        assert r2a.status_code == 200
        assert r2a.json()["content"][0]["text"] == "OK_T1"
        assert r2a.headers["X-Gemini-Temporary-Chat"] == "1"
        assert ps_calls[-1]["temporary"] is True

        r2b = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "max_tokens": 256,
            "messages": [
                {"role": "user", "content": "Remember 8842"},
                {"role": "assistant", "content": "OK_T1"},
                {"role": "user", "content": "What was the code?"},
            ],
        })
        assert r2b.status_code == 200
        assert r2b.headers["X-Gemini-Sticky-Session"] == "hit"
        assert r2b.json()["content"][0]["text"] == "REMEMBERED_8842"
        assert ps_calls[-1]["temporary"] is True

        # 2b. Neon -> routes directly to StreamGenerate by default, or via /v1/processSession when opted in
        r2n_default = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Neon default stream_generate"}],
        })
        assert r2n_default.status_code == 200
        assert r2n_default.json()["content"][0]["text"] == "SG_FALLBACK_OK"
        assert r2n_default.headers["X-Gemini-Temporary-Chat"] == "1"
        assert sg_calls[-1]["temporary"] is True
        assert len(sg_calls) == 1

        monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen,neon")
        r2n = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Neon opt-in non-task chat"}],
        })
        assert r2n.status_code == 200
        assert r2n.json()["content"][0]["text"] == "OK_T1"
        assert r2n.headers["X-Gemini-Temporary-Chat"] == "1"
        assert ps_calls[-1]["model"] == "neon"
        assert ps_calls[-1]["temporary"] is True
        monkeypatch.delenv("GEMINI_API_PROCESS_SESSION_MODELS", raising=False)

        # 3. Carbon -> routes directly to StreamGenerate with native temporary=True
        r3 = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-carbon",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Carbon check"}],
        })
        assert r3.status_code == 200
        assert r3.json()["choices"][0]["message"]["content"] == "SG_FALLBACK_OK"
        assert sg_calls[-1]["temporary"] is True
        assert len(sg_calls) == 2

        # /health reports process_session_models and process_session_cooldowns
        r_health = tc.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["process_session_models"] == ["hydrogen"]
        assert r_health.json()["process_session_cooldowns"] == {}
        assert r_health.json()["process_session_max_prompt_bytes"] == http_api._DEFAULT_PS_MAX_PROMPT_BYTES

        # 4. Hydrogen processSession error before emission -> falls back automatically to StreamGenerate
        fail_next_ps = True
        r4 = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-hydrogen",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Fallback check"}],
        })
        assert r4.status_code == 200
        assert r4.json()["choices"][0]["message"]["content"] == "SG_FALLBACK_OK"
        assert len(sg_calls) == 3


def test_process_session_circuit_breaker_and_fast_refusal_fallback(monkeypatch, tmp_path):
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

    # Canned refusal on processSession falls back to StreamGenerate after 1 attempt (not 2)
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen,neon")
    ps_attempts = 0
    sg_attempts = 0

    async def refusing_ps(**kwargs):
        nonlocal ps_attempts
        ps_attempts += 1
        assert kwargs.get("first_content_timeout") == 45.0
        yield ps.ProcessSessionChunk(
            text="I seem to be encountering an error. Can I try something else for you?",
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
        r = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Hello neon"}],
        })
        assert r.status_code == 200
        assert r.json()["content"][0]["text"] == "TASK_FALLBACK_OK"
        assert ps_attempts == 1
        assert sg_attempts == 1
