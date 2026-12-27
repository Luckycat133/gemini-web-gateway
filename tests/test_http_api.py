"""Unit tests for the lightweight Gemini Web HTTP API with sticky sessions."""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api


from tests._http_api_helpers import _make_fake_client  # noqa: F401


@pytest.mark.parametrize("init_fails", [False, True])
def test_slot_client_waits_for_manager_readiness_during_shared_initialization(monkeypatch, init_fails):
    from gemini_web_core import client_manager

    monkeypatch.setattr(client_manager, "COOKIE_MANAGER_AVAILABLE", False)

    async def run():
        started = asyncio.Event()
        release = asyncio.Event()

        class HalfInitializedClient:
            _running = False
            init_calls = 0
            ready = False

            async def init(self, **_kwargs):
                self.init_calls += 1
                # The SDK sets this before awaiting its account/model RPCs.
                self._running = True
                started.set()
                await release.wait()
                if init_fails:
                    raise RuntimeError("account/model initialization failed")
                self.ready = True

        client = HalfInitializedClient()
        manager = client_manager.ClientManager()
        manager._client = client
        monkeypatch.setattr(http_api, "get_gemini_client", manager.get_client)
        monkeypatch.setattr(http_api, "initialize_client", manager.initialize)
        limiter = http_api._ConcurrencyLimiter()
        initial = asyncio.create_task(manager.initialize())
        borrower = None
        try:
            await started.wait()
            borrower = asyncio.create_task(limiter.acquire_slot_client(1))
            await asyncio.sleep(0)
            assert not borrower.done(), "the SDK running flag does not establish manager readiness"
            release.set()
            results = await asyncio.gather(initial, borrower, return_exceptions=True)
            assert client.init_calls == 1
            if init_fails:
                assert all(isinstance(result, RuntimeError) for result in results)
                assert all(str(result) == "account/model initialization failed" for result in results)
            else:
                assert results == [client, client]
                assert client.ready is True
        finally:
            release.set()
            await asyncio.gather(initial, *([borrower] if borrower is not None else []), return_exceptions=True)

    asyncio.run(run())


def test_hydrogen_reacquires_closed_client_before_stream_generate_cooldown(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen")
    previous = SimpleNamespace(_running=True, build_label="boq_previous")
    current = SimpleNamespace(_running=True, build_label="boq_current")
    limiter = http_api._ConcurrencyLimiter()
    limiter.note_stream_generate_1095(cooldown_seconds=60)
    ps_calls = []

    async def initialize():
        return previous if previous._running else current

    async def materialize(*_args, **_kwargs):
        # Another request's SDK error closes the cached transport after init.
        previous._running = False
        return []

    async def process_session(**kwargs):
        ps_calls.append(kwargs)
        assert kwargs["client"] is current
        yield ProcessSessionChunk(text="HYDROGEN_READY", is_final=True)

    monkeypatch.setattr(http_api, "initialize_client", initialize)
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: current)
    monkeypatch.setattr(http_api, "_materialize_attachments", materialize)
    monkeypatch.setattr(http_api, "_stream_process_session", process_session)
    monkeypatch.setattr(http_api, "_ConcurrencyLimiter", lambda **_kwargs: limiter)

    with TestClient(http_api.create_app()) as client:
        response = client.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Readiness check"}],
            },
        )
    assert response.status_code == 200
    assert response.json()["content"][0]["text"] == "HYDROGEN_READY"
    assert len(ps_calls) == 1


def test_http_api_health_hello_models_and_sticky_anthropic_reuse(monkeypatch, tmp_path):
    calls: list[dict] = []
    fake_client = _make_fake_client(calls, images_on_turn=True)
    deleted: list[str] = []

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(side_effect=lambda cid: deleted.append(cid) or True))

    with TestClient(http_api.create_app()) as tc:
        assert tc.head("/api/hello").status_code == 200
        assert tc.get("/api/hello").status_code == 200

        h = tc.get("/health")
        assert h.status_code == 200
        h_json = h.json()
        assert h_json["service"] == "gemini-web-api"
        assert h_json["sticky_hits"] == 0 and h_json["sticky_misses"] == 0

        models = tc.get("/v1/models").json()["data"]
        assert [m["id"] for m in models] == [
            "gemini-4-auto",
            "gemini-4-helium",
            "gemini-4-neon",
            "gemini-4-carbon",
        ]
        by_id = {m["id"]: m for m in models}
        assert by_id["gemini-4-auto"]["effort_levels"] == ["low"]
        assert all(
            by_id[mid]["effort_levels"] == ["low", "medium", "high"]
            for mid in ("gemini-4-helium", "gemini-4-neon", "gemini-4-carbon")
        )

        # Turn 1 (miss) + multimodal image input + generated image output + <FollowUp/> stripped
        png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon[1m]",
                "output_config": {"effort": "high"},
                "system": [{"type": "text", "text": "Be concise", "cache_control": {"type": "ephemeral"}}],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                            {"type": "text", "text": "Turn one question"},
                        ],
                    }
                ],
            },
        )
        assert r1.status_code == 200
        assert r1.headers["x-gemini-sticky-session"] == "miss"
        assert r1.headers["x-gemini-chat-id"] == "c_sticky_1"
        body1 = r1.json()
        assert body1["content"][0] == {"type": "thinking", "thinking": "plan...", "signature": "gemini-web"}
        text1 = body1["content"][1]["text"]
        assert "FollowUp" not in text1
        assert "Hello world" in text1 and "/v1/media/" in text1
        assert calls[0]["model"] == "neon" and calls[0]["thinking_level"] == "high"
        assert calls[0]["timeout"] == 0.0
        assert len(calls[0]["files"]) == 1

        # Verify generated image downloadable via /v1/media/{filename}
        media_name = text1.split("/v1/media/")[1].split(")")[0]
        img_resp = tc.get(f"/v1/media/{media_name}")
        assert img_resp.status_code == 200 and img_resp.content == b"PNGDATA"

        # Turn 2 with prefix [U1, A1] -> sticky HIT, sends ONLY delta user prompt
        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "output_config": {"effort": "high"},
                "system": "Be concise",
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                            {"type": "text", "text": "Turn one question"},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": text1}]},
                    {"role": "user", "content": "Followup question"},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["x-gemini-sticky-session"] == "hit"
        assert r2.headers["x-gemini-chat-id"] == "c_sticky_1"
        assert calls[1]["prompt"] == "Followup question"
        assert calls[1]["initial_metadata"] == ["c_sticky_1", "r_1", "rc_1"]
        assert "Second turn!" in r2.json()["content"][0]["text"]

        h2 = tc.get("/health").json()
        assert h2["sticky_hits"] == 1 and h2["sticky_misses"] == 1 and h2["sticky_chats"] == 1

    # Shutdown cleans up owned remote chat once
    assert deleted == ["c_sticky_1"]


def test_http_api_anthropic_sse_followup_strip_and_openai_routes(monkeypatch, tmp_path):
    calls: list[dict] = []
    fake_client = _make_fake_client(calls, images_on_turn=False)
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        # Anthropic SSE stream strips split <FollowUp .../> and includes signature_delta
        sse_resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen-medium",
                "stream": True,
                "messages": [{"role": "user", "content": "Stream test with 2 < 3 math"}],
            },
        )
        assert sse_resp.status_code == 200
        raw = sse_resp.text
        assert "event: message_start" in raw
        assert '"type": "thinking_delta"' in raw
        assert '"type": "signature_delta"' in raw
        assert '"type": "text_delta"' in raw
        assert "FollowUp" not in raw
        assert "event: message_stop" in raw

        # OpenAI SSE stream + include_usage
        oai = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-hydrogen",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "OpenAI stream"}],
            },
        )
        assert oai.status_code == 200
        assert "FollowUp" not in oai.text
        assert "data: [DONE]" in oai.text
        data_lines = [
            line[6:] for line in oai.text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"
        ]
        parsed = [json.loads(item) for item in data_lines]
        assert any(p["choices"][0]["delta"].get("content") for p in parsed if p["choices"])
        assert any(p.get("usage", {}).get("prompt_tokens", 0) > 0 for p in parsed)

        # OpenAI non-streaming has prompt_tokens > 0
        oai_sync = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Count my prompt tokens please"}],
            },
        )
        assert oai_sync.status_code == 200
        assert oai_sync.json()["usage"]["prompt_tokens"] > 0

        # OpenAI image generations
        im = tc.post(
            "/v1/images/generations",
            json={
                "model": "gemini-4-hydrogen",
                "prompt": "A small boat",
                "response_format": "b64_json",
            },
        )
        assert im.status_code == 200
        assert calls[-1]["timeout"] == 0.0
        im_data = im.json()["data"][0]
        assert "/v1/media/" in im_data["url"]
        assert base64.b64decode(im_data["b64_json"]) == b"PNGDATA"


def test_http_api_tool_calling_anthropic_and_openai_sticky_reuse(monkeypatch, tmp_path):
    calls: list[dict] = []

    class FakeChat:
        def __init__(self, metadata=None, model=None):
            self.metadata = list(metadata) if metadata else []
            self.model = model

    class FakeToolClient:
        client = object()

        def start_chat(self, **kwargs):
            return FakeChat(**kwargs)

        async def generate_content_stream(self, **kwargs):
            chat = kwargs["chat"]
            calls.append({**kwargs, "initial_metadata": list(chat.metadata)})
            if not chat.metadata:
                chat.metadata = ["c_tool_1", "r_t1", "rc_t1"]
                yield SimpleNamespace(
                    thoughts_delta="",
                    thoughts="",
                    text_delta="Checking file now.\n<to",
                    text="Checking file now.\n<to",
                    metadata=chat.metadata,
                    images=[],
                )
                yield SimpleNamespace(
                    thoughts_delta="",
                    thoughts="",
                    text_delta='ol_call>\n{"name": "Read", "arguments": {"file_path": "/tmp/a.txt"}}\n</tool_call>\n<FollowUp label="x" query="y"/>',
                    text='Checking file now.\n<tool_call>\n{"name": "Read", "arguments": {"file_path": "/tmp/a.txt"}}\n</tool_call>\n<FollowUp label="x" query="y"/>',
                    metadata=chat.metadata,
                    images=[],
                )
            else:
                chat.metadata = ["c_tool_1", "r_t2", "rc_t2"]
                yield SimpleNamespace(
                    thoughts_delta="",
                    thoughts="",
                    text_delta='Done: version 0.24.10<FollowUp label="next" query="n"/>',
                    text='Done: version 0.24.10<FollowUp label="next" query="n"/>',
                    metadata=chat.metadata,
                    images=[],
                )

    fake_client = FakeToolClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [
        {
            "name": "Read",
            "description": "Read a file from disk.",
            "input_schema": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        }
    ]

    with TestClient(http_api.create_app()) as tc:
        # Anthropic SSE tool call Turn 1 -> tool_result Turn 2 (with base64 image)
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "stream": True,
                "system": "Be helpful.",
                "tools": tools,
                "messages": [{"role": "user", "content": "Read /tmp/a.txt"}],
            },
        )
        assert r1.status_code == 200
        assert r1.headers["x-gemini-sticky-session"] == "miss"
        sse_raw = r1.text
        assert '"type": "tool_use"' in sse_raw
        assert '"name": "Read"' in sse_raw
        assert '"type": "input_json_delta"' in sse_raw
        assert '"stop_reason": "tool_use"' in sse_raw
        assert "<tool_call>" not in sse_raw
        assert "FollowUp" not in sse_raw

        # Extract tool_use id from SSE output
        tool_id = None
        for line in sse_raw.splitlines():
            if line.startswith("data: ") and '"type": "tool_use"' in line:
                tool_id = json.loads(line[6:])["content_block"]["id"]
                break
        assert tool_id

        png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode("ascii")
        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "system": "Be helpful.",
                "tools": tools,
                "messages": [
                    {"role": "user", "content": "Read /tmp/a.txt"},
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "Checking file now."},
                            {"type": "tool_use", "id": tool_id, "name": "Read", "input": {"file_path": "/tmp/a.txt"}},
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_id,
                                "content": [
                                    {"type": "text", "text": "0.24.10"},
                                    {
                                        "type": "image",
                                        "source": {"type": "base64", "media_type": "image/png", "data": png_b64},
                                    },
                                ],
                            }
                        ],
                    },
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["x-gemini-sticky-session"] == "hit"
        assert calls[1]["initial_metadata"] == ["c_tool_1", "r_t1", "rc_t1"]
        assert calls[1]["prompt"].startswith(f"[tool_result:{tool_id}] 0.24.10")
        assert "Client parser active for tools: Read." in calls[1]["prompt"]
        assert len(calls[1]["files"]) == 1
        assert r2.json()["stop_reason"] == "end_turn"
        assert "0.24.10" in r2.json()["content"][0]["text"]
        assert "FollowUp" not in r2.json()["content"][0]["text"]

        # OpenAI non-streaming tool call Turn 1 -> role=tool Turn 2 hits sticky
        oai_tools = [
            {
                "type": "function",
                "function": {
                    "name": "Read",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}},
                },
            }
        ]
        o1 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-neon",
                "tools": oai_tools,
                "messages": [{"role": "user", "content": "OpenAI read /tmp/a.txt"}],
            },
        )
        assert o1.status_code == 200
        o1_body = o1.json()
        assert o1_body["choices"][0]["finish_reason"] == "tool_calls"
        oai_tc = o1_body["choices"][0]["message"]["tool_calls"][0]
        assert oai_tc["function"]["name"] == "Read"

        o2 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-neon",
                "tools": oai_tools,
                "messages": [
                    {"role": "user", "content": "OpenAI read /tmp/a.txt"},
                    o1_body["choices"][0]["message"],
                    {"role": "tool", "tool_call_id": oai_tc["id"], "content": "0.24.10"},
                ],
            },
        )
        assert o2.status_code == 200
        assert o2.headers["x-gemini-sticky-session"] == "hit"
        assert o2.json()["choices"][0]["finish_reason"] == "stop"
        assert "0.24.10" in o2.json()["choices"][0]["message"]["content"]


def test_stream_tag_filter_preserves_angle_brackets_and_invalid_tool_calls():
    filt = http_api._StreamTagFilter({"Read"})
    events = []
    for piece in [
        "x < y and 1 <foo",
        " > 2\n",
        "<tool_call>",
        '{"name":"Unknown","arguments":{}}',
        "</tool_call>",
        "<FollowUp label='a'/>",
    ]:
        events.extend(filt.feed(piece))
    events.extend(filt.finalize())
    combined_text = "".join(payload for kind, payload in events if kind == "text")
    assert "x < y and 1 <foo > 2" in combined_text
    assert '{"name":"Unknown"' in combined_text
    assert "FollowUp" not in combined_text
    assert all(kind == "text" for kind, _ in events)


def test_sticky_chat_store_checkpoint_cap(monkeypatch):
    deleted: list[str] = []
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(side_effect=lambda cid: deleted.append(cid) or True))

    async def _run() -> None:
        store = http_api.StickyChatStore(max_sessions=32, max_checkpoints_per_chat=4)
        for i in range(1, 7):
            fps = [f"fp_{j}" for j in range(1, i + 1)]
            await store.record(
                model="hydrogen",
                thinking_level="medium",
                system_hash="sys",
                fingerprints=fps,
                metadata=["c_same", f"r_{i}", f"rc_{i}"],
            )
        assert store.active_count == 4
        assert store.chat_count == 1
        assert deleted == []
        await store.close()
        assert deleted == ["c_same"]

    asyncio.run(_run())


def test_mid_conversation_system_messages_preserve_sticky_hit(monkeypatch, tmp_path):
    calls: list[dict] = []
    fake_client = _make_fake_client(calls, images_on_turn=False)
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "system": "Top invariant system",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "system", "content": "SessionStart hook"},
                ],
            },
        )
        assert r1.status_code == 200
        assert r1.headers["x-gemini-sticky-session"] == "miss"
        assert "[System]\nSessionStart hook" in calls[0]["prompt"]
        assistant_text = r1.json()["content"][1]["text"]

        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "system": "Top invariant system",
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "system", "content": "SessionStart hook"},
                    {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
                    {"role": "user", "content": "Followup"},
                    {"role": "system", "content": "Deferred tools"},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["x-gemini-sticky-session"] == "hit"
        assert calls[1]["initial_metadata"] == ["c_sticky_1", "r_1", "rc_1"]
        assert "[User]\nFollowup" in calls[1]["prompt"]
        assert "[System]\nDeferred tools" in calls[1]["prompt"]
        assert "SessionStart hook" not in calls[1]["prompt"]
        h = tc.get("/health").json()
        assert h["sticky_hits"] == 1 and h["sticky_chats"] == 1


def test_compact_tool_signatures_and_short_utility_fast_path(monkeypatch, tmp_path):
    calls: list[dict] = []
    fake_client = _make_fake_client(calls, images_on_turn=False)
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        # Short utility request (max_tokens <= 128, no tools) resolves thinking_level=low
        r_fast = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Generate a 3-word title"}],
            },
        )
        assert r_fast.status_code == 200
        assert calls[0]["thinking_level"] == "low"

        # Compact typed tool signature format avoids verbose JSON schema bloat
        r_tool = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "max_tokens": 2048,
                "tools": [
                    {
                        "name": "Read",
                        "description": "Read a file from disk.",
                        "input_schema": {
                            "type": "object",
                            "properties": {
                                "file_path": {"type": "string"},
                                "offset": {"type": "number"},
                            },
                            "required": ["file_path"],
                        },
                    }
                ],
                "messages": [{"role": "user", "content": "Inspect README"}],
            },
        )
        assert r_tool.status_code == 200
        prompt_sent = calls[1]["prompt"]
        assert "Read(file_path: string, offset?: number) — Read a file from disk." in prompt_sent
        assert '"input_schema"' not in prompt_sent


def test_stream_tag_filter_strips_blank_lines_before_followup_and_keeps_paragraphs():
    filt = http_api._StreamTagFilter(set())
    out1 = "".join(
        p
        for k, p in (filt.feed("OK\n\n") + filt.feed('<FollowUp label="next" query="q"/>') + filt.finalize())
        if k == "text"
    )
    assert out1 == "OK"

    filt2 = http_api._StreamTagFilter(set())
    out2 = "".join(p for k, p in (filt2.feed("Line 1\n\n") + filt2.feed("Line 2") + filt2.finalize()) if k == "text")
    assert out2 == "Line 1\n\nLine 2"


def test_non_streaming_upstream_error_returns_json_and_cleans_orphan_chat(monkeypatch, tmp_path):
    deleted: list[str] = []

    class FakeChat:
        def __init__(self, metadata=None, model=None):
            self.metadata = list(metadata) if metadata else []

    class FailingClient:
        client = object()

        def start_chat(self, **kwargs):
            return FakeChat(**kwargs)

        async def generate_content_stream(self, **kwargs):
            kwargs["chat"].metadata = ["c_orphan_err", "r_o", "rc_o"]
            yield SimpleNamespace(
                thoughts_delta="",
                thoughts="",
                text_delta="partial",
                text="partial",
                metadata=kwargs["chat"].metadata,
                images=[],
            )
            raise RuntimeError("upstream socket dropped")

    fake_client = FailingClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(side_effect=lambda cid: deleted.append(cid) or True))

    with TestClient(http_api.create_app()) as tc:
        resp_ant = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert resp_ant.status_code == 502
        assert resp_ant.json()["type"] == "error"
        assert resp_ant.json()["error"]["message"]

        resp_oai = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Hello again"}],
            },
        )
        assert resp_oai.status_code == 502
        assert resp_oai.json()["error"]["message"]

    assert deleted == ["c_orphan_err", "c_orphan_err"]
