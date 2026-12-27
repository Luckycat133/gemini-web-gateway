"""Unit tests for the lightweight Gemini Web HTTP API with sticky sessions."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api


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
        response = client.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Readiness check"}],
        })
    assert response.status_code == 200
    assert response.json()["content"][0]["text"] == "HYDROGEN_READY"
    assert len(ps_calls) == 1


def _make_fake_client(calls: list[dict], *, images_on_turn: bool = False):
    class FakeChat:
        def __init__(self, metadata=None, model=None):
            self.metadata = list(metadata) if metadata else []
            self.model = model

    class FakeImage:
        title = "Render"

        async def save(self, path="temp", filename=None, verbose=False, client=None):
            target = Path(path) / (filename or "gen.png")
            target.write_bytes(b"PNGDATA")
            return str(target)

    class FakeClient:
        client = object()

        def start_chat(self, **kwargs):
            return FakeChat(**kwargs)

        async def generate_content_stream(self, **kwargs):
            chat = kwargs["chat"]
            calls.append({**kwargs, "initial_metadata": list(chat.metadata)})
            is_followup = bool(chat.metadata)
            if not is_followup:
                chat.metadata = ["c_sticky_1", "r_1", "rc_1"]
                yield SimpleNamespace(
                    thoughts_delta="plan...", thoughts="plan...", text_delta="Hello <Foll", text="Hello <Foll",
                    metadata=chat.metadata, images=[],
                )
                yield SimpleNamespace(
                    thoughts_delta="", thoughts="plan...", text_delta='owUp label="Next" query="q"/>world',
                    text='Hello <FollowUp label="Next" query="q"/>world',
                    metadata=chat.metadata, images=[FakeImage()] if images_on_turn else [],
                )
            else:
                chat.metadata = ["c_sticky_1", "r_2", "rc_2"]
                yield SimpleNamespace(
                    thoughts_delta="", thoughts="", text_delta="Second turn!", text="Second turn!",
                    metadata=chat.metadata, images=[],
                )

        async def generate_content(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                text="",
                metadata=["c_img_only", "r_i", "rc_i"],
                images=[FakeImage()],
            )

    return FakeClient()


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
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon[1m]",
            "output_config": {"effort": "high"},
            "system": [{"type": "text", "text": "Be concise", "cache_control": {"type": "ephemeral"}}],
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                {"type": "text", "text": "Turn one question"},
            ]}],
        })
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
        r2 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "output_config": {"effort": "high"},
            "system": "Be concise",
            "messages": [
                {"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                    {"type": "text", "text": "Turn one question"},
                ]},
                {"role": "assistant", "content": [{"type": "text", "text": text1}]},
                {"role": "user", "content": "Followup question"},
            ],
        })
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
        sse_resp = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen-medium",
            "stream": True,
            "messages": [{"role": "user", "content": "Stream test with 2 < 3 math"}],
        })
        assert sse_resp.status_code == 200
        raw = sse_resp.text
        assert "event: message_start" in raw
        assert '"type": "thinking_delta"' in raw
        assert '"type": "signature_delta"' in raw
        assert '"type": "text_delta"' in raw
        assert "FollowUp" not in raw
        assert "event: message_stop" in raw

        # OpenAI SSE stream + include_usage
        oai = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-hydrogen",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "OpenAI stream"}],
        })
        assert oai.status_code == 200
        assert "FollowUp" not in oai.text
        assert "data: [DONE]" in oai.text
        data_lines = [line[6:] for line in oai.text.splitlines() if line.startswith("data: ") and line != "data: [DONE]"]
        parsed = [json.loads(item) for item in data_lines]
        assert any(p["choices"][0]["delta"].get("content") for p in parsed if p["choices"])
        assert any(p.get("usage", {}).get("prompt_tokens", 0) > 0 for p in parsed)

        # OpenAI non-streaming has prompt_tokens > 0
        oai_sync = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "Count my prompt tokens please"}],
        })
        assert oai_sync.status_code == 200
        assert oai_sync.json()["usage"]["prompt_tokens"] > 0

        # OpenAI image generations
        im = tc.post("/v1/images/generations", json={
            "model": "gemini-4-hydrogen",
            "prompt": "A small boat",
            "response_format": "b64_json",
        })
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
                    thoughts_delta="", thoughts="",
                    text_delta="Checking file now.\n<to",
                    text="Checking file now.\n<to",
                    metadata=chat.metadata, images=[],
                )
                yield SimpleNamespace(
                    thoughts_delta="", thoughts="",
                    text_delta='ol_call>\n{"name": "Read", "arguments": {"file_path": "/tmp/a.txt"}}\n</tool_call>\n<FollowUp label="x" query="y"/>',
                    text='Checking file now.\n<tool_call>\n{"name": "Read", "arguments": {"file_path": "/tmp/a.txt"}}\n</tool_call>\n<FollowUp label="x" query="y"/>',
                    metadata=chat.metadata, images=[],
                )
            else:
                chat.metadata = ["c_tool_1", "r_t2", "rc_t2"]
                yield SimpleNamespace(
                    thoughts_delta="", thoughts="",
                    text_delta='Done: version 0.24.10<FollowUp label="next" query="n"/>',
                    text='Done: version 0.24.10<FollowUp label="next" query="n"/>',
                    metadata=chat.metadata, images=[],
                )

    fake_client = FakeToolClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [{
        "name": "Read",
        "description": "Read a file from disk.",
        "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
    }]

    with TestClient(http_api.create_app()) as tc:
        # Anthropic SSE tool call Turn 1 -> tool_result Turn 2 (with base64 image)
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "stream": True,
            "system": "Be helpful.",
            "tools": tools,
            "messages": [{"role": "user", "content": "Read /tmp/a.txt"}],
        })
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
        r2 = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "system": "Be helpful.",
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Read /tmp/a.txt"},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "Checking file now."},
                    {"type": "tool_use", "id": tool_id, "name": "Read", "input": {"file_path": "/tmp/a.txt"}},
                ]},
                {"role": "user", "content": [{
                    "type": "tool_result",
                    "tool_use_id": tool_id,
                    "content": [
                        {"type": "text", "text": "0.24.10"},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64}},
                    ],
                }]},
            ],
        })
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
        oai_tools = [{
            "type": "function",
            "function": {"name": "Read", "description": "Read a file", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}}},
        }]
        o1 = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-neon",
            "tools": oai_tools,
            "messages": [{"role": "user", "content": "OpenAI read /tmp/a.txt"}],
        })
        assert o1.status_code == 200
        o1_body = o1.json()
        assert o1_body["choices"][0]["finish_reason"] == "tool_calls"
        oai_tc = o1_body["choices"][0]["message"]["tool_calls"][0]
        assert oai_tc["function"]["name"] == "Read"

        o2 = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-neon",
            "tools": oai_tools,
            "messages": [
                {"role": "user", "content": "OpenAI read /tmp/a.txt"},
                o1_body["choices"][0]["message"],
                {"role": "tool", "tool_call_id": oai_tc["id"], "content": "0.24.10"},
            ],
        })
        assert o2.status_code == 200
        assert o2.headers["x-gemini-sticky-session"] == "hit"
        assert o2.json()["choices"][0]["finish_reason"] == "stop"
        assert "0.24.10" in o2.json()["choices"][0]["message"]["content"]


def test_stream_tag_filter_preserves_angle_brackets_and_invalid_tool_calls():
    filt = http_api._StreamTagFilter({"Read"})
    events = []
    for piece in ["x < y and 1 <foo", " > 2\n", "<tool_call>", '{"name":"Unknown","arguments":{}}', "</tool_call>", "<FollowUp label='a'/>"]:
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
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "system": "Top invariant system",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "SessionStart hook"},
            ],
        })
        assert r1.status_code == 200
        assert r1.headers["x-gemini-sticky-session"] == "miss"
        assert "[System]\nSessionStart hook" in calls[0]["prompt"]
        assistant_text = r1.json()["content"][1]["text"]

        r2 = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "system": "Top invariant system",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "system", "content": "SessionStart hook"},
                {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
                {"role": "user", "content": "Followup"},
                {"role": "system", "content": "Deferred tools"},
            ],
        })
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
        r_fast = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Generate a 3-word title"}],
        })
        assert r_fast.status_code == 200
        assert calls[0]["thinking_level"] == "low"

        # Compact typed tool signature format avoids verbose JSON schema bloat
        r_tool = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "max_tokens": 2048,
            "tools": [{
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
            }],
            "messages": [{"role": "user", "content": "Inspect README"}],
        })
        assert r_tool.status_code == 200
        prompt_sent = calls[1]["prompt"]
        assert "Read(file_path: string, offset?: number) — Read a file from disk." in prompt_sent
        assert '"input_schema"' not in prompt_sent


def test_stream_tag_filter_strips_blank_lines_before_followup_and_keeps_paragraphs():
    filt = http_api._StreamTagFilter(set())
    out1 = "".join(p for k, p in (filt.feed("OK\n\n") + filt.feed('<FollowUp label="next" query="q"/>') + filt.finalize()) if k == "text")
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
            yield SimpleNamespace(thoughts_delta="", thoughts="", text_delta="partial", text="partial", metadata=kwargs["chat"].metadata, images=[])
            raise RuntimeError("upstream socket dropped")

    fake_client = FailingClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(side_effect=lambda cid: deleted.append(cid) or True))

    with TestClient(http_api.create_app()) as tc:
        resp_ant = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert resp_ant.status_code == 502
        assert resp_ant.json()["type"] == "error"
        assert resp_ant.json()["error"]["message"]

        resp_oai = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "Hello again"}],
        })
        assert resp_oai.status_code == 502
        assert resp_oai.json()["error"]["message"]

    assert deleted == ["c_orphan_err", "c_orphan_err"]


def test_generation_failure_reply_rejected_and_not_cached_in_sticky_store(monkeypatch, tmp_path):
    deleted: list[str] = []

    class FakeChat:
        def __init__(self, metadata=None, model=None):
            self.metadata = list(metadata) if metadata else []

    class CannedFailureClient:
        client = object()

        def start_chat(self, **kwargs):
            return FakeChat(**kwargs)

        async def generate_content_stream(self, **kwargs):
            kwargs["chat"].metadata = ["c_poison_1", "r_p", "rc_p"]
            err_msg = "I seem to be encountering an error. Can I try something else for you?"
            yield SimpleNamespace(
                thoughts_delta="", thoughts="", text_delta=err_msg, text=err_msg,
                metadata=kwargs["chat"].metadata, images=[],
            )

    fake_client = CannedFailureClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(side_effect=lambda cid: deleted.append(cid) or True))

    with TestClient(http_api.create_app()) as tc:
        r_sync = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert r_sync.status_code == 502
        assert r_sync.json()["type"] == "error"
        assert tc.get("/health").json()["sticky_chats"] == 0

        r_stream = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "stream": True,
            "messages": [{"role": "user", "content": "Hello stream"}],
        })
        assert r_stream.status_code == 200
        assert "event: error" in r_stream.text
        assert "event: message_stop" not in r_stream.text
        assert tc.get("/health").json()["sticky_chats"] == 0

    assert set(deleted) == {"c_poison_1"} and len(deleted) == 2


def test_thinking_client_scoped_bounded_timeout(monkeypatch):
    import pytest
    from gemini_webapi import GeminiClient
    from gemini_webapi.types import AvailableModel
    from gemini_web_core.services.model_policy import model_policy_scope
    from gemini_web_core.thinking_client import ThinkingLevelGeminiClient

    observed_timeouts: list[tuple[float, float]] = []

    class Transport:
        def stream(self, *_args, **kwargs):
            observed_timeouts.append((client.timeout, client.watchdog_timeout))
            assert kwargs["timeout"] == 90.0
            raise asyncio.CancelledError()

    monkeypatch.setattr(GeminiClient, "_sync_activity", AsyncMock())
    monkeypatch.setattr(GeminiClient, "close", AsyncMock())
    client = ThinkingLevelGeminiClient()
    client._model_registry = {"flash": AvailableModel(model_id="flash", model_name="gemini-flash", display_name="Flash", description="", capacity=1)}
    client.client = Transport()
    client._running = True
    client.timeout = 30.0
    client.watchdog_timeout = 30.0

    async def _run() -> None:
        with model_policy_scope("query"):
            with pytest.raises(asyncio.CancelledError):
                async for _ in client.generate_content_stream("hi", current_retry=0, timeout=90.0):
                    pass

    asyncio.run(_run())
    assert observed_timeouts == [(90.0, 90.0)]
    assert (client.timeout, client.watchdog_timeout) == (30.0, 30.0)


def test_context_file_spillover_and_timeout_scaling(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_UPSTREAM_TIMEOUT", raising=False)
    assert http_api._upstream_timeout("medium") == 0.0
    assert http_api._upstream_timeout("low") == 0.0
    assert http_api._upstream_timeout("high") == 0.0

    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "100")
    large_prompt = ("System context\n" * 15) + "\nPlease reply READY_OK"
    wrapper, ctx_path, ctx_tmp_dir = http_api._spill_large_prompt_to_file(large_prompt, "Please reply READY_OK")
    try:
        assert ctx_path is not None and ctx_path.is_file()
        assert ctx_path.name == "message.txt"
        assert ctx_path.read_text(encoding="utf-8") == large_prompt
        assert "message.txt" in wrapper and "Please reply READY_OK" in wrapper
    finally:
        if ctx_tmp_dir is not None:
            import shutil
            shutil.rmtree(ctx_tmp_dir, ignore_errors=True)


@pytest.mark.parametrize("configured", [None, "0", "-1", "invalid", "20"])
def test_http_stream_generate_receives_uncapped_default_or_explicit_budget(monkeypatch, tmp_path, configured):
    if configured is None:
        monkeypatch.delenv("GEMINI_API_UPSTREAM_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_UPSTREAM_TIMEOUT", configured)
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "0")
    calls = []
    client = _make_fake_client(calls)
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))
    with TestClient(http_api.create_app()) as tc:
        response = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen", "messages": [{"role": "user", "content": "Hello"}],
        })
    assert response.status_code == 200
    assert len(calls) == 1
    assert calls[0]["timeout"] == (20.0 if configured == "20" else 0.0)


@pytest.mark.parametrize("model", ["hydrogen", "neon", "carbon"])
@pytest.mark.parametrize("configured", [None, "20"])
def test_http_process_session_has_no_first_content_cutoff(monkeypatch, tmp_path, model, configured):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    if configured is None:
        monkeypatch.delenv("GEMINI_API_UPSTREAM_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("GEMINI_API_UPSTREAM_TIMEOUT", configured)
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen,neon,carbon")
    client = SimpleNamespace(_running=True, build_label="boq_ready")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    calls = []

    async def native(**kwargs):
        calls.append(kwargs)
        yield ProcessSessionChunk(text="ORIGINAL_TURN", is_final=True)

    monkeypatch.setattr(http_api, "_stream_process_session", native)
    with TestClient(http_api.create_app()) as tc:
        response = tc.post("/v1/messages", json={
            "model": f"gemini-4-{model}", "messages": [{"role": "user", "content": "Hello"}],
        })
    assert response.status_code == 200
    assert len(calls) == 1
    assert calls[0]["first_content_timeout"] is None
    expected = 0.0 if configured is None else (20.0 if model == "hydrogen" else 90.0)
    assert calls[0]["timeout"] == expected


@pytest.mark.parametrize("model", ["helium", "neon", "carbon"])
@pytest.mark.parametrize("outcome", ["error", "refusal", "cooldown"])
def test_native_http_chat_never_changes_transport_after_failure_or_cooldown(monkeypatch, tmp_path, model, outcome):
    from gemini_webapi.exceptions import APIError
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.delenv("GEMINI_API_PROCESS_SESSION_MODELS", raising=False)
    calls = []
    sdk_calls = []

    class Client:
        _running = True
        build_label = "boq_ready"

        def start_chat(self, **_kwargs):
            return SimpleNamespace(metadata=[])

        async def generate_content_stream(self, **kwargs):
            sdk_calls.append(kwargs)
            yield SimpleNamespace(text="WRONG_SDK_TRANSPORT", thoughts="", images=[])

    client = Client()
    limiter = http_api._ConcurrencyLimiter()
    if outcome == "cooldown":
        limiter.note_process_session_failure(model, threshold=1, cooldown_seconds=60)
        limiter.note_stream_generate_1095(cooldown_seconds=60)
    monkeypatch.setattr(http_api, "_ConcurrencyLimiter", lambda **_kwargs: limiter)
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    original_sleep = asyncio.sleep

    async def skip_retry_wait(delay):
        await original_sleep(0 if delay in {1.0, 2.0, 5.0, 10.0} else delay)

    monkeypatch.setattr(http_api.asyncio, "sleep", skip_retry_wait)

    async def native(**kwargs):
        calls.append(kwargs)
        if outcome == "error":
            raise APIError(f"{model} original upstream failure {len(calls)}")
        if outcome == "refusal":
            yield ProcessSessionChunk(text="I encountered an error doing what you asked. Could you try again?", is_final=True)
        else:
            yield ProcessSessionChunk(text="NATIVE_SELECTED_MODEL", is_final=True)

    monkeypatch.setattr(http_api, "_stream_process_session", native)
    with TestClient(http_api.create_app()) as tc:
        for index in range(2):
            response = tc.post("/v1/messages", json={
                "model": f"gemini-4-{model}", "messages": [{"role": "user", "content": f"request {index}"}],
            })
            if outcome == "cooldown":
                assert response.status_code == 200
                assert response.json()["content"][0]["text"] == "NATIVE_SELECTED_MODEL"
            else:
                assert response.status_code == 502
                expected = (f"{model} original upstream failure {index + 1}" if outcome == "error"
                            else "I encountered an error doing what you asked. Could you try again?")
                assert response.json()["error"]["message"] == expected
                if outcome == "refusal":
                    assert response.headers["x-should-retry"] == "false"
                else:
                    assert "x-should-retry" not in response.headers
    assert len(calls) == (4 if outcome == "refusal" else 2)
    assert all(call["model"] == model for call in calls)
    assert sdk_calls == []


@pytest.mark.parametrize("model", ["helium", "neon", "carbon"])
@pytest.mark.parametrize("sdk_route", ["disabled", "image"])
def test_explicit_sdk_http_routes_disable_task_payload_slots(monkeypatch, tmp_path, model, sdk_route):
    from contextlib import contextmanager

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "0" if sdk_route == "disabled" else "1")
    scopes = []
    calls = []

    class Client:
        _running = True
        build_label = "boq_ready"
        task_slots = None

        @contextmanager
        def no_hang_scope(self, enabled=True):
            self.task_slots = enabled
            scopes.append(enabled)
            try:
                yield
            finally:
                self.task_slots = None

        def start_chat(self, **kwargs):
            assert kwargs["model"] == model
            return SimpleNamespace(metadata=[])

        async def generate_content_stream(self, **kwargs):
            assert self.task_slots is False, "HTTP Chat must never enable Task slots"
            calls.append(kwargs)
            yield SimpleNamespace(text="ORDINARY_CHAT", thoughts="", images=[])

    client = Client()
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    native = AsyncMock(side_effect=AssertionError("the selected SDK route must not dispatch native Chat"))
    monkeypatch.setattr(http_api, "_stream_process_session", native)
    content = "Hello" if sdk_route == "disabled" else [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(b"PNG").decode()}},
        {"type": "text", "text": "Describe the image"},
    ]
    with TestClient(http_api.create_app()) as tc:
        response = tc.post("/v1/messages", json={
            "model": f"gemini-4-{model}", "messages": [{"role": "user", "content": content}],
        })
    assert response.status_code == 200
    assert scopes == [False] and len(calls) == 1
    assert calls[0]["model"] == model
    if sdk_route == "image":
        assert len(calls[0]["files"]) == 1 and calls[0]["files"][0].endswith(".png")
    native.assert_not_called()


@pytest.mark.parametrize("anthropic", [False, True])
def test_native_chat_error_preserves_upstream_quota_retry_after(anthropic):
    from gemini_webapi.exceptions import UsageLimitExceededError

    original = UsageLimitExceededError("Original selected-model quota failure")
    original.code = "UPSTREAM_LIMIT_EXCEEDED"
    original.retry_after_seconds = 123
    wrapped = http_api._ChatUpstreamError(str(original), original_error=original)
    status, kind, message, headers = http_api._api_error_response_parts(wrapped, anthropic=anthropic)
    assert status == 429 and kind == "rate_limit_error"
    assert message == str(original) and headers == {"Retry-After": "123"}


@pytest.mark.parametrize("anthropic", [False, True])
def test_uncertain_accepted_chat_error_instructs_clients_not_to_retry(anthropic):
    from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError

    error = ProcessSessionUncertainError("processSession GET stream failed (HTTP 400)")
    status, kind, message, headers = http_api._api_error_response_parts(error, anthropic=anthropic)
    assert (status, kind, message) == (502, "api_error", str(error))
    assert headers == {"x-should-retry": "false"}


def test_sdk_timeout_retry_does_not_retry_a_completed_canned_failure(monkeypatch, tmp_path):
    from gemini_webapi.exceptions import TimeoutError as SDKTimeoutError

    deleted: list[str] = []
    calls: list[dict] = []
    seen_files_during_call: list[bool] = []

    class FakeChat:
        def __init__(self, metadata=None, model=None):
            self.metadata = list(metadata) if metadata else []

    class FlakyThenGoodClient:
        client = object()

        def start_chat(self, **kwargs):
            return FakeChat(**kwargs)

        async def generate_content_stream(self, **kwargs):
            calls.append({**kwargs, "initial_metadata": list(kwargs["chat"].metadata)})
            files = kwargs.get("files") or []
            seen_files_during_call.append(any(Path(p).is_file() for p in files))
            attempt_no = len(calls)
            if attempt_no == 1:
                kwargs["chat"].metadata = ["c_timeout_orphan", "r_0", "rc_0"]
                raise SDKTimeoutError("Connection idle for 45.0s")
            if attempt_no == 2:
                kwargs["chat"].metadata = ["c_good_chat", "r_1", "rc_1"]
                yield SimpleNamespace(thoughts_delta="", thoughts="", text_delta="RECOVERED_TIMEOUT", text="RECOVERED_TIMEOUT", metadata=kwargs["chat"].metadata, images=[])
                return
            if attempt_no == 3:
                kwargs["chat"].metadata = ["c_refusal_orphan", "r_2", "rc_2"]
                yield SimpleNamespace(thoughts_delta="", thoughts="", text_delta="由于程序代码的局限，我没法办到。", text="由于程序代码的局限，我没法办到。", metadata=kwargs["chat"].metadata, images=[])
                return
            kwargs["chat"].metadata = ["c_refusal_recovered", "r_3", "rc_3"]
            yield SimpleNamespace(thoughts_delta="", thoughts="", text_delta="RECOVERED_REFUSAL", text="RECOVERED_REFUSAL", metadata=kwargs["chat"].metadata, images=[])

    fake_client = FlakyThenGoodClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "50")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(side_effect=lambda cid: deleted.append(cid) or True))

    with TestClient(http_api.create_app()) as tc:
        r_timeout = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "stream": True,
            "system": "A long enough system prompt to trigger message.txt spillover",
            "messages": [{"role": "user", "content": "Say RECOVERED_TIMEOUT"}],
        })
        assert r_timeout.status_code == 200
        assert "RECOVERED_TIMEOUT" in r_timeout.text
        assert "event: message_stop" in r_timeout.text
        assert "event: error" not in r_timeout.text
        # Spillover temp file existed during both calls, and is cleaned up afterward
        assert all(seen_files_during_call)
        for c in calls:
            for f in (c.get("files") or []):
                assert not Path(f).exists()

        r_refusal = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "Say RECOVERED_REFUSAL"}],
        })
        assert r_refusal.status_code == 502
        assert r_refusal.json()["error"]["message"] == "由于程序代码的局限，我没法办到。"
        assert len(calls) == 3

    assert "c_timeout_orphan" in deleted
    assert "c_refusal_orphan" in deleted


def test_early_frame_observer_and_one_shot_cleanup(monkeypatch, tmp_path):
    from gemini_web_core.services.cleanup_scope import observe_upstream_identity

    deleted: list[str] = []
    scheduled: list[tuple[str, dict]] = []

    class FakeChat:
        def __init__(self, metadata=None, model=None):
            self.metadata = list(metadata) if metadata else []

    class ObserverTestClient:
        client = object()

        def __init__(self) -> None:
            self.calls = 0

        def start_chat(self, **kwargs):
            return FakeChat(**kwargs)

        async def generate_content_stream(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                # Emit upstream cid via cleanup frame observer, then fail before chat.metadata is populated
                observe_upstream_identity(SimpleNamespace(cid="c_early_orphan_frame"))
                raise RuntimeError("mid-stream disconnect before chat.metadata")
            # Call 2: one-shot utility response
            kwargs["chat"].metadata = ["c_oneshot_1", "r_o", "rc_o"]
            observe_upstream_identity(SimpleNamespace(cid="c_oneshot_1"))
            yield SimpleNamespace(
                thoughts_delta="", thoughts="", text_delta="FAST_TITLE", text="FAST_TITLE",
                metadata=kwargs["chat"].metadata, images=[],
            )

    fake_client = ObserverTestClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(side_effect=lambda cid: deleted.append(cid) or True))
    monkeypatch.setattr(
        http_api,
        "schedule_remote_chat_cleanup",
        lambda cid, **kwargs: scheduled.append((cid, kwargs)),
    )

    with TestClient(http_api.create_app()) as tc:
        r_err = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "Trigger mid-stream error"}],
        })
        assert r_err.status_code == 502

        r_oneshot = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Say FAST_TITLE"}],
        })
        assert r_oneshot.status_code == 200
        assert r_oneshot.json()["content"][0]["text"] == "FAST_TITLE"
        h = tc.get("/health").json()
        assert h["sticky_sessions"] == 0 and h["sticky_chats"] == 0

    assert "c_early_orphan_frame" in deleted
    assert "c_oneshot_1" in deleted
    assert any(cid == "c_early_orphan_frame" and kw["retain_chat"] and kw["source"] == "http_api:active" for cid, kw in scheduled)
    assert any(cid == "c_oneshot_1" and kw["retain_chat"] and kw["source"] == "http_api:active" for cid, kw in scheduled)


def test_sticky_prune_expired_and_failed_delete_reschedules(monkeypatch):
    import time as time_mod

    deleted: list[str] = []
    scheduled: list[tuple[str, dict]] = []
    fail_delete = False

    async def fake_delete(cid: str) -> bool:
        deleted.append(cid)
        if fail_delete:
            return False
        return True

    monkeypatch.setattr(http_api, "delete_remote_chat", fake_delete)
    monkeypatch.setattr(
        http_api,
        "schedule_remote_chat_cleanup",
        lambda cid, **kwargs: scheduled.append((cid, kwargs)),
    )

    async def _run() -> None:
        nonlocal fail_delete
        store = http_api.StickyChatStore(max_sessions=16, idle_ttl_seconds=1.0)
        await store.record(
            model="hydrogen",
            thinking_level="medium",
            system_hash="sys",
            fingerprints=["fp1"],
            metadata=["c_expire_ok", "r1", "rc1"],
        )
        assert any(cid == "c_expire_ok" and kw["source"] == "http_api:sticky" and kw["delete_after_seconds"] == 1 for cid, kw in scheduled)
        # Age the entry past idle_ttl_seconds
        next(iter(store._entries.values())).updated_at = time_mod.monotonic() - 10.0
        pruned = await store.prune_expired()
        assert pruned == 1
        assert "c_expire_ok" in deleted
        assert store.active_count == 0

        fail_delete = True
        await store.record(
            model="hydrogen",
            thinking_level="medium",
            system_hash="sys",
            fingerprints=["fp2"],
            metadata=["c_retry_sched", "r2", "rc2"],
        )
        await store.evict_chat("c_retry_sched")
        assert any(
            cid == "c_retry_sched" and kw["source"] == "http_api:cleanup_retry" and kw["delete_after_seconds"] == 0
            for cid, kw in scheduled
        )

    asyncio.run(_run())


def test_normalize_chat_metadata_preserves_three_ids_without_shifting_trailing_empty():
    from gemini_web_core.services.process_session_transport import PS_CONTINUATION_PREFIX

    sdk_meta = ["c_abc", "r_1", "rc_1", None, None, None, None, None, None, ""]
    assert http_api._normalize_chat_metadata(sdk_meta) == ["c_abc", "r_1", "rc_1"]

    ps_meta = ["c_abc", "r_1", "rc_1", f"{PS_CONTINUATION_PREFIX}tok_123"]
    assert http_api._normalize_chat_metadata(ps_meta) == ps_meta


def test_stream_tag_filter_handles_embedded_closing_tag_and_missing_trailing_brace():
    flt = http_api._StreamTagFilter({"Bash"})
    embedded = (
        '<tool_call>\n'
        '{"name": "Bash", "arguments": {"command": "python3 -c \'s.split(\\"</tool_call>\\")\'"}}\n'
        '</tool_call>\n'
    )
    events = flt.feed(embedded) + flt.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]
    assert len(tool_events) == 1
    assert tool_events[0]["name"] == "Bash"
    assert "</tool_call>" in tool_events[0]["input"]["command"]

    flt2 = http_api._StreamTagFilter({"Bash"})
    missing_brace = '<tool_call>\n{"name": "Bash", "arguments": {"command": "echo hi"}\n</tool_call>'
    events2 = flt2.feed(missing_brace) + flt2.finalize()
    tool_events2 = [payload for kind, payload in events2 if kind == "tool_use"]
    assert len(tool_events2) == 1
    assert tool_events2[0]["input"] == {"command": "echo hi"}

    flt3 = http_api._StreamTagFilter({"Bash"})
    braces_in_str_and_newline = (
        '<tool_call>\n{"name": "Bash", "arguments": {"command": "awk \'{print $1}\'\necho done"}\n</tool_call>'
    )
    events3 = flt3.feed(braces_in_str_and_newline) + flt3.finalize()
    tool_events3 = [payload for kind, payload in events3 if kind == "tool_use"]
    assert len(tool_events3) == 1
    assert tool_events3[0]["input"] == {"command": "awk '{print $1}'\necho done"}


def test_is_retryable_upstream_error_classifies_transient_curl_and_sticky_400():
    from gemini_webapi.exceptions import APIError, UsageLimitExceededError

    assert http_api._is_retryable_upstream_error(
        RuntimeError("Failed to perform, curl: (35) BoringSSL SSL_connect: Connection closed abruptly"),
        has_sticky_meta=False,
    ) is True
    assert http_api._is_retryable_upstream_error(
        RuntimeError("Failed to perform, curl: (28) Operation timed out after 30003 milliseconds"),
        has_sticky_meta=False,
    ) is True
    assert http_api._is_retryable_upstream_error(
        APIError("Failed to generate contents. Status: 400"),
        has_sticky_meta=True,
    ) is True
    assert http_api._is_retryable_upstream_error(
        APIError("Failed to generate contents. Status: 400"),
        has_sticky_meta=False,
    ) is False
    assert http_api._is_retryable_upstream_error(
        APIError("Failed to generate contents. Status: 400"),
        has_sticky_meta=False,
        client_closed=True,
    ) is True
    assert http_api._is_retryable_upstream_error(
        RuntimeError("Session is closed"),
        has_sticky_meta=False,
        client_closed=True,
    ) is True
    assert http_api._is_retryable_upstream_error(
        APIError("Failed to generate contents (stream). Unknown API error code: 1095."),
        has_sticky_meta=False,
    ) is True
    assert http_api._is_retryable_upstream_error(
        UsageLimitExceededError("limit reached"),
        has_sticky_meta=True,
    ) is False


def test_is_retryable_canned_refusal_matches_common_short_cn_en_refusals():
    for sample in (
        "由于程序代码的局限，我没法办到。",
        "我是一个语言模型，在这方面帮不上忙。",
        "身为一个语言模型，我没法提供这方面的帮助。",
        "作为一个语言模型，我无法协助完成这个请求。",
        "身为一名大语言模型，我帮不上忙。",
        "抱歉，我无法协助完成这个请求。",
        "I'm sorry, I can't assist with that.",
        "I'm just a language model, so I can't help you with that.",
        "I can't help with that.",
    ):
        assert http_api._is_retryable_canned_refusal(sample) is True

    # Genuine substantive reply that merely starts apologetically or is long must not retry.
    assert http_api._is_retryable_canned_refusal("抱歉，我无法复现该 bug，原因如下：" + "a" * 200) is False
    assert http_api._is_retryable_canned_refusal("作为一个语言模型，我可以帮你清理这些文件。") is False
    assert http_api._is_retryable_canned_refusal("OK-1") is False


def test_canned_refusal_after_thinking_returns_original_error_without_retry(monkeypatch, tmp_path):
    attempts: list[int] = []

    class FakeChat:
        def __init__(self, metadata=None, model=None):
            self.metadata = list(metadata) if metadata else []

    class ThinkThenRefuseClient:
        client = object()

        def start_chat(self, **kwargs):
            return FakeChat(**kwargs)

        async def generate_content_stream(self, **kwargs):
            attempts.append(1)
            kwargs["chat"].metadata = [f"c_tr_{len(attempts)}", "r_1", "rc_1"]
            if len(attempts) == 1:
                yield SimpleNamespace(
                    thoughts_delta="checking policy...", thoughts="checking policy...",
                    text_delta="由于程序代码的局限，我没法办到。", text="由于程序代码的局限，我没法办到。",
                    metadata=kwargs["chat"].metadata, images=[],
                )
            else:
                yield SimpleNamespace(
                    thoughts_delta="working on it", thoughts="working on it",
                    text_delta="REAL_ANSWER", text="REAL_ANSWER",
                    metadata=kwargs["chat"].metadata, images=[],
                )

    fake_client = ThinkThenRefuseClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "stream": True,
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert resp.status_code == 200
        assert len(attempts) == 1
        assert "REAL_ANSWER" not in resp.text
        events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
        assert next(event["error"]["message"] for event in events if event.get("type") == "error") == "由于程序代码的局限，我没法办到。"


def test_transient_error_text_dropped_before_recovered_tool_use(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    calls: list[dict] = []

    async def fake_process_session(**kwargs):
        calls.append(kwargs)
        err_msg = "I encountered an error doing what you asked. Could you try again?"
        yield ProcessSessionChunk(text=err_msg * 3, is_final=False)
        tool_xml = (
            '<tool_call>{"id":"toolu_recovered_1","name":"Read",'
            '"input":{"file_path":"README.md"}}</tool_call>'
        )
        yield ProcessSessionChunk(text=err_msg * 3 + tool_xml, is_final=True)

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    stub_client = SimpleNamespace(_running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[]))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "max_tokens": 128,
            "tools": [{"name": "Read", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "Read README"}],
        })
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["content"]) == 1
    assert body["content"][0]["type"] == "tool_use"
    assert body["content"][0]["name"] == "Read"
    assert body["content"][0]["input"] == {"file_path": "README.md"}
    assert "encountered an error" not in resp.text


def test_canned_refusal_process_session_retries_twice_and_no_cooldown_on_exhaustion(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    refusal_text = "我是一个文本 AI，这超出了我的能力范围。"
    attempts = 0
    mode = "recover_on_second_retry"
    limiter = http_api._ConcurrencyLimiter()

    async def fake_process_session(**kwargs):
        nonlocal attempts
        attempts += 1
        if mode == "recover_on_second_retry" and attempts <= 2:
            yield ProcessSessionChunk(text=refusal_text, is_final=True)
        elif mode == "recover_on_second_retry":
            yield ProcessSessionChunk(text="CLEAN_ANSWER", is_final=True)
        else:
            yield ProcessSessionChunk(text=refusal_text, is_final=True)

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "carbon,neon")
    stub_client = SimpleNamespace(_running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[]))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "_ConcurrencyLimiter", lambda **_kwargs: limiter)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    app = http_api.create_app()
    with TestClient(app) as tc:
        r_ok = tc.post("/v1/messages", json={
            "model": "gemini-4-carbon",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert r_ok.status_code == 200
        assert r_ok.json()["content"][0]["text"] == "CLEAN_ANSWER"
        assert attempts == 3

        attempts = 0
        mode = "fail"
        r_fail = tc.post("/v1/messages", json={
            "model": "gemini-4-carbon",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert r_fail.status_code == 502
        assert attempts == 4
        assert limiter.is_process_session_cooling_down("carbon") is False


def test_cloud_api_prompt_cache_10m_ttl_and_usage_reporting(monkeypatch, tmp_path):
    class FakeChat:
        def __init__(self, metadata=None, model=None):
            self.metadata = list(metadata) if metadata else []

    class EchoClient:
        client = object()

        def start_chat(self, **kwargs):
            return FakeChat(**kwargs)

        async def generate_content_stream(self, **kwargs):
            chat = kwargs["chat"]
            cid = chat.metadata[0] if chat.metadata else "c_cache_10m"
            chat.metadata = [cid, "r_1", "rc_1"]
            yield SimpleNamespace(
                thoughts_delta="", thoughts="", text_delta="pong", text="pong",
                metadata=chat.metadata, images=[],
            )

    fake_client = EchoClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.delenv("GEMINI_API_STICKY_IDLE_TTL", raising=False)
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    sys_prompt = "You are a concise engineering assistant. " * 20
    with TestClient(http_api.create_app()) as tc:
        h = tc.get("/health").json()
        assert h["prompt_cache_ttl_seconds"] == 3600
        assert h["concurrency"]["max"] == 6

        # Turn 1 (miss): creates cache for system prompt.
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "system": sys_prompt,
            "messages": [{"role": "user", "content": "First turn question"}],
        })
        assert r1.status_code == 200
        assert r1.headers["x-gemini-cache-ttl"] == "3600"
        assert r1.headers["x-gemini-sticky-session"] == "miss"
        assert r1.headers["x-request-id"].startswith("msg_")
        u1 = r1.json()["usage"]
        assert u1["cache_creation_input_tokens"] > 0
        assert u1["cache_read_input_tokens"] == 0

        # Turn 2 (hit): reads cached prefix in Anthropic usage.
        r2 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "system": sys_prompt,
            "messages": [
                {"role": "user", "content": "First turn question"},
                {"role": "assistant", "content": "pong"},
                {"role": "user", "content": "Second turn"},
            ],
        })
        assert r2.status_code == 200
        assert r2.headers["x-gemini-sticky-session"] == "hit"
        u2 = r2.json()["usage"]
        assert u2["cache_read_input_tokens"] > 0
        assert u2["cache_creation_input_tokens"] == 0

        # OpenAI Turn 2 (hit): reports prompt_tokens_details.cached_tokens.
        o1 = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-neon",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "OAI turn 1"},
            ],
        })
        assert o1.status_code == 200
        assert o1.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        o2 = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-neon",
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "OAI turn 1"},
                {"role": "assistant", "content": "pong"},
                {"role": "user", "content": "OAI turn 2"},
            ],
        })
        assert o2.status_code == 200
        assert o2.json()["usage"]["prompt_tokens_details"]["cached_tokens"] > 0


def test_concurrency_limiter_returns_cloud_overload_and_rate_limit_statuses(monkeypatch, tmp_path):
    import pytest
    from gemini_web_core.client_manager import ClientRateLimited

    limiter = http_api._ConcurrencyLimiter(max_concurrent=1, max_queued=0, queue_timeout=1.0)
    limiter.reserve()
    with pytest.raises(http_api._GatewayOverloadedError):
        limiter.reserve()
    assert limiter.snapshot()["rejected"] == 1
    limiter.cancel_reservation()

    status_ant, err_type_ant, _msg, hdrs_ant = http_api._api_error_response_parts(
        http_api._GatewayOverloadedError(retry_after=5),
        anthropic=True,
    )
    assert status_ant == 529 and err_type_ant == "overloaded_error" and hdrs_ant["Retry-After"] == "5"

    status_oai, err_type_oai, _msg, hdrs_oai = http_api._api_error_response_parts(
        http_api._GatewayOverloadedError(retry_after=5),
        anthropic=False,
    )
    assert status_oai == 429 and err_type_oai == "rate_limit_error" and hdrs_oai["Retry-After"] == "5"

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(
        http_api,
        "initialize_client",
        AsyncMock(side_effect=ClientRateLimited(retry_after_seconds=42)),
    )
    with TestClient(http_api.create_app()) as tc:
        r_rl = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert r_rl.status_code == 429
        assert r_rl.headers["retry-after"] == "42"
        assert r_rl.json()["error"]["type"] == "rate_limit_error"


def test_format_exc_handles_empty_and_non_empty_messages():
    assert http_api._format_exc(asyncio.TimeoutError()) == "TimeoutError"
    assert http_api._format_exc(RuntimeError("boom")) == "RuntimeError: boom"
    assert http_api._format_exc(RuntimeError("   ")) == "RuntimeError"


def test_cleanup_if_due_passes_budget_and_falls_back_for_legacy_callable(monkeypatch):
    recorded_calls: list[dict] = []

    async def cleanup_with_budget(*, max_items: int = 100, time_budget_seconds: float = 60.0):
        recorded_calls.append({"max_items": max_items, "time_budget_seconds": time_budget_seconds})

    monkeypatch.setattr(http_api, "cleanup_due_remote_chats", cleanup_with_budget)
    asyncio.run(http_api._call_cleanup_due_remote_chats())
    assert recorded_calls == [{"max_items": 20, "time_budget_seconds": 20.0}]

    legacy_calls = 0

    async def cleanup_zero_arg():
        nonlocal legacy_calls
        legacy_calls += 1

    monkeypatch.setattr(http_api, "cleanup_due_remote_chats", cleanup_zero_arg)
    asyncio.run(http_api._call_cleanup_due_remote_chats())
    assert legacy_calls == 1

    error_calls = 0

    async def cleanup_budgeted_raises_type_error(*, max_items: int = 100, time_budget_seconds: float = 60.0):
        nonlocal error_calls
        error_calls += 1
        raise TypeError("internal failure")

    monkeypatch.setattr(http_api, "cleanup_due_remote_chats", cleanup_budgeted_raises_type_error)
    with pytest.raises(TypeError, match="internal failure"):
        asyncio.run(http_api._call_cleanup_due_remote_chats())
    assert error_calls == 1


def test_recovery_timeout_is_retried_and_concurrent_retry_does_not_reset_shared_client(monkeypatch, tmp_path):
    from gemini_webapi.exceptions import APIError

    assert http_api._is_retryable_upstream_error(
        APIError("The connection to Gemini was lost while generating the response, and recovery timed out."),
        has_sticky_meta=False,
    ) is True

    recover_calls: list[bool] = []
    attempts = 0

    class FakeChat:
        def __init__(self, metadata=None, model=None):
            self.metadata = list(metadata) if metadata else []

    class RecoveryTimeoutClient:
        client = object()
        _running = True

        def start_chat(self, **kwargs):
            return FakeChat(**kwargs)

        async def generate_content_stream(self, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise APIError("The connection to Gemini was lost while generating the response, and recovery timed out.")
            kwargs["chat"].metadata = ["c_rec_ok", "r_1", "rc_1"]
            yield SimpleNamespace(
                thoughts_delta="", thoughts="", text_delta="RECOVERED_OK", text="RECOVERED_OK",
                metadata=kwargs["chat"].metadata, images=[],
            )

    fake_client = RecoveryTimeoutClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "recover_client_connection", AsyncMock(side_effect=lambda **kw: recover_calls.append(True)))
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert r.status_code == 200
        assert attempts == 2
        assert r.json()["content"][0]["text"] == "RECOVERED_OK"
        assert recover_calls == []


def test_context_file_preserves_every_turn_and_system_without_truncation(monkeypatch):
    import shutil

    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "100000")
    original = "SYSTEM_RULES\r\n" + "".join(f"turn-{i} " + ("x" * 2000) for i in range(10)) + "FINAL_QUESTION"
    wrapper, path, directory = http_api._spill_large_prompt_to_file(original, "FINAL_QUESTION", max_inline_bytes=6000)
    try:
        assert path is not None
        assert path.read_bytes() == original.encode("utf-8")
        assert "FINAL_QUESTION" in wrapper
        assert "omitted" not in wrapper and "truncated" not in wrapper
    finally:
        if directory is not None:
            shutil.rmtree(directory)


@pytest.mark.parametrize("model", ["neon", "carbon", "hydrogen"])
def test_large_context_file_is_preserved_during_1095_retry(monkeypatch, tmp_path, model):
    from gemini_webapi.exceptions import APIError

    seen_calls = []

    class Client:
        _running = True

        def start_chat(self, **kwargs):
            return SimpleNamespace(metadata=list(kwargs.get("metadata") or []))

        async def generate_content_stream(self, **kwargs):
            files = kwargs.get("files") or []
            assert len(files) == 1
            path = Path(files[0])
            seen_calls.append((kwargs["prompt"], path, path.read_bytes()))
            if len(seen_calls) == 1:
                raise APIError("Unknown API error code: 1095")
            kwargs["chat"].metadata = ["c_full_context", "r_1", "rc_1"]
            yield SimpleNamespace(text="FULL_CONTEXT_OK", thoughts="", metadata=kwargs["chat"].metadata, images=[])

    client = Client()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "1000")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))
    messages = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"UNIQUE_TURN_{i} " + "A" * 25000} for i in range(10)]
    messages.append({"role": "user", "content": "FINAL_QUESTION"})
    with TestClient(http_api.create_app()) as tc:
        response = tc.post("/v1/messages", json={"model": f"gemini-4-{model}", "system": "SYSTEM_RULES", "messages": messages})
    assert response.status_code == 200
    assert response.json()["content"][0]["text"] == "FULL_CONTEXT_OK"
    assert len(seen_calls) == 2
    assert seen_calls[0][2] == seen_calls[1][2]
    for _, path, content in seen_calls:
        assert b"SYSTEM_RULES" in content
        assert all(message["content"].encode() in content for message in messages)
        assert not path.exists()


@pytest.mark.parametrize("model", ["neon", "carbon", "helium"])
def test_large_context_uses_native_chat_with_full_text_attachment(monkeypatch, tmp_path, model):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    client = SimpleNamespace(_running=True, build_label="boq_ready")
    seen = []
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "1000")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: client)

    async def native_chat(**kwargs):
        assert kwargs["model"] == model
        files = kwargs["files"]
        assert len(files) == 1 and Path(files[0]).name == "message.txt"
        seen.append(Path(files[0]).read_bytes())
        assert len(kwargs["prompt"].encode()) < http_api._DEFAULT_PS_MAX_PROMPT_BYTES
        yield ProcessSessionChunk(text="NATIVE_FULL_CONTEXT_OK", is_final=True)

    monkeypatch.setattr(http_api, "_stream_process_session", native_chat)
    original = "HEAD_MARKER\n" + "x" * 125000 + "MIDDLE_MARKER\n" + "y" * 125000 + "TAIL_MARKER"
    with TestClient(http_api.create_app()) as tc:
        response = tc.post("/v1/messages", json={"model": f"gemini-4-{model}", "system": "SYSTEM_RULES", "messages": [{"role": "user", "content": original}]})
    assert response.status_code == 200
    assert response.json()["content"][0]["text"] == "NATIVE_FULL_CONTEXT_OK"
    assert len(seen) == 1
    assert original.encode() in seen[0] and b"SYSTEM_RULES" in seen[0]


def test_attachment_scope_failure_never_retries_via_legacy_transport(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionAttachmentScopeChanged

    legacy = AsyncMock()
    client = SimpleNamespace(_running=True, build_label="boq_ready", generate_content_stream=legacy)
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "100")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: client)

    async def native_chat(**kwargs):
        assert kwargs["files"]
        raise ProcessSessionAttachmentScopeChanged("Chat attachment account changed.")
        yield

    monkeypatch.setattr(http_api, "_stream_process_session", native_chat)
    with TestClient(http_api.create_app()) as tc:
        response = tc.post("/v1/messages", json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "context" * 1000}]})
    assert response.status_code >= 400
    legacy.assert_not_called()


def test_uncertain_native_turn_is_retained_and_client_retry_cannot_redispatch(monkeypatch, tmp_path):
    from gemini_web_core.services.cleanup_scope import observe_upstream_identity
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk, ProcessSessionUncertainError

    legacy = AsyncMock()
    deleted = AsyncMock(return_value=True)
    scheduled = []
    calls = []
    client = SimpleNamespace(_running=True, build_label="boq_ready", generate_content_stream=legacy)
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    monkeypatch.setattr(http_api, "delete_remote_chat", deleted)
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda cid, **kwargs: scheduled.append((cid, kwargs)))

    async def native_chat(**kwargs):
        calls.append(kwargs)
        observe_upstream_identity(ProcessSessionChunk(cid="c_owned_uncertain"))
        raise ProcessSessionUncertainError("original response unavailable")
        yield

    monkeypatch.setattr(http_api, "_stream_process_session", native_chat)
    payload = {"model": "gemini-4-neon", "messages": [{"role": "user", "content": "perform this once"}]}
    with TestClient(http_api.create_app()) as tc:
        first = tc.post("/v1/messages", json=payload)
        retry = tc.post("/v1/messages", json=payload)
    assert first.status_code >= 400 and retry.status_code >= 400
    assert first.json()["error"]["type"] == retry.json()["error"]["type"] == "api_error"
    assert first.headers["x-should-retry"] == retry.headers["x-should-retry"] == "false"
    assert first.json()["error"]["message"] == retry.json()["error"]["message"] == "original response unavailable"
    assert len(calls) == 1
    legacy.assert_not_called()
    deleted.assert_not_called()
    assert any(cid == "c_owned_uncertain" and opts.get("retain_chat") for cid, opts in scheduled)


@pytest.mark.parametrize("first_outcome", ["uncertain", "cancelled"])
def test_identical_inflight_retry_rechecks_uncertain_outcome_and_releases_waiting_reservations(
    monkeypatch, tmp_path, first_outcome,
):
    from contextlib import asynccontextmanager
    from gemini_web_core.services.cleanup_scope import observe_upstream_identity
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk, ProcessSessionUncertainError

    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen")
    legacy = AsyncMock()
    deleted = AsyncMock(return_value=True)
    scheduled = []
    client = SimpleNamespace(_running=True, build_label="boq_ready", generate_content_stream=legacy)
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    monkeypatch.setattr(http_api, "delete_remote_chat", deleted)
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda cid, **kwargs: scheduled.append((cid, kwargs)))

    async def run():
        submitted = asyncio.Event()
        finish = asyncio.Event()
        retry_waiting = asyncio.Event()
        cancel_waiting = asyncio.Event()
        scope_calls = 0
        dispatched = []
        original_cancellation = []

        class Store(http_api.StickyChatStore):
            @asynccontextmanager
            async def request_scope(self, **kwargs):
                nonlocal scope_calls
                scope_calls += 1
                if scope_calls == 2:
                    retry_waiting.set()
                elif scope_calls == 3:
                    cancel_waiting.set()
                async with super().request_scope(**kwargs):
                    yield

        store = Store()
        limiter = http_api._ConcurrencyLimiter(max_concurrent=2, max_queued=2, queue_timeout=2)

        async def native(**kwargs):
            dispatched.append(kwargs)
            submitted.set()
            if first_outcome == "uncertain":
                observe_upstream_identity(ProcessSessionChunk(cid="c_owned_pending"))
            try:
                await finish.wait()
            except asyncio.CancelledError as error:
                # The transport preserves cancellation and marks only accepted turns.
                error.process_session_uncertain = True
                error.process_session_cid = "c_owned_pending"
                original_cancellation.append(error)
                raise
            raise ProcessSessionUncertainError("The accepted original turn is unresolved")
            yield

        monkeypatch.setattr(http_api, "_stream_process_session", native)

        async def prepare():
            _, _, _, stream = await http_api._execute_gemini_stream(
                store=store, limiter=limiter, endpoint="/v1/messages", model="hydrogen",
                thinking_level="medium", effective_system="Preserve this request",
                messages=[http_api._PreparedMessage(role="user", fingerprint="same-payload", text="Run once")],
                allowed_tools=set(), media_dir=tmp_path, base_url="http://testserver",
            )
            return stream

        async def consume(stream):
            return [event async for event in stream]

        tasks = []
        try:
            first = asyncio.create_task(consume(await prepare()))
            tasks.append(first)
            await asyncio.wait_for(submitted.wait(), timeout=2)
            # Both retries pass the initial store lookup before the original fails.
            retry = asyncio.create_task(consume(await prepare()))
            tasks.append(retry)
            await asyncio.wait_for(retry_waiting.wait(), timeout=2)
            cancelled_waiter = asyncio.create_task(consume(await prepare()))
            tasks.append(cancelled_waiter)
            await asyncio.wait_for(cancel_waiting.wait(), timeout=2)
            assert limiter.snapshot()["queued"] == 2
            assert len(store._request_locks) == 1
            assert next(iter(store._request_locks.values()))[1] == 3
            cancelled_waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled_waiter
            assert limiter.snapshot()["queued"] == 1
            assert next(iter(store._request_locks.values()))[1] == 2
            assert len(dispatched) == 1
            if first_outcome == "cancelled":
                first.cancel()
                with pytest.raises(asyncio.CancelledError) as caught:
                    await first
                assert original_cancellation == [caught.value]
            else:
                finish.set()
                with pytest.raises(ProcessSessionUncertainError):
                    await first
            with pytest.raises(ProcessSessionUncertainError):
                await asyncio.wait_for(retry, timeout=2)
            with pytest.raises(ProcessSessionUncertainError):
                await prepare()
            assert len(dispatched) == 1
            assert store._request_locks == {}
            assert limiter.snapshot()["active"] == limiter.snapshot()["queued"] == 0
            assert limiter.snapshot()["rejected"] == 0
            assert any(cid == "c_owned_pending" and options.get("retain_chat") for cid, options in scheduled)
            legacy.assert_not_called()
            deleted.assert_not_called()
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


def test_default_queue_wait_is_uncapped_but_explicit_budget_is_preserved(monkeypatch):
    monkeypatch.delenv("GEMINI_API_QUEUE_TIMEOUT", raising=False)
    assert http_api._queue_timeout() == 0
    monkeypatch.setenv("GEMINI_API_QUEUE_TIMEOUT", "12.5")
    assert http_api._queue_timeout() == 12.5


def test_http_queued_and_active_cid_survives_ttl_lru_until_last_reference(monkeypatch, tmp_path):
    from gemini_web_core.infrastructure.account_identity import current_account_key
    from gemini_web_core.session_manager import session_cleanup_protected
    from gemini_web_core.services.cleanup_scope import observe_upstream_identity
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    monkeypatch.setenv("GEMINI_PSID", "http-lease-owner")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    owner = current_account_key()
    cid = "c_0123456789abcdef"
    deleted = AsyncMock(return_value=True)
    scheduled = []
    client = SimpleNamespace(_running=True, build_label="boq_ready", client=object())
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: client)
    monkeypatch.setattr(http_api, "delete_remote_chat", deleted)
    monkeypatch.setattr(http_api, "_delete_task_metadata", AsyncMock())
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda target, **options: scheduled.append((target, options)))

    async def run():
        second_waiting = asyncio.Event()
        submitted = asyncio.Event()
        finish = asyncio.Event()
        calls = []

        class Store(http_api.StickyChatStore):
            lock_calls = 0

            def lock_for(self, chat_id):
                self.lock_calls += 1
                if self.lock_calls == 2:
                    second_waiting.set()
                return super().lock_for(chat_id)

        store = Store(max_sessions=1, idle_ttl_seconds=1)
        limiter = http_api._ConcurrencyLimiter(max_concurrent=2, max_queued=2)
        await store.record(model="hydrogen", thinking_level="medium", system_hash=http_api._sha256_text(""),
                           fingerprints=["u", "a"], metadata=[cid, "r_prev", "rc_prev", "ps:PREV"])
        lock = store.lock_for(cid)
        store.lock_calls = 0

        async def native(**kwargs):
            calls.append(kwargs)
            observe_upstream_identity(ProcessSessionChunk(cid=cid))
            submitted.set()
            await finish.wait()
            yield ProcessSessionChunk(text="FINISHED", cid=cid, continuation_token="NEXT", is_final=True)

        monkeypatch.setattr(http_api, "_stream_process_session", native)

        async def prepare(last):
            return (await http_api._execute_gemini_stream(
                store=store, limiter=limiter, endpoint="/v1/messages", model="hydrogen", thinking_level="medium",
                effective_system="", messages=[
                    http_api._PreparedMessage(role="user", fingerprint="u", text="First"),
                    http_api._PreparedMessage(role="assistant", fingerprint="a", text="Previous"),
                    http_api._PreparedMessage(role="user", fingerprint=last, text=last),
                ], allowed_tools=set(), media_dir=tmp_path, base_url="http://testserver",
            ))[-1]

        async def consume(stream):
            return [event async for event in stream]

        tasks = []
        try:
            first_stream = await prepare("next")
            assert session_cleanup_protected(cid, account_key=owner), "match must pin before initialization/queue waits"
            first = asyncio.create_task(consume(first_stream))
            tasks.append(first)
            await asyncio.wait_for(submitted.wait(), timeout=2)
            second = asyncio.create_task(consume(await prepare("other")))
            tasks.append(second)
            await asyncio.wait_for(second_waiting.wait(), timeout=2)
            for entry in store._entries.values():
                entry.updated_at -= 1000
            await store.prune_expired()
            await store.record(model="hydrogen", thinking_level="medium", system_hash="different",
                               fingerprints=["new"], metadata=["c_fedcba9876543210"])
            assert store.lock_for(cid) is lock
            assert not any(call.args[0] == cid for call in deleted.await_args_list)
            assert session_cleanup_protected(cid, account_key=owner)
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            assert session_cleanup_protected(cid, account_key=owner), "one queued cancellation must not unpin the active user"
            assert [options for target, options in scheduled if target == cid][-1].get("retain_chat") is True
            finish.set()
            await asyncio.wait_for(first, timeout=2)
            assert not session_cleanup_protected(cid, account_key=owner)
            latest = [options for target, options in scheduled if target == cid][-1]
            assert latest["retain_chat"] is False and latest["delete_after_seconds"] == 1
            assert latest.get("_owner_account") == owner
            assert len(calls) == 1
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


def test_direct_http_cleanup_checks_protection_before_deleting_task_metadata(monkeypatch):
    from gemini_web_core.infrastructure.account_identity import current_account_key
    from gemini_web_core.session_manager import SessionState, session_cleanup_protected

    monkeypatch.setenv("GEMINI_PSID", "http-guard-owner")
    owner = current_account_key()
    cid = "c_0123456789abcdef"
    state = SessionState(session=None, account_key=owner, unverified_chat_ids={cid})
    metadata = AsyncMock()
    deleted = AsyncMock(return_value=True)
    client = SimpleNamespace(_running=True, client=object())
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: client)
    monkeypatch.setattr(http_api, "_delete_task_metadata", metadata)
    monkeypatch.setattr(http_api, "delete_remote_chat", deleted)
    monkeypatch.setattr(http_api, "default_cleanup_guard", session_cleanup_protected, raising=False)
    asyncio.run(http_api._cleanup_chat_ids([cid]))
    assert state.unverified_chat_ids == {cid}
    metadata.assert_not_awaited()
    deleted.assert_not_awaited()


@pytest.mark.parametrize("failure", ["error", "cancelled"])
def test_matched_http_pin_is_released_when_client_preparation_fails(monkeypatch, tmp_path, failure):
    from gemini_web_core.infrastructure.account_identity import current_account_key
    from gemini_web_core.session_manager import session_cleanup_protected

    monkeypatch.setenv("GEMINI_PSID", "prepare-owner")
    scheduled = []
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda cid, **options: scheduled.append((cid, options)))

    async def run():
        store = http_api.StickyChatStore()
        limiter = http_api._ConcurrencyLimiter()
        cid = "c_0123456789abcdef"
        owner = current_account_key()
        await store.record(model="hydrogen", thinking_level="medium", system_hash=http_api._sha256_text(""),
                           fingerprints=["u", "a"], metadata=[cid, "r_old", "rc_old", "ps:OLD"])

        async def initialize():
            assert session_cleanup_protected(cid, account_key=owner)
            if failure == "cancelled":
                raise asyncio.CancelledError
            raise RuntimeError("client preparation failed")

        monkeypatch.setattr(http_api, "initialize_client", initialize)
        with pytest.raises(asyncio.CancelledError if failure == "cancelled" else RuntimeError):
            await http_api._execute_gemini_stream(
                store=store, limiter=limiter, endpoint="/v1/messages", model="hydrogen", thinking_level="medium",
                effective_system="", messages=[http_api._PreparedMessage(role="user", fingerprint=fp, text=fp)
                                               for fp in ["u", "a", "next"]],
                allowed_tools=set(), media_dir=tmp_path, base_url="http://testserver",
            )
        assert not session_cleanup_protected(cid, account_key=owner)
        assert store._cid_pins == {}
        assert limiter.snapshot()["queued"] == 0
        assert scheduled[-1][1]["retain_chat"] is False
        assert scheduled[-1][1]["_owner_account"] == owner

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["complete", "failure", "uncertain", "cancelled_owner_change"])
def test_first_observed_http_cid_uses_owner_bound_guard_and_terminal_release(monkeypatch, tmp_path, outcome):
    from gemini_web_core.infrastructure.account_identity import current_account_key
    from gemini_web_core.session_manager import session_cleanup_protected
    from gemini_web_core.services.cleanup_scope import observe_upstream_identity
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk, ProcessSessionUncertainError

    monkeypatch.setenv("GEMINI_PSID", "original-http-owner")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    owner = current_account_key()
    cid = "c_0123456789abcdef"
    scheduled = []
    client = SimpleNamespace(_running=True, build_label="boq_ready", client=object())
    metadata = AsyncMock()
    deleted = AsyncMock(return_value=True)
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: client)
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda target, **options: scheduled.append((target, options)))
    monkeypatch.setattr(http_api, "_delete_task_metadata", metadata)
    monkeypatch.setattr(http_api, "delete_remote_chat", deleted)

    async def run():
        store = http_api.StickyChatStore()
        limiter = http_api._ConcurrencyLimiter()

        async def native(**kwargs):
            observe_upstream_identity(ProcessSessionChunk(cid=cid))
            assert session_cleanup_protected(cid, account_key=owner)
            latest = scheduled[-1][1]
            assert latest["retain_chat"] is True and latest["_owner_account"] == owner
            if outcome == "uncertain":
                raise ProcessSessionUncertainError("original outcome unknown")
            if outcome == "cancelled_owner_change":
                monkeypatch.setenv("GEMINI_PSID", "another-http-owner")
                error = asyncio.CancelledError()
                error.process_session_uncertain = True
                error.process_session_cid = cid
                raise error
            if outcome == "failure":
                raise http_api.ProcessSessionAttachmentError("original fatal upstream failure")
            yield ProcessSessionChunk(text="COMPLETE", cid=cid, continuation_token="DONE", is_final=True)

        monkeypatch.setattr(http_api, "_stream_process_session", native)
        _, _, _, stream = await http_api._execute_gemini_stream(
            store=store, limiter=limiter, endpoint="/v1/messages", model="hydrogen", thinking_level="medium",
            effective_system="", messages=[http_api._PreparedMessage(role="user", fingerprint="fresh", text="Run")],
            allowed_tools=set(), media_dir=tmp_path, base_url="http://testserver",
        )
        if outcome == "complete":
            assert ("text", "COMPLETE") in [event async for event in stream]
        else:
            error_type = asyncio.CancelledError if outcome == "cancelled_owner_change" else RuntimeError
            with pytest.raises(error_type):
                _ = [event async for event in stream]
        if outcome in {"uncertain", "cancelled_owner_change"}:
            assert session_cleanup_protected(cid, account_key=owner)
            assert store._cid_pins[(owner, cid)][1] == 0
            assert [options for target, options in scheduled if target == cid][-1]["retain_chat"] is True
            metadata.assert_not_awaited()
            deleted.assert_not_awaited()
        else:
            assert not session_cleanup_protected(cid, account_key=owner)
            assert store._cid_pins == {}
            if outcome == "failure":
                metadata.assert_awaited_once()
                deleted.assert_awaited_once_with(cid)
        assert all(options.get("_owner_account") == owner for target, options in scheduled if target == cid)

    asyncio.run(run())


@pytest.mark.parametrize("terminal", ["uncertain", "retired"])
def test_already_queued_continuation_rechecks_the_original_uncertain_turn(monkeypatch, tmp_path, terminal):
    from gemini_web_core.services.cleanup_scope import observe_upstream_identity
    from gemini_web_core.services.process_session_transport import ProcessSessionAttachmentError, ProcessSessionChunk, ProcessSessionUncertainError

    monkeypatch.setenv("GEMINI_PSID", "queued-uncertain-owner")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))
    monkeypatch.setattr(http_api, "_delete_task_metadata", AsyncMock())
    client = SimpleNamespace(_running=True, build_label="boq_ready")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: client)
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *_args, **_kwargs: None)
    cid = "c_0123456789abcdef"

    async def run():
        entered = asyncio.Event()
        queued = asyncio.Event()
        release = asyncio.Event()
        dispatched = []

        class Store(http_api.StickyChatStore):
            lock_calls = 0

            def lock_for(self, chat_id):
                self.lock_calls += 1
                if self.lock_calls == 2:
                    queued.set()
                return super().lock_for(chat_id)

        store = Store()
        limiter = http_api._ConcurrencyLimiter()
        await store.record(model="hydrogen", thinking_level="medium", system_hash=http_api._sha256_text(""),
                           fingerprints=["u", "a"], metadata=[cid, "r_prev", "rc_prev", "ps:PREV"])

        async def native(**kwargs):
            dispatched.append(kwargs)
            if len(dispatched) == 1:
                observe_upstream_identity(ProcessSessionChunk(cid=cid))
                entered.set()
                await release.wait()
                if terminal == "retired":
                    await store.evict_chat(cid)
                    raise ProcessSessionAttachmentError("The original turn was definitively rejected")
                raise ProcessSessionUncertainError("The first accepted turn is unresolved")
            yield ProcessSessionChunk(text="MUST_NOT_DISPATCH", cid=cid, continuation_token="NEXT", is_final=True)

        monkeypatch.setattr(http_api, "_stream_process_session", native)

        async def prepare(last):
            return (await http_api._execute_gemini_stream(
                store=store, limiter=limiter, endpoint="/v1/messages", model="hydrogen", thinking_level="medium",
                effective_system="", messages=[
                    http_api._PreparedMessage(role="user", fingerprint="u", text="First"),
                    http_api._PreparedMessage(role="assistant", fingerprint="a", text="Previous"),
                    http_api._PreparedMessage(role="user", fingerprint=last, text=last),
                ], allowed_tools=set(), media_dir=tmp_path, base_url="http://testserver",
            ))[-1]

        async def consume(stream):
            return [event async for event in stream]

        tasks = []
        try:
            tasks.append(asyncio.create_task(consume(await prepare("A"))))
            await asyncio.wait_for(entered.wait(), timeout=2)
            tasks.append(asyncio.create_task(consume(await prepare("B"))))
            await asyncio.wait_for(queued.wait(), timeout=2)
            release.set()
            results = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=2)
            assert isinstance(results[0], ProcessSessionUncertainError if terminal == "uncertain" else ProcessSessionAttachmentError)
            assert isinstance(results[1], ProcessSessionUncertainError)
            assert len(dispatched) == 1
            assert limiter.snapshot()["active"] == limiter.snapshot()["queued"] == 0
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(run())


def test_delayed_cleanup_removes_all_cached_checkpoints_for_the_retired_chat(monkeypatch):
    monkeypatch.setenv("GEMINI_PSID", "retired-cache-owner")
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *_args, **_kwargs: None)
    cleanup = AsyncMock()
    monkeypatch.setattr(http_api, "_cleanup_chat_ids", cleanup)
    cid = "c_0123456789abcdef"

    async def run():
        store = http_api.StickyChatStore()
        await store.record(model="hydrogen", thinking_level="medium", system_hash="s", fingerprints=["u"], metadata=[cid])
        lease = store.cleanup_lease()
        lease.pin(cid)
        await store.evict_chat(cid)
        await store.record(model="hydrogen", thinking_level="medium", system_hash="s", fingerprints=["u", "a"], metadata=[cid])
        await lease.release()
        assert any(cid in call.args[0] for call in cleanup.await_args_list)
        assert all(entry.chat_id != cid for entry in store._entries.values())
        assert cid not in store._cid_counts
        assert cid not in store._cid_locks

    asyncio.run(run())


def test_uncertain_cid_cannot_be_reused_by_a_different_continuation_payload(monkeypatch):
    from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError

    monkeypatch.setenv("GEMINI_PSID", "uncertain-cid-owner")
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda *_args, **_kwargs: None)

    async def run():
        store = http_api.StickyChatStore()
        cid = "c_0123456789abcdef"
        await store.record(model="carbon", thinking_level="high", system_hash="sys",
                           fingerprints=["u", "a"], metadata=[cid, "r", "rc", "ps:TOKEN"])
        lease = store.cleanup_lease()
        lease.retain(cid)
        await lease.release()
        with pytest.raises(ProcessSessionUncertainError):
            await store.match_prefix(model="carbon", thinking_level="high", system_hash="sys",
                                     fingerprints=["u", "a", "different-followup"])

    asyncio.run(run())


def test_uncertain_continuation_retains_matched_cid_before_any_new_identity(monkeypatch, tmp_path):
    from gemini_web_core.infrastructure.account_identity import current_account_key
    from gemini_web_core.session_manager import session_cleanup_protected
    from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError

    monkeypatch.setenv("GEMINI_PSID", "unobserved-continuation-owner")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    scheduled = []
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda cid, **options: scheduled.append((cid, options)))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=SimpleNamespace(_running=True, build_label="boq_ready")))

    async def native(**_kwargs):
        raise ProcessSessionUncertainError("prompt response unavailable before CID frame")
        yield

    monkeypatch.setattr(http_api, "_stream_process_session", native)

    async def run():
        store = http_api.StickyChatStore()
        cid = "c_0123456789abcdef"
        await store.record(model="hydrogen", thinking_level="medium", system_hash=http_api._sha256_text(""),
                           fingerprints=["u", "a"], metadata=[cid, "r", "rc", "ps:TOKEN"])
        _, _, _, stream = await http_api._execute_gemini_stream(
            store=store, limiter=http_api._ConcurrencyLimiter(), endpoint="/v1/messages", model="hydrogen",
            thinking_level="medium", effective_system="",
            messages=[http_api._PreparedMessage(role="user", fingerprint=fp, text=fp) for fp in ["u", "a", "next"]],
            allowed_tools=set(), media_dir=tmp_path, base_url="http://testserver",
        )
        with pytest.raises(ProcessSessionUncertainError):
            _ = [event async for event in stream]
        assert session_cleanup_protected(cid, account_key=current_account_key())
        assert scheduled[-1][1]["retain_chat"] is True
        with pytest.raises(ProcessSessionUncertainError):
            await store.match_prefix(model="hydrogen", thinking_level="medium", system_hash=http_api._sha256_text(""),
                                     fingerprints=["u", "a", "different"])

    asyncio.run(run())


@pytest.mark.parametrize("receipt", ["failed", "pending", "already_completed", "raise"])
def test_failed_canonical_retention_blocks_sticky_dispatch_and_keeps_local_guard(monkeypatch, tmp_path, receipt):
    from gemini_web_core.domain import CleanupObservation, CleanupState
    from gemini_web_core.infrastructure.account_identity import current_account_key
    from gemini_web_core.session_manager import session_cleanup_protected
    from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError

    monkeypatch.setenv("GEMINI_PSID", "failed-retention-owner")
    cid = "c_0123456789abcdef"

    def schedule(target, **options):
        if not options["retain_chat"]:
            return None
        if receipt == "raise":
            raise OSError("retention store unavailable")
        return CleanupObservation(state=CleanupState(receipt), upstream_chat_id=target)

    initialized = AsyncMock()
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", schedule)
    monkeypatch.setattr(http_api, "initialize_client", initialized)

    async def run():
        store = http_api.StickyChatStore()
        limiter = http_api._ConcurrencyLimiter()
        await store.record(model="hydrogen", thinking_level="medium", system_hash=http_api._sha256_text(""),
                           fingerprints=["u", "a"], metadata=[cid, "r", "rc", "ps:TOKEN"])
        with pytest.raises(ProcessSessionUncertainError):
            await http_api._execute_gemini_stream(
                store=store, limiter=limiter, endpoint="/v1/messages", model="hydrogen", thinking_level="medium",
                effective_system="", messages=[http_api._PreparedMessage(role="user", fingerprint=fp, text=fp)
                                               for fp in ["u", "a", "next"]],
                allowed_tools=set(), media_dir=tmp_path, base_url="http://testserver",
            )
        initialized.assert_not_awaited()
        assert limiter.snapshot()["queued"] == 0
        assert session_cleanup_protected(cid, account_key=current_account_key())

    asyncio.run(run())


def test_fresh_lazy_initialization_binds_cleanup_lease_to_the_initialized_owner(monkeypatch, tmp_path):
    from gemini_web_core.infrastructure.account_identity import current_account_key
    from gemini_web_core.session_manager import session_cleanup_protected
    from gemini_web_core.services.cleanup_scope import observe_upstream_identity
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    monkeypatch.delenv("GEMINI_PSID", raising=False)
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    scheduled = []
    client = SimpleNamespace(_running=True, build_label="boq_ready")
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda cid, **options: scheduled.append((cid, options)))

    async def initialize():
        monkeypatch.setenv("GEMINI_PSID", "lazy-initialized-owner")
        return client

    async def native(**_kwargs):
        cid = "c_0123456789abcdef"
        observe_upstream_identity(ProcessSessionChunk(cid=cid))
        assert session_cleanup_protected(cid, account_key=current_account_key())
        assert scheduled[-1][1]["_owner_account"] == current_account_key()
        yield ProcessSessionChunk(text="DONE", cid=cid, continuation_token="NEXT", is_final=True)

    monkeypatch.setattr(http_api, "initialize_client", initialize)
    monkeypatch.setattr(http_api, "_stream_process_session", native)

    async def run():
        _, _, _, stream = await http_api._execute_gemini_stream(
            store=http_api.StickyChatStore(), limiter=http_api._ConcurrencyLimiter(), endpoint="/v1/messages",
            model="hydrogen", thinking_level="medium", effective_system="",
            messages=[http_api._PreparedMessage(role="user", fingerprint="fresh", text="Run")],
            allowed_tools=set(), media_dir=tmp_path, base_url="http://testserver",
        )
        assert ("text", "DONE") in [event async for event in stream]

    asyncio.run(run())


@pytest.mark.parametrize("account_changed", [False, True])
def test_terminal_cleanup_waits_for_last_pin_and_preserves_its_owner(monkeypatch, account_changed):
    from gemini_web_core.infrastructure.account_identity import current_account_key
    from gemini_web_core.session_manager import session_cleanup_protected

    monkeypatch.setenv("GEMINI_PSID", "terminal-cleanup-owner")
    owner = current_account_key()
    cid = "c_0123456789abcdef"
    scheduled = []
    metadata = AsyncMock()
    deleted = AsyncMock(return_value=True)
    monkeypatch.setattr(http_api, "schedule_remote_chat_cleanup", lambda target, **options: scheduled.append((target, options)))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: SimpleNamespace(_running=True, client=object()))
    monkeypatch.setattr(http_api, "_delete_task_metadata", metadata)
    monkeypatch.setattr(http_api, "delete_remote_chat", deleted)

    async def run():
        store = http_api.StickyChatStore()
        first, second = store.cleanup_lease(), store.cleanup_lease()
        first.pin(cid)
        second.pin(cid)
        await first.release(cleanup=[cid])
        assert session_cleanup_protected(cid, account_key=owner)
        metadata.assert_not_awaited()
        if account_changed:
            monkeypatch.setenv("GEMINI_PSID", "other-cleanup-owner")
        await second.release()
        assert not session_cleanup_protected(cid, account_key=owner)
        assert store._pending_cid_cleanup == set()
        assert scheduled[-1][1]["_owner_account"] == owner
        assert scheduled[-1][1]["retain_chat"] is False and scheduled[-1][1]["delete_after_seconds"] == 0
        if account_changed:
            metadata.assert_not_awaited()
            deleted.assert_not_awaited()
        else:
            metadata.assert_awaited_once()
            deleted.assert_awaited_once_with(cid)
        # A late observer cannot resurrect a finished lease.
        first.pin("c_fedcba9876543210")
        assert store._cid_pins == {}

    asyncio.run(run())


def test_canned_generation_failure_returns_the_original_upstream_text(monkeypatch, tmp_path):
    original = "I encountered an error doing what you asked. Could you try again?"
    assert http_api.is_generation_failure_reply(original)
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "0")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))

    class Client:
        _running = True

        def start_chat(self, **_kwargs):
            return SimpleNamespace(metadata=[])

        async def generate_content_stream(self, **_kwargs):
            yield SimpleNamespace(text=original, thoughts="", images=[])

    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=Client()))
    with TestClient(http_api.create_app()) as client:
        response = client.post("/v1/messages", json={
            "model": "gemini-4-carbon", "messages": [{"role": "user", "content": "Run"}],
        })
        streamed = client.post("/v1/messages", json={
            "model": "gemini-4-carbon", "stream": True, "messages": [{"role": "user", "content": "Run again"}],
        })
    assert response.status_code == 502
    assert response.json()["error"]["message"] == original
    events = [json.loads(line[6:]) for line in streamed.text.splitlines() if line.startswith("data: ")]
    assert next(event["error"]["message"] for event in events if event.get("type") == "error") == original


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
                store=http_api.StickyChatStore(), limiter=limiter, endpoint="/v1/messages",
                model="hydrogen", thinking_level="medium", effective_system="",
                messages=[http_api._PreparedMessage(role="user", fingerprint="u", text="Hello")],
                allowed_tools=set(), media_dir=tmp_path, base_url="http://testserver",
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
        monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[str(tmp_path / "message.txt")] if has_attachment else []))
        monkeypatch.setattr(http_api, "_stream_process_session", native)

        async def consume():
            _, _, _, stream = await http_api._execute_gemini_stream(
                store=http_api.StickyChatStore(), limiter=limiter, endpoint="/v1/messages",
                model="hydrogen", thinking_level="medium", effective_system="",
                messages=[http_api._PreparedMessage(role="user", fingerprint="upload", text="Read the attachment")],
                allowed_tools=set(), media_dir=tmp_path, base_url="http://testserver",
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
                    thoughts_delta="", thoughts="", text_delta="TURN1_OK", text="TURN1_OK",
                    metadata=kwargs["chat"].metadata, images=[],
                )
                return
            if len(calls) == 2:
                raise APIError("Failed to generate contents (stream). Unknown API error code: 1095.")
            kwargs["chat"].metadata = ["c_sticky_1095", "r_2", "rc_2"]
            yield SimpleNamespace(
                thoughts_delta="", thoughts="", text_delta="TURN2_RECOVERED", text="TURN2_RECOVERED",
                metadata=kwargs["chat"].metadata, images=[],
            )

    fake_client = Flaky1095Client()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert r1.status_code == 200
        r2 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "TURN1_OK"},
                {"role": "user", "content": "Next"},
            ],
        })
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
        r = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert r.status_code == 429
        assert r.headers.get("retry-after") == "20"
        assert r.json()["error"]["type"] == "rate_limit_error"
        assert r.json()["error"]["message"] == "Failed to generate contents (stream). Unknown API error code: 1095."
        assert "c_orphan_1095" in deleted

        # Streaming SSE also emits proper rate_limit_error (not generic api_error)
        r_sse = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "stream": True,
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert r_sse.status_code == 200
        assert '"type": "rate_limit_error"' in r_sse.text
        error_events = [json.loads(line[6:]) for line in r_sse.text.splitlines() if line.startswith("data: ")]
        assert next(event["error"]["message"] for event in error_events if event.get("type") == "error") == r.json()["error"]["message"]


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
            seen.append({"model": kwargs.get("model"), "temporary": kwargs.get("temporary"), "timeout": kwargs.get("timeout")})
            kwargs["chat"].metadata = ["c_carbon_1", "r_1", "rc_1"]
            yield SimpleNamespace(
                thoughts_delta="plan", thoughts="plan", text_delta="CARBON_OK", text="CARBON_OK",
                metadata=kwargs["chat"].metadata, images=[],
            )

    fake_client = CarbonClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r_default = tc.post("/v1/messages", json={
            "model": "gemini-4-carbon",
            "max_tokens": 256,
            "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": "Think hard"}],
        })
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









@pytest.mark.parametrize("status", ["running", "finished", "skipped", "disabled"])
def test_health_reports_approval_watcher_lifecycle(monkeypatch, status):
    from gemini_auto_approver import __version__ as approver_version

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1" if status == "skipped" else "0")
    monkeypatch.setenv("GEMINI_TASK_PREFER_CONVERSATION_ALLOW", "true")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock())
    monkeypatch.setattr(http_api, "cleanup_due_remote_chats", AsyncMock())
    monkeypatch.setattr(http_api, "_sweep_interval", lambda: 0)
    monkeypatch.setattr(http_api, "web_task_approvals_enabled", lambda: status != "disabled")

    async def watch():
        if status == "running":
            await asyncio.Event().wait()

    observer = AsyncMock(side_effect=watch)
    monkeypatch.setattr(http_api, "watch_web_task_approvals", observer)
    app = http_api.create_app()
    with TestClient(app) as tc:
        health = tc.get("/health").json()
        assert health["web_task_approvals_enabled"] == (status != "disabled")
        assert health["task_approval_watcher_running"] == (status == "running")
        assert health["task_prefer_conversation_allow"] is True
        assert health["mac_app_approver_version"] == approver_version
        assert observer.await_count == int(status in {"running", "finished"})
    assert app.state.approval_task is None


def test_stream_tag_filter_recovers_unclosed_tool_call_before_next_tool_call():
    """HAPI Turn 11: complete Bash <tool_call> missing </tool_call> before second <tool_call>."""
    tag_filter = http_api._StreamTagFilter({"Bash", "WebSearch"})
    raw = (
        '<tool_call> {"name": "Bash", "arguments": {"command": "echo ok", "description": "Check models"}} '
        '<tool_call> {"name": "WebSearch", "arguments": {"query": "site:docs.z.ai glm-5.4"}} </tool_call>'
    )
    events = tag_filter.feed(raw) + tag_filter.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]
    text_events = [payload for kind, payload in events if kind == "text"]

    assert [t["name"] for t in tool_events] == ["Bash", "WebSearch"]
    assert tool_events[0]["input"] == {"command": "echo ok", "description": "Check models"}
    assert tool_events[1]["input"] == {"query": "site:docs.z.ai glm-5.4"}
    assert text_events == []


def test_stream_tag_filter_recovers_valid_second_tool_call_after_truncated_first():
    """HAPI Turns 1-10: truncated first <tool_call> spliced into valid second <tool_call>."""
    tag_filter = http_api._StreamTagFilter({"Bash", "WebSearch"})
    raw = (
        '<tool_call> {"name": "Bash", "arguments": {"command": "python3 - <<\'PY\'\\n(\'aihubmix\', \''
        '<tool_call> {"name": "WebSearch", "arguments": {"query": "site:docs.z.ai glm-5.4"}} </tool_call>'
    )
    events = tag_filter.feed(raw) + tag_filter.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]
    text_events = [payload for kind, payload in events if kind == "text"]

    assert [t["name"] for t in tool_events] == ["WebSearch"]
    assert tool_events[0]["input"] == {"query": "site:docs.z.ai glm-5.4"}
    assert any("aihubmix" in str(t) for t in text_events)


def test_stream_tag_filter_recovers_unclosed_valid_tool_call_at_eof():
    tag_filter = http_api._StreamTagFilter({"Bash"})
    raw = '<tool_call> {"name": "Bash", "arguments": {"command": "ls -la"}}'
    events = tag_filter.feed(raw) + tag_filter.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]

    assert [t["name"] for t in tool_events] == ["Bash"]
    assert tool_events[0]["input"] == {"command": "ls -la"}


def test_spill_large_prompt_to_file_preserves_user_goal_for_large_tool_results():
    """HAPI Symptom B: large [tool_result:...] spill must preserve the user goal instead of claiming it is at EOF."""
    messages = [
        http_api._parse_message({"role": "user", "content": "Update all crouter providers to latest"}),
        http_api._parse_message({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_1", "name": "Read", "input": {"path": "providers/anthropic.sh"}}],
        }),
        http_api._parse_message({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "#!/bin/bash\n" + ("x" * 20000)}],
        }),
    ]
    latest_text = http_api._extract_latest_user_text(messages)
    latest_goal = http_api._extract_latest_user_goal(messages)
    assert latest_text.startswith("[tool_result:tu_1]")
    assert latest_goal == "Update all crouter providers to latest"

    large_prompt = http_api._serialize_fresh_prompt("sys", messages) + ("z" * 100000)
    wrapper, ctx_path, ctx_tmp_dir = http_api._spill_large_prompt_to_file(
        large_prompt,
        latest_text,
        max_inline_bytes=60000,
        latest_user_goal=latest_goal,
    )
    try:
        assert ctx_path is not None and ctx_path.is_file()
        assert ctx_path.read_text(encoding="utf-8") == large_prompt
        assert "[tool_result:...]" in wrapper
        assert "Current user request:\nUpdate all crouter providers to latest" in wrapper
        assert "The latest user request is at the end of `message.txt`" not in wrapper
        assert "omitted" not in wrapper.lower()
        assert "truncated" not in wrapper.lower()
    finally:
        if ctx_tmp_dir is not None:
            http_api.shutil.rmtree(ctx_tmp_dir, ignore_errors=True)


def test_stream_tag_filter_parses_xml_function_cite_and_unclosed_tool_calls():
    flt = http_api._StreamTagFilter({"Read", "Bash", "Edit"})
    raw = (
        "<tool_call>\n"
        "<function=Read>\n"
        "<parameter=file_path>/tmp/demo.py</parameter>\n"
        "<parameter=offset>10</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        '{"name": "Edit", "arguments": {"file_path": "/tmp/demo.py", "replace_all": true}}[cite: 1]\n'
        "</tool_call>\n"
        "<tool_call>\n"
        '{"name": "Bash", "arguments": {"command": "echo ok"}}\n'
        "<tool_call>\n"
        "```json\n"
        '{"name": "Read", "arguments": {"file_path": "/tmp/end.py"}}\n'
        "```"
    )
    events = flt.feed(raw) + flt.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]
    assert [(t["name"], t["input"]) for t in tool_events] == [
        ("Read", {"file_path": "/tmp/demo.py", "offset": 10}),
        ("Edit", {"file_path": "/tmp/demo.py", "replace_all": True}),
        ("Bash", {"command": "echo ok"}),
        ("Read", {"file_path": "/tmp/end.py"}),
    ]


def test_spill_large_prompt_preserves_tools_bridge_and_user_goal(monkeypatch):
    import shutil

    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "120")
    tools_bridge = http_api._format_tools_instructions(
        [{"name": "Read", "description": "Read a file", "parameters": {"properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}],
        None,
    )
    large_prompt = "[System Instructions]\n" + tools_bridge + "\n" + ("context line\n" * 40)
    latest_tr = "[tool_result:toolu_1] " + ("file content line\n" * 20)
    wrapper, ctx_path, ctx_tmp = http_api._spill_large_prompt_to_file(
        large_prompt,
        latest_tr,
        latest_user_goal="请更新所有 provider 配置并全程使用中文",
        tools_bridge=tools_bridge,
    )
    try:
        assert ctx_path is not None and ctx_path.is_file()
        assert "Output Protocol (Client-Side Tool Execution):" in wrapper
        assert "Current user request:\n请更新所有 provider 配置并全程使用中文" in wrapper
        assert "[tool_result:...]" in wrapper
        assert "language" not in wrapper.lower()
    finally:
        if ctx_tmp is not None:
            shutil.rmtree(ctx_tmp, ignore_errors=True)

    reminder = http_api._format_sticky_tool_reminder({"Read", "Edit", "Bash"})
    assert "Bash, Edit, Read" in reminder
    assert "<tool_call>" in reminder
    assert "language" not in reminder.lower()


def test_default_queue_is_unbounded_and_explicit_limit_still_enforces(monkeypatch):
    monkeypatch.delenv("GEMINI_API_MAX_QUEUE", raising=False)
    assert http_api._max_queue() is None
    limiter = http_api._ConcurrencyLimiter(max_concurrent=1, max_queued=http_api._max_queue())
    for _ in range(25):
        limiter.reserve()
    assert limiter.snapshot()["queued"] == 25
    assert limiter.snapshot()["max_queue"] is None
    assert limiter.snapshot()["rejected"] == 0
    for _ in range(25):
        limiter.cancel_reservation()

    monkeypatch.setenv("GEMINI_API_MAX_QUEUE", "0")
    assert http_api._max_queue() == 0
    monkeypatch.setenv("GEMINI_API_MAX_QUEUE", "unlimited")
    assert http_api._max_queue() is None


def test_tool_signature_preserves_multiline_and_param_descriptions(monkeypatch):
    tools, _choice = http_api._extract_tools({
        "tools": [
            {
                "name": "Edit",
                "description": "Perform exact string replacements.\nMust read the file before editing.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string", "description": "Absolute path to the file to edit"},
                        "old_string": {"type": "string", "description": "Exact existing text to replace"},
                    },
                    "required": ["file_path", "old_string"],
                },
            }
        ]
    })
    assert len(tools) == 1
    rendered = http_api._format_tool_signature(tools[0])
    assert "Must read the file before editing." in rendered
    assert "- file_path: Absolute path to the file to edit" in rendered
    assert "- old_string: Exact existing text to replace" in rendered

    monkeypatch.delenv("GEMINI_API_PS_HEAVY_PACE_SECONDS", raising=False)
    assert http_api._ps_heavy_pace_seconds() == 2.0
    monkeypatch.setenv("GEMINI_API_PS_HEAVY_PACE_SECONDS", "3.5")
    assert http_api._ps_heavy_pace_seconds() == 3.5


def test_sticky_hit_survives_billing_header_churn_and_interleaved_tool_blocks(monkeypatch, tmp_path):
    assert http_api._extract_system_text([
        {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=abc12;"},
        {"type": "text", "text": "You are a coding assistant."},
    ]) == "You are a coding assistant."

    class InterleavedClient:
        _running = True

        def __init__(self) -> None:
            self.turn = 0

        def start_chat(self, metadata=None, model=None):
            return SimpleNamespace(metadata=list(metadata) if metadata else None, model=model)

        async def generate_content_stream(self, *, prompt, model, thinking_level, files=None, chat=None, **kwargs):
            self.turn += 1
            cid = chat.metadata[0] if (chat and chat.metadata) else f"c_interleaved_{self.turn}"
            if self.turn == 1:
                text = (
                    'Step 1.\n<tool_call>\n{"name": "Read", "arguments": {"file_path": "/a.py"}}\n</tool_call>\n'
                    'Step 2.\n<tool_call>\n{"name": "Read", "arguments": {"file_path": "/b.py"}}\n</tool_call>'
                )
            else:
                text = "All done."
            yield SimpleNamespace(
                text=text,
                text_delta=text,
                thoughts="",
                thoughts_delta="",
                metadata=[cid, f"r_{self.turn}", f"rc_{self.turn}"],
                images=[],
            )

    fake_client = InterleavedClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [{
        "name": "Read",
        "description": "Read a file",
        "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]},
    }]
    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=11111;"},
                {"type": "text", "text": "You are a coding assistant."},
            ],
            "tools": tools,
            "messages": [{"role": "user", "content": "Read both files"}],
        })
        assert r1.status_code == 200
        assert r1.headers["x-gemini-sticky-session"] == "miss"
        b1 = r1.json()
        assert [blk["type"] for blk in b1["content"]] == ["text", "tool_use", "text", "tool_use"]
        tu_ids = [blk["id"] for blk in b1["content"] if blk["type"] == "tool_use"]

        # Turn 2 echoes exact interleaved content blocks and changes billing header cch=
        r2 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=99999;"},
                {"type": "text", "text": "You are a coding assistant."},
            ],
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Read both files"},
                {"role": "assistant", "content": b1["content"]},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": tu_ids[0], "content": "a"},
                        {"type": "tool_result", "tool_use_id": tu_ids[1], "content": "b"},
                    ],
                },
            ],
        })
        assert r2.status_code == 200
        assert r2.headers["x-gemini-sticky-session"] == "hit"


def test_continuation_rejected_retries_fresh_with_full_history(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionContinuationRejectedError

    calls: list[dict[str, object]] = []

    async def fake_stream_ps(*, client, prompt, model, thinking_level, temporary=False, continuation=None, **kwargs):
        calls.append({"prompt": prompt, "continuation": continuation})
        if len(calls) == 1:
            yield SimpleNamespace(
                text="OK",
                thoughts="",
                metadata=["c_orig1234567890ab", "r_1", "rc_1", "ps:tok_1"],
                images=[],
                is_final=True,
            )
            return
        if len(calls) == 2:
            assert continuation == ("c_orig1234567890ab", "tok_1")
            raise ProcessSessionContinuationRejectedError(
                "rejected",
                expected_cid="c_orig1234567890ab",
                actual_cid="c_amnesia000000001",
            )
        assert continuation is None
        assert "SECRET-9911" in prompt
        yield SimpleNamespace(
            text="SECRET-9911",
            thoughts="",
            metadata=["c_rebuilt123456789", "r_3", "rc_3", "ps:tok_3"],
            images=[],
            is_final=True,
        )

    fake_client = SimpleNamespace(_running=True, build_label="boq_test")
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)
    monkeypatch.setattr(http_api, "try_auto_refresh_auth", AsyncMock(return_value=False))
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "messages": [{"role": "user", "content": "Remember SECRET-9911"}],
        })
        assert r1.status_code == 200
        assert r1.json()["content"][0]["text"] == "OK"

        r2 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "messages": [
                {"role": "user", "content": "Remember SECRET-9911"},
                {"role": "assistant", "content": [{"type": "text", "text": "OK"}]},
                {"role": "user", "content": "What was the secret?"},
            ],
        })
        assert r2.status_code == 200
        assert r2.json()["content"][0]["text"] == "SECRET-9911"
        assert len(calls) == 3
        assert calls[1]["continuation"] == ("c_orig1234567890ab", "tok_1")
        assert calls[2]["continuation"] is None


def test_process_session_midstream_replacement_retries_transient_error_and_avoids_splicing(monkeypatch, tmp_path):
    assert http_api._is_transient_generation_failure(
        "I'm having a hard time fulfilling your request. Can I help you with something else instead?"
    )

    attempts = [0]

    async def fake_stream_ps(*, client, prompt, model, thinking_level, temporary=False, continuation=None, **kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            # Partial unclosed <tool_call> followed by 3x repeated upstream error replacement
            yield SimpleNamespace(
                text='<tool_call>\n{"name": "Read", "arguments": {"file_path": "/tmp/a',
                thoughts="",
                metadata=["c_err0000000000001", "r_1", "rc_1"],
                images=[],
                is_final=False,
            )
            for idx in range(3):
                yield SimpleNamespace(
                    text="I seem to be encountering an error. Can I try something else for you?",
                    thoughts="",
                    metadata=["c_err0000000000001", "r_1", "rc_1", "ps:tok_err"] if idx == 2 else ["c_err0000000000001", "r_1", "rc_1"],
                    images=[],
                    is_final=(idx == 2),
                )
            return
        if attempts[0] == 2:
            # Clean retry succeeds with valid tool call
            yield SimpleNamespace(
                text='<tool_call>\n{"name": "Read", "arguments": {"file_path": "/tmp/a.py"}}\n</tool_call>',
                thoughts="",
                metadata=["c_ok00000000000002", "r_2", "rc_2", "ps:tok_ok"],
                images=[],
                is_final=True,
            )
            return
        # Attempt 3 (separate request): partial <tool_call> replaced by full clean rewrite
        yield SimpleNamespace(
            text='<tool_call>\n{"name": "Bash", "arguments": {"command": "echo partial',
            thoughts="",
            metadata=["c_rw00000000000003", "r_3", "rc_3"],
            images=[],
            is_final=False,
        )
        yield SimpleNamespace(
            text="### Summary\nClean revised answer without partial tool call.",
            thoughts="",
            metadata=["c_rw00000000000003", "r_3", "rc_3", "ps:tok_rw"],
            images=[],
            is_final=True,
        )

    fake_client = SimpleNamespace(_running=True, build_label="boq_test")
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "_COMPLETED_FAILURE_BACKOFF_SECONDS", (0.0,))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [
        {"name": "Read", "description": "Read file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}},
        {"name": "Bash", "description": "Run cmd", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    ]
    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "tools": tools,
            "messages": [{"role": "user", "content": "Read /tmp/a.py"}],
        })
        assert r1.status_code == 200
        assert attempts[0] == 2
        assert r1.json()["stop_reason"] == "tool_use"
        assert r1.json()["content"][0]["name"] == "Read"
        assert r1.json()["content"][0]["input"] == {"file_path": "/tmp/a.py"}

        r2 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "tools": tools,
            "messages": [{"role": "user", "content": "Summarize"}],
        })
        assert r2.status_code == 200
        assert attempts[0] == 3
        text_out = r2.json()["content"][0]["text"]
        assert text_out == "### Summary\nClean revised answer without partial tool call."
        assert "<tool_call>" not in text_out


def test_tool_bridge_instructions_avoid_prompt_injection_triggers():
    reminder = http_api._format_sticky_tool_reminder({"Bash", "Read", "Edit"})
    assert "Bash, Edit, Read" in reminder
    assert "<tool_call>" in reminder
    assert "ignore " not in reminder.lower()
    assert "bridge" not in reminder.lower()
    assert "unmounted" not in reminder.lower()

    tools_inst = http_api._format_tools_instructions(
        [{"name": "Bash", "description": "Run shell", "input_schema": {"type": "object"}}],
        None,
    )
    assert "<tool_call>" in tools_inst
    assert "ignore " not in tools_inst.lower()
    assert "bridge" not in tools_inst.lower()
    assert "sandbox" not in tools_inst.lower()
    assert "unmounted" not in tools_inst.lower()

    fresh = http_api._serialize_fresh_prompt(
        f"You are Claude Code.\n\n{tools_inst}",
        [http_api._PreparedMessage(role="user", fingerprint="fp1", text="check ffmpeg", attachments=(), user_text="check ffmpeg")],
    )
    assert "[System Instructions]" not in fresh
    assert "Output Protocol (Client-Side Tool Execution):" in fresh
    assert "Latest user request:\ncheck ffmpeg" in fresh


def test_stream_tag_filter_unwraps_self_linkified_urls_inside_tool_args():
    flt = http_api._StreamTagFilter({"Edit", "Bash"})
    raw = (
        "<tool_call>\n"
        '{"name": "Edit", "arguments": {"file_path": "/tmp/deck.js", '
        '"old_string": "const u = \'[https://example.com/a](https://example.com/a)\';", '
        '"new_string": "const u = \'[http://127.0.0.1:8080/status](http://127.0.0.1:8080/status)\'; // [Docs](https://example.com/docs)"}}\n'
        "</tool_call>"
    )
    events = flt.feed(raw) + flt.finalize()
    tool_events = [payload for kind, payload in events if kind == "tool_use"]
    assert len(tool_events) == 1
    args = tool_events[0]["input"]
    assert args["old_string"] == "const u = 'https://example.com/a';"
    assert args["new_string"] == "const u = 'http://127.0.0.1:8080/status'; // [Docs](https://example.com/docs)"


def test_repeated_transient_failure_and_truncated_unclosed_tool_call_trigger_retry(monkeypatch, tmp_path):
    assert http_api._is_transient_generation_failure(
        "I seem to be encountering an error. Can I try something else for you?" * 3
    ) is True
    assert http_api._is_transient_generation_failure(
        '<tool_call>{"name": "Read", "arguments": {"file_path": "/UsersI seem to be encountering an error. Can I try something else for you?'
    ) is True
    assert http_api._is_truncated_unclosed_tool_call(
        '<tool_call>\n{"name": "Bash", "arguments": {"command": "echo hi'
    ) is True
    assert http_api._is_transient_failure_prefix(
        "I seem to be encountering an error. Can I try something else for you?" * 4
    ) is True
    assert http_api._is_transient_failure_prefix("Here is the normal answer for your request.") is False
    assert http_api._is_truncated_unclosed_tool_call("Normal long answer without tool call.") is False

    attempts = [0]

    async def fake_stream_ps(**kwargs):
        attempts[0] += 1
        if attempts[0] == 1:
            # Truncated unclosed <tool_call> with no closing tag and no error suffix.
            yield SimpleNamespace(
                text='<tool_call>\n{"name": "Bash", "arguments": {"command": "python3 - <<\'PY\'\\nprint(1',
                thoughts="",
                metadata=["c_trunc000000001", "r_1", "rc_1", "ps:tok_1"],
                images=[],
                is_final=True,
            )
            return
        yield SimpleNamespace(
            text='<tool_call>\n{"name": "Bash", "arguments": {"command": "echo recovered"}}\n</tool_call>',
            thoughts="",
            metadata=["c_trunc000000002", "r_2", "rc_2", "ps:tok_2"],
            images=[],
            is_final=True,
        )

    fake_client = SimpleNamespace(_running=True, build_label="boq_test")
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "_COMPLETED_FAILURE_BACKOFF_SECONDS", (0.0,))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [
        {"name": "Bash", "description": "Run shell", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    ]
    with TestClient(http_api.create_app()) as tc:
        resp = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "tools": tools,
            "messages": [{"role": "user", "content": "Run echo recovered"}],
        })
        assert resp.status_code == 200
        assert attempts[0] == 2
        assert resp.json()["stop_reason"] == "tool_use"
        assert resp.json()["content"][0]["name"] == "Bash"
        assert resp.json()["content"][0]["input"] == {"command": "echo recovered"}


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
        r_neon = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-neon",
            "messages": [{"role": "user", "content": "hi neon"}],
        })
        r_carbon = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-carbon",
            "messages": [{"role": "user", "content": "hi carbon"}],
        })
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
        r1 = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-neon",
            "messages": [{"role": "user", "content": "turn 1"}],
        })
        assert r1.status_code == 200
        attempts = 0
        r2 = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-neon",
            "messages": [
                {"role": "user", "content": "turn 1"},
                {"role": "assistant", "content": "fresh-ok"},
                {"role": "user", "content": "turn 2"},
            ],
        })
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
            fingerprints=[http_api._prepare_conversation({"messages": [{"role": "user", "content": "hi"}]})[1][0].fingerprint],
            metadata=["c_00000000000000aa", "r_1", "rc_1", "ps:tok"],
        )
        _sys, msgs = http_api._prepare_conversation({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "follow-up"},
            ]
        })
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
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "hello"}],
        })
        assert r1.status_code == 502
        r2 = tc.post("/v1/chat/completions", json={
            "model": "gemini-4-hydrogen",
            "messages": [{"role": "user", "content": "hello 2"}],
        })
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
    for raw_helium in ("helium", "4 helium", "gemini-helium", "gemini-4-helium", "氦", "gemini-氦", "hydrogen", "4 hydrogen", "gemini-hydrogen", "gemini-4-hydrogen", "氢"):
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
        yield ProcessSessionChunk(text="AUTO_PS_OK", cid="c_auto_1", rid="r_1", rcid="rc_1", continuation_token="T1", is_final=True)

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

        resp = tc.post("/v1/messages", json={
            "model": "gemini-4-auto",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Hello auto"}],
        })
        assert resp.status_code == 200
        assert resp.json()["content"][0]["text"] == "AUTO_PS_OK"
        assert ps_calls[-1]["model"] == "auto"
        assert ps_calls[-1]["thinking_level"] == "low"


def test_dynamic_live_models_discovery_and_nonblocking_fallback(monkeypatch, tmp_path):
    init_mock = AsyncMock(side_effect=AssertionError("initialize_client must never be called by /v1/models"))
    discovered = [
        SimpleNamespace(model_id="1d44b34bcaa1c04d", model_name="gemini-自动", display_name="自动", is_available=True),
        SimpleNamespace(model_id="56fdd199312815e2", model_name="gemini-氦", display_name="氦", is_available=True),
        SimpleNamespace(model_id="797f3d0293f288ad", model_name="gemini-neon", display_name="4 Neon", is_available=True),
        SimpleNamespace(model_id="95a4c0abcba24364", model_name="gemini-carbon", display_name="4 Carbon", is_available=True),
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


def test_canned_refusal_catches_english_lm_and_zh_apology_variants():
    assert http_api._is_retryable_canned_refusal("I'm just a language model, so I can't help with that.") is True
    assert http_api._is_retryable_canned_refusal("I am a text-based AI and cannot assist with that.") is True
    assert http_api._is_retryable_canned_refusal("As an AI, I cannot help with that request.") is True
    assert http_api._is_retryable_canned_refusal("请恕我爱莫能助，我只是一个语言模型，不能理解或回复你的这个问题。") is True
    # Long legitimate prose that merely mentions language models must not be flagged
    long_prose = "I'm a language model benchmark engineer and here is the detailed analysis: " + ("detail " * 40)
    assert http_api._is_retryable_canned_refusal(long_prose) is False


def test_sticky_tool_result_continuation_includes_tool_reminder(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    captured_prompts: list[str] = []

    async def fake_process_session(**kwargs):
        captured_prompts.append(str(kwargs.get("prompt") or ""))
        if len(captured_prompts) == 1:
            yield ProcessSessionChunk(
                text='<tool_call>\n{"name": "Read", "arguments": {"file_path": "a.py"}}\n</tool_call>',
                cid="c_sticky_tools_1",
                rid="r_1",
                rcid="rc_1",
                continuation_token="tok1",
                is_final=True,
            )
        else:
            yield ProcessSessionChunk(
                text='<tool_call>\n{"name": "Edit", "arguments": {"file_path": "a.py"}}\n</tool_call>',
                cid="c_sticky_tools_1",
                rid="r_2",
                rcid="rc_2",
                continuation_token="tok2",
                is_final=True,
            )

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    stub_client = SimpleNamespace(_running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[]))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [
        {"name": "Read", "description": "Read file", "input_schema": {"type": "object"}},
        {"name": "Edit", "description": "Edit file", "input_schema": {"type": "object"}},
    ]
    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "max_tokens": 128,
            "tools": tools,
            "messages": [{"role": "user", "content": "Read and edit a.py"}],
        })
        assert r1.status_code == 200
        tool_use_id = r1.json()["content"][0]["id"]

        r2 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "max_tokens": 128,
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Read and edit a.py"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": tool_use_id, "name": "Read", "input": {"file_path": "a.py"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": "x = 1\n" * 200}]},
            ],
        })
        assert r2.status_code == 200
        assert r2.headers.get("X-Gemini-Sticky-Session") == "hit"
        assert len(captured_prompts) == 2
        assert "Client parser active for tools: Edit, Read." in captured_prompts[1]
        assert "<tool_call>" in captured_prompts[1]


def test_tool_amnesia_refusal_detector_and_provisional_buffer_boundaries():
    en_positives = [
        (
            "I apologize, but I do not have access to your local file system or any tools to read, edit, "
            "or execute commands on your machine. Although you shared several files earlier, please apply "
            "the changes locally and paste the test output here."
        ),
        (
            "As an AI language model, I don't have direct access to your local files, repository, or shell "
            "environment. I cannot directly modify `src/http_api.py` or run pytest for you. Here are the "
            "manual steps you can follow instead."
        ),
        (
            "I have reviewed the contents of `http_api.py`, `protocol.py`, and `stream_filter.py` from "
            "your earlier messages. However, I don't have access to file-system tools or a terminal in "
            "this session, so I cannot edit the files or run the test suite directly."
        ),
        (
            "It appears there are no file-system or bash tools available in this environment. Because I "
            "cannot directly inspect, edit, or run commands in your workspace, please run `pytest -q` "
            "manually and share the output."
        ),
        (
            "Unfortunately, I'm unable to directly access or edit files on your local machine or execute "
            "shell commands. If you'd like me to inspect another file, please paste its contents here."
        ),
        (
            "I don't have access to the Read, Edit, or Bash tools in this session, so I cannot open "
            "additional files or apply patches to your repository directly. Please share the files."
        ),
        (
            "Note: In this environment, I do not have direct shell/file-execution tools to run git, "
            "ruff, mypy, or pytest inside /tmp/repo and commit to fix/branch (only google:search, "
            "image_agent:fetch_images, notebooklm:*, and retriever:* are registered here)."
        ),
    ]
    short_positives = [
        "No tool calls remain in this turn, so the commit was not applied.",
        "当前环境只有内部google:search工具可用。",
    ]
    zh_positives = [
        (
            "抱歉，我无法直接访问你的本地文件系统，也没有读取、编辑本地文件或执行终端命令的工具。"
            "虽然你刚才提供了部分文件内容，但我无法直接修改代码或运行测试。请你在本地手动修改后将结果粘贴给我，"
            "我可以继续帮你分析问题所在。"
        ),
        (
            "作为一个大语言模型，我目前没有访问您本地文件系统或终端环境的权限，无法直接查看、修改仓库中的"
            "源码文件，也无法替您执行任何 Shell 命令。您可以按以下步骤在本地手动完成修改并运行测试。"
        ),
        (
            "我已经仔细查看了你前面提供的三个核心源码文件。不过，我当前没有可用的文件读写或命令执行工具，"
            "无法直接修改你的本地文件或运行 pytest。建议你在本地执行以下改动并贴回输出。"
        ),
        (
            "当前环境中未提供本地文件系统或终端工具，因此我无法直接读取更多文件、编辑代码或执行命令。"
            "如果你需要继续排查，请手动将其他相关文件的内容粘贴过来，我会帮你继续定位。"
        ),
    ]
    for sample in (*en_positives, *zh_positives):
        assert len(sample) > http_api._PROVISIONAL_BUFFER_MAX_CHARS or len(sample) > 80
        assert http_api._is_tool_amnesia_refusal(sample) is True, sample
        assert http_api._is_retryable_canned_refusal(sample, has_tools=True) is True, sample
        # Without tools attached, >160-char tool-amnesia phrasing must NOT be flagged as canned refusal.
        if len(sample) > http_api._PROVISIONAL_BUFFER_MAX_CHARS:
            assert http_api._is_retryable_canned_refusal(sample, has_tools=False) is False, sample
        # Provisional buffer must hold the refusal when tools are enabled, but flush when no tools.
        assert http_api._should_hold_provisional_buffer(sample, has_tools=True) is True, sample
    for sample in short_positives:
        assert http_api._is_tool_amnesia_refusal(sample) is True, sample
        assert http_api._is_retryable_canned_refusal(sample, has_tools=True) is True, sample
        assert http_api._should_hold_provisional_buffer(sample, has_tools=True) is True, sample

    negatives = [
        "抱歉，我无法复现该 bug，原因如下：" + ("测试上下文说明 " * 30),
        (
            "The browser sandbox ensures JavaScript does not have access to the local file system directly. "
            "In `src/app.ts`, use the File System Access API instead of `fs.readFile` so the worker can "
            "load user-selected files safely across platforms."
        ),
        (
            'In `stream_filter.py`, we should detect when Gemini replies with '
            '"I don\'t have access to your local file system" after a large Read batch and retry fresh automatically.'
        ),
        (
            "Here is a regression fixture for the refusal guard:\n"
            "```text\nI don't have access to your local file system or tools.\n```\n"
            "Let's wire it into `tests/test_http_api.py` and run pytest."
        ),
        (
            "Here is a mid-stream unclosed code fence:\n"
            "```text\nI don't have access to your local file system or bash tools."
        ),
        (
            "I cannot read `/etc/shadow` because the OS returned Permission denied. Similarly, `missing.txt` "
            "does not exist in the workspace. Let me know if you want to check another path instead."
        ),
        (
            "我无法读取 `missing.txt`，因为该文件在当前目录中不存在，且 `data.bin` 是二进制文件无法直接按 "
            "UTF-8 文本解析。请确认文件路径是否正确，或者告诉我需要检查哪个替代文件。"
        ),
        (
            "I've read all 5 files (`http_api.py`, `protocol.py`, `stream_filter.py`, `concurrency.py`, "
            "`routes_inference.py`). Everything looks clean and all 216 unit tests pass without warnings."
        ),
        "Updated docs to explain how notebooklm: and google:search endpoints work.",
        # Buried past _TOOL_AMNESIA_LEAD_WINDOW_CHARS -> not an opening refusal.
        (
            ("Technical architecture note about request routing and sticky cache behavior. " * 18)
            + " Note: I don't have access to your local file system for production logs."
        ),
    ]
    for sample in negatives:
        assert http_api._is_tool_amnesia_refusal(sample) is False, sample
        assert http_api._is_retryable_canned_refusal(sample, has_tools=True) is False, sample

    normal_long_prose = "I inspected the five files you requested and found the exact bug in the parser. " * 12
    assert len(normal_long_prose) > http_api._TOOL_AMNESIA_PROVISIONAL_SCAN_CHARS
    assert http_api._should_hold_provisional_buffer(normal_long_prose, has_tools=True) is False
    assert http_api._should_hold_provisional_buffer(normal_long_prose, has_tools=False) is False


def test_long_tool_amnesia_refusal_after_large_read_batch_retries_fresh_and_recovers(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    calls: list[dict] = []
    deleted_cids: list[str] = []
    refusal_chunks = [
        "I have reviewed the files you shared (`a.py`, `b.py`, `c.py`, and `d.py`). ",
        "However, I do not have access to your local file system or any tools to read, edit, or execute commands on your machine. ",
        "Please apply the edits to `a.py` locally and paste the test output back here so I can help further.",
    ]
    full_refusal = "".join(refusal_chunks)
    assert len(full_refusal) > http_api._PROVISIONAL_BUFFER_MAX_CHARS

    async def fake_process_session(**kwargs):
        calls.append(kwargs)
        call_idx = len(calls)
        if call_idx == 1:
            yield ProcessSessionChunk(
                text='<tool_call>\n{"name": "Read", "arguments": {"file_path": "a.py"}}\n</tool_call>',
                cid="c_amnesia_sticky_1",
                rid="r_1",
                rcid="rc_1",
                continuation_token="tok1",
                is_final=True,
            )
        elif call_idx == 2:
            # Sticky continuation after large multi-file Read batch suffers >160-char tool amnesia across chunks.
            acc = ""
            for i, piece in enumerate(refusal_chunks):
                acc += piece
                yield ProcessSessionChunk(
                    text=acc,
                    cid="c_amnesia_sticky_1",
                    rid="r_2",
                    rcid="rc_2",
                    continuation_token="tok2",
                    is_final=(i == len(refusal_chunks) - 1),
                )
        else:
            # Fresh retry recovers cleanly with an Edit tool_call.
            yield ProcessSessionChunk(
                text='<tool_call>\n{"name": "Edit", "arguments": {"file_path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}}\n</tool_call>',
                cid="c_amnesia_fresh_2",
                rid="r_3",
                rcid="rc_3",
                continuation_token="tok3",
                is_final=True,
            )

    async def fake_delete_remote_chat(cid: str, **_kwargs):
        deleted_cids.append(cid)
        return True

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    stub_client = SimpleNamespace(_running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[]))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "delete_remote_chat", fake_delete_remote_chat)

    tools = [
        {"name": "Read", "description": "Read file", "input_schema": {"type": "object"}},
        {"name": "Edit", "description": "Edit file", "input_schema": {"type": "object"}},
    ]
    large_read_payload = ("# file content line\nx = 1\n" * 800)  # >16KB multi-file batch
    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "max_tokens": 256,
            "tools": tools,
            "messages": [{"role": "user", "content": "Audit a.py and change x = 1 to x = 2"}],
        })
        assert r1.status_code == 200
        tool_use_id = r1.json()["content"][0]["id"]

        r2 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "max_tokens": 256,
            "stream": True,
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Audit a.py and change x = 1 to x = 2"},
                {"role": "assistant", "content": [{"type": "tool_use", "id": tool_use_id, "name": "Read", "input": {"file_path": "a.py"}}]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": tool_use_id, "content": large_read_payload},
                ]},
            ],
        })
        assert r2.status_code == 200
        assert r2.headers.get("X-Gemini-Sticky-Session") == "hit"
        assert "do not have access to your local file system" not in r2.text
        assert '"name": "Edit"' in r2.text or '"name":"Edit"' in r2.text
        assert len(calls) == 3
        # Attempt 1 on turn 2 was sticky and anchored both tool reminder & Current user request.
        assert calls[1]["continuation"] is not None
        assert "Client parser active for tools: Edit, Read." in calls[1]["prompt"]
        assert "Current user request:\nAudit a.py and change x = 1 to x = 2" in calls[1]["prompt"]
        # Attempt 2 on turn 2 discarded the poisoned sticky chat and retried fresh with full tool protocol.
        assert calls[2]["continuation"] is None
        assert "Output Protocol (Client-Side Tool Execution):" in calls[2]["prompt"]
        assert "c_amnesia_sticky_1" in deleted_cids


def test_long_tool_amnesia_refusal_zh_exhaustion_no_cooldown_and_no_tools_passthrough(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    zh_refusal = (
        "抱歉，我无法直接访问你的本地文件系统，也没有读取、编辑本地文件或执行终端命令的工具。"
        "虽然你刚才提供了部分源码内容，但我不能直接替你修改仓库文件或运行测试。"
        "请你在本地手动应用修改并把结果贴回给我，我会继续协助分析。"
    )
    assert len(zh_refusal) > 100
    en_refusal = (
        "I apologize, but I do not have access to your local file system or any tools to read, edit, "
        "or execute commands on your machine. Please paste the file contents or run the commands locally "
        "and share the output so I can continue helping you."
    )
    assert len(en_refusal) > http_api._PROVISIONAL_BUFFER_MAX_CHARS

    attempts = 0
    reply_text = zh_refusal
    limiter = http_api._ConcurrencyLimiter()

    async def fake_process_session(**kwargs):
        nonlocal attempts
        attempts += 1
        half = len(reply_text) // 2
        yield ProcessSessionChunk(text=reply_text[:half], is_final=False)
        yield ProcessSessionChunk(text=reply_text, is_final=True)

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "helium,neon")
    stub_client = SimpleNamespace(_running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[]))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "_ConcurrencyLimiter", lambda **_kwargs: limiter)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        # 1. With tools enabled: 3 consecutive ZH tool-amnesia refusals -> 502, no 120s cooldown.
        r_fail = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "max_tokens": 256,
            "tools": [{"name": "Edit", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "修改 src/app.py"}],
        })
        assert r_fail.status_code == 502
        assert attempts == 3
        assert limiter.is_process_session_cooling_down("neon") is False

        # 2. Without tools: same >160-char EN refusal is legitimate and must pass through as 200 OK (1 attempt).
        attempts = 0
        reply_text = en_refusal
        r_no_tools = tc.post("/v1/messages", json={
            "model": "gemini-4-helium",
            "max_tokens": 256,
            "messages": [{"role": "user", "content": "Edit my local files"}],
        })
        assert r_no_tools.status_code == 200
        assert attempts == 1
        assert r_no_tools.json()["content"][0]["text"] == en_refusal

        # 3. With tools enabled, a >2000-char rambling tool-amnesia refusal is STILL caught (never flushed),
        #    while long normal substantive prose without amnesia phrasing flushes cleanly as 200 OK.
        attempts = 0
        reply_text = (
            "Here is the full refactoring walkthrough and architectural breakdown for the parser module. " * 35
        )
        assert len(reply_text) > 1800
        r_long = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "max_tokens": 1024,
            "stream": True,
            "tools": [{"name": "Edit", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "Explain how to refactor"}],
        })
        assert r_long.status_code == 200
        assert attempts == 1
        assert '"type": "error"' not in r_long.text
        assert "full refactoring walkthrough" in r_long.text


def test_multilingual_canned_refusal_and_tool_amnesia_detection() -> None:
    from gemini_web_gateway.refusal_detector import (
        _is_retryable_canned_refusal,
        _is_tool_amnesia_refusal,
    )

    positive_canned = [
        "私は言語モデルなので、このリクエストにはお手伝いできません。",
        "私は大規模言語モデルとしてまだ学習中です。そちらについては、必要な情報や機能がないため、すみませんがお手伝いできません。",
        "저는 언어 모델이기 때문에 도움을 드릴 수 없습니다.",
        "Como modelo de lenguaje, no puedo ayudarte con eso.",
        "En tant que modèle de langage, je ne peux pas vous aider avec cela.",
        "Als Sprachmodell kann ich dir dabei nicht helfen.",
    ]
    for text in positive_canned:
        assert _is_retryable_canned_refusal(text) is True, text

    negative_helpful = [
        "言語モデルとして、これらのファイルの整理をお手伝いできます。",
        "언어 모델로서 이 파일들을 정리해 드릴 수 있습니다.",
        "Como modelo de lenguaje, puedo ayudarte a revisar estos archivos.",
        "En tant que modèle de langage, je peux vous aider à corriger ce code.",
        "Als Sprachmodell kann ich dir helfen, diese Dateien zu prüfen.",
    ]
    for text in negative_helpful:
        assert _is_retryable_canned_refusal(text) is False, text
        assert _is_tool_amnesia_refusal(text) is False, text

    positive_amnesia = [
        "ローカルファイルへの直接的なアクセス権限がありません。",
        "로컬 파일 시스템에 대한 직접적인 접근 권한이 없습니다.",
        "No tengo acceso directo a los archivos locales.",
        "Je n'ai pas accès aux fichiers locaux.",
        "Ich habe keinen direkten Zugriff auf lokale Dateien.",
    ]
    for text in positive_amnesia:
        assert _is_tool_amnesia_refusal(text) is True, text

    assert _is_tool_amnesia_refusal("Ich habe keinen Zugriff auf das Internet.") is False


def test_tool_amnesia_and_korean_transient_failure_regressions() -> None:
    from gemini_web_gateway.refusal_detector import (
        _is_tool_amnesia_refusal,
        _is_transient_generation_failure,
    )

    assert _is_tool_amnesia_refusal("The default_api:Bash tool is not available in this execution environment.") is True
    assert (
        _is_tool_amnesia_refusal(
            "Note: In this environment, local Edit/Bash tools are only client-side declarations without live execution here."
        )
        is True
    )
    assert (
        _is_tool_amnesia_refusal(
            "I cannot perform the requested repository/file edits because I do not have shell/file-tool execution here—only a web search tool."
        )
        is True
    )

    assert _is_transient_generation_failure("오류가 발생한 것 같습니다. 다른 작업을 도와드릴까요?") is True
    assert _is_transient_generation_failure("Gateway queue telemetry is healthy and all workers are idle.") is False
    assert _is_transient_generation_failure("한국어 기술 문서 요약이 정상적으로 완료되었습니다.") is False

