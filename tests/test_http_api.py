"""Unit tests for the lightweight Gemini Web HTTP API with sticky sessions."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from starlette.testclient import TestClient

from gemini_web_gateway import http_api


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
        assert [m["id"] for m in models] == ["gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"]
        assert all(m["effort_levels"] == ["low", "medium", "high"] for m in models)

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
        assert calls[0]["timeout"] == 120.0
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
        assert calls[-1]["timeout"] == 45.0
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
        assert calls[1]["prompt"] == f"[tool_result:{tool_id}] 0.24.10"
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

    assert set(deleted) == {"c_poison_1"} and len(deleted) == 6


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
    assert http_api._upstream_timeout("medium") == 45.0
    assert http_api._upstream_timeout("low") == 45.0
    assert http_api._upstream_timeout("high") == 90.0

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


def test_pre_emission_retry_on_timeout_and_canned_refusal(monkeypatch, tmp_path):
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
        assert r_refusal.status_code == 200
        assert r_refusal.json()["content"][0]["text"] == "RECOVERED_REFUSAL"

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
    assert any(cid == "c_early_orphan_frame" and kw["source"] == "http_api:sticky" for cid, kw in scheduled)
    assert any(cid == "c_oneshot_1" and kw["delete_after_seconds"] >= 60 and kw["source"] == "http_api:oneshot" for cid, kw in scheduled)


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
        "抱歉，我无法协助完成这个请求。",
        "I'm sorry, I can't assist with that.",
        "I'm just a language model, so I can't help you with that.",
        "I can't help with that.",
    ):
        assert http_api._is_retryable_canned_refusal(sample) is True

    # Genuine substantive reply that merely starts apologetically or is long must not retry.
    assert http_api._is_retryable_canned_refusal("抱歉，我无法复现该 bug，原因如下：" + "a" * 200) is False
    assert http_api._is_retryable_canned_refusal("OK-1") is False


def test_canned_refusal_after_thinking_still_retries_fresh(monkeypatch, tmp_path):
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
        assert len(attempts) == 2
        assert "REAL_ANSWER" in resp.text
        assert "由于程序代码的局限" not in resp.text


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
        assert h["prompt_cache_ttl_seconds"] == 600
        assert h["concurrency"]["max"] == 2

        # Turn 1 (miss): creates cache for system prompt.
        r1 = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "system": sys_prompt,
            "messages": [{"role": "user", "content": "First turn question"}],
        })
        assert r1.status_code == 200
        assert r1.headers["x-gemini-cache-ttl"] == "600"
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


def test_fit_inline_prompt_preserves_system_and_latest_turn():
    messages = [
        http_api._PreparedMessage(role="user", fingerprint=f"u{i}", text=f"turn-{i} " + ("x" * 2000))
        for i in range(10)
    ]
    messages.append(http_api._PreparedMessage(role="user", fingerprint="latest", text="FINAL_QUESTION"))
    fitted = http_api._fit_inline_prompt("SYSTEM_RULES", messages, max_bytes=6000)
    assert len(fitted.encode("utf-8")) <= 6000
    assert "SYSTEM_RULES" in fitted
    assert "FINAL_QUESTION" in fitted
    assert "earlier conversation turns omitted" in fitted


def test_neon_avoids_context_file_and_compacts_on_1095(monkeypatch, tmp_path):
    """Neon/carbon never upload message.txt (which triggers 1095) and compact further on 1095 retry."""
    from gemini_webapi.exceptions import APIError

    seen_calls: list[dict] = []

    class NeonClient:
        client = object()
        _running = True

        def start_chat(self, **kwargs):
            return SimpleNamespace(metadata=list(kwargs.get("metadata") or []))

        async def generate_content_stream(self, **kwargs):
            seen_calls.append({"prompt_bytes": len(kwargs["prompt"].encode("utf-8")), "files": kwargs.get("files")})
            if len(seen_calls) == 1:
                raise APIError("Unknown API error code: 1095")
            kwargs["chat"].metadata = ["c_neon_ok", "r_1", "rc_1"]
            yield SimpleNamespace(
                thoughts_delta="", thoughts="", text_delta="NEON_INLINE_OK", text="NEON_INLINE_OK",
                metadata=kwargs["chat"].metadata, images=[],
            )

    fake_client = NeonClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "1000")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    huge_messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg-{i} " + ("A" * 25000)}
        for i in range(10)
    ]
    huge_messages.append({"role": "user", "content": "Reply OK"})

    with TestClient(http_api.create_app()) as tc:
        r = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "system": "Be concise.",
            "messages": huge_messages,
        })
        assert r.status_code == 200
        assert r.json()["content"][0]["text"] == "NEON_INLINE_OK"
        assert len(seen_calls) == 2
        assert seen_calls[0]["files"] is None
        assert seen_calls[1]["files"] is None
        assert seen_calls[0]["prompt_bytes"] <= http_api._DEFAULT_INLINE_PROMPT_MAX_BYTES
        assert seen_calls[1]["prompt_bytes"] <= http_api._RETRY_COMPACT_PROMPT_MAX_BYTES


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
        assert "c_orphan_1095" in deleted

        # Streaming SSE also emits proper rate_limit_error (not generic api_error)
        r_sse = tc.post("/v1/messages", json={
            "model": "gemini-4-neon",
            "stream": True,
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert r_sse.status_code == 200
        assert '"type": "rate_limit_error"' in r_sse.text


def test_hydrogen_high_uses_process_session_and_serialized_lane_enforces_cooldown(monkeypatch):
    fake_client = SimpleNamespace(_running=True, build_label="boq_test")
    monkeypatch.delenv("GEMINI_API_PROCESS_SESSION_MODELS", raising=False)
    assert http_api._can_use_process_session(fake_client, "hydrogen", "high", [], None) is True
    assert http_api._can_use_process_session(fake_client, "neon", "high", [], None) is False
    assert http_api._can_use_process_session(fake_client, "carbon", "high", [], None) is False
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "hydrogen,neon")
    assert http_api._can_use_process_session(fake_client, "neon", "high", [], None) is True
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
    """Carbon gets extended 90s/180s watchdog timeouts and X-Gemini-Temporary: 0 opts out per request."""
    monkeypatch.delenv("GEMINI_API_UPSTREAM_TIMEOUT", raising=False)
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
        # CORS preflight works out-of-the-box for browser-based UIs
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
        assert h["cors_origins"] == ["*"]
        assert h["auth_status"] in {"ready", "expired", "uninitialized"}
        assert "auth_reason" in h
        assert h["mac_app_ax_backend"] in {"native", "cua-driver", "unavailable", "unsupported"}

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







