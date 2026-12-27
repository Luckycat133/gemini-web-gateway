"""Unit tests for the lightweight Gemini Web HTTP API with sticky sessions."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api


from tests._http_api_helpers import _make_fake_client  # noqa: F401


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
                    thoughts_delta="checking policy...",
                    thoughts="checking policy...",
                    text_delta="由于程序代码的局限，我没法办到。",
                    text="由于程序代码的局限，我没法办到。",
                    metadata=kwargs["chat"].metadata,
                    images=[],
                )
            else:
                yield SimpleNamespace(
                    thoughts_delta="working on it",
                    thoughts="working on it",
                    text_delta="REAL_ANSWER",
                    text="REAL_ANSWER",
                    metadata=kwargs["chat"].metadata,
                    images=[],
                )

    fake_client = ThinkThenRefuseClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert resp.status_code == 200
        assert len(attempts) == 1
        assert "REAL_ANSWER" not in resp.text
        events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
        assert (
            next(event["error"]["message"] for event in events if event.get("type") == "error")
            == "由于程序代码的局限，我没法办到。"
        )


def test_transient_error_text_dropped_before_recovered_tool_use(monkeypatch, tmp_path):
    from gemini_web_core.services.process_session_transport import ProcessSessionChunk

    calls: list[dict] = []

    async def fake_process_session(**kwargs):
        calls.append(kwargs)
        err_msg = "I encountered an error doing what you asked. Could you try again?"
        yield ProcessSessionChunk(text=err_msg * 3, is_final=False)
        tool_xml = '<tool_call>{"id":"toolu_recovered_1","name":"Read","input":{"file_path":"README.md"}}</tool_call>'
        yield ProcessSessionChunk(text=err_msg * 3 + tool_xml, is_final=True)

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    stub_client = SimpleNamespace(
        _running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[])
    )
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        resp = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 128,
                "tools": [{"name": "Read", "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "Read README"}],
            },
        )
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
    stub_client = SimpleNamespace(
        _running=True, build_label="boq_test", start_chat=lambda **_kw: SimpleNamespace(metadata=[])
    )
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_process_session)
    monkeypatch.setattr(http_api, "_ConcurrencyLimiter", lambda **_kwargs: limiter)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    app = http_api.create_app()
    with TestClient(app) as tc:
        r_ok = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-carbon",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["content"][0]["text"] == "CLEAN_ANSWER"
        assert attempts == 3

        attempts = 0
        mode = "fail"
        r_fail = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-carbon",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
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
                thoughts_delta="",
                thoughts="",
                text_delta="pong",
                text="pong",
                metadata=chat.metadata,
                images=[],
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
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "system": sys_prompt,
                "messages": [{"role": "user", "content": "First turn question"}],
            },
        )
        assert r1.status_code == 200
        assert r1.headers["x-gemini-cache-ttl"] == "3600"
        assert r1.headers["x-gemini-sticky-session"] == "miss"
        assert r1.headers["x-request-id"].startswith("msg_")
        u1 = r1.json()["usage"]
        assert u1["cache_creation_input_tokens"] > 0
        assert u1["cache_read_input_tokens"] == 0

        # Turn 2 (hit): reads cached prefix in Anthropic usage.
        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "system": sys_prompt,
                "messages": [
                    {"role": "user", "content": "First turn question"},
                    {"role": "assistant", "content": "pong"},
                    {"role": "user", "content": "Second turn"},
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.headers["x-gemini-sticky-session"] == "hit"
        u2 = r2.json()["usage"]
        assert u2["cache_read_input_tokens"] > 0
        assert u2["cache_creation_input_tokens"] == 0

        # OpenAI Turn 2 (hit): reports prompt_tokens_details.cached_tokens.
        o1 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-neon",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "OAI turn 1"},
                ],
            },
        )
        assert o1.status_code == 200
        assert o1.json()["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        o2 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-4-neon",
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "OAI turn 1"},
                    {"role": "assistant", "content": "pong"},
                    {"role": "user", "content": "OAI turn 2"},
                ],
            },
        )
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
        r_rl = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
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
    assert recorded_calls == [{"max_items": 10, "time_budget_seconds": 15.0}]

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

    assert (
        http_api._is_retryable_upstream_error(
            APIError("The connection to Gemini was lost while generating the response, and recovery timed out."),
            has_sticky_meta=False,
        )
        is True
    )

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
                raise APIError(
                    "The connection to Gemini was lost while generating the response, and recovery timed out."
                )
            kwargs["chat"].metadata = ["c_rec_ok", "r_1", "rc_1"]
            yield SimpleNamespace(
                thoughts_delta="",
                thoughts="",
                text_delta="RECOVERED_OK",
                text="RECOVERED_OK",
                metadata=kwargs["chat"].metadata,
                images=[],
            )

    fake_client = RecoveryTimeoutClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(
        http_api, "recover_client_connection", AsyncMock(side_effect=lambda **kw: recover_calls.append(True))
    )
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    with TestClient(http_api.create_app()) as tc:
        r = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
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
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"UNIQUE_TURN_{i} " + "A" * 25000} for i in range(10)
    ]
    messages.append({"role": "user", "content": "FINAL_QUESTION"})
    with TestClient(http_api.create_app()) as tc:
        response = tc.post(
            "/v1/messages", json={"model": f"gemini-4-{model}", "system": "SYSTEM_RULES", "messages": messages}
        )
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
        response = tc.post(
            "/v1/messages",
            json={
                "model": f"gemini-4-{model}",
                "system": "SYSTEM_RULES",
                "messages": [{"role": "user", "content": original}],
            },
        )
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
        response = tc.post(
            "/v1/messages", json={"model": "gemini-4-neon", "messages": [{"role": "user", "content": "context" * 1000}]}
        )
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
    monkeypatch,
    tmp_path,
    first_outcome,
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
                store=store,
                limiter=limiter,
                endpoint="/v1/messages",
                model="hydrogen",
                thinking_level="medium",
                effective_system="Preserve this request",
                messages=[http_api._PreparedMessage(role="user", fingerprint="same-payload", text="Run once")],
                allowed_tools=set(),
                media_dir=tmp_path,
                base_url="http://testserver",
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
