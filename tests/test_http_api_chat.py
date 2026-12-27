"""Unit tests for the lightweight Gemini Web HTTP API with sticky sessions."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from gemini_web_gateway import http_api


from tests._http_api_helpers import _make_fake_client  # noqa: F401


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
                thoughts_delta="",
                thoughts="",
                text_delta=err_msg,
                text=err_msg,
                metadata=kwargs["chat"].metadata,
                images=[],
            )

    fake_client = CannedFailureClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(side_effect=lambda cid: deleted.append(cid) or True))

    with TestClient(http_api.create_app()) as tc:
        r_sync = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert r_sync.status_code == 502
        assert r_sync.json()["type"] == "error"
        assert tc.get("/health").json()["sticky_chats"] == 0

        r_stream = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "stream": True,
                "messages": [{"role": "user", "content": "Hello stream"}],
            },
        )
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
    client._model_registry = {
        "flash": AvailableModel(
            model_id="flash", model_name="gemini-flash", display_name="Flash", description="", capacity=1
        )
    }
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
        response = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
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
        response = tc.post(
            "/v1/messages",
            json={
                "model": f"gemini-4-{model}",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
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
            yield ProcessSessionChunk(
                text="I encountered an error doing what you asked. Could you try again?", is_final=True
            )
        else:
            yield ProcessSessionChunk(text="NATIVE_SELECTED_MODEL", is_final=True)

    monkeypatch.setattr(http_api, "_stream_process_session", native)
    with TestClient(http_api.create_app()) as tc:
        for index in range(2):
            response = tc.post(
                "/v1/messages",
                json={
                    "model": f"gemini-4-{model}",
                    "messages": [{"role": "user", "content": f"request {index}"}],
                },
            )
            if outcome == "cooldown":
                assert response.status_code == 200
                assert response.json()["content"][0]["text"] == "NATIVE_SELECTED_MODEL"
            else:
                assert response.status_code == 502
                expected = (
                    f"{model} original upstream failure {index + 1}"
                    if outcome == "error"
                    else "I encountered an error doing what you asked. Could you try again?"
                )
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
    if sdk_route == "image":
        monkeypatch.setattr(http_api, "supports_process_session_files", lambda _files: False)
    content = (
        "Hello"
        if sdk_route == "disabled"
        else [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(b"PNG").decode()},
            },
            {"type": "text", "text": "Describe the image"},
        ]
    )
    with TestClient(http_api.create_app()) as tc:
        response = tc.post(
            "/v1/messages",
            json={
                "model": f"gemini-4-{model}",
                "messages": [{"role": "user", "content": content}],
            },
        )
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
                yield SimpleNamespace(
                    thoughts_delta="",
                    thoughts="",
                    text_delta="RECOVERED_TIMEOUT",
                    text="RECOVERED_TIMEOUT",
                    metadata=kwargs["chat"].metadata,
                    images=[],
                )
                return
            if attempt_no == 3:
                kwargs["chat"].metadata = ["c_refusal_orphan", "r_2", "rc_2"]
                yield SimpleNamespace(
                    thoughts_delta="",
                    thoughts="",
                    text_delta="由于程序代码的局限，我没法办到。",
                    text="由于程序代码的局限，我没法办到。",
                    metadata=kwargs["chat"].metadata,
                    images=[],
                )
                return
            kwargs["chat"].metadata = ["c_refusal_recovered", "r_3", "rc_3"]
            yield SimpleNamespace(
                thoughts_delta="",
                thoughts="",
                text_delta="RECOVERED_REFUSAL",
                text="RECOVERED_REFUSAL",
                metadata=kwargs["chat"].metadata,
                images=[],
            )

    fake_client = FlakyThenGoodClient()
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_CONTEXT_FILE_BYTES", "50")
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=fake_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: fake_client)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(side_effect=lambda cid: deleted.append(cid) or True))

    with TestClient(http_api.create_app()) as tc:
        r_timeout = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "stream": True,
                "system": "A long enough system prompt to trigger message.txt spillover",
                "messages": [{"role": "user", "content": "Say RECOVERED_TIMEOUT"}],
            },
        )
        assert r_timeout.status_code == 200
        assert "RECOVERED_TIMEOUT" in r_timeout.text
        assert "event: message_stop" in r_timeout.text
        assert "event: error" not in r_timeout.text
        # Spillover temp file existed during both calls, and is cleaned up afterward
        assert all(seen_files_during_call)
        for c in calls:
            for f in c.get("files") or []:
                assert not Path(f).exists()

        r_refusal = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Say RECOVERED_REFUSAL"}],
            },
        )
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
                thoughts_delta="",
                thoughts="",
                text_delta="FAST_TITLE",
                text="FAST_TITLE",
                metadata=kwargs["chat"].metadata,
                images=[],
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
        r_err = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Trigger mid-stream error"}],
            },
        )
        assert r_err.status_code == 502

        r_oneshot = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-hydrogen",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "Say FAST_TITLE"}],
            },
        )
        assert r_oneshot.status_code == 200
        assert r_oneshot.json()["content"][0]["text"] == "FAST_TITLE"
        h = tc.get("/health").json()
        assert h["sticky_sessions"] == 0 and h["sticky_chats"] == 0

    assert "c_early_orphan_frame" in deleted
    assert "c_oneshot_1" in deleted
    assert any(
        cid == "c_early_orphan_frame" and kw["retain_chat"] and kw["source"] == "http_api:active"
        for cid, kw in scheduled
    )
    assert any(
        cid == "c_oneshot_1" and kw["retain_chat"] and kw["source"] == "http_api:active" for cid, kw in scheduled
    )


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
        assert any(
            cid == "c_expire_ok" and kw["source"] == "http_api:sticky" and kw["delete_after_seconds"] == 1
            for cid, kw in scheduled
        )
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
        "<tool_call>\n"
        '{"name": "Bash", "arguments": {"command": "python3 -c \'s.split(\\"</tool_call>\\")\'"}}\n'
        "</tool_call>\n"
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

    assert (
        http_api._is_retryable_upstream_error(
            RuntimeError("Failed to perform, curl: (35) BoringSSL SSL_connect: Connection closed abruptly"),
            has_sticky_meta=False,
        )
        is True
    )
    assert (
        http_api._is_retryable_upstream_error(
            RuntimeError("Failed to perform, curl: (28) Operation timed out after 30003 milliseconds"),
            has_sticky_meta=False,
        )
        is True
    )
    assert (
        http_api._is_retryable_upstream_error(
            APIError("Failed to generate contents. Status: 400"),
            has_sticky_meta=True,
        )
        is True
    )
    assert (
        http_api._is_retryable_upstream_error(
            APIError("Failed to generate contents. Status: 400"),
            has_sticky_meta=False,
        )
        is False
    )
    assert (
        http_api._is_retryable_upstream_error(
            APIError("Failed to generate contents. Status: 400"),
            has_sticky_meta=False,
            client_closed=True,
        )
        is True
    )
    assert (
        http_api._is_retryable_upstream_error(
            RuntimeError("Session is closed"),
            has_sticky_meta=False,
            client_closed=True,
        )
        is True
    )
    assert (
        http_api._is_retryable_upstream_error(
            APIError("Failed to generate contents (stream). Unknown API error code: 1095."),
            has_sticky_meta=False,
        )
        is True
    )
    assert (
        http_api._is_retryable_upstream_error(
            UsageLimitExceededError("limit reached"),
            has_sticky_meta=True,
        )
        is False
    )
