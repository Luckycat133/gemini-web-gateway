"""Unit tests for Wave 3 runtime optimizations (telemetry, logging, media pruning, orphan reaping, quota backoff)."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.testclient import TestClient

from gemini_web_core.domain import CleanupObservation, CleanupState
from gemini_web_core.services.process_session_transport import ProcessSessionChunk
from gemini_web_gateway import http_api, routes_gateway
from gemini_web_gateway.sticky_store import StickyChatStore
from gemini_web_gateway.stream_telemetry import log_request_outcome


def test_sticky_hit_fresh_retry_resets_recorded_sticky_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[dict] = []

    async def fake_stream_ps(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            yield ProcessSessionChunk(
                text='<tool_call>\n{"name": "Read", "arguments": {"file_path": "a.py"}}\n</tool_call>',
                cid="c_sticky_tele_1",
                rid="r_1",
                rcid="rc_1",
                continuation_token="tok_1",
                is_final=True,
            )
            return
        if len(calls) == 2:
            # Turn 2 hits sticky, then returns a Chinese canned refusal triggering fresh retry.
            yield ProcessSessionChunk(
                text="我没法提供这方面的帮助，因为我只是一个语言模型。",
                cid="c_sticky_tele_1",
                rid="r_2",
                rcid="rc_2",
                continuation_token="tok_2",
                is_final=True,
            )
            return
        yield ProcessSessionChunk(
            text="Fresh retry answer OK.",
            cid="c_sticky_tele_fresh",
            rid="r_3",
            rcid="rc_3",
            continuation_token="tok_3",
            is_final=True,
        )

    stub_client = SimpleNamespace(_running=True, build_label="boq_test")
    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION_MODELS", "neon")
    monkeypatch.setattr(http_api, "_COMPLETED_FAILURE_BACKOFF_SECONDS", (0.0,))
    monkeypatch.setattr(http_api, "initialize_client", AsyncMock(return_value=stub_client))
    monkeypatch.setattr(http_api, "get_gemini_client", lambda: stub_client)
    monkeypatch.setattr(http_api, "_materialize_attachments", AsyncMock(return_value=[]))
    monkeypatch.setattr(http_api, "_stream_process_session", fake_stream_ps)
    monkeypatch.setattr(http_api, "delete_remote_chat", AsyncMock(return_value=True))

    tools = [{"name": "Read", "description": "Read file", "input_schema": {"type": "object"}}]
    with TestClient(http_api.create_app()) as tc:
        r1 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": tools,
                "messages": [{"role": "user", "content": "Read a.py"}],
            },
        )
        assert r1.status_code == 200
        tool_use_id = r1.json()["content"][0]["id"]

        r2 = tc.post(
            "/v1/messages",
            json={
                "model": "gemini-4-neon",
                "max_tokens": 256,
                "tools": tools,
                "messages": [
                    {"role": "user", "content": "Read a.py"},
                    {
                        "role": "assistant",
                        "content": [{"type": "tool_use", "id": tool_use_id, "name": "Read", "input": {"file_path": "a.py"}}],
                    },
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": "x = 1"}],
                    },
                ],
            },
        )
        assert r2.status_code == 200
        assert r2.json()["content"][0]["text"] == "Fresh retry answer OK."
        assert len(calls) == 3

        reqs = tc.get("/v1/gateway/requests?limit=5").json()["requests"]
        latest = reqs[0]
        assert latest["retry_count"] == 1
        assert latest["sticky_hit"] is False
        assert latest["cached_tokens_est"] == 0


def test_gateway_request_error_log_is_always_single_line_and_capped(caplog: pytest.LogCaptureFixture) -> None:
    multiline_err = RuntimeError("First line\r\nSecond line\n\tThird line " + ("x" * 400))
    with caplog.at_level(logging.WARNING, logger="gemini_web_gateway.stream_telemetry"):
        log_request_outcome(
            endpoint="/v1/messages",
            model="neon",
            thinking_level="medium",
            transport_label="process_session",
            used_temporary=True,
            sticky_hit=False,
            tools_count=1,
            tool_calls_count=0,
            wait_ms=2,
            elapsed_ms=10,
            slow_wait_ms=10_000,
            slow_elapsed_ms=10_000,
            error=multiline_err,
        )
    msgs = [rec.getMessage() for rec in caplog.records if "gateway_request_error" in rec.getMessage()]
    assert len(msgs) == 1
    msg = msgs[0]
    assert "\n" not in msg
    assert "\r" not in msg
    detail = msg.split("detail=", 1)[1]
    assert detail.startswith("First line Second line Third line ")
    assert len(detail) <= 240


def test_lifespan_startup_prunes_stale_media_without_new_image_writes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    media_dir = tmp_path / "api-media"
    media_dir.mkdir()
    stale = media_dir / "old_img.jpg"
    fresh = media_dir / "new_img.jpg"
    stale.write_bytes(b"old")
    fresh.write_bytes(b"new")
    old_ts = time.time() - (2 * 86400)
    os.utime(stale, (old_ts, old_ts))

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_MEDIA_DIR", str(media_dir))
    with TestClient(http_api.create_app()) as tc:
        assert tc.get("/api/hello").status_code == 200

    assert not stale.exists()
    assert fresh.exists()


def test_reap_orphaned_active_pins_releases_only_unpinned_http_api_active_retained() -> None:
    store = StickyChatStore(idle_ttl_seconds=60.0)
    # Mark one chat as actively pinned in this live process.
    store._cid_pins[("acct1", "c_live_active")] = (object(), 1)  # type: ignore[assignment]

    observations = {
        "c_orphan_1": CleanupObservation(
            state=CleanupState.RETAINED,
            upstream_chat_id="c_orphan_1",
            source="http_api:active",
            delete_at=0.0,
        ),
        "c_live_active": CleanupObservation(
            state=CleanupState.RETAINED,
            upstream_chat_id="c_live_active",
            source="http_api:active",
            delete_at=0.0,
        ),
        "c_uncertain": CleanupObservation(
            state=CleanupState.RETAINED,
            upstream_chat_id="c_uncertain",
            source="http_api:uncertain",
            delete_at=0.0,
        ),
        "c_sticky": CleanupObservation(
            state=CleanupState.RETAINED,
            upstream_chat_id="c_sticky",
            source="http_api:sticky",
            delete_at=0.0,
        ),
        "c_mcp": CleanupObservation(
            state=CleanupState.RETAINED,
            upstream_chat_id="c_mcp",
            source="mcp:chat",
            delete_at=0.0,
        ),
        "c_pending": CleanupObservation(
            state=CleanupState.PENDING,
            upstream_chat_id="c_pending",
            source="http_api:active",
            delete_at=time.time() + 300,
        ),
    }
    fake_cm = SimpleNamespace(list_cleanup_observations=lambda: observations)
    scheduled: list[tuple[str, dict]] = []

    def fake_schedule(cid: str, **kwargs):
        scheduled.append((cid, kwargs))

    reaped = http_api._reap_orphaned_active_pins(store, cleanup_manager=fake_cm, schedule_fn=fake_schedule)
    assert reaped == 1
    assert len(scheduled) == 1
    cid, kwargs = scheduled[0]
    assert cid == "c_orphan_1"
    assert kwargs["retain_chat"] is False
    assert kwargs["delete_after_seconds"] == 0
    assert kwargs["source"] == "http_api:startup_reap"
    assert kwargs["reschedule_pending"] is True


def test_quota_transient_error_backs_off_and_recovers_on_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"n": 0}

    async def _fetch(get_fn, init_fn, *, wait_on_cooldown=True):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(ok=False, data=None, error=SimpleNamespace(code="timeout", message="upstream timeout"))
        return SimpleNamespace(ok=True, data={"remaining": 88}, error=None)

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_API_QUOTA_CACHE_SECONDS", "60")
    monkeypatch.setattr(routes_gateway, "fetch_initialized_quota_summary", _fetch)
    monkeypatch.setattr(routes_gateway, "get_gemini_client", lambda: object())
    monkeypatch.setattr(routes_gateway, "initialize_client", AsyncMock(return_value=object()))

    with TestClient(http_api.create_app()) as tc:
        r1 = tc.get("/v1/quota")
        assert r1.status_code == 503
        assert calls["n"] == 1

        # Second immediate poll is served from error backoff without hammering upstream.
        r2 = tc.get("/v1/quota")
        assert r2.status_code == 503
        assert "upstream timeout" in (r2.json().get("error") or "")
        assert calls["n"] == 1

        # Explicit ?refresh=1 bypasses backoff and clears it on success.
        r3 = tc.get("/v1/quota?refresh=1")
        assert r3.status_code == 200
        assert r3.json()["data"] == {"remaining": 88}
        assert calls["n"] == 2
