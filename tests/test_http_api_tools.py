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
    monkeypatch.setattr(
        http_api, "schedule_remote_chat_cleanup", lambda target, **options: scheduled.append((target, options))
    )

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
        await store.record(
            model="hydrogen",
            thinking_level="medium",
            system_hash=http_api._sha256_text(""),
            fingerprints=["u", "a"],
            metadata=[cid, "r_prev", "rc_prev", "ps:PREV"],
        )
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
            return (
                await http_api._execute_gemini_stream(
                    store=store,
                    limiter=limiter,
                    endpoint="/v1/messages",
                    model="hydrogen",
                    thinking_level="medium",
                    effective_system="",
                    messages=[
                        http_api._PreparedMessage(role="user", fingerprint="u", text="First"),
                        http_api._PreparedMessage(role="assistant", fingerprint="a", text="Previous"),
                        http_api._PreparedMessage(role="user", fingerprint=last, text=last),
                    ],
                    allowed_tools=set(),
                    media_dir=tmp_path,
                    base_url="http://testserver",
                )
            )[-1]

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
            await store.record(
                model="hydrogen",
                thinking_level="medium",
                system_hash="different",
                fingerprints=["new"],
                metadata=["c_fedcba9876543210"],
            )
            assert store.lock_for(cid) is lock
            assert not any(call.args[0] == cid for call in deleted.await_args_list)
            assert session_cleanup_protected(cid, account_key=owner)
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            assert session_cleanup_protected(cid, account_key=owner), (
                "one queued cancellation must not unpin the active user"
            )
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
    monkeypatch.setattr(
        http_api, "schedule_remote_chat_cleanup", lambda cid, **options: scheduled.append((cid, options))
    )

    async def run():
        store = http_api.StickyChatStore()
        limiter = http_api._ConcurrencyLimiter()
        cid = "c_0123456789abcdef"
        owner = current_account_key()
        await store.record(
            model="hydrogen",
            thinking_level="medium",
            system_hash=http_api._sha256_text(""),
            fingerprints=["u", "a"],
            metadata=[cid, "r_old", "rc_old", "ps:OLD"],
        )

        async def initialize():
            assert session_cleanup_protected(cid, account_key=owner)
            if failure == "cancelled":
                raise asyncio.CancelledError
            raise RuntimeError("client preparation failed")

        monkeypatch.setattr(http_api, "initialize_client", initialize)
        with pytest.raises(asyncio.CancelledError if failure == "cancelled" else RuntimeError):
            await http_api._execute_gemini_stream(
                store=store,
                limiter=limiter,
                endpoint="/v1/messages",
                model="hydrogen",
                thinking_level="medium",
                effective_system="",
                messages=[http_api._PreparedMessage(role="user", fingerprint=fp, text=fp) for fp in ["u", "a", "next"]],
                allowed_tools=set(),
                media_dir=tmp_path,
                base_url="http://testserver",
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
    monkeypatch.setattr(
        http_api, "schedule_remote_chat_cleanup", lambda target, **options: scheduled.append((target, options))
    )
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
            store=store,
            limiter=limiter,
            endpoint="/v1/messages",
            model="hydrogen",
            thinking_level="medium",
            effective_system="",
            messages=[http_api._PreparedMessage(role="user", fingerprint="fresh", text="Run")],
            allowed_tools=set(),
            media_dir=tmp_path,
            base_url="http://testserver",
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
    from gemini_web_core.services.process_session_transport import (
        ProcessSessionAttachmentError,
        ProcessSessionChunk,
        ProcessSessionUncertainError,
    )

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
        await store.record(
            model="hydrogen",
            thinking_level="medium",
            system_hash=http_api._sha256_text(""),
            fingerprints=["u", "a"],
            metadata=[cid, "r_prev", "rc_prev", "ps:PREV"],
        )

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
            return (
                await http_api._execute_gemini_stream(
                    store=store,
                    limiter=limiter,
                    endpoint="/v1/messages",
                    model="hydrogen",
                    thinking_level="medium",
                    effective_system="",
                    messages=[
                        http_api._PreparedMessage(role="user", fingerprint="u", text="First"),
                        http_api._PreparedMessage(role="assistant", fingerprint="a", text="Previous"),
                        http_api._PreparedMessage(role="user", fingerprint=last, text=last),
                    ],
                    allowed_tools=set(),
                    media_dir=tmp_path,
                    base_url="http://testserver",
                )
            )[-1]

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
            assert isinstance(
                results[0], ProcessSessionUncertainError if terminal == "uncertain" else ProcessSessionAttachmentError
            )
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
        await store.record(
            model="hydrogen", thinking_level="medium", system_hash="s", fingerprints=["u"], metadata=[cid]
        )
        lease = store.cleanup_lease()
        lease.pin(cid)
        await store.evict_chat(cid)
        await store.record(
            model="hydrogen", thinking_level="medium", system_hash="s", fingerprints=["u", "a"], metadata=[cid]
        )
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
        await store.record(
            model="carbon",
            thinking_level="high",
            system_hash="sys",
            fingerprints=["u", "a"],
            metadata=[cid, "r", "rc", "ps:TOKEN"],
        )
        lease = store.cleanup_lease()
        lease.retain(cid)
        await lease.release()
        with pytest.raises(ProcessSessionUncertainError):
            await store.match_prefix(
                model="carbon", thinking_level="high", system_hash="sys", fingerprints=["u", "a", "different-followup"]
            )

    asyncio.run(run())


def test_uncertain_continuation_retains_matched_cid_before_any_new_identity(monkeypatch, tmp_path):
    from gemini_web_core.infrastructure.account_identity import current_account_key
    from gemini_web_core.session_manager import session_cleanup_protected
    from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError

    monkeypatch.setenv("GEMINI_PSID", "unobserved-continuation-owner")
    monkeypatch.setenv("GEMINI_API_PROCESS_SESSION", "1")
    scheduled = []
    monkeypatch.setattr(
        http_api, "schedule_remote_chat_cleanup", lambda cid, **options: scheduled.append((cid, options))
    )
    monkeypatch.setattr(
        http_api, "initialize_client", AsyncMock(return_value=SimpleNamespace(_running=True, build_label="boq_ready"))
    )

    async def native(**_kwargs):
        raise ProcessSessionUncertainError("prompt response unavailable before CID frame")
        yield

    monkeypatch.setattr(http_api, "_stream_process_session", native)

    async def run():
        store = http_api.StickyChatStore()
        cid = "c_0123456789abcdef"
        await store.record(
            model="hydrogen",
            thinking_level="medium",
            system_hash=http_api._sha256_text(""),
            fingerprints=["u", "a"],
            metadata=[cid, "r", "rc", "ps:TOKEN"],
        )
        _, _, _, stream = await http_api._execute_gemini_stream(
            store=store,
            limiter=http_api._ConcurrencyLimiter(),
            endpoint="/v1/messages",
            model="hydrogen",
            thinking_level="medium",
            effective_system="",
            messages=[http_api._PreparedMessage(role="user", fingerprint=fp, text=fp) for fp in ["u", "a", "next"]],
            allowed_tools=set(),
            media_dir=tmp_path,
            base_url="http://testserver",
        )
        with pytest.raises(ProcessSessionUncertainError):
            _ = [event async for event in stream]
        assert session_cleanup_protected(cid, account_key=current_account_key())
        assert scheduled[-1][1]["retain_chat"] is True
        with pytest.raises(ProcessSessionUncertainError):
            await store.match_prefix(
                model="hydrogen",
                thinking_level="medium",
                system_hash=http_api._sha256_text(""),
                fingerprints=["u", "a", "different"],
            )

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
        await store.record(
            model="hydrogen",
            thinking_level="medium",
            system_hash=http_api._sha256_text(""),
            fingerprints=["u", "a"],
            metadata=[cid, "r", "rc", "ps:TOKEN"],
        )
        with pytest.raises(ProcessSessionUncertainError):
            await http_api._execute_gemini_stream(
                store=store,
                limiter=limiter,
                endpoint="/v1/messages",
                model="hydrogen",
                thinking_level="medium",
                effective_system="",
                messages=[http_api._PreparedMessage(role="user", fingerprint=fp, text=fp) for fp in ["u", "a", "next"]],
                allowed_tools=set(),
                media_dir=tmp_path,
                base_url="http://testserver",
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
    monkeypatch.setattr(
        http_api, "schedule_remote_chat_cleanup", lambda cid, **options: scheduled.append((cid, options))
    )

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
            store=http_api.StickyChatStore(),
            limiter=http_api._ConcurrencyLimiter(),
            endpoint="/v1/messages",
            model="hydrogen",
            thinking_level="medium",
            effective_system="",
            messages=[http_api._PreparedMessage(role="user", fingerprint="fresh", text="Run")],
            allowed_tools=set(),
            media_dir=tmp_path,
            base_url="http://testserver",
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
    monkeypatch.setattr(
        http_api, "schedule_remote_chat_cleanup", lambda target, **options: scheduled.append((target, options))
    )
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
        response = client.post(
            "/v1/messages",
            json={
                "model": "gemini-4-carbon",
                "messages": [{"role": "user", "content": "Run"}],
            },
        )
        streamed = client.post(
            "/v1/messages",
            json={
                "model": "gemini-4-carbon",
                "stream": True,
                "messages": [{"role": "user", "content": "Run again"}],
            },
        )
    assert response.status_code == 502
    assert response.json()["error"]["message"] == original
    events = [json.loads(line[6:]) for line in streamed.text.splitlines() if line.startswith("data: ")]
    assert next(event["error"]["message"] for event in events if event.get("type") == "error") == original
