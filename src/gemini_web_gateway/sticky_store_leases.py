"""Cleanup lease, CID pinning, uncertain-turn fence, and request-scope mixin for StickyChatStore."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
import logging
import os
from typing import TYPE_CHECKING, Any

from gemini_web_core.client_wrapper import schedule_remote_chat_cleanup
from gemini_web_core.domain import CleanupObservation, CleanupState
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError
from gemini_web_core.session_manager import SessionState

from .concurrency import _await_or_disconnect
from .sticky_store_helpers import (
    _cleanup_chat_ids,
    _http_api_attr,
    _time_mod,
    _uncertain_fence_ttl_seconds,
)

if TYPE_CHECKING:
    from .sticky_store import StickyChatStore

logger = logging.getLogger(__name__)


@dataclass
class _StickyEntry:
    metadata: tuple[str, ...]
    chat_id: str | None
    updated_at: float
    base_system_hash: str = ""
    tool_signatures: dict[str, str] = field(default_factory=dict)
    base_key: tuple[Any, ...] | None = None


@dataclass
class _HttpChatCleanupLease:
    store: StickyChatStore
    owner: str | None
    cids: set[str] = field(default_factory=set)
    closed: bool = False

    def pin(self, cid: str) -> None:
        if self.closed:
            return
        if cid not in self.cids:
            self.store._pin_cid(self.owner, cid)
            self.cids.add(cid)

    def retain(self, cid: str) -> None:
        if self.closed:
            return
        self.pin(cid)
        self.store._mark_uncertain_cid_locked((self.owner, cid))

    async def release(self, *, cleanup: list[str] | tuple[str, ...] = ()) -> None:
        if self.closed:
            return
        for cid in cleanup:
            self.pin(cid)
        self.closed = True
        self.store._pending_cid_cleanup.update((self.owner, cid) for cid in cleanup)
        await self.release_cids(list(self.cids))

    async def release_cids(self, cids: list[str], *, cleanup: bool = False) -> None:
        owned = set(cids) & self.cids
        if cleanup and owned:
            self.store._pending_cid_cleanup.update((self.owner, cid) for cid in owned)
        targets = []
        for cid in owned:
            self.cids.remove(cid)
            if self.store._unpin_cid(self.owner, cid):
                targets.append(cid)
        if targets:
            await self.store._dispatch_cleanup(targets, retry_delay=1.5, owner_account=self.owner)


class _StickyPinningMixin:
    """CID pinning, uncertain-turn fencing, lock serialization, and async cleanup dispatch."""

    if TYPE_CHECKING:
        _max_sessions: int
        _idle_ttl_seconds: float
        _uncertain_fence_ttl_override: float | None
        _cleanup_tasks: set[asyncio.Task[Any]]
        _uncertain_requests: OrderedDict[tuple[Any, ...], tuple[str, float]]
        _request_locks: dict[tuple[Any, ...], tuple[asyncio.Lock, int]]
        _cid_pins: dict[tuple[str | None, str], tuple[SessionState, int]]
        _uncertain_cids: OrderedDict[tuple[str | None, str], float]
        _pending_cid_cleanup: set[tuple[str | None, str]]
        _cid_counts: dict[str, int]
        _cid_keys: dict[str, list[tuple[Any, ...]]]
        _cid_locks: dict[str, asyncio.Lock]
        _cid_lock_users: dict[str, int]
        _spilled_cids: set[str]
        _last_fence_log_at: float
        _guard: asyncio.Lock

        def _pop_entry_locked(self, key: tuple[Any, ...]) -> _StickyEntry | None: ...

    def _uncertain_fence_ttl(self) -> float:
        if self._uncertain_fence_ttl_override is not None:
            return self._uncertain_fence_ttl_override
        return _uncertain_fence_ttl_seconds()

    def _get_uncertain_request_locked(self, key: tuple[Any, ...]) -> str | None:
        entry = self._uncertain_requests.get(key)
        if entry is None:
            return None
        error, expires_at = entry
        if _time_mod().monotonic() >= expires_at:
            self._uncertain_requests.pop(key, None)
            return None
        return error

    async def _dispatch_cleanup(
        self,
        cids: list[str],
        *,
        retry_delay: float = 0.0,
        owner_account: str | None = None,
    ) -> None:
        targets = [cid for cid in dict.fromkeys(cids) if cid]
        if not targets:
            return
        cleanup_fn = _http_api_attr("_cleanup_chat_ids", _cleanup_chat_ids)
        if os.environ.get("PYTEST_CURRENT_TEST"):
            await cleanup_fn(targets, retry_delay=retry_delay, owner_account=owner_account)
            return

        async def _runner() -> None:
            with suppress(Exception):
                await cleanup_fn(targets, retry_delay=retry_delay, owner_account=owner_account)

        task = asyncio.create_task(_runner())
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    async def drain_cleanup(self, *, timeout: float = 5.0) -> None:
        if not self._cleanup_tasks:
            return
        pending = list(self._cleanup_tasks)
        done, still_pending = await asyncio.wait(pending, timeout=timeout)
        for task in still_pending:
            task.cancel()
        if still_pending:
            await asyncio.gather(*still_pending, return_exceptions=True)
        for task in done:
            with suppress(Exception):
                task.result()

    def _expire_uncertain_cid_locked(self, key: tuple[str | None, str]) -> None:
        self._uncertain_cids.pop(key, None)
        pin = self._cid_pins.get(key)
        if pin is not None and pin[1] == 0:
            self._cid_pins.pop(key, None)
        cid = key[1]
        for entry_key in self._cid_keys.pop(cid, []):
            self._pop_entry_locked(entry_key)
        self._cid_counts.pop(cid, None)
        self._spilled_cids.discard(cid)
        if not self._cid_protected(cid) and self._cid_lock_users.get(cid, 0) == 0:
            self._cid_locks.pop(cid, None)

    def _prune_uncertain_locked(self) -> None:
        now = _time_mod().monotonic()
        expired_reqs = [k for k, (_, exp) in self._uncertain_requests.items() if now >= exp]
        for k in expired_reqs:
            self._uncertain_requests.pop(k, None)
        expired_cids = [k for k, exp in self._uncertain_cids.items() if now >= exp]
        for k in expired_cids:
            self._expire_uncertain_cid_locked(k)

    def _log_uncertain_fence_hit(self, *, reason: str) -> None:
        now = _time_mod().monotonic()
        if now - self._last_fence_log_at >= 30.0:
            self._last_fence_log_at = now
            log = _http_api_attr("logger", logger)
            log.warning(
                "Blocking retry under active uncertain-turn fence reason=%s ttl_s=%.0f",
                reason,
                self._uncertain_fence_ttl(),
            )

    def cleanup_lease(self) -> _HttpChatCleanupLease:
        acct_key_fn = _http_api_attr("current_account_key", current_account_key)
        return _HttpChatCleanupLease(self, acct_key_fn())  # type: ignore[arg-type]

    def _cid_protected(self, cid: str) -> bool:
        return any(key[1] == cid for key in self._cid_pins)

    def require_verified_previous_turn(self, owner: str | None, cid: str | None) -> None:
        if cid:
            exp = self._uncertain_cids.get((owner, cid))
            if exp is not None:
                if _time_mod().monotonic() >= exp:
                    self._expire_uncertain_cid_locked((owner, cid))
                else:
                    raise ProcessSessionUncertainError("The original Chat turn has no verified outcome.")
        if cid and (owner, cid) in self._pending_cid_cleanup:
            raise ProcessSessionUncertainError("The queued Chat conversation was retired before dispatch.")

    def _pin_cid(self, owner: str | None, cid: str) -> None:
        key = (owner, cid)
        state, users = self._cid_pins.get(key, (None, 0))
        if state is None:
            state = SessionState(session=None, upstream_chat_id=cid, account_key=owner, unverified_chat_ids={cid})
        self._cid_pins[key] = (state, users + 1)
        self._cid_locks.setdefault(cid, asyncio.Lock())
        schedule_fn = _http_api_attr("schedule_remote_chat_cleanup", schedule_remote_chat_cleanup)
        try:
            observation = schedule_fn(
                cid,
                retain_chat=True,
                source="http_api:active",
                _owner_account=owner,
            )
            if observation is not None and (
                not isinstance(observation, CleanupObservation)
                or observation.state != CleanupState.RETAINED
                or observation.upstream_chat_id != cid
            ):
                raise ProcessSessionUncertainError("The Chat conversation could not be protected from cleanup.")
        except Exception as error:
            self._mark_uncertain_cid_locked(key)
            self._cid_pins[key] = (state, users)
            if isinstance(error, ProcessSessionUncertainError):
                raise
            raise ProcessSessionUncertainError(
                "The Chat conversation cleanup protection could not be verified."
            ) from error

    def _mark_uncertain_cid_locked(self, key: tuple[str | None, str]) -> None:
        self._uncertain_cids[key] = _time_mod().monotonic() + self._uncertain_fence_ttl()
        self._uncertain_cids.move_to_end(key)
        limit = max(64, self._max_sessions * 4)
        while len(self._uncertain_cids) > limit:
            old_key, _ = self._uncertain_cids.popitem(last=False)
            self._expire_uncertain_cid_locked(old_key)

    def _unpin_cid(self, owner: str | None, cid: str) -> bool:
        key = (owner, cid)
        state, users = self._cid_pins[key]
        if users > 1:
            self._cid_pins[key] = (state, users - 1)
            return False
        exp = self._uncertain_cids.get(key)
        if exp is not None and _time_mod().monotonic() < exp:
            self._cid_pins[key] = (state, 0)
            return False
        if exp is not None:
            self._uncertain_cids.pop(key, None)
        self._cid_pins.pop(key)
        if self._cid_protected(cid):
            return False
        if cid not in self._cid_counts and self._cid_lock_users.get(cid, 0) == 0:
            self._cid_locks.pop(cid, None)
        cleanup = key in self._pending_cid_cleanup
        self._pending_cid_cleanup.discard(key)
        if cleanup:
            for entry_key in self._cid_keys.pop(cid, []):
                self._pop_entry_locked(entry_key)
            self._cid_counts.pop(cid, None)
            if self._cid_lock_users.get(cid, 0) == 0:
                self._cid_locks.pop(cid, None)
            self._spilled_cids.discard(cid)
        schedule_fn = _http_api_attr("schedule_remote_chat_cleanup", schedule_remote_chat_cleanup)
        with suppress(Exception):
            schedule_fn(
                cid,
                retain_chat=False,
                delete_after_seconds=0 if cleanup else max(0, int(self._idle_ttl_seconds)),
                source="http_api:cleanup_retry" if cleanup else "http_api:sticky",
                reschedule_pending=True,
                _owner_account=owner,
            )
        return cleanup

    def lock_for(self, chat_id: str | None) -> asyncio.Lock:
        if not chat_id:
            return asyncio.Lock()
        lock = self._cid_locks.get(chat_id)
        if lock is None:
            lock = asyncio.Lock()
            self._cid_locks[chat_id] = lock
        return lock

    async def retain_uncertain_request(
        self,
        *,
        model: str,
        thinking_level: str,
        system_hash: str,
        fingerprints: list[str],
        error: str,
    ) -> None:
        """Fence automatic client retries of a turn without a verified outcome."""
        key = (model, thinking_level, system_hash, tuple(fingerprints))
        async with self._guard:
            self._prune_uncertain_locked()
            self._uncertain_requests[key] = (error, _time_mod().monotonic() + self._uncertain_fence_ttl())
            self._uncertain_requests.move_to_end(key)
            while len(self._uncertain_requests) > self._max_sessions:
                self._uncertain_requests.popitem(last=False)

    @asynccontextmanager
    async def acquire_cid_lock(
        self,
        chat_id: str | None,
        *,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[None]:
        if not chat_id:
            yield
            return
        async with self._guard:
            lock = self.lock_for(chat_id)
            self._cid_lock_users[chat_id] = self._cid_lock_users.get(chat_id, 0) + 1
        acquired = False
        try:
            await _await_or_disconnect(
                lock.acquire(),
                is_disconnected=is_disconnected,
                on_cancel_result=lambda _acquired: lock.release(),
            )
            acquired = True
            yield
        finally:
            if acquired:
                lock.release()
            async with self._guard:
                remaining = self._cid_lock_users.get(chat_id, 0) - 1
                if remaining <= 0:
                    self._cid_lock_users.pop(chat_id, None)
                    if chat_id not in self._cid_counts and not self._cid_protected(chat_id):
                        self._cid_locks.pop(chat_id, None)
                else:
                    self._cid_lock_users[chat_id] = remaining

    @asynccontextmanager
    async def request_scope(
        self,
        *,
        model: str,
        thinking_level: str,
        system_hash: str,
        fingerprints: list[str],
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[None]:
        """Serialize identical payloads and recheck their outcome after waiting."""
        key = (model, thinking_level, system_hash, tuple(fingerprints))
        async with self._guard:
            lock, users = self._request_locks.get(key, (asyncio.Lock(), 0))
            self._request_locks[key] = (lock, users + 1)
        acquired = False
        try:
            await _await_or_disconnect(
                lock.acquire(),
                is_disconnected=is_disconnected,
                on_cancel_result=lambda _res: lock.release(),
            )
            acquired = True
            async with self._guard:
                uncertain = self._get_uncertain_request_locked(key)
                if uncertain is not None:
                    self._log_uncertain_fence_hit(reason="request_scope")
                    raise ProcessSessionUncertainError(uncertain)
            yield
        finally:
            if acquired:
                lock.release()
            async with self._guard:
                popped = self._request_locks.pop(key, None)
                if popped is not None:
                    popped_lock, users = popped
                    if users > 1:
                        self._request_locks[key] = (popped_lock, users - 1)
