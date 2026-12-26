"""Sticky conversation session store, cleanup leases, and remote chat cleanup."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
import logging
import math
import os
import sys
import time
from typing import Any

from gemini_web_core.client_wrapper import (
    delete_remote_chat,
    get_gemini_client,
    initialize_client,
    schedule_remote_chat_cleanup,
)
from gemini_web_core.domain import CleanupObservation, CleanupState
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.remote_chat_cleanup_manager import default_cleanup_guard
from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError
from gemini_web_core.services.web_context_transport import delete_task_metadata
from gemini_web_core.session_manager import SessionState

from .concurrency import _await_or_disconnect
from .protocol import _normalize_chat_metadata

logger = logging.getLogger(__name__)

_STICKY_MAX_SESSIONS = 256
_STICKY_IDLE_TTL_SECONDS = 3600.0
_STICKY_MAX_CHECKPOINTS_PER_CHAT = 8
_SWEEP_INTERVAL_SECONDS = 30.0
_UNCERTAIN_REQUEST_TTL_SECONDS = 60.0


def _http_api_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _time_mod() -> Any:
    return _http_api_attr("time", time)


def _uncertain_fence_ttl_seconds() -> float:
    raw = os.environ.get("GEMINI_API_UNCERTAIN_FENCE_TTL_SECONDS", "").strip()
    if not raw:
        return _UNCERTAIN_REQUEST_TTL_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return _UNCERTAIN_REQUEST_TTL_SECONDS
    return parsed if math.isfinite(parsed) and parsed > 0 else _UNCERTAIN_REQUEST_TTL_SECONDS


def _sticky_idle_ttl() -> float:
    raw = os.environ.get("GEMINI_API_STICKY_IDLE_TTL", "").strip()
    if not raw:
        return _STICKY_IDLE_TTL_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return _STICKY_IDLE_TTL_SECONDS
    return parsed if parsed > 0 else _STICKY_IDLE_TTL_SECONDS


def _sweep_interval() -> float:
    raw = os.environ.get("GEMINI_API_SWEEP_INTERVAL", "").strip()
    if not raw:
        return _SWEEP_INTERVAL_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return _SWEEP_INTERVAL_SECONDS
    return parsed if parsed > 0 else 0.0


async def _cleanup_chat_ids(
    cids: list[str], *, retry_delay: float = 0.0, owner_account: str | None = None,
) -> None:
    targets = [cid for cid in dict.fromkeys(cids) if cid]
    if not targets:
        return
    acct_key_fn = _http_api_attr("current_account_key", current_account_key)
    cleanup_guard_fn = _http_api_attr("default_cleanup_guard", default_cleanup_guard)
    get_client_fn = _http_api_attr("get_gemini_client", get_gemini_client)
    init_client_fn = _http_api_attr("initialize_client", initialize_client)
    delete_task_meta_fn = _http_api_attr("_delete_task_metadata", delete_task_metadata)
    delete_chat_fn = _http_api_attr("delete_remote_chat", delete_remote_chat)
    schedule_cleanup_fn = _http_api_attr("schedule_remote_chat_cleanup", schedule_remote_chat_cleanup)

    owner = owner_account or acct_key_fn()

    def protected(cid: str) -> bool:
        if acct_key_fn() != owner:
            return True
        try:
            return cleanup_guard_fn(cid, account_key=owner)
        except Exception:
            return True

    async def _get_live_client() -> Any:
        with suppress(Exception):
            cur = get_client_fn()
            if cur is not None and not getattr(cur, "_running", True):
                return await init_client_fn()
            return cur
        return None

    async def _delete_one(cid: str) -> None:
        if protected(cid):
            return
        deleted = False
        live_client = await _get_live_client()
        # Legacy HTTP no-hang turns may have Task metadata even with temporary=True.
        # Clean only this owned target before deleting its conversation.
        if protected(cid):
            return
        if live_client is not None and getattr(live_client, "client", None) is not None:
            with suppress(Exception):
                await delete_task_meta_fn(live_client, cid)
        if protected(cid):
            return
        with suppress(Exception):
            deleted = bool(await delete_chat_fn(cid))
        if not deleted and retry_delay > 0:
            await asyncio.sleep(retry_delay)
            live_client = await _get_live_client()
            if protected(cid):
                return
            if live_client is not None and getattr(live_client, "client", None) is not None:
                with suppress(Exception):
                    await delete_task_meta_fn(live_client, cid)
            if protected(cid):
                return
            with suppress(Exception):
                deleted = bool(await delete_chat_fn(cid))
        if not deleted:
            with suppress(Exception):
                schedule_cleanup_fn(
                    cid,
                    retain_chat=False,
                    delete_after_seconds=0,
                    source="http_api:cleanup_retry",
                    reschedule_pending=True,
                )

    await asyncio.gather(*(_delete_one(cid) for cid in targets), return_exceptions=True)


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


class StickyChatStore:
    """Bounded LRU store mapping conversation prefixes to active Gemini ChatSession metadata."""

    def __init__(
        self,
        *,
        max_sessions: int = _STICKY_MAX_SESSIONS,
        idle_ttl_seconds: float = _STICKY_IDLE_TTL_SECONDS,
        max_checkpoints_per_chat: int = _STICKY_MAX_CHECKPOINTS_PER_CHAT,
        uncertain_fence_ttl_seconds: float | None = None,
    ) -> None:
        self._max_sessions = max_sessions
        self._idle_ttl_seconds = idle_ttl_seconds
        self._max_checkpoints_per_chat = max(1, max_checkpoints_per_chat)
        self._uncertain_fence_ttl_override = uncertain_fence_ttl_seconds
        self._entries: OrderedDict[tuple[Any, ...], _StickyEntry] = OrderedDict()
        self._base_entries: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
        self._cleanup_tasks: set[asyncio.Task[Any]] = set()
        self._uncertain_requests: OrderedDict[tuple[Any, ...], tuple[str, float]] = OrderedDict()
        self._request_locks: dict[tuple[Any, ...], tuple[asyncio.Lock, int]] = {}
        self._cid_pins: dict[tuple[str | None, str], tuple[SessionState, int]] = {}
        self._uncertain_cids: OrderedDict[tuple[str | None, str], float] = OrderedDict()
        self._pending_cid_cleanup: set[tuple[str | None, str]] = set()
        self._cid_counts: dict[str, int] = {}
        self._cid_keys: dict[str, list[tuple[Any, ...]]] = {}
        self._cid_locks: dict[str, asyncio.Lock] = {}
        self._cid_lock_users: dict[str, int] = {}
        self._spilled_cids: set[str] = set()
        self._last_fence_log_at: float = 0.0
        self._hits = 0
        self._misses = 0
        self._guard = asyncio.Lock()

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

    def _pop_entry_locked(self, key: tuple[Any, ...]) -> _StickyEntry | None:
        entry = self._entries.pop(key, None)
        if entry is not None and entry.base_key is not None:
            keys_for_base = self._base_entries.get(entry.base_key)
            if keys_for_base is not None:
                with suppress(ValueError):
                    keys_for_base.remove(key)
                if not keys_for_base:
                    self._base_entries.pop(entry.base_key, None)
        return entry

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
            log.warning("Blocking retry under active uncertain-turn fence reason=%s ttl_s=%.0f", reason, self._uncertain_fence_ttl())

    def mark_spilled(self, cid: str | None) -> None:
        if cid:
            self._spilled_cids.add(cid)

    def was_spilled(self, cid: str | None) -> bool:
        return bool(cid and cid in self._spilled_cids)

    def cleanup_lease(self) -> _HttpChatCleanupLease:
        acct_key_fn = _http_api_attr("current_account_key", current_account_key)
        return _HttpChatCleanupLease(self, acct_key_fn())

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
                cid, retain_chat=True, source="http_api:active", _owner_account=owner,
            )
            # Offline adapters may omit the receipt. A real receipt must prove
            # retention; an already claimed deletion cannot safely be reused.
            if observation is not None and (
                not isinstance(observation, CleanupObservation) or observation.state != CleanupState.RETAINED
                or observation.upstream_chat_id != cid
            ):
                raise ProcessSessionUncertainError("The Chat conversation could not be protected from cleanup.")
        except Exception as error:
            self._mark_uncertain_cid_locked(key)
            self._cid_pins[key] = (state, users)
            if isinstance(error, ProcessSessionUncertainError):
                raise
            raise ProcessSessionUncertainError("The Chat conversation cleanup protection could not be verified.") from error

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
            # Deferred deletion invalidates every checkpoint, including ones
            # recorded after retirement while another reference held the CID.
            for entry_key in self._cid_keys.pop(cid, []):
                self._pop_entry_locked(entry_key)
            self._cid_counts.pop(cid, None)
            if self._cid_lock_users.get(cid, 0) == 0:
                self._cid_locks.pop(cid, None)
            self._spilled_cids.discard(cid)
        schedule_fn = _http_api_attr("schedule_remote_chat_cleanup", schedule_remote_chat_cleanup)
        with suppress(Exception):
            schedule_fn(
                cid, retain_chat=False, delete_after_seconds=0 if cleanup else max(0, int(self._idle_ttl_seconds)),
                source="http_api:cleanup_retry" if cleanup else "http_api:sticky",
                reschedule_pending=True, _owner_account=owner,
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

    @property
    def active_count(self) -> int:
        return len(self._entries)

    @property
    def chat_count(self) -> int:
        return len(self._cid_counts)

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def idle_ttl_seconds(self) -> float:
        return self._idle_ttl_seconds

    async def prune_expired(self) -> int:
        async with self._guard:
            expired_cids = self._prune_expired_locked()
        cleanup_fn = _http_api_attr("_cleanup_chat_ids", _cleanup_chat_ids)
        await cleanup_fn(expired_cids)
        return len(expired_cids)

    async def match_prefix(
        self,
        *,
        model: str,
        thinking_level: str,
        system_hash: str,
        fingerprints: list[str],
        cleanup_lease: _HttpChatCleanupLease | None = None,
    ) -> tuple[int, tuple[str, ...], str | None] | None:
        hit = await self.match_prefix_additive(
            model=model,
            thinking_level=thinking_level,
            system_hash=system_hash,
            fingerprints=fingerprints,
            cleanup_lease=cleanup_lease,
        )
        if hit is None:
            return None
        return hit[0], hit[1], hit[2]

    async def match_prefix_additive(
        self,
        *,
        model: str,
        thinking_level: str,
        system_hash: str,
        fingerprints: list[str],
        cleanup_lease: _HttpChatCleanupLease | None = None,
        base_system_hash: str = "",
        tool_signatures: dict[str, str] | None = None,
    ) -> tuple[int, tuple[str, ...], str | None, tuple[str, ...]] | None:
        expired_cids: list[str] = []
        matched: tuple[int, tuple[str, ...], str | None, tuple[str, ...]] | None = None
        acct_key_fn = _http_api_attr("current_account_key", current_account_key)
        async with self._guard:
            self._prune_uncertain_locked()
            uncertain = self._get_uncertain_request_locked((model, thinking_level, system_hash, tuple(fingerprints)))
            if uncertain is not None:
                self._log_uncertain_fence_hit(reason="match_prefix")
                raise ProcessSessionUncertainError(uncertain)
            expired_cids.extend(self._prune_expired_locked())
            for split_idx in range(len(fingerprints) - 1, 0, -1):
                prefix = tuple(fingerprints[:split_idx])
                key = (model, thinking_level, system_hash, prefix)
                entry = self._entries.get(key)
                added_tools: tuple[str, ...] = ()
                if entry is None and base_system_hash and tool_signatures:
                    base_key = (model, thinking_level, base_system_hash, prefix)
                    candidate_keys = self._base_entries.get(base_key)
                    if candidate_keys:
                        for mapped_key in reversed(candidate_keys):
                            cand = self._entries.get(mapped_key)
                            if (
                                cand is not None
                                and cand.tool_signatures
                                and len(tool_signatures) >= len(cand.tool_signatures)
                                and all(tool_signatures.get(tname) == tsig for tname, tsig in cand.tool_signatures.items())
                            ):
                                key = mapped_key
                                entry = cand
                                added_tools = tuple(
                                    tsig for tname, tsig in tool_signatures.items() if tname not in cand.tool_signatures
                                )
                                break
                if entry is not None:
                    owner = cleanup_lease.owner if cleanup_lease is not None else acct_key_fn()
                    self.require_verified_previous_turn(owner, entry.chat_id)
                    if key not in self._entries:
                        continue
                    entry.updated_at = _time_mod().monotonic()
                    self._entries.move_to_end(key)
                    matched = (split_idx, entry.metadata, entry.chat_id, added_tools)
                    if entry.chat_id and cleanup_lease is not None:
                        cleanup_lease.pin(entry.chat_id)
                    break
            if matched is not None:
                self._hits += 1
            else:
                self._misses += 1
        await self._dispatch_cleanup(expired_cids)
        return matched

    async def retain_uncertain_request(
        self, *, model: str, thinking_level: str, system_hash: str,
        fingerprints: list[str], error: str,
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

    async def record(
        self,
        *,
        model: str,
        thinking_level: str,
        system_hash: str,
        fingerprints: list[str],
        metadata: list[str] | tuple[str, ...],
        base_system_hash: str = "",
        tool_signatures: dict[str, str] | None = None,
    ) -> str | None:
        clean_meta = tuple(_normalize_chat_metadata(metadata))
        if not clean_meta:
            return None
        cid = clean_meta[0] if clean_meta[0].startswith("c_") else None
        fp_tuple = tuple(fingerprints)
        key = (model, thinking_level, system_hash, fp_tuple)
        base_key = (model, thinking_level, base_system_hash, fp_tuple) if (base_system_hash and tool_signatures) else None
        evict_cids: list[str] = []
        async with self._guard:
            evict_cids.extend(self._prune_expired_locked())
            existing = self._pop_entry_locked(key)
            if existing is not None and existing.chat_id:
                self._remove_key_tracking_locked(key, existing.chat_id, evict_cids)
            self._entries[key] = _StickyEntry(
                metadata=clean_meta,
                chat_id=cid,
                updated_at=_time_mod().monotonic(),
                base_system_hash=base_system_hash,
                tool_signatures=dict(tool_signatures) if tool_signatures else {},
                base_key=base_key,
            )
            if base_key is not None:
                keys_for_base = self._base_entries.setdefault(base_key, [])
                with suppress(ValueError):
                    keys_for_base.remove(key)
                keys_for_base.append(key)
            if cid:
                self._cid_counts[cid] = self._cid_counts.get(cid, 0) + 1
                keys_for_cid = self._cid_keys.setdefault(cid, [])
                keys_for_cid.append(key)
                while len(keys_for_cid) > self._max_checkpoints_per_chat:
                    old_key = keys_for_cid.pop(0)
                    old_entry = self._pop_entry_locked(old_key)
                    if old_entry is not None and old_entry.chat_id:
                        self._decrement_cid_locked(old_entry.chat_id, evict_cids)
            while len(self._entries) > self._max_sessions:
                oldest_key = next((candidate for candidate, entry in self._entries.items()
                                   if not entry.chat_id or not self._cid_protected(entry.chat_id)), None)
                if oldest_key is None:
                    break
                oldest = self._pop_entry_locked(oldest_key)
                if oldest is not None and oldest.chat_id:
                    self._remove_key_tracking_locked(oldest_key, oldest.chat_id, evict_cids)
        async with self._guard:
            cid_protected = bool(cid and self._cid_protected(cid))
            cid_still_active = bool(cid and cid in self._cid_counts)
            filtered_evict_cids = [c for c in evict_cids if c != cid and c not in self._cid_counts]
        if cid and not cid_protected:
            schedule_fn = _http_api_attr("schedule_remote_chat_cleanup", schedule_remote_chat_cleanup)
            with suppress(Exception):
                schedule_fn(
                    cid,
                    retain_chat=False,
                    delete_after_seconds=max(0, int(self._idle_ttl_seconds)),
                    source="http_api:sticky",
                    reschedule_pending=True,
                )
        if filtered_evict_cids:
            await self._dispatch_cleanup(filtered_evict_cids)
        return cid if cid_still_active or cid_protected else cid

    async def evict_chat(self, cid: str | None) -> None:
        if not cid:
            return
        async with self._guard:
            for key in self._cid_keys.pop(cid, []):
                self._pop_entry_locked(key)
            self._cid_counts.pop(cid, None)
            self._spilled_cids.discard(cid)
            if not self._cid_protected(cid):
                if self._cid_lock_users.get(cid, 0) == 0:
                    self._cid_locks.pop(cid, None)
            else:
                self._pending_cid_cleanup.update(key for key in self._cid_pins if key[1] == cid)
        if not self._cid_protected(cid):
            await self._dispatch_cleanup([cid], retry_delay=1.5)

    async def close(self) -> None:
        async with self._guard:
            all_cids = [cid for cid in self._cid_counts if not self._cid_protected(cid)]
            self._entries = OrderedDict((key, entry) for key, entry in self._entries.items()
                                        if entry.chat_id and self._cid_protected(entry.chat_id))
            rebuilt_base: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
            for key, entry in self._entries.items():
                if entry.base_key is not None:
                    rebuilt_base.setdefault(entry.base_key, []).append(key)
            self._base_entries = rebuilt_base
            self._uncertain_requests.clear()
            for cid in all_cids:
                self._cid_counts.pop(cid, None)
                self._cid_keys.pop(cid, None)
                self._spilled_cids.discard(cid)
                if self._cid_lock_users.get(cid, 0) == 0:
                    self._cid_locks.pop(cid, None)
        await self.drain_cleanup()
        cleanup_fn = _http_api_attr("_cleanup_chat_ids", _cleanup_chat_ids)
        await cleanup_fn(all_cids)

    def _prune_expired_locked(self) -> list[str]:
        self._prune_uncertain_locked()
        cutoff = _time_mod().monotonic() - self._idle_ttl_seconds
        stale_keys = [k for k, v in self._entries.items() if v.updated_at < cutoff
                      and not (v.chat_id and self._cid_protected(v.chat_id))]
        to_delete: list[str] = []
        for key in stale_keys:
            entry = self._pop_entry_locked(key)
            if entry is not None and entry.chat_id:
                self._remove_key_tracking_locked(key, entry.chat_id, to_delete)
        return to_delete

    def _remove_key_tracking_locked(self, key: tuple[Any, ...], cid: str, out: list[str]) -> None:
        keys_for_cid = self._cid_keys.get(cid)
        if keys_for_cid is not None:
            with suppress(ValueError):
                keys_for_cid.remove(key)
            if not keys_for_cid:
                self._cid_keys.pop(cid, None)
        self._decrement_cid_locked(cid, out)

    def _decrement_cid_locked(self, cid: str, out: list[str]) -> None:
        count = self._cid_counts.get(cid, 0) - 1
        if count <= 0:
            self._cid_counts.pop(cid, None)
            self._cid_keys.pop(cid, None)
            self._spilled_cids.discard(cid)
            if not self._cid_protected(cid) and self._cid_lock_users.get(cid, 0) == 0:
                self._cid_locks.pop(cid, None)
            out.append(cid)
        else:
            self._cid_counts[cid] = count
