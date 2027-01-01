"""Sticky conversation session store with LRU prefix matching and eviction."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import suppress
import logging
from typing import Any

from gemini_web_core.client_wrapper import schedule_remote_chat_cleanup
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.services.process_session_transport import ProcessSessionUncertainError
from gemini_web_core.session_manager import SessionState

from .protocol import _normalize_chat_metadata
from .sticky_store_helpers import (
    _STICKY_IDLE_TTL_SECONDS as _STICKY_IDLE_TTL_SECONDS,
    _STICKY_MAX_CHECKPOINTS_PER_CHAT as _STICKY_MAX_CHECKPOINTS_PER_CHAT,
    _STICKY_MAX_SESSIONS as _STICKY_MAX_SESSIONS,
    _SWEEP_INTERVAL_SECONDS as _SWEEP_INTERVAL_SECONDS,
    _UNCERTAIN_REQUEST_TTL_SECONDS as _UNCERTAIN_REQUEST_TTL_SECONDS,
    _cleanup_chat_ids as _cleanup_chat_ids,
    _http_api_attr as _http_api_attr,
    _sticky_idle_ttl as _sticky_idle_ttl,
    _sweep_interval as _sweep_interval,
    _time_mod as _time_mod,
    _uncertain_fence_ttl_seconds as _uncertain_fence_ttl_seconds,
)
from .sticky_store_leases import (
    _HttpChatCleanupLease as _HttpChatCleanupLease,
    _StickyEntry as _StickyEntry,
    _StickyPinningMixin,
)

logger = logging.getLogger(__name__)


class StickyChatStore(_StickyPinningMixin):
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

    def mark_spilled(self, cid: str | None) -> None:
        if cid:
            self._spilled_cids.add(cid)

    def was_spilled(self, cid: str | None) -> bool:
        return bool(cid and cid in self._spilled_cids)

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
                                and all(
                                    tool_signatures.get(tname) == tsig for tname, tsig in cand.tool_signatures.items()
                                )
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
        base_key = (
            (model, thinking_level, base_system_hash, fp_tuple) if (base_system_hash and tool_signatures) else None
        )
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
                oldest_key = next(
                    (
                        candidate
                        for candidate, entry in self._entries.items()
                        if not entry.chat_id or not self._cid_protected(entry.chat_id)
                    ),
                    None,
                )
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
            self._entries = OrderedDict(
                (key, entry)
                for key, entry in self._entries.items()
                if entry.chat_id and self._cid_protected(entry.chat_id)
            )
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
        stale_keys = [
            k
            for k, v in self._entries.items()
            if v.updated_at < cutoff and not (v.chat_id and self._cid_protected(v.chat_id))
        ]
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
