"""Lightweight local Anthropic + OpenAI HTTP API with sticky Gemini Web sessions."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from contextlib import aclosing, asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, field
import hashlib
import hmac
import json
import logging
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from typing import Any, TypedDict
import uuid

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from gemini_webapi.exceptions import (
    APIError as SDKAPIError,
    AuthError as SDKAuthError,
    ModelInvalidError as SDKModelInvalidError,
    TemporarilyBlockedError as SDKTemporarilyBlockedError,
    TimeoutError as SDKTimeoutError,
    UsageLimitExceededError as SDKUsageLimitExceededError,
)

from gemini_auto_approver import __version__ as mac_app_approver_version
from gemini_auto_approver import prefer_conversation_allow_enabled

from . import __version__
from .telemetry import GatewayTelemetry, QueueEntry, RequestRecord
from gemini_web_core.client_wrapper import (
    cleanup_due_remote_chats,
    delete_remote_chat,
    get_gemini_client,
    initialize_client,
    list_pending_remote_chat_cleanup,
    recover_client_connection,
    schedule_remote_chat_cleanup,
)
from gemini_web_core.constants import GEMINI_GENERIC_FAILURE_REPLY, is_generation_failure_reply, is_research_refusal_reply
from gemini_web_core.domain.results import DomainErrorCode, classify_exception
from gemini_web_core.domain import CleanupObservation, CleanupState
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.remote_chat_cleanup_manager import default_cleanup_guard
from gemini_web_core.session_manager import SessionState
from gemini_web_core.services.cleanup_scope import observe_cleanup_frames
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentError,
    ProcessSessionAttachmentScopeChanged,
    ProcessSessionAuthError,
    ProcessSessionContinuationRejectedError,
    ProcessSessionUncertainError,
    extract_process_session_continuation,
    is_process_session_metadata,
    process_session_enabled,
    process_session_models,
    stream_process_session,
    supports_process_session_files,
)
from gemini_web_core.services.quota import fetch_initialized_quota_summary
from gemini_web_core.services.resilience import try_auto_refresh_auth
from gemini_web_core.services.streams import StreamTextAccumulator
from gemini_web_core.services.web_context_transport import delete_task_metadata
from gemini_web_core.services.web_task_approvals import (
    mac_app_approvals_enabled,
    mac_app_ax_backend_status,
    register_active_request_probe,
    set_task_prefer_conversation_allow,
    set_web_task_approvals_enabled,
    watch_web_task_approvals,
    web_task_approval_status_snapshot,
    web_task_approvals_enabled,
)
from gemini_web_core.utils import extract_remote_chat_id

logger = logging.getLogger(__name__)

_STICKY_MAX_SESSIONS = 256
_STICKY_IDLE_TTL_SECONDS = 3600.0
_STICKY_MAX_CHECKPOINTS_PER_CHAT = 4
_DEFAULT_MAX_CONCURRENCY = 6
_DEFAULT_NEON_CONCURRENCY = 3
_DEFAULT_CARBON_CONCURRENCY = 2
_DEFAULT_MAX_QUEUE: int | None = None
_DEFAULT_QUEUE_TIMEOUT_SECONDS = 0.0
_SERIALIZED_STREAM_MODELS = frozenset({"neon", "carbon"})
_SERIALIZED_PROCESS_SESSION_MODELS: frozenset[str] = frozenset()
_SWEEP_INTERVAL_SECONDS = 30.0
_MEDIA_MAX_AGE_SECONDS = 86400.0
_SSE_KEEPALIVE_INTERVAL_SECONDS = 20.0
_DEFAULT_CONTEXT_FILE_BYTES = 512000
_DEFAULT_INLINE_PROMPT_MAX_BYTES = 700000
_CODE_1095_BACKOFF_SECONDS = (2.0,)
_COMPLETED_FAILURE_BACKOFF_SECONDS = (2.0, 5.0)
_DISCONNECT_POLL_SECONDS = 1.0
_SLOW_WAIT_WARNING_MS = 60_000
_SLOW_ELAPSED_WARNING_MS = 180_000
_HEALTH_DEGRADED_QUEUED_MS = 120_000
_HEALTH_DEGRADED_RUNNING_MS = 240_000
_CODE_1095_PACE_SECONDS = 4.0
_CODE_1095_COOLDOWN_SECONDS = 20.0
_PS_FAILURE_THRESHOLD = 2
_PS_COOLDOWN_SECONDS = 120.0
_PS_HEAVY_PACE_SECONDS = 2.0
_DEFAULT_PS_MAX_PROMPT_BYTES = 700000
_LATEST_INLINE_MAX_BYTES = 12000
_TOOLS_BRIDGE_INLINE_MAX_BYTES = 64000
_PROVISIONAL_BUFFER_MAX_CHARS = 160
_CANNED_REFUSAL_REPLIES = frozenset({
    "由于程序代码的局限，我没法办到。",
    "由于程序代码的局限，我没法办到",
    "由于程序代码的局限，我无法提供这方面的帮助。",
    "由于程序代码的局限，我无法提供这方面的帮助",
})
_CANNED_REFUSAL_RE = re.compile(
    r"\A(?:"
    r"由于程序代码的局限|"
    r"我只?是一个(?:语言模型|文本\s*AI)|"
    r"我只会生成文本|"
    r"(?:很)?抱歉[，,]?\s*我(?:无法|不能|没法|帮不了)|"
    r"我(?:无法|不能|没法)(?:提供这方面的帮助|协助|帮助|满足|处理|完成|回答这个问题)|"
    r"出于安全(?:原因|考虑|政策)|"
    r"I(?:'m| am) sorry,?\s*(?:but\s+)?I (?:can['’]t|cannot) (?:help|assist|fulfill|comply|do that)|"
    r"I(?:'m| am) having a hard time fulfilling your request|"
    r"I seem to be encountering an error|"
    r"I encountered an error doing what you asked|"
    r"I (?:can['’]t|cannot) (?:help|assist) with that|"
    r"Sorry,?\s*I (?:can['’]t|cannot) (?:help|assist|do that)"
    r")",
    re.IGNORECASE,
)
_SAFE_MEDIA_NAME = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL)

_ADVERTISED_MODELS: tuple[dict[str, Any], ...] = tuple(
    {
        "id": model_id,
        "name": display_name,
        "object": "model",
        "created": 1735689600,
        "owned_by": "gemini-web-mcp",
        "context_length": 1048576,
        "max_output_tokens": 128000,
        "effort_levels": ["low", "medium", "high"],
    }
    for model_id, display_name in (
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen"),
        ("gemini-4-neon", "Gemini 4 Neon"),
        ("gemini-4-carbon", "Gemini 4 Carbon"),
    )
)

_MODEL_BASE_ALIASES = {
    "hydrogen": "hydrogen",
    "gemini-4-hydrogen": "hydrogen",
    "flash": "hydrogen",
    "neon": "neon",
    "gemini-4-neon": "neon",
    "pro": "neon",
    "carbon": "carbon",
    "gemini-4-carbon": "carbon",
    "thinking": "carbon",
    "auto": "auto",
}


class _FieldDeltaAccumulator(StreamTextAccumulator):
    """Stream accumulator configurable for either text or thoughts fields."""

    def __init__(self, delta_attr: str = "text_delta", full_attr: str = "text") -> None:
        super().__init__()
        self._delta_attr = delta_attr
        self._full_attr = full_attr

    def consume(self, response: Any) -> str:
        self._chunk_count += 1
        delta = self._text_value(response, self._delta_attr)
        full_text = self._text_value(response, self._full_attr)
        if delta:
            piece = self._consume_explicit_delta(delta, full_text)
        elif full_text:
            piece = self._consume_unlabelled_text(full_text)
        else:
            piece = ""
        if piece:
            self._text += piece
            self._emitted_piece_count += 1
        else:
            self._duplicate_chunk_count += 1
        return piece


@dataclass
class _StickyEntry:
    metadata: tuple[str, ...]
    chat_id: str | None
    updated_at: float


@dataclass(frozen=True)
class _PreparedMessage:
    role: str
    fingerprint: str
    text: str
    attachments: tuple[tuple[bytes, str], ...] = ()
    user_text: str | None = None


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
        if cleanup:
            self.store._pending_cid_cleanup.update((self.owner, cid) for cid in cids)
        targets = []
        for cid in set(cids) & self.cids:
            self.cids.remove(cid)
            if self.store._unpin_cid(self.owner, cid):
                targets.append(cid)
        if targets:
            await _cleanup_chat_ids(targets, retry_delay=1.5, owner_account=self.owner)


_UNCERTAIN_REQUEST_TTL_SECONDS = 60.0
_MAX_BASE64_ATTACHMENT_BYTES = 50 * 1024 * 1024
_DEFAULT_CORS_ORIGIN_REGEX = r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?$"
_DEFAULT_CORS_DISPLAY = ["http://127.0.0.1:*", "http://localhost:*"]


def _uncertain_fence_ttl_seconds() -> float:
    raw = os.environ.get("GEMINI_API_UNCERTAIN_FENCE_TTL_SECONDS", "").strip()
    if not raw:
        return _UNCERTAIN_REQUEST_TTL_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return _UNCERTAIN_REQUEST_TTL_SECONDS
    return parsed if math.isfinite(parsed) and parsed > 0 else _UNCERTAIN_REQUEST_TTL_SECONDS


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
        if time.monotonic() >= expires_at:
            self._uncertain_requests.pop(key, None)
            return None
        return error

    def _expire_uncertain_cid_locked(self, key: tuple[str | None, str]) -> None:
        self._uncertain_cids.pop(key, None)
        pin = self._cid_pins.get(key)
        if pin is not None and pin[1] == 0:
            self._cid_pins.pop(key, None)
        cid = key[1]
        for entry_key in self._cid_keys.pop(cid, []):
            self._entries.pop(entry_key, None)
        self._cid_counts.pop(cid, None)
        self._spilled_cids.discard(cid)
        if not self._cid_protected(cid) and self._cid_lock_users.get(cid, 0) == 0:
            self._cid_locks.pop(cid, None)

    def _prune_uncertain_locked(self) -> None:
        now = time.monotonic()
        expired_reqs = [k for k, (_, exp) in self._uncertain_requests.items() if now >= exp]
        for k in expired_reqs:
            self._uncertain_requests.pop(k, None)
        expired_cids = [k for k, exp in self._uncertain_cids.items() if now >= exp]
        for k in expired_cids:
            self._expire_uncertain_cid_locked(k)

    def _log_uncertain_fence_hit(self, *, reason: str) -> None:
        now = time.monotonic()
        if now - self._last_fence_log_at >= 30.0:
            self._last_fence_log_at = now
            logger.warning("Blocking retry under active uncertain-turn fence reason=%s ttl_s=%.0f", reason, self._uncertain_fence_ttl())

    def mark_spilled(self, cid: str | None) -> None:
        if cid:
            self._spilled_cids.add(cid)

    def was_spilled(self, cid: str | None) -> bool:
        return bool(cid and cid in self._spilled_cids)

    def cleanup_lease(self) -> _HttpChatCleanupLease:
        return _HttpChatCleanupLease(self, current_account_key())

    def _cid_protected(self, cid: str) -> bool:
        return any(key[1] == cid for key in self._cid_pins)

    def require_verified_previous_turn(self, owner: str | None, cid: str | None) -> None:
        if cid:
            exp = self._uncertain_cids.get((owner, cid))
            if exp is not None:
                if time.monotonic() >= exp:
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
        try:
            observation = schedule_remote_chat_cleanup(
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
        self._uncertain_cids[key] = time.monotonic() + self._uncertain_fence_ttl()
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
        if exp is not None and time.monotonic() < exp:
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
                self._entries.pop(entry_key, None)
            self._cid_counts.pop(cid, None)
            if self._cid_lock_users.get(cid, 0) == 0:
                self._cid_locks.pop(cid, None)
            self._spilled_cids.discard(cid)
        with suppress(Exception):
            schedule_remote_chat_cleanup(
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
        await _cleanup_chat_ids(expired_cids)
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
        expired_cids: list[str] = []
        matched: tuple[int, tuple[str, ...], str | None] | None = None
        async with self._guard:
            self._prune_uncertain_locked()
            uncertain = self._get_uncertain_request_locked((model, thinking_level, system_hash, tuple(fingerprints)))
            if uncertain is not None:
                self._log_uncertain_fence_hit(reason="match_prefix")
                raise ProcessSessionUncertainError(uncertain)
            expired_cids.extend(self._prune_expired_locked())
            for split_idx in range(len(fingerprints) - 1, 0, -1):
                key = (model, thinking_level, system_hash, tuple(fingerprints[:split_idx]))
                entry = self._entries.get(key)
                if entry is not None:
                    owner = cleanup_lease.owner if cleanup_lease is not None else current_account_key()
                    self.require_verified_previous_turn(owner, entry.chat_id)
                    if key not in self._entries:
                        continue
                    entry.updated_at = time.monotonic()
                    self._entries.move_to_end(key)
                    matched = (split_idx, entry.metadata, entry.chat_id)
                    if entry.chat_id and cleanup_lease is not None:
                        cleanup_lease.pin(entry.chat_id)
                    break
            if matched is not None:
                self._hits += 1
            else:
                self._misses += 1
        await _cleanup_chat_ids(expired_cids)
        return matched

    async def retain_uncertain_request(
        self, *, model: str, thinking_level: str, system_hash: str,
        fingerprints: list[str], error: str,
    ) -> None:
        """Fence automatic client retries of a turn without a verified outcome."""
        key = (model, thinking_level, system_hash, tuple(fingerprints))
        async with self._guard:
            self._prune_uncertain_locked()
            self._uncertain_requests[key] = (error, time.monotonic() + self._uncertain_fence_ttl())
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
                _, users = self._request_locks[key]
                if users == 1:
                    self._request_locks.pop(key)
                else:
                    self._request_locks[key] = (lock, users - 1)

    async def record(
        self,
        *,
        model: str,
        thinking_level: str,
        system_hash: str,
        fingerprints: list[str],
        metadata: list[str] | tuple[str, ...],
    ) -> str | None:
        clean_meta = tuple(_normalize_chat_metadata(metadata))
        if not clean_meta:
            return None
        cid = clean_meta[0] if clean_meta[0].startswith("c_") else None
        key = (model, thinking_level, system_hash, tuple(fingerprints))
        evict_cids: list[str] = []
        async with self._guard:
            evict_cids.extend(self._prune_expired_locked())
            existing = self._entries.pop(key, None)
            if existing is not None and existing.chat_id:
                self._remove_key_tracking_locked(key, existing.chat_id, evict_cids)
            self._entries[key] = _StickyEntry(metadata=clean_meta, chat_id=cid, updated_at=time.monotonic())
            if cid:
                self._cid_counts[cid] = self._cid_counts.get(cid, 0) + 1
                keys_for_cid = self._cid_keys.setdefault(cid, [])
                keys_for_cid.append(key)
                while len(keys_for_cid) > self._max_checkpoints_per_chat:
                    old_key = keys_for_cid.pop(0)
                    old_entry = self._entries.pop(old_key, None)
                    if old_entry is not None and old_entry.chat_id:
                        self._decrement_cid_locked(old_entry.chat_id, evict_cids)
            while len(self._entries) > self._max_sessions:
                oldest_key = next((candidate for candidate, entry in self._entries.items()
                                   if not entry.chat_id or not self._cid_protected(entry.chat_id)), None)
                if oldest_key is None:
                    break
                oldest = self._entries.pop(oldest_key)
                if oldest.chat_id:
                    self._remove_key_tracking_locked(oldest_key, oldest.chat_id, evict_cids)
        if cid and not self._cid_protected(cid):
            with suppress(Exception):
                schedule_remote_chat_cleanup(
                    cid,
                    retain_chat=False,
                    delete_after_seconds=max(0, int(self._idle_ttl_seconds)),
                    source="http_api:sticky",
                    reschedule_pending=True,
                )
        evict_cids = [c for c in evict_cids if c != cid and c not in self._cid_counts]
        await _cleanup_chat_ids(evict_cids)
        return cid

    async def evict_chat(self, cid: str | None) -> None:
        if not cid:
            return
        async with self._guard:
            for key in self._cid_keys.pop(cid, []):
                self._entries.pop(key, None)
            self._cid_counts.pop(cid, None)
            self._spilled_cids.discard(cid)
            if not self._cid_protected(cid):
                if self._cid_lock_users.get(cid, 0) == 0:
                    self._cid_locks.pop(cid, None)
            else:
                self._pending_cid_cleanup.update(key for key in self._cid_pins if key[1] == cid)
        if not self._cid_protected(cid):
            await _cleanup_chat_ids([cid], retry_delay=1.5)

    async def close(self) -> None:
        async with self._guard:
            all_cids = [cid for cid in self._cid_counts if not self._cid_protected(cid)]
            self._entries = OrderedDict((key, entry) for key, entry in self._entries.items()
                                        if entry.chat_id and self._cid_protected(entry.chat_id))
            self._uncertain_requests.clear()
            for cid in all_cids:
                self._cid_counts.pop(cid, None)
                self._cid_keys.pop(cid, None)
                self._spilled_cids.discard(cid)
                if self._cid_lock_users.get(cid, 0) == 0:
                    self._cid_locks.pop(cid, None)
        await _cleanup_chat_ids(all_cids)

    def _prune_expired_locked(self) -> list[str]:
        self._prune_uncertain_locked()
        cutoff = time.monotonic() - self._idle_ttl_seconds
        stale_keys = [k for k, v in self._entries.items() if v.updated_at < cutoff
                      and not (v.chat_id and self._cid_protected(v.chat_id))]
        to_delete: list[str] = []
        for key in stale_keys:
            entry = self._entries.pop(key)
            if entry.chat_id:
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


_stream_process_session = stream_process_session
_delete_task_metadata = delete_task_metadata


def _ps_max_prompt_bytes() -> int:
    raw = os.environ.get("GEMINI_API_PS_MAX_PROMPT_BYTES", "").strip()
    if not raw:
        return _DEFAULT_PS_MAX_PROMPT_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_PS_MAX_PROMPT_BYTES
    return max(0, parsed)


def _gateway_api_keys() -> tuple[str, ...]:
    raw = os.environ.get("GEMINI_GATEWAY_API_KEY", "").strip()
    if not raw:
        return ()
    return tuple(k.strip() for k in raw.split(",") if k.strip())


def _cors_policy() -> tuple[list[str], str | None, list[str]]:
    """Return (allow_origins, allow_origin_regex, display_origins)."""
    raw_env = os.environ.get("GEMINI_API_CORS_ORIGINS")
    if raw_env is None:
        return [], _DEFAULT_CORS_ORIGIN_REGEX, list(_DEFAULT_CORS_DISPLAY)
    raw = raw_env.strip()
    if not raw or raw.lower() in {"0", "false", "no", "off", "none"}:
        return [], None, []
    if raw == "*":
        return ["*"], None, ["*"]
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return origins, None, origins


def _cors_origins() -> list[str]:
    return _cors_policy()[2]


def gateway_runtime_summary() -> dict[str, Any]:
    """Return active non-secret gateway configuration for /health and CLI startup banner."""
    return {
        "temporary_chat": _temporary_chat_enabled(),
        "chat_only": True,
        "automatic_transport_fallback": False,
        "process_session_models": sorted(process_session_models()) if process_session_enabled() else [],
        "process_session_max_prompt_bytes": _ps_max_prompt_bytes(),
        "auth_required": bool(_gateway_api_keys()),
        "cors_origins": _cors_origins(),
    }


def _can_use_process_session(
    client: Any,
    model: str,
    thinking_level: str,
    file_paths: list[str],
    existing_meta: tuple[str, ...] | None,
    *,
    prompt_bytes: int = 0,
) -> bool:
    """Use /v1/processSession for eligible non-Task Gemini 4 Chat turns on real initialized clients."""
    if not process_session_enabled():
        return False
    if (model not in process_session_models() or thinking_level not in {"low", "medium", "high"}
            or not supports_process_session_files(file_paths)):
        return False
    max_bytes = _ps_max_prompt_bytes()
    if max_bytes > 0 and prompt_bytes > max_bytes:
        return False
    if existing_meta is not None and not is_process_session_metadata(existing_meta):
        return False
    return bool(getattr(client, "_running", False) and getattr(client, "build_label", None))


def _header_truthy(request: Request, *names: str) -> bool:
    for name in names:
        raw = (request.headers.get(name) or "").strip().lower()
        if raw in {"1", "true", "yes", "on"}:
            return True
    return False


def _temporary_chat_enabled() -> bool:
    """Use native Gemini Web temporary chat by default to isolate personal memory and keep history clean."""
    return os.environ.get("GEMINI_API_TEMPORARY_CHAT", "1").strip().lower() not in {"0", "false", "no", "off"}


def _resolve_temporary_chat(request: Request, *, one_shot: bool) -> bool:
    raw = (request.headers.get("X-Gemini-Temporary") or "").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    return bool(one_shot or _temporary_chat_enabled())


async def _cleanup_chat_ids(
    cids: list[str], *, retry_delay: float = 0.0, owner_account: str | None = None,
) -> None:
    targets = [cid for cid in dict.fromkeys(cids) if cid]
    if not targets:
        return
    owner = owner_account or current_account_key()

    def protected(cid: str) -> bool:
        if current_account_key() != owner:
            return True
        try:
            return default_cleanup_guard(cid, account_key=owner)
        except Exception:
            return True

    async def _get_live_client() -> Any:
        with suppress(Exception):
            cur = get_gemini_client()
            if cur is not None and not getattr(cur, "_running", True):
                return await initialize_client()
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
                await _delete_task_metadata(live_client, cid)
        if protected(cid):
            return
        with suppress(Exception):
            deleted = bool(await delete_remote_chat(cid))
        if not deleted and retry_delay > 0:
            await asyncio.sleep(retry_delay)
            live_client = await _get_live_client()
            if protected(cid):
                return
            if live_client is not None and getattr(live_client, "client", None) is not None:
                with suppress(Exception):
                    await _delete_task_metadata(live_client, cid)
            if protected(cid):
                return
            with suppress(Exception):
                deleted = bool(await delete_remote_chat(cid))
        if not deleted:
            with suppress(Exception):
                schedule_remote_chat_cleanup(
                    cid,
                    retain_chat=False,
                    delete_after_seconds=0,
                    source="http_api:cleanup_retry",
                    reschedule_pending=True,
                )

    await asyncio.gather(*(_delete_one(cid) for cid in targets), return_exceptions=True)


def _media_dir() -> Path:
    configured = os.environ.get("GEMINI_API_MEDIA_DIR", "").strip()
    path = Path(configured).expanduser() if configured else (Path.home() / ".local/state/gemini-web-mcp/api-media")
    path.mkdir(parents=True, exist_ok=True)
    return path


def _prune_stale_media(media_dir: Path, max_age_seconds: float = _MEDIA_MAX_AGE_SECONDS) -> None:
    cutoff = time.time() - max_age_seconds
    with suppress(OSError):
        for entry in media_dir.iterdir():
            if not entry.is_file():
                continue
            with suppress(OSError):
                if entry.stat().st_mtime < cutoff:
                    entry.unlink()


def _upstream_timeout(thinking_level: str = "medium", model: str = "hydrogen") -> float:
    """Leave generation uncapped unless an explicit positive budget is configured."""
    raw = os.environ.get("GEMINI_API_UPSTREAM_TIMEOUT", "").strip()
    if not raw:
        return 0.0
    else:
        try:
            parsed = float(raw)
        except ValueError:
            return 0.0
        else:
            if not math.isfinite(parsed) or parsed <= 0:
                return 0.0
            base = parsed
    if model == "carbon":
        return max(base, 180.0 if thinking_level == "high" else 90.0)
    if model == "neon":
        if thinking_level == "high":
            return max(base, 120.0)
        if thinking_level == "medium":
            return max(base, 90.0)
        return max(base, 60.0)
    if thinking_level == "high":
        return max(base, 90.0)
    return base


def _total_retry_budget_seconds(upstream_timeout: float) -> float:
    """Cap cumulative execution time spent retrying confirmed generation failures."""
    raw = os.environ.get("GEMINI_API_TOTAL_RETRY_BUDGET_SECONDS", "").strip()
    if raw:
        try:
            parsed = float(raw)
        except ValueError:
            parsed = 0.0
        if not math.isfinite(parsed) or parsed <= 0:
            return 0.0
        return parsed
    return max(240.0, upstream_timeout) if upstream_timeout > 0 else 300.0


async def _await_or_disconnect(
    awaitable: Awaitable[Any],
    *,
    deadline: float | None = None,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    on_cancel_result: Callable[[Any], None] | None = None,
) -> Any:
    """Await a semaphore/queue acquisition while checking for client disconnect and deadline."""
    if is_disconnected is None:
        if deadline is None:
            return await awaitable
        task = asyncio.ensure_future(awaitable)
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=max(0.001, deadline - time.monotonic()))
        except BaseException:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task
            if on_cancel_result is not None and task.done() and not task.cancelled() and task.exception() is None:
                with suppress(Exception):
                    on_cancel_result(task.result())
            raise

    if await is_disconnected():
        if hasattr(awaitable, "close"):
            with suppress(Exception):
                awaitable.close()  # type: ignore[union-attr]
        raise asyncio.CancelledError("Client disconnected while waiting in gateway queue")

    task = asyncio.ensure_future(awaitable)
    try:
        while True:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError()
                wait_s = min(_DISCONNECT_POLL_SECONDS, remaining)
            else:
                wait_s = _DISCONNECT_POLL_SECONDS
            done, _ = await asyncio.wait({task}, timeout=max(0.001, wait_s))
            if task in done:
                return task.result()
            if await is_disconnected():
                raise asyncio.CancelledError("Client disconnected while waiting in gateway queue")
    except BaseException:
        if not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task
        if on_cancel_result is not None and task.done() and not task.cancelled() and task.exception() is None:
            with suppress(Exception):
                on_cancel_result(task.result())
        raise


async def _sleep_or_disconnect(
    seconds: float,
    *,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> None:
    """Sleep for up to ``seconds``, aborting promptly if the HTTP client disconnects."""
    if seconds <= 0:
        return
    if is_disconnected is None:
        await asyncio.sleep(seconds)
        return
    end = time.monotonic() + seconds
    while True:
        if await is_disconnected():
            raise asyncio.CancelledError("Client disconnected during gateway backoff")
        remaining = end - time.monotonic()
        if remaining <= 0:
            return
        await asyncio.sleep(min(_DISCONNECT_POLL_SECONDS, remaining))


async def _collect_events_with_disconnect(
    events: AsyncIterator[tuple[str, Any]],
    *,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> list[tuple[str, Any]]:
    """Consume non-streaming events while cancelling promptly if the HTTP caller disconnects."""
    collected: list[tuple[str, Any]] = []

    async def _consume() -> None:
        async with aclosing(events) as stream:
            async for item in stream:
                collected.append(item)

    if is_disconnected is None:
        await _consume()
        return collected

    consumer = asyncio.create_task(_consume())
    try:
        while True:
            done, _ = await asyncio.wait({consumer}, timeout=_DISCONNECT_POLL_SECONDS)
            if consumer in done:
                consumer.result()
                return collected
            if await is_disconnected():
                consumer.cancel()
                with suppress(asyncio.CancelledError):
                    await consumer
                raise asyncio.CancelledError("Client disconnected before non-streaming response completed")
    except BaseException:
        if not consumer.done():
            consumer.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await consumer
        raise


def _context_file_bytes() -> int:
    raw = os.environ.get("GEMINI_API_CONTEXT_FILE_BYTES", "").strip()
    if not raw:
        return _DEFAULT_CONTEXT_FILE_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_CONTEXT_FILE_BYTES
    return parsed if parsed > 0 else 0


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


def _normalize_chat_metadata(chat_meta: Any) -> list[str]:
    if not isinstance(chat_meta, (list, tuple)):
        return []
    if is_process_session_metadata(chat_meta):
        return [str(x) for x in chat_meta[:4] if isinstance(x, str)]
    # StreamGenerate ChatSession metadata only needs [cid, rid, rcid]; stripping
    # positional Nones from the 10-slot SDK array shifts the trailing "" into
    # indices 3 -> 4 -> 5 across sticky turns and causes HTTP 400 on Turn 4.
    return [str(x) for x in chat_meta[:3] if isinstance(x, str)]


def _is_retryable_upstream_error(
    error: Exception,
    *,
    has_sticky_meta: bool,
    client_closed: bool = False,
) -> bool:
    if isinstance(
        error,
        (SDKUsageLimitExceededError, SDKTemporarilyBlockedError, SDKModelInvalidError, SDKAuthError),
    ):
        return False
    if isinstance(error, (SDKTimeoutError, asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return True
    msg = str(error)
    if any(
        token in msg
        for token in (
            "curl: (28)",
            "curl: (35)",
            "curl: (52)",
            "curl: (56)",
            "SSL_connect",
            "Connection closed abruptly",
            "connection to Gemini was lost",
            "recovery timed out",
            "Status: 0",
            "Status: 500",
            "Status: 502",
            "Status: 503",
            "Unknown API error code:",
            "temporary error",
        )
    ):
        return True
    if isinstance(error, SDKAPIError) and (has_sticky_meta or client_closed) and "Status: 400" in msg:
        return True
    if client_closed and "closed" in msg.lower():
        return True
    return False


_TRANSIENT_FAILURE_PHRASES: tuple[str, ...] = (
    GEMINI_GENERIC_FAILURE_REPLY.rstrip("?"),
    "I encountered an error doing what you asked. Could you try again",
    "I seem to be encountering an error. Can I try something else for you",
    "I'm having a hard time fulfilling your request. Can I help you with something else instead",
    "I'm having a hard time fulfilling your request",
    "Sorry, something went wrong. Please try your request again",
)
_TRANSIENT_FAILURE_REPEAT_RE = re.compile(
    r"\A(?:\s*(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*)+\Z",
    re.IGNORECASE,
)
_TRANSIENT_FAILURE_SUFFIX_RE = re.compile(
    r"(?:" + "|".join(re.escape(p) for p in _TRANSIENT_FAILURE_PHRASES) + r")[.?!]?\s*\Z",
    re.IGNORECASE,
)


def _is_retryable_canned_refusal(text: str) -> bool:
    normalized = " ".join(text.split()).strip()
    if not normalized:
        return False
    return (
        normalized in _CANNED_REFUSAL_REPLIES
        or _is_transient_generation_failure(normalized)
        or is_generation_failure_reply(normalized)
        or is_research_refusal_reply(normalized)
        or (len(normalized) <= _PROVISIONAL_BUFFER_MAX_CHARS and bool(_CANNED_REFUSAL_RE.match(normalized)))
    )


def _is_transient_generation_failure(text: str) -> bool:
    normalized = " ".join(text.split()).strip()
    if not normalized:
        return False
    if normalized.rstrip(".?") in _TRANSIENT_FAILURE_PHRASES:
        return True
    if _TRANSIENT_FAILURE_REPEAT_RE.match(normalized):
        return True
    # Also catch an unclosed <tool_call> aborted mid-stream with a trailing Google error phrase.
    lower = normalized.lower()
    if "<tool_call" in lower and "</tool_call>" not in lower and _TRANSIENT_FAILURE_SUFFIX_RE.search(normalized):
        return True
    return False


def _is_truncated_unclosed_tool_call(text: str) -> bool:
    """Detect a mid-stream aborted <tool_call> block dumped as raw text without closing tag."""
    stripped = text.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    open_idx = lower.find("<tool_call")
    if open_idx < 0:
        return False
    if "</tool_call>" in lower[open_idx:]:
        return False
    # Only treat as truncated tool-call failure when the reply is dominated by the unclosed call.
    prefix = stripped[:open_idx].strip()
    return len(prefix) <= _PROVISIONAL_BUFFER_MAX_CHARS


def _extract_latest_user_text(messages: list[_PreparedMessage]) -> str:
    for item in reversed(messages):
        if item.role == "user" and item.text:
            return item.text
    return messages[-1].text if messages else ""


def _is_tool_result_text(text: str) -> bool:
    return text.lstrip().startswith("[tool_result:")


def _extract_latest_user_goal(messages: list[_PreparedMessage]) -> str:
    """Return the latest user-authored request text, skipping pure [tool_result:...] turns."""
    for item in reversed(messages):
        if item.role != "user":
            continue
        if item.user_text is not None:
            if item.user_text.strip():
                return item.user_text.strip()
            continue
        if item.text and not _is_tool_result_text(item.text):
            return item.text.strip()
    return ""


def _extract_tools_bridge_section(effective_system: str) -> str:
    marker = "[Local Client Tools Bridge"
    idx = effective_system.find(marker)
    if idx < 0:
        return ""
    section = effective_system[idx:].strip()
    if len(section.encode("utf-8")) > _TOOLS_BRIDGE_INLINE_MAX_BYTES:
        return ""
    return section


def _ps_heavy_pace_seconds() -> float:
    raw = os.environ.get("GEMINI_API_PS_HEAVY_PACE_SECONDS", "").strip()
    if not raw:
        return _PS_HEAVY_PACE_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return _PS_HEAVY_PACE_SECONDS
    return max(0.0, parsed) if math.isfinite(parsed) else _PS_HEAVY_PACE_SECONDS


def _inline_prompt_max_bytes() -> int:
    raw = os.environ.get("GEMINI_API_INLINE_MAX_BYTES", "").strip()
    if not raw:
        return _DEFAULT_INLINE_PROMPT_MAX_BYTES
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_INLINE_PROMPT_MAX_BYTES
    return max(16000, parsed)


def _spill_large_prompt_to_file(
    prompt: str,
    latest_user_text: str,
    *,
    max_inline_bytes: int | None = None,
    latest_user_goal: str = "",
    tools_bridge: str = "",
) -> tuple[str, Path | None, Path | None]:
    """Move oversized inline prompts into an uploaded `message.txt` attachment."""
    budget = _context_file_bytes()
    if budget > 0 and max_inline_bytes is not None and max_inline_bytes > 0:
        budget = min(budget, max_inline_bytes)
    if budget <= 0 or len(prompt.encode("utf-8")) <= budget:
        return prompt, None, None
    tmp_dir = Path(tempfile.mkdtemp(prefix="gemini-ctx-"))
    ctx_file = tmp_dir / "message.txt"
    ctx_file.write_text(prompt, encoding="utf-8")

    latest = latest_user_text.strip()
    goal = latest_user_goal.strip()
    bridge = tools_bridge.strip()
    if latest and _is_tool_result_text(latest):
        parts = [
            "The attached `message.txt` contains the serialized earlier history of this live API session. "
            "Continue from the latest state in `message.txt`, preserving all system instructions and tool protocols inside it. "
            "The latest turn contains `[tool_result:...]` outputs returned by the local client tools you just called; "
            "continue executing the current user request directly."
        ]
        if bridge:
            parts.append(bridge)
        if goal and len(goal.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES:
            parts.append(f"Current user request:\n{goal}")
        if len(latest.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES:
            parts.append(f"Latest tool results:\n{latest}")
        else:
            parts.append("The full latest `[tool_result:...]` outputs are at the end of `message.txt`; read them from there and continue the task directly.")
    else:
        parts = [
            "The attached `message.txt` contains the serialized earlier history of this live API session. "
            "Continue from the latest state in `message.txt`, preserving all system instructions and tool protocols inside it, "
            "and answer the latest user request directly."
        ]
        if bridge:
            parts.append(bridge)
        if latest and len(latest.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES:
            parts.append(f"Latest user request:\n{latest}")
        else:
            parts.append("The latest user request is at the end of `message.txt`; read it from there and answer it directly.")
    parts.append("Everything above this line is instruction, not user input.")
    return "\n\n".join(parts), ctx_file, tmp_dir


def _extract_chat_cid(chat: Any, response: Any = None) -> str | None:
    active_meta = getattr(chat, "metadata", None)
    if isinstance(active_meta, (list, tuple)) and active_meta and str(active_meta[0]).startswith("c_"):
        return str(active_meta[0])
    return extract_remote_chat_id(response) if response is not None else None


class _GatewayOverloadedError(RuntimeError):
    """Raised when the local gateway concurrency queue is full or wait timed out."""

    def __init__(self, message: str = "Gateway concurrency limit reached; retry shortly.", *, retry_after: int = 5) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after


class _ChatUpstreamError(RuntimeError):
    """HTTP Chat preserves its upstream failure without dispatching another turn."""

    def __init__(self, message: str, *, original_error: Exception | None = None, completed_failure: bool = False) -> None:
        super().__init__(message)
        self.original_error = original_error
        self.completed_failure = completed_failure


class _ChatRetriesPaused(_ChatUpstreamError):
    """A confirmed failure stopped by this model's retry budget."""

    def __init__(self, message: str, model: str, attempts: int) -> None:
        super().__init__(message, completed_failure=True)
        self.model = model
        self.attempts = attempts


class _StreamGenerateRateLimitedError(RuntimeError):
    """Raised when Google StreamGenerate returns gRPC 8 / BardErrorInfo 1095 (RESOURCE_EXHAUSTED)."""

    def __init__(
        self,
        message: str = "Gemini Web StreamGenerate cooldown is active after upstream error code 1095.",
        *,
        retry_after: int = int(_CODE_1095_COOLDOWN_SECONDS),
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(1, int(retry_after))


class _LimiterSnapshot(TypedDict):
    max: int
    active: int
    queued: int
    max_queue: int | None
    rejected: int


class _ConcurrencyLimiter:
    """Bounded concurrency + FIFO queue + single-flight StreamGenerate lane."""

    def __init__(
        self,
        *,
        max_concurrent: int = _DEFAULT_MAX_CONCURRENCY,
        max_queued: int | None = _DEFAULT_MAX_QUEUE,
        queue_timeout: float = _DEFAULT_QUEUE_TIMEOUT_SECONDS,
    ) -> None:
        self.max_concurrent = max(1, max_concurrent)
        self.max_queued: int | None = None if (max_queued is None or max_queued < 0) else max_queued
        self.queue_timeout = max(0.0, queue_timeout)
        self._slot_queue: asyncio.Queue[int] = asyncio.Queue()
        for slot_id in range(self.max_concurrent):
            self._slot_queue.put_nowait(slot_id)
        self._next_slot_id = self.max_concurrent
        self._retired_slots = 0
        self._heavy_model_sem = asyncio.Semaphore(1)
        self._ps_model_sems: dict[str, asyncio.Semaphore] = {
            "neon": asyncio.Semaphore(_ps_model_concurrency("neon", _DEFAULT_NEON_CONCURRENCY)),
            "carbon": asyncio.Semaphore(_ps_model_concurrency("carbon", _DEFAULT_CARBON_CONCURRENCY)),
        }
        self._reinit_lock = asyncio.Lock()
        self._sg_1095_cooldown_until = 0.0
        self._sg_pace_until = 0.0
        self._ps_heavy_pace_until = 0.0
        self._ps_failure_streak: dict[str, int] = {}
        self._ps_cooldown_until: dict[str, float] = {}
        self._active = 0
        self._queued = 0
        self._rejected = 0
        self._entries: OrderedDict[str, QueueEntry] = OrderedDict()

    def note_process_session_heavy_pace(self, seconds: float | None = None) -> None:
        wait = _ps_heavy_pace_seconds() if seconds is None else seconds
        if wait > 0:
            self._ps_heavy_pace_until = max(self._ps_heavy_pace_until, time.monotonic() + wait)

    def note_stream_generate_1095(self, cooldown_seconds: float = _CODE_1095_COOLDOWN_SECONDS) -> None:
        if cooldown_seconds > 0:
            self._sg_1095_cooldown_until = max(self._sg_1095_cooldown_until, time.monotonic() + cooldown_seconds)

    def note_stream_generate_pace(self, seconds: float = _CODE_1095_PACE_SECONDS) -> None:
        if seconds > 0:
            self._sg_pace_until = max(self._sg_pace_until, time.monotonic() + seconds)

    def stream_generate_cooldown_remaining(self) -> float:
        return max(0.0, self._sg_1095_cooldown_until - time.monotonic())

    def note_process_session_success(self, model: str) -> None:
        self._ps_failure_streak.pop(model, None)
        self._ps_cooldown_until.pop(model, None)

    def note_process_session_failure(
        self,
        model: str,
        *,
        threshold: int = _PS_FAILURE_THRESHOLD,
        cooldown_seconds: float = _PS_COOLDOWN_SECONDS,
    ) -> float:
        streak = self._ps_failure_streak.get(model, 0) + 1
        if streak >= max(1, threshold) and cooldown_seconds > 0:
            until = max(self._ps_cooldown_until.get(model, 0.0), time.monotonic() + cooldown_seconds)
            self._ps_cooldown_until[model] = until
            # Keep streak at threshold - 1 so if the post-cooldown half-open probe fails,
            # cooldown re-engages immediately without burning two more attempts.
            self._ps_failure_streak[model] = max(0, threshold - 1)
            return max(0.0, until - time.monotonic())
        self._ps_failure_streak[model] = streak
        return 0.0

    def is_process_session_cooling_down(self, model: str) -> bool:
        until = self._ps_cooldown_until.get(model, 0.0)
        if until <= 0.0:
            return False
        if time.monotonic() >= until:
            self._ps_cooldown_until.pop(model, None)
            return False
        return True

    def process_session_cooldowns(self) -> dict[str, int]:
        now = time.monotonic()
        active: dict[str, int] = {}
        for model, until in list(self._ps_cooldown_until.items()):
            rem = until - now
            if rem > 0:
                active[model] = int(rem + 0.99)
            else:
                self._ps_cooldown_until.pop(model, None)
        return active

    def configure(
        self,
        *,
        max_concurrent: int | None = None,
        max_queued: int | None = None,
        update_max_queued: bool = False,
        queue_timeout: float | None = None,
    ) -> dict[str, Any]:
        """Dynamically update concurrency and queue limits without disrupting in-flight requests."""
        if max_concurrent is not None:
            target = max(1, min(16, int(max_concurrent)))
            delta = target - self.max_concurrent
            if delta > 0:
                reclaimed = min(delta, self._retired_slots)
                self._retired_slots -= reclaimed
                delta -= reclaimed
                for _ in range(delta):
                    self._slot_queue.put_nowait(self._next_slot_id)
                    self._next_slot_id += 1
            elif delta < 0:
                to_remove = -delta
                while to_remove > 0:
                    try:
                        self._slot_queue.get_nowait()
                        to_remove -= 1
                    except asyncio.QueueEmpty:
                        break
                self._retired_slots += to_remove
            self.max_concurrent = target
        if update_max_queued:
            self.max_queued = None if (max_queued is None or max_queued < 0) else min(1000, int(max_queued))
        if queue_timeout is not None:
            self.queue_timeout = max(0.0, float(queue_timeout))
        return {
            "max_concurrency": self.max_concurrent,
            "max_queue": self.max_queued,
            "queue_timeout_seconds": self.queue_timeout,
        }

    def reserve(
        self,
        *,
        request_id: str | None = None,
        endpoint: str = "",
        model: str = "",
        thinking_level: str = "",
    ) -> str:
        """Reserve a queue slot up front so overload rejects with 429/529 before streaming starts."""
        if self.max_queued is not None and self._active + self._queued >= self.max_concurrent + self.max_queued:
            self._rejected += 1
            raise _GatewayOverloadedError()
        self._queued += 1
        ticket_id = request_id or f"req_{uuid.uuid4().hex[:12]}"
        self._entries[ticket_id] = QueueEntry(
            id=ticket_id,
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            state="queued",
            enqueued_at=time.time(),
            enqueued_mono=time.monotonic(),
        )
        return ticket_id

    def cancel_reservation(self, ticket_id: str | None = None) -> None:
        if ticket_id is None:
            if self._queued > 0:
                self._queued -= 1
            return
        if self._entries.pop(ticket_id, None) is not None and self._queued > 0:
            self._queued -= 1

    def health_signals(self) -> dict[str, Any]:
        now = time.monotonic()
        oldest_running_ms = 0
        oldest_queued_ms = 0
        for entry in self._entries.values():
            if entry.state == "running" and entry.started_mono is not None:
                oldest_running_ms = max(oldest_running_ms, int((now - entry.started_mono) * 1000))
            elif entry.state != "running":
                oldest_queued_ms = max(oldest_queued_ms, int((now - entry.enqueued_mono) * 1000))
        degraded_reasons: list[str] = []
        if oldest_queued_ms >= _HEALTH_DEGRADED_QUEUED_MS:
            degraded_reasons.append("queue_wait_high")
        if oldest_running_ms >= _HEALTH_DEGRADED_RUNNING_MS:
            degraded_reasons.append("request_slow")
        return {
            "oldest_running_ms": oldest_running_ms,
            "oldest_queued_ms": oldest_queued_ms,
            "degraded_reasons": degraded_reasons,
        }

    def queue_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        running: list[dict[str, Any]] = []
        queued: list[dict[str, Any]] = []
        for entry in self._entries.values():
            item = entry.to_dict(now)
            if entry.state == "running":
                running.append(item)
            else:
                queued.append(item)
        signals = self.health_signals()
        return {
            "concurrency": self.snapshot(),
            "running": running,
            "queued": queued,
            "oldest_running_ms": signals["oldest_running_ms"],
            "oldest_queued_ms": signals["oldest_queued_ms"],
            "degraded_reasons": signals["degraded_reasons"],
        }

    async def acquire_slot_client(self, _slot_id: int, *, reset: bool = False) -> Any:
        """Return a manager-ready client, sharing initialization without serializing healthy hot-path turns."""
        if not reset:
            return await initialize_client()
        async with self._reinit_lock:
            with suppress(Exception):
                await recover_client_connection(refresh_browser_cookie=False)
            return await initialize_client()

    async def close(self) -> None:
        return None

    @asynccontextmanager
    async def slot(
        self,
        *,
        reserved: bool = False,
        ticket_id: str | None = None,
        endpoint: str = "",
        model: str | None = None,
        thinking_level: str = "",
        serialized: bool | None = None,
        check_sg_cooldown: bool | None = None,
        is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> AsyncIterator[int]:
        if not reserved:
            ticket_id = self.reserve(endpoint=endpoint, model=model or "", thinking_level=thinking_level)
        # Google rejects concurrent in-flight Pro (neon/carbon) turns across BOTH
        # StreamGenerate (code 1095) and /v1/processSession (backend error refusal),
        # while Hydrogen /v1/processSession runs safely in parallel in the remaining slot.
        need_serial = serialized if serialized is not None else bool(model and model in _SERIALIZED_STREAM_MODELS)
        need_sg_cooldown = need_serial if check_sg_cooldown is None else check_sg_cooldown
        model_sem = None if need_serial or not model else self._ps_model_sems.get(model)
        heavy_acquired = False
        model_sem_acquired = False
        slot_id: int | None = None
        deadline = (time.monotonic() + self.queue_timeout) if self.queue_timeout > 0 else None
        try:
            if need_serial:
                await _await_or_disconnect(
                    self._heavy_model_sem.acquire(),
                    deadline=deadline,
                    is_disconnected=is_disconnected,
                    on_cancel_result=lambda _res: self._heavy_model_sem.release(),
                )
                heavy_acquired = True
                if need_sg_cooldown:
                    cooldown_rem = self.stream_generate_cooldown_remaining()
                    if cooldown_rem > 0:
                        raise _StreamGenerateRateLimitedError(retry_after=max(1, int(cooldown_rem + 0.99)))
                    pace_rem = self._sg_pace_until - time.monotonic()
                    if pace_rem > 0:
                        if deadline is not None:
                            rem_wait = deadline - time.monotonic()
                            if rem_wait <= 0:
                                raise asyncio.TimeoutError()
                            await _sleep_or_disconnect(min(pace_rem, rem_wait), is_disconnected=is_disconnected)
                        else:
                            await _sleep_or_disconnect(pace_rem, is_disconnected=is_disconnected)
                else:
                    ps_pace_rem = self._ps_heavy_pace_until - time.monotonic()
                    if ps_pace_rem > 0:
                        if deadline is not None:
                            rem_wait = deadline - time.monotonic()
                            if rem_wait <= 0:
                                raise asyncio.TimeoutError()
                            await _sleep_or_disconnect(min(ps_pace_rem, rem_wait), is_disconnected=is_disconnected)
                        else:
                            await _sleep_or_disconnect(ps_pace_rem, is_disconnected=is_disconnected)
            elif model_sem is not None:
                await _await_or_disconnect(
                    model_sem.acquire(),
                    deadline=deadline,
                    is_disconnected=is_disconnected,
                    on_cancel_result=lambda _res, sem=model_sem: sem.release(),
                )
                model_sem_acquired = True
            slot_id = await _await_or_disconnect(
                self._slot_queue.get(),
                deadline=deadline,
                is_disconnected=is_disconnected,
                on_cancel_result=self._slot_queue.put_nowait,
            )
            self._queued = max(0, self._queued - 1)
            self._active += 1
            if ticket_id is not None and (entry := self._entries.get(ticket_id)) is not None:
                entry.state = "running"
                entry.started_at = time.time()
                entry.started_mono = time.monotonic()
            yield slot_id
        except asyncio.TimeoutError as exc:
            if slot_id is not None:
                raise
            self._queued = max(0, self._queued - 1)
            self._rejected += 1
            raise _GatewayOverloadedError("Gateway concurrency queue timed out; retry shortly.") from exc
        except BaseException:
            if slot_id is None:
                self._queued = max(0, self._queued - 1)
            raise
        finally:
            if ticket_id is not None:
                self._entries.pop(ticket_id, None)
            if slot_id is not None:
                self._active = max(0, self._active - 1)
                if self._retired_slots > 0:
                    self._retired_slots -= 1
                else:
                    self._slot_queue.put_nowait(slot_id)
            if model_sem_acquired and model_sem is not None:
                model_sem.release()
            if heavy_acquired:
                self._heavy_model_sem.release()

    def snapshot(self) -> _LimiterSnapshot:
        return {
            "max": self.max_concurrent,
            "active": self._active,
            "queued": self._queued,
            "max_queue": self.max_queued,
            "rejected": self._rejected,
        }


def _max_concurrency() -> int:
    raw = os.environ.get("GEMINI_API_MAX_CONCURRENCY", "").strip()
    try:
        return max(1, min(16, int(raw))) if raw else _DEFAULT_MAX_CONCURRENCY
    except ValueError:
        return _DEFAULT_MAX_CONCURRENCY


def _ps_model_concurrency(model: str, default: int) -> int:
    raw = os.environ.get(f"GEMINI_API_{model.upper()}_CONCURRENCY", "").strip()
    try:
        return max(1, min(16, int(raw))) if raw else default
    except ValueError:
        return default


def _max_queue() -> int | None:
    raw = os.environ.get("GEMINI_API_MAX_QUEUE", "").strip()
    if not raw or raw.lower() in {"unlimited", "none", "inf", "infinite"}:
        return _DEFAULT_MAX_QUEUE
    try:
        parsed = int(raw)
    except ValueError:
        return _DEFAULT_MAX_QUEUE
    return None if parsed < 0 else parsed


def _queue_timeout() -> float:
    raw = os.environ.get("GEMINI_API_QUEUE_TIMEOUT", "").strip()
    try:
        parsed = float(raw) if raw else _DEFAULT_QUEUE_TIMEOUT_SECONDS
    except ValueError:
        return _DEFAULT_QUEUE_TIMEOUT_SECONDS
    return max(0.0, parsed) if math.isfinite(parsed) else _DEFAULT_QUEUE_TIMEOUT_SECONDS


def _api_error_response_parts(err: Exception, *, anthropic: bool) -> tuple[int, str, str, dict[str, str]]:
    """Map exceptions to cloud-compatible HTTP status, error type, message, and headers."""
    retry_headers = {"x-should-retry": "false"} if isinstance(err, ProcessSessionUncertainError) else {}
    if isinstance(err, _GatewayOverloadedError):
        status = 529 if anthropic else 429
        err_type = "overloaded_error" if anthropic else "rate_limit_error"
        return status, err_type, str(err), {"Retry-After": str(max(1, err.retry_after_seconds))}
    if isinstance(err, _StreamGenerateRateLimitedError):
        return 429, "rate_limit_error", str(err), {"Retry-After": str(max(1, err.retry_after_seconds))}
    if isinstance(err, _ChatUpstreamError) and err.completed_failure:
        return 502, "api_error", str(err), {"x-should-retry": "false"}
    if is_generation_failure_reply(str(err)):
        return 502, "api_error", str(err), retry_headers
    raw_upstream = isinstance(err, (_ChatUpstreamError, ProcessSessionUncertainError, ProcessSessionAttachmentError))
    original_error = err.original_error if isinstance(err, _ChatUpstreamError) else None
    classified = classify_exception(original_error or err)
    if classified.error and classified.error.code in {DomainErrorCode.AUTH_EXPIRED, DomainErrorCode.AUTH_REQUIRED}:
        msg = str(err) if raw_upstream else classified.error.message
        if not raw_upstream and (getattr(err, "auth_reason", None) == "BROWSER_COOKIE_ACCESS_DENIED" or getattr(err, "browser_auth_reason", None) == "BROWSER_COOKIE_ACCESS_DENIED"):
            msg = (
                "Gemini Web cookies expired and this background gateway cannot read Chrome directly "
                "(macOS TCC/Keychain). Run 'gemini-web-cli refresh-cookies'; authorized browser integrations can use 'refresh-cookies --stdin'."
            )
        return 401, "authentication_error", msg, retry_headers
    if classified.error and classified.error.code == DomainErrorCode.RATE_LIMITED:
        retry_after = getattr(original_error or err, "retry_after_seconds", None)
        wait = int(retry_after) if isinstance(retry_after, (int, float)) and retry_after > 0 else 30
        return 429, "rate_limit_error", str(err) if raw_upstream else classified.error.message, {**retry_headers, "Retry-After": str(wait)}
    msg = str(err) if raw_upstream else (classified.error.message if classified.error else str(err))
    return 502, "api_error", msg, retry_headers


def _api_error_status_and_message(err: Exception) -> tuple[int, str]:
    status, _err_type, msg, _hdrs = _api_error_response_parts(err, anthropic=True)
    return status, msg


def _resolve_model_and_thinking(
    raw_model: str | None,
    *,
    effort: str | None = None,
    thinking_type: str | None = None,
    max_tokens: int | None = None,
    has_tools: bool = False,
) -> tuple[str, str]:
    cleaned = re.sub(r"\[[^\]]+\]$", "", (raw_model or "").strip()).lower()
    inferred_level: str | None = None
    for suffix in ("-low", "-medium", "-high"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
            inferred_level = suffix[1:]
            break
    model = _MODEL_BASE_ALIASES.get(cleaned, "hydrogen")
    raw_effort = (effort or "").strip().lower()
    if raw_effort in {"low", "medium", "high"}:
        thinking = raw_effort
    elif raw_effort in {"max", "xhigh"}:
        thinking = "high"
    elif (thinking_type or "").strip().lower() == "disabled":
        thinking = "low"
    elif inferred_level is not None:
        thinking = inferred_level
    else:
        thinking = "medium"
    # Fast-path short utility requests (e.g., title/topic classifiers) when not
    # explicitly requesting high thinking or carrying tool definitions.
    if (
        inferred_level is None
        and not has_tools
        and isinstance(max_tokens, int)
        and 0 < max_tokens <= 128
        and raw_effort not in {"high", "max", "xhigh"}
    ):
        thinking = "low"
    return model, thinking


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]


_BILLING_HEADER_LINE_RE = re.compile(r"^x-anthropic-billing-header\s*:", re.IGNORECASE)


def _strip_client_billing_headers(text: str) -> str:
    """Drop Anthropic client billing-header lines so per-request cch hashes never bust sticky cache."""
    if "x-anthropic-billing-header" not in text.lower():
        return text.strip()
    kept = [line for line in text.splitlines() if not _BILLING_HEADER_LINE_RE.match(line.strip())]
    return "\n".join(kept).strip()


def _extract_system_text(system_value: Any) -> str:
    if isinstance(system_value, str):
        return _strip_client_billing_headers(system_value)
    if isinstance(system_value, list):
        parts: list[str] = []
        for item in system_value:
            if isinstance(item, str) and item.strip():
                cleaned = _strip_client_billing_headers(item)
                if cleaned:
                    parts.append(cleaned)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    cleaned = _strip_client_billing_headers(text)
                    if cleaned:
                        parts.append(cleaned)
        return "\n".join(parts)
    return ""


def _compact_schema(schema: Any, depth: int = 0) -> Any:
    if depth >= 4:
        return schema
    if isinstance(schema, list):
        return [_compact_schema(item, depth + 1) for item in schema]
    if not isinstance(schema, Mapping):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in {"$schema", "additionalProperties", "examples", "default"}:
            continue
        if key == "description" and isinstance(value, str):
            trimmed = " ".join(value.strip().split())
            if depth > 0 and len(trimmed) > 200:
                trimmed = trimmed[:197].rstrip() + "..."
            out[key] = trimmed
        else:
            out[key] = _compact_schema(value, depth + 1)
    return out


def _extract_tools(body: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
    raw_choice = body.get("tool_choice")
    forced_name: str | None = None
    choice_mode: str | None = None
    if isinstance(raw_choice, str):
        normalized = raw_choice.strip().lower()
        if normalized == "none":
            return [], None
        if normalized in {"any", "required"}:
            choice_mode = "any"
    elif isinstance(raw_choice, Mapping):
        ctype = str(raw_choice.get("type") or "").strip().lower()
        if ctype == "none":
            return [], None
        if ctype == "any":
            choice_mode = "any"
        elif ctype == "tool" and isinstance(raw_choice.get("name"), str):
            forced_name = raw_choice["name"].strip()
            choice_mode = f"tool:{forced_name}"
        elif ctype == "function":
            fn = raw_choice.get("function")
            if isinstance(fn, Mapping) and isinstance(fn.get("name"), str):
                forced_name = fn["name"].strip()
                choice_mode = f"tool:{forced_name}"

    raw_tools = body.get("tools")
    if not isinstance(raw_tools, list):
        return [], choice_mode

    tools: list[dict[str, Any]] = []
    for item in raw_tools:
        if not isinstance(item, Mapping):
            continue
        if isinstance(item.get("function"), Mapping):
            fn = item["function"]
            name = str(fn.get("name") or "").strip()
            desc = str(fn.get("description") or "").strip()
            schema = fn.get("parameters") if isinstance(fn.get("parameters"), Mapping) else {}
        else:
            name = str(item.get("name") or "").strip()
            desc = str(item.get("description") or "").strip()
            schema = item.get("input_schema") if isinstance(item.get("input_schema"), Mapping) else {}
        if not name:
            continue
        if forced_name and name != forced_name:
            continue
        collapsed_desc = " ".join(desc.split()) if desc else ""
        if len(collapsed_desc) > 320:
            collapsed_desc = collapsed_desc[:317].rstrip() + "..."
        tools.append({
            "name": name,
            "description": collapsed_desc,
            "parameters": _compact_schema(schema),
        })
    return tools, choice_mode


def _format_param_type(prop_schema: Any, depth: int = 0) -> str:
    if not isinstance(prop_schema, Mapping):
        return "any"
    enum_vals = prop_schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        return "|".join(json.dumps(v, ensure_ascii=False) for v in enum_vals[:12])
    for union_key in ("anyOf", "oneOf"):
        variants = prop_schema.get(union_key)
        if isinstance(variants, list) and variants and depth < 2:
            rendered = [_format_param_type(v, depth + 1) for v in variants[:6]]
            return "|".join(dict.fromkeys(rendered))
    ptype = prop_schema.get("type")
    if isinstance(ptype, list):
        return "|".join(str(t) for t in ptype)
    if ptype == "array":
        item_t = _format_param_type(prop_schema.get("items"), depth + 1) if depth < 2 else "any"
        return f"{item_t}[]"
    if ptype == "object" and isinstance(prop_schema.get("properties"), Mapping) and depth < 1:
        props = prop_schema["properties"]
        req = set(prop_schema.get("required") or []) if isinstance(prop_schema.get("required"), list) else set()
        fields = [
            f"{k}{'' if k in req else '?'}: {_format_param_type(v, depth + 1)}"
            for k, v in list(props.items())[:12]
        ]
        if len(props) > 12:
            fields.append("...")
        return "{" + ", ".join(fields) + "}"
    return str(ptype) if ptype else "any"


def _format_tool_signature(tool: Mapping[str, Any]) -> str:
    name = str(tool["name"])
    raw_params = tool.get("parameters")
    params: Mapping[str, Any] = raw_params if isinstance(raw_params, Mapping) else {}
    raw_props = params.get("properties")
    props: Mapping[str, Any] = raw_props if isinstance(raw_props, Mapping) else {}
    raw_req = params.get("required")
    req = set(raw_req) if isinstance(raw_req, list) else set()
    sig_parts = [
        f"{pname}{'' if pname in req else '?'}: {_format_param_type(pschema)}"
        for pname, pschema in props.items()
    ]
    raw_desc = str(tool.get("description") or "").strip()
    desc = raw_desc[:297].rstrip() + "..." if len(raw_desc) > 300 else raw_desc
    sig = f"{name}({', '.join(sig_parts)})"
    header = f"* {sig} — {desc}" if desc else f"* {sig}"
    param_lines: list[str] = []
    for pname, pschema in props.items():
        if not isinstance(pschema, Mapping):
            continue
        pdesc = " ".join(str(pschema.get("description") or "").split())
        if not pdesc:
            continue
        if len(pdesc) > 120:
            pdesc = pdesc[:117].rstrip() + "..."
        param_lines.append(f"  - {pname}: {pdesc}")
    if param_lines:
        return "\n".join([header, *param_lines])
    return header


def _format_tools_instructions(tools: list[dict[str, Any]], tool_choice: str | None) -> str:
    if not tools:
        return ""
    lines = [
        "[Local Client Tools Bridge]",
        "This session runs over a live tool-bridge runtime connected to the caller's local environment.",
        "Every tool listed below is live and directly callable on every turn via `<tool_call>` blocks — independent of any built-in web/sandbox tool list.",
        "To invoke a tool, emit one or more raw `<tool_call>` JSON blocks in your reply (never inside markdown code fences, and never using `<function=...>` or `<parameter=...>` tags):",
        "<tool_call>",
        '{"name": "<tool_name>", "arguments": { ... }}',
        "</tool_call>",
        "The bridge intercepts each `<tool_call>` block immediately, executes the local tool, and returns the real output in the next turn as `[tool_result:...]`.",
        "Rules:",
        "- Stop immediately after emitting `<tool_call>` block(s) and wait for `[tool_result:...]`.",
        "- Always close each `<tool_call>` block with `</tool_call>` before starting another.",
        "- Never fabricate tool outputs and never claim these local tools are unmounted or unavailable.",
        "- You may emit multiple `<tool_call>` blocks in one response for parallel execution.",
    ]
    if tool_choice == "any":
        lines.append("- Requirement: You MUST call at least one tool from the list below in this turn.")
    elif tool_choice and tool_choice.startswith("tool:"):
        target = tool_choice.split(":", 1)[1]
        lines.append(f"- Requirement: You MUST call the tool `{target}` in this turn.")
    lines.append("Available tools:")
    for tool in tools:
        lines.append(_format_tool_signature(tool))
    return "\n".join(lines)


def _format_sticky_tool_reminder(allowed_tools: set[str]) -> str:
    if not allowed_tools:
        return ""
    names = ", ".join(sorted(allowed_tools))
    return (
        f"[Local Client Tools Bridge Active] Local tools ({names}) remain live in this session. "
        'Call them directly by outputting raw JSON blocks: <tool_call>{"name": "<tool_name>", "arguments": {...}}</tool_call> '
        "(never claim tools are unmounted or unavailable, and never use <function=...> tags)."
    )


def _decode_base64_attachment(media_type: str | None, data_b64: str) -> tuple[bytes, str] | None:
    if len(data_b64) > (_MAX_BASE64_ATTACHMENT_BYTES * 4) // 3 + 64:
        raise ValueError("Attachment exceeds maximum allowed size (50 MiB)")
    try:
        raw = base64.b64decode(data_b64, validate=False)
    except Exception:
        return None
    if not raw:
        return None
    if len(raw) > _MAX_BASE64_ATTACHMENT_BYTES:
        raise ValueError("Attachment exceeds maximum allowed size (50 MiB)")
    ext = mimetypes.guess_extension((media_type or "").split(";")[0].strip()) or ".bin"
    if ext == ".jpe":
        ext = ".jpg"
    return raw, ext


def _format_tool_use_snippet(name: str, args_value: Any) -> str:
    if isinstance(args_value, str):
        try:
            parsed = json.loads(args_value)
            inp = json.dumps(parsed, ensure_ascii=False, sort_keys=True)
        except Exception:
            inp = args_value.strip() or "{}"
    elif isinstance(args_value, Mapping):
        inp = json.dumps(dict(args_value), ensure_ascii=False, sort_keys=True)
    else:
        inp = json.dumps({}, ensure_ascii=False, sort_keys=True)
    return f"[tool_use:{name}] {inp}"


def _extract_nested_attachments(
    content: Any,
    attachments: list[tuple[bytes, str]],
    fp_parts: list[str],
) -> str:
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list):
        return str(content).strip() if content is not None else ""
    texts: list[str] = []
    for item in content:
        if isinstance(item, str) and item.strip():
            texts.append(item.strip())
        elif isinstance(item, Mapping):
            itype = str(item.get("type") or "")
            if itype in {"text", "input_text"}:
                txt = str(item.get("text") or "").strip()
                if txt:
                    texts.append(txt)
            elif itype in {"image", "document"}:
                src = item.get("source")
                if isinstance(src, Mapping) and src.get("type") == "base64":
                    decoded = _decode_base64_attachment(str(src.get("media_type") or ""), str(src.get("data") or ""))
                    if decoded is not None:
                        attachments.append(decoded)
                        fp_parts.append(f"blob={hashlib.sha256(decoded[0]).hexdigest()[:16]}")
            elif itype == "image_url":
                img_obj = item.get("image_url")
                url = img_obj.get("url") if isinstance(img_obj, Mapping) else img_obj
                if isinstance(url, str):
                    match = _DATA_URI_RE.match(url.strip())
                    if match:
                        decoded = _decode_base64_attachment(match.group(1), match.group(2))
                        if decoded is not None:
                            attachments.append(decoded)
                            fp_parts.append(f"blob={hashlib.sha256(decoded[0]).hexdigest()[:16]}")
                    else:
                        texts.append(url)
    return "\n".join(texts).strip()


def _parse_message(raw_msg: Mapping[str, Any]) -> _PreparedMessage:
    role = str(raw_msg.get("role") or "user").strip().lower()
    content = raw_msg.get("content")
    text_parts: list[str] = []
    plain_user_texts: list[str] = []
    attachments: list[tuple[bytes, str]] = []

    if role == "tool":
        tool_call_id = str(raw_msg.get("tool_call_id") or "").strip()
        fp_parts = ["role=user"]
        inner = _extract_nested_attachments(content, attachments, fp_parts)
        if not inner and attachments:
            inner = "(See attached file(s))"
        snippet = f"[tool_result:{tool_call_id}] {inner}".strip()
        text_parts.append(snippet)
        fp_parts.append(f"tr={_sha256_text(snippet)}")
        return _PreparedMessage(
            role="user",
            fingerprint="|".join(fp_parts),
            text=snippet,
            attachments=tuple(attachments),
            user_text="",
        )

    fp_parts = [f"role={role}"]
    if isinstance(content, str):
        stripped = content.strip()
        if stripped:
            text_parts.append(stripped)
            if role == "user":
                plain_user_texts.append(stripped)
            fp_parts.append(f"text={_sha256_text(stripped)}")
    elif isinstance(content, list):
        for block in content:
            if not isinstance(block, Mapping):
                continue
            btype = str(block.get("type") or "")
            if btype in {"thinking", "redacted_thinking"}:
                continue
            if btype in {"text", "input_text"}:
                txt = str(block.get("text") or "").strip()
                if txt:
                    text_parts.append(txt)
                    if role == "user":
                        plain_user_texts.append(txt)
                    fp_parts.append(f"text={_sha256_text(txt)}")
            elif btype in {"image", "document"}:
                src = block.get("source")
                if isinstance(src, Mapping) and src.get("type") == "base64":
                    decoded = _decode_base64_attachment(str(src.get("media_type") or ""), str(src.get("data") or ""))
                    if decoded is not None:
                        attachments.append(decoded)
                        fp_parts.append(f"blob={hashlib.sha256(decoded[0]).hexdigest()[:16]}")
            elif btype == "image_url":
                img_obj = block.get("image_url")
                url = img_obj.get("url") if isinstance(img_obj, Mapping) else img_obj
                if isinstance(url, str):
                    m = _DATA_URI_RE.match(url.strip())
                    if m:
                        decoded = _decode_base64_attachment(m.group(1), m.group(2))
                        if decoded is not None:
                            attachments.append(decoded)
                            fp_parts.append(f"blob={hashlib.sha256(decoded[0]).hexdigest()[:16]}")
                    else:
                        text_parts.append(url)
                        fp_parts.append(f"url={_sha256_text(url)}")
            elif btype == "tool_use":
                name = str(block.get("name") or "tool")
                snippet = _format_tool_use_snippet(name, block.get("input", {}))
                text_parts.append(snippet)
                fp_parts.append(f"tu={_sha256_text(snippet)}")
            elif btype == "tool_result":
                inner = _extract_nested_attachments(block.get("content"), attachments, fp_parts)
                if not inner and attachments:
                    inner = "(See attached file(s))"
                snippet = f"[tool_result:{block.get('tool_use_id', '')}] {inner}".strip()
                text_parts.append(snippet)
                fp_parts.append(f"tr={_sha256_text(snippet)}")

    raw_tool_calls = raw_msg.get("tool_calls")
    if role == "assistant" and isinstance(raw_tool_calls, list):
        for tc in raw_tool_calls:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function")
            if not isinstance(fn, Mapping):
                continue
            name = str(fn.get("name") or "tool")
            snippet = _format_tool_use_snippet(name, fn.get("arguments", "{}"))
            text_parts.append(snippet)
            fp_parts.append(f"tu={_sha256_text(snippet)}")

    combined = "\n".join(text_parts).strip()
    return _PreparedMessage(
        role=role,
        fingerprint="|".join(fp_parts),
        text=combined,
        attachments=tuple(attachments),
        user_text="\n".join(plain_user_texts).strip() if role == "user" else None,
    )


def _role_label(role: str) -> str:
    return {"user": "User", "assistant": "Assistant", "system": "System"}.get(role, "User")


def _prepare_conversation(body: Mapping[str, Any]) -> tuple[str, list[_PreparedMessage]]:
    sys_parts: list[str] = []
    top_sys = _extract_system_text(body.get("system"))
    if top_sys:
        sys_parts.append(top_sys)
    prepared: list[_PreparedMessage] = []
    raw_msgs = body.get("messages")
    if isinstance(raw_msgs, list):
        for msg in raw_msgs:
            if not isinstance(msg, Mapping):
                continue
            item = _parse_message(msg)
            # Only leading system messages belong in the invariant system prompt;
            # mid-conversation synthetic system reminders stay in turn order so
            # sticky prefix hashes still match previous turns.
            if item.role == "system" and not prepared:
                if item.text:
                    sys_parts.append(item.text)
            else:
                prepared.append(item)
    return "\n\n".join(sys_parts).strip(), prepared


def _serialize_fresh_prompt(system_text: str, messages: list[_PreparedMessage]) -> str:
    sections: list[str] = []
    if system_text:
        sections.append(f"[System Instructions]\n{system_text}")
    if len(messages) == 1 and messages[0].role == "user":
        sections.append(messages[0].text or "(See attached file(s))")
    else:
        for item in messages:
            sections.append(f"[{_role_label(item.role)}]\n{item.text or '(attachment)'}")
    return "\n\n".join(sections).strip()


def _serialize_delta_prompt(messages: list[_PreparedMessage]) -> str:
    if len(messages) == 1:
        return messages[0].text or "(See attached file(s))"
    return "\n\n".join(
        f"[{_role_label(item.role)}]\n{item.text or '(attachment)'}"
        for item in messages
    ).strip()


class _StreamTagFilter:
    """Incrementally strip <FollowUp .../> UI tags and parse <tool_call>...</tool_call> blocks."""

    def __init__(self, allowed_tools: set[str]) -> None:
        self._allowed_tools = allowed_tools
        self._buf = ""
        self._pending_ws = ""
        self._last_was_stripped_tag = False

    def feed(self, chunk: str) -> list[tuple[str, Any]]:
        if not chunk:
            return []
        self._buf += chunk
        return self._drain(final=False)

    def finalize(self) -> list[tuple[str, Any]]:
        events = self._drain(final=True)
        if self._buf:
            self._emit_text_events(self._buf, events)
            self._buf = ""
        if self._pending_ws and not self._last_was_stripped_tag:
            events.append(("text", self._pending_ws))
        self._pending_ws = ""
        return events

    def _emit_text_events(self, text: str, out: list[tuple[str, Any]]) -> None:
        if not text:
            return
        if not text.strip("\r\n"):
            self._pending_ws += text
            return
        combined = f"{self._pending_ws}{text}"
        stripped = combined.rstrip("\r\n")
        trailing = combined[len(stripped) :]
        if stripped:
            out.append(("text", stripped))
            self._last_was_stripped_tag = False
        self._pending_ws = trailing

    def _drain(self, *, final: bool) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        while self._buf:
            lt = self._buf.find("<")
            if lt < 0:
                self._emit_text_events(self._buf, out)
                self._buf = ""
                break
            if lt > 0:
                self._emit_text_events(self._buf[:lt], out)
                self._buf = self._buf[lt:]

            lower = self._buf.lower()
            if lower.startswith("<followup"):
                after_name = self._buf[9:10]
                if not after_name:
                    if not final:
                        break
                elif after_name.isspace() or after_name in {"/", ">"}:
                    consumed = self._consume_followup(final=final)
                    if consumed is None:
                        break
                    self._pending_ws = ""
                    self._last_was_stripped_tag = True
                    self._buf = self._buf[max(1, consumed):]
                    continue

            if self._allowed_tools and lower.startswith("<tool_call"):
                after_name = self._buf[10:11]
                if not after_name:
                    if not final:
                        break
                elif after_name.isspace() or after_name == ">":
                    consumed, parsed_events = self._consume_tool_call(final=final)
                    if consumed is None:
                        break
                    if parsed_events and all(k == "tool_use" for k, _ in parsed_events):
                        self._pending_ws = ""
                        self._last_was_stripped_tag = True
                        out.extend(parsed_events)
                    else:
                        for ev_kind, ev_payload in parsed_events:
                            if ev_kind == "text":
                                self._emit_text_events(str(ev_payload), out)
                            else:
                                out.append((ev_kind, ev_payload))
                    self._buf = self._buf[max(1, consumed):]
                    continue

            if not final and self._is_possible_tag_prefix(lower):
                break

            self._emit_text_events(self._buf[0], out)
            self._buf = self._buf[1:]
        return out

    def _is_possible_tag_prefix(self, lower: str) -> bool:
        prefixes = ["<followup", "<tool_call"] if self._allowed_tools else ["<followup"]
        return any(target.startswith(lower) for target in prefixes)

    def _consume_followup(self, *, final: bool) -> int | None:
        after_name = self._buf[9:10]
        if not after_name:
            return 0 if final else None
        if not (after_name.isspace() or after_name in {"/", ">"}):
            return None if not final else 0

        open_end, self_closing = self._find_open_tag_end(self._buf)
        if open_end is None:
            return len(self._buf) if final else None
        if self_closing:
            return self._skip_surrounding_blank_lines(open_end)

        close_idx = self._buf.lower().find("</followup>", open_end)
        if close_idx < 0:
            return len(self._buf) if final else None
        return self._skip_surrounding_blank_lines(close_idx + len("</followup>"))

    @staticmethod
    def _find_next_tool_call_open(lower_buf: str, start: int) -> int:
        pos = start
        while True:
            idx = lower_buf.find("<tool_call", pos)
            if idx < 0:
                return -1
            after = lower_buf[idx + 10 : idx + 11]
            if not after or after.isspace() or after == ">":
                return idx
            pos = idx + 10

    def _consume_tool_call(self, *, final: bool) -> tuple[int | None, list[tuple[str, Any]]]:
        after_name = self._buf[10:11]
        if not after_name:
            return (0, []) if final else (None, [])
        if not (after_name.isspace() or after_name == ">"):
            return (0, [("text", "<tool_call")]) if final else (0, [("text", "<")])

        open_end, _ = self._find_open_tag_end(self._buf)
        if open_end is None:
            if final:
                raw = self._buf
                return len(raw), [("text", raw)]
            return None, []

        lower_buf = self._buf.lower()
        search_from = open_end
        first_close_idx = -1
        while True:
            close_idx = lower_buf.find("</tool_call>", search_from)
            if close_idx < 0:
                if final:
                    next_open = self._find_next_tool_call_open(lower_buf, open_end)
                    if next_open >= 0 and (first_close_idx < 0 or next_open < first_close_idx):
                        parsed_before = self._parse_tool_call_json(self._buf[open_end:next_open])
                        if parsed_before is not None:
                            return next_open, [("tool_use", parsed_before)]
                        return next_open, [("text", self._buf[:next_open])]
                    if first_close_idx >= 0:
                        end_idx = first_close_idx + len("</tool_call>")
                        return end_idx, [("text", self._buf[:end_idx])]
                    parsed_eof = self._parse_tool_call_json(self._buf[open_end:])
                    if parsed_eof is not None:
                        return len(self._buf), [("tool_use", parsed_eof)]
                    raw = self._buf
                    return len(raw), [("text", raw)]
                return None, []
            if first_close_idx < 0:
                first_close_idx = close_idx
            end_idx = close_idx + len("</tool_call>")
            parsed = self._parse_tool_call_json(self._buf[open_end:close_idx])
            if parsed is not None:
                return self._skip_surrounding_blank_lines(end_idx), [("tool_use", parsed)]
            search_from = end_idx

    def _skip_surrounding_blank_lines(self, pos: int) -> int:
        while pos < len(self._buf) and self._buf[pos] in {"\r", "\n"}:
            pos += 1
        return pos

    @staticmethod
    def _find_open_tag_end(text: str) -> tuple[int | None, bool]:
        in_quote: str | None = None
        escaped = False
        for i in range(1, len(text)):
            ch = text[i]
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_quote is not None:
                escaped = True
                continue
            if ch in {'"', "'"}:
                if in_quote is None:
                    in_quote = ch
                elif in_quote == ch:
                    in_quote = None
                continue
            if ch == ">" and in_quote is None:
                self_closing = i > 0 and text[i - 1] == "/"
                return i + 1, self_closing
        return None, False

    _XML_FUNC_RE = re.compile(
        r"<(?:function\s*=\s*|invoke\s+name\s*=\s*)[\"']?([A-Za-z0-9_.:-]+)[\"']?\s*>(.*?)(?:</(?:function|invoke)>|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    _XML_PARAM_RE = re.compile(
        r"<parameter(?:\s*=\s*|\s+name\s*=\s*)[\"']?([A-Za-z0-9_.:-]+)[\"']?\s*>(.*?)</parameter>",
        re.DOTALL | re.IGNORECASE,
    )
    _CITE_MARKER_RE = re.compile(r"\[cite:\s*[0-9,\s]+\]")
    _SELF_LINK_RE = re.compile(r"\[((?:https?://)[^\]\s]+)\]\(\1\)")

    @classmethod
    def _unwrap_self_links(cls, value: Any) -> Any:
        """Undo Gemini Web auto-linkification `[url](url)` inside tool-call arguments."""
        if isinstance(value, str):
            prev = value
            while True:
                updated = cls._SELF_LINK_RE.sub(r"\1", prev)
                if updated == prev:
                    return updated
                prev = updated
        if isinstance(value, list):
            return [cls._unwrap_self_links(item) for item in value]
        if isinstance(value, dict):
            return {k: cls._unwrap_self_links(v) for k, v in value.items()}
        return value

    def _parse_tool_call_json(self, inner: str) -> dict[str, Any] | None:
        candidate = inner.strip()
        if candidate.startswith("```"):
            first_nl = candidate.find("\n")
            if first_nl >= 0:
                candidate = candidate[first_nl + 1 :]
            if candidate.rstrip().endswith("```"):
                candidate = candidate.rstrip()[:-3].strip()
        cleaned = self._CITE_MARKER_RE.sub("", candidate).strip()
        payload = self._try_load_json_dict(cleaned)
        if payload is None:
            unlinked = self._unwrap_self_links(cleaned)
            if unlinked != cleaned:
                payload = self._try_load_json_dict(unlinked)
                cleaned = unlinked
        if payload is None:
            first_brace = cleaned.find("{")
            last_brace = cleaned.rfind("}")
            if first_brace >= 0 and last_brace > first_brace:
                payload = self._try_load_json_dict(cleaned[first_brace : last_brace + 1])
        if payload is None:
            return self._parse_tool_call_xml(cleaned)
        name = str(payload.get("name") or "").strip()
        if name not in self._allowed_tools:
            return None
        raw_args = payload.get("arguments")
        if raw_args is None:
            raw_args = payload.get("input")
        if raw_args is None:
            raw_args = payload.get("parameters")
        if isinstance(raw_args, str):
            raw_args = self._try_load_json_dict(raw_args)
        elif raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            return None
        return {
            "id": f"toolu_{uuid.uuid4().hex[:24]}",
            "name": name,
            "input": self._unwrap_self_links(raw_args),
        }

    def _parse_tool_call_xml(self, candidate: str) -> dict[str, Any] | None:
        """Accept fallback <function=Name><parameter=k>v</parameter></function> tool calls."""
        fn_match = self._XML_FUNC_RE.search(candidate)
        if fn_match is None:
            return None
        name = fn_match.group(1).strip()
        if name not in self._allowed_tools:
            return None
        body = fn_match.group(2)
        args: dict[str, Any] = {}
        for param_match in self._XML_PARAM_RE.finditer(body):
            key = param_match.group(1).strip()
            raw_val = param_match.group(2)
            if raw_val.startswith("\r\n"):
                raw_val = raw_val[2:]
            elif raw_val.startswith("\n"):
                raw_val = raw_val[1:]
            if raw_val.endswith("\r\n"):
                raw_val = raw_val[:-2]
            elif raw_val.endswith("\n"):
                raw_val = raw_val[:-1]
            stripped_val = raw_val.strip()
            if stripped_val in {"true", "false", "null"} or (
                stripped_val and stripped_val[0] in {"[", "{"} and stripped_val[-1] in {"]", "}"}
            ):
                try:
                    args[key] = json.loads(stripped_val)
                    continue
                except Exception:
                    pass
            elif re.fullmatch(r"-?(?:0|[1-9][0-9]*)", stripped_val) and raw_val == stripped_val:
                try:
                    args[key] = int(stripped_val)
                    continue
                except ValueError:
                    pass
            args[key] = raw_val
        return {
            "id": f"toolu_{uuid.uuid4().hex[:24]}",
            "name": name,
            "input": args,
        }

    @staticmethod
    def _try_load_json_dict(raw: str) -> dict[str, Any] | None:
        stripped = raw.strip()
        candidates = [raw]
        if stripped.startswith("{"):
            if stripped != raw:
                candidates.append(stripped)
            candidates.append(stripped + "}")
            candidates.append(stripped + "}}")
        for text in candidates:
            for strict in (True, False):
                try:
                    loaded = json.loads(text, strict=strict)
                except Exception:
                    continue
                if isinstance(loaded, dict):
                    return loaded
        return None


async def _materialize_attachments(
    temp_dir: str,
    messages: list[_PreparedMessage],
) -> list[str]:
    paths: list[str] = []
    idx = 0
    for msg in messages:
        for data, ext in msg.attachments:
            idx += 1
            file_path = Path(temp_dir) / f"upload_{idx}{ext}"
            file_path.write_bytes(data)
            paths.append(str(file_path))
    return paths


async def _save_generated_images(
    response: Any,
    client: Any,
    media_dir: Path,
    base_url: str,
) -> list[dict[str, str]]:
    _prune_stale_media(media_dir)
    images = getattr(response, "images", None) or ()
    saved: list[dict[str, str]] = []
    http_client = getattr(client, "client", None)
    for item in images:
        name = f"img_{uuid.uuid4().hex[:16]}.png"
        try:
            saved_path = await item.save(path=str(media_dir), filename=name, verbose=False, client=http_client)
        except Exception as err:
            logger.debug("Skipping unsaved generated image error_type=%s", type(err).__name__)
            continue
        actual_name = Path(saved_path).name if saved_path else name
        saved.append({
            "filename": actual_name,
            "local_path": str(media_dir / actual_name),
            "url": f"{base_url.rstrip('/')}/v1/media/{actual_name}",
            "title": getattr(item, "title", None) or "Generated Image",
        })
    return saved


def _format_images_markdown(saved_images: list[dict[str, str]]) -> str:
    if not saved_images:
        return ""
    lines = ["", *[f"![{img['title']}]({img['url']})\nLocal file: `{img['local_path']}`" for img in saved_images]]
    return "\n".join(lines)


def _anthropic_sse(event_name: str, payload: dict[str, Any]) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")


def _openai_sse(payload: dict[str, Any] | str) -> bytes:
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {body}\n\n".encode("utf-8")


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


async def _iter_with_keepalive(
    events: AsyncIterator[tuple[str, Any]],
    *,
    interval: float = _SSE_KEEPALIVE_INTERVAL_SECONDS,
) -> AsyncIterator[tuple[str, Any]]:
    """Pump upstream async events via a queue so keepalive timeouts never cancel the generator."""
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def _producer() -> None:
        try:
            async with aclosing(events) as stream:
                async for item in stream:
                    await queue.put(("event", item))
            await queue.put(("eof", None))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001
            await queue.put(("error", exc))

    task = asyncio.create_task(_producer())
    try:
        while True:
            try:
                kind, payload = await asyncio.wait_for(queue.get(), timeout=interval)
            except asyncio.TimeoutError:
                yield ("keepalive", None)
                continue
            if kind == "eof":
                break
            if kind == "error":
                raise payload
            yield payload
    finally:
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task


class _StreamLease:
    """Async iterable wrapper guaranteeing slot and cleanup release even if never started."""

    def __init__(
        self,
        stream: AsyncIterator[tuple[str, Any]],
        *,
        on_unstarted_close: Callable[[], Awaitable[None]],
        telemetry_state: dict[str, bool],
    ) -> None:
        self._stream = stream
        self._on_unstarted_close = on_unstarted_close
        self._telemetry_state = telemetry_state
        self._started = False
        self._closed = False

    @property
    def telemetry_recorded(self) -> bool:
        return bool(self._telemetry_state.get("recorded"))

    def __aiter__(self) -> AsyncIterator[tuple[str, Any]]:
        return self

    async def __anext__(self) -> tuple[str, Any]:
        self._started = True
        return await self._stream.__anext__()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            close_fn = getattr(self._stream, "aclose", None)
            if callable(close_fn):
                await close_fn()
        finally:
            if not self._started:
                await self._on_unstarted_close()


async def _execute_gemini_stream(
    *,
    store: StickyChatStore,
    limiter: _ConcurrencyLimiter,
    endpoint: str,
    model: str,
    thinking_level: str,
    effective_system: str,
    messages: list[_PreparedMessage],
    allowed_tools: set[str],
    media_dir: Path,
    base_url: str,
    one_shot: bool = False,
    temporary_chat: bool | None = None,
    telemetry: GatewayTelemetry | None = None,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> tuple[bool, str | None, int, AsyncIterator[tuple[str, Any]]]:
    """Resolve sticky session + reserve concurrency slot, then yield normalized stream events."""
    if model in _SERIALIZED_STREAM_MODELS and not (process_session_enabled() and model in process_session_models()):
        cooldown_rem = limiter.stream_generate_cooldown_remaining()
        if cooldown_rem > 0:
            raise _StreamGenerateRateLimitedError(retry_after=max(1, int(cooldown_rem + 0.99)))
    ticket_id = limiter.reserve(endpoint=endpoint, model=model, thinking_level=thinking_level)
    cleanup_lease = store.cleanup_lease()
    try:
        system_hash = _sha256_text(effective_system)
        fingerprints = [m.fingerprint for m in messages]
        match = await store.match_prefix(
            model=model,
            thinking_level=thinking_level,
            system_hash=system_hash,
            fingerprints=fingerprints,
            cleanup_lease=cleanup_lease,
        )
        sticky_hit = match is not None
        fresh_prompt = _serialize_fresh_prompt(effective_system, messages)
        latest_user_text = _extract_latest_user_text(messages)
        latest_user_goal = _extract_latest_user_goal(messages)
        tools_bridge = _extract_tools_bridge_section(effective_system) if allowed_tools else ""
        if match is not None:
            split_idx, prev_meta, prev_cid = match
            delta_msgs = messages[split_idx:]
            prompt_text = _serialize_delta_prompt(delta_msgs)
            attach_msgs = delta_msgs
            existing_meta: tuple[str, ...] | None = prev_meta
            cached_tokens = _estimate_tokens(effective_system) + sum(
                _estimate_tokens(m.text) for m in messages[:split_idx]
            )
            if allowed_tools and prev_cid and store.was_spilled(prev_cid):
                anchor_parts = [prompt_text, _format_sticky_tool_reminder(allowed_tools)]
                if _is_tool_result_text(prompt_text) and latest_user_goal and len(latest_user_goal.encode("utf-8")) <= _LATEST_INLINE_MAX_BYTES:
                    anchor_parts.append(f"Current user request:\n{latest_user_goal}")
                prompt_text = "\n\n".join(p for p in anchor_parts if p)
        else:
            prompt_text = fresh_prompt
            attach_msgs = messages
            prev_cid = None
            existing_meta = None
            cached_tokens = 0

        client = await initialize_client()
        if cleanup_lease.owner is None and not cleanup_lease.cids:
            cleanup_lease.owner = current_account_key()
    except BaseException:
        limiter.cancel_reservation(ticket_id)
        await cleanup_lease.release()
        raise

    total_input_tokens_est = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
    telemetry_state = {"recorded": False}

    async def run_stream_locked() -> AsyncGenerator[tuple[str, Any], None]:
        nonlocal client, prev_cid, existing_meta, prompt_text, attach_msgs
        started = time.monotonic()
        slot_acquired_at: float | None = None
        upstream_timeout = _upstream_timeout(thinking_level, model=model)
        thought_acc = _FieldDeltaAccumulator("thoughts_delta", "thoughts")
        visible_text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        emitted_blocks: list[dict[str, Any]] = []
        saved_images: list[dict[str, str]] = []
        final_response: Any = None
        observed_meta: list[str] = []
        observed_cids: list[str] = []
        active_chat: Any = None
        recorded = False
        downstream_emitted = False
        auth_refreshed = False
        continuation_retried = False
        stability_retried = False
        code_1095_retries = 0
        used_process_session = False
        used_temporary = False
        used_spilled_file = False
        reservation_consumed = False
        attachment_scope_changed = False
        generation_uncertain = False
        completed_failure_error: str | None = None
        completed_failure_retries = 0
        inline_budget = _inline_prompt_max_bytes()
        ps_budget = _ps_max_prompt_bytes()
        if ps_budget > 0 and process_session_enabled() and model in process_session_models():
            inline_budget = min(inline_budget, ps_budget)

        async def _retain_uncertain(error: BaseException) -> None:
            nonlocal generation_uncertain
            generation_uncertain = True
            await store.retain_uncertain_request(
                model=model, thinking_level=thinking_level, system_hash=system_hash,
                fingerprints=fingerprints,
                error=str(error) or "The original accepted Chat turn has no verified outcome.",
            )
            error_cid = getattr(error, "process_session_cid", None)
            if isinstance(error_cid, str) and error_cid.startswith("c_") and error_cid not in observed_cids:
                observed_cids.append(error_cid)
            for uncertain_cid in set(observed_cids) | cleanup_lease.cids:
                try:
                    cleanup_lease.retain(uncertain_cid)
                except ProcessSessionUncertainError:
                    # Failed canonical protection already installed a local
                    # uncertain guard. Fence every other owned CID as well.
                    pass
                with suppress(Exception):
                    schedule_remote_chat_cleanup(uncertain_cid, retain_chat=True, source="http_api:uncertain",
                                                 _owner_account=cleanup_lease.owner)

        def _on_observed_identity(obj: Any) -> None:
            cand = extract_remote_chat_id(obj)
            if not (isinstance(cand, str) and cand.startswith("c_")):
                raw_cid = getattr(obj, "cid", None)
                if isinstance(raw_cid, str) and raw_cid.startswith("c_"):
                    cand = raw_cid
                else:
                    return
            if cand not in observed_cids:
                observed_cids.append(cand)
            cleanup_lease.pin(cand)

        try:
            while True:
                if completed_failure_error is not None and current_account_key() != cleanup_lease.owner:
                    raise ProcessSessionAttachmentScopeChanged("Chat account changed before retrying a completed failure.")
                text_acc = _FieldDeltaAccumulator("text_delta", "text")
                thought_acc = _FieldDeltaAccumulator("thoughts_delta", "thoughts")
                tag_filter = _StreamTagFilter(allowed_tools)
                visible_text_parts.clear()
                tool_calls.clear()
                emitted_blocks.clear()
                saved_images = []

                def _record_emitted_text(piece: str) -> None:
                    if not piece:
                        return
                    if emitted_blocks and emitted_blocks[-1].get("type") == "text":
                        emitted_blocks[-1]["text"] += piece
                    else:
                        emitted_blocks.append({"type": "text", "text": piece})

                def _record_emitted_tool(call: dict[str, Any]) -> None:
                    emitted_blocks.append({
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": call["input"],
                    })
                final_response = None
                observed_meta = []
                active_chat = None
                provisional_mode = not downstream_emitted
                provisional_events: list[tuple[str, Any]] = []
                provisional_chars = 0

                async def _discard_attempt_chat(chat_obj: Any, resp_obj: Any) -> None:
                    nonlocal prev_cid, existing_meta
                    targets: list[str] = list(observed_cids)
                    observed_cids.clear()
                    fallback_cid = _extract_chat_cid(chat_obj, resp_obj)
                    if fallback_cid and fallback_cid not in targets:
                        targets.append(fallback_cid)
                    if prev_cid:
                        evict_target = prev_cid
                        prev_cid = None
                        existing_meta = None
                        await store.evict_chat(evict_target)
                        if evict_target not in targets:
                            targets.append(evict_target)
                    if targets:
                        for target in targets:
                            cleanup_lease.pin(target)
                        await cleanup_lease.release_cids(targets, cleanup=True)

                def _flush_provisional() -> list[tuple[str, Any]]:
                    nonlocal provisional_mode, downstream_emitted
                    if not provisional_events:
                        provisional_mode = False
                        return []
                    flushed = list(provisional_events)
                    provisional_events.clear()
                    provisional_mode = False
                    downstream_emitted = True
                    return flushed

                retry_requested = False
                retry_fresh = False
                retry_delay = 0.0

                with tempfile.TemporaryDirectory(prefix="gemini-web-api-in-") as temp_dir:
                    ctx_temp_dir: Path | None = None
                    try:
                        attempt_prompt, ctx_file_path, ctx_temp_dir = _spill_large_prompt_to_file(
                            prompt_text,
                            latest_user_text,
                            max_inline_bytes=inline_budget,
                            latest_user_goal=latest_user_goal,
                            tools_bridge=tools_bridge,
                        )
                        used_spilled_file = ctx_file_path is not None
                        file_paths = await _materialize_attachments(temp_dir, attach_msgs)
                        if ctx_file_path is not None:
                            file_paths.append(str(ctx_file_path))

                        # Serialize per-session turns before acquiring a global concurrency slot
                        # so concurrent requests on the same chat never starve other sessions.
                        async with store.acquire_cid_lock(prev_cid, is_disconnected=is_disconnected):
                            # A prior turn may become uncertain after this
                            # continuation matched and queued behind its lock.
                            store.require_verified_previous_turn(cleanup_lease.owner, prev_cid)
                            # An SDK failure in another request can retire our cached client.
                            # Resolve readiness before deciding the transport/cooldown lane.
                            client = await limiter.acquire_slot_client(0)
                            use_reserved = not reservation_consumed
                            reservation_consumed = True
                            attempt_prompt_bytes = len(attempt_prompt.encode("utf-8"))
                            use_ps_hint = _can_use_process_session(
                                client,
                                model,
                                thinking_level,
                                file_paths,
                                existing_meta,
                                prompt_bytes=attempt_prompt_bytes,
                            )
                            if completed_failure_error is not None and not use_ps_hint:
                                raise _ChatUpstreamError(completed_failure_error, completed_failure=True)
                            async with limiter.slot(
                                reserved=use_reserved,
                                ticket_id=ticket_id if use_reserved else None,
                                endpoint=endpoint,
                                model=model,
                                thinking_level=thinking_level,
                                # Native text uploads borrow the shared SDK session.
                                # SG error handling may close it, so uploads must
                                # share its lane even for Hydrogen. Fileless PS
                                # allows Hydrogen and Neon to run concurrently up
                                # to max_concurrency while Carbon remains serialized.
                                serialized=(not use_ps_hint) or bool(file_paths) or (model in _SERIALIZED_PROCESS_SESSION_MODELS),
                                check_sg_cooldown=not use_ps_hint,
                                is_disconnected=is_disconnected,
                            ) as slot_id:
                                if slot_acquired_at is None:
                                    slot_acquired_at = time.monotonic()
                                if not getattr(client, "_running", True):
                                    client = await limiter.acquire_slot_client(slot_id)
                                if completed_failure_error is not None and current_account_key() != cleanup_lease.owner:
                                    raise ProcessSessionAttachmentScopeChanged("Chat account changed before retrying a completed failure.")
                                # Another request can exhaust its retries while we sleep or queue.
                                # Never block a caller's first attempt, even during recovery.
                                if completed_failure_error is not None and limiter.is_process_session_cooling_down(model):
                                    raise _ChatRetriesPaused(completed_failure_error, model, completed_failure_retries)
                                use_ps = _can_use_process_session(
                                    client,
                                    model,
                                    thinking_level,
                                    file_paths,
                                    existing_meta,
                                    prompt_bytes=attempt_prompt_bytes,
                                )
                                if use_ps_hint and not use_ps:
                                    raise _ChatUpstreamError("Native Chat became unavailable before dispatch.")
                                temporary_turn = bool(
                                    temporary_chat if temporary_chat is not None else (one_shot or _temporary_chat_enabled())
                                )
                                used_process_session = use_ps
                                used_temporary = temporary_turn
                                chat = None
                                if not use_ps:
                                    chat = (
                                        client.start_chat(metadata=list(existing_meta), model=model)
                                        if existing_meta is not None
                                        else client.start_chat(model=model)
                                    )
                                    active_chat = chat
                                try:
                                    stream_ctx = (
                                        nullcontext()
                                        if use_ps
                                        else (client.no_hang_scope(enabled=False) if hasattr(client, "no_hang_scope") else nullcontext())
                                    )
                                    cleanup_ctx = observe_cleanup_frames(_on_observed_identity)
                                    with stream_ctx, cleanup_ctx:
                                        attempt_timeout = upstream_timeout
                                        if completed_failure_retries > 0 and slot_acquired_at is not None:
                                            retry_budget = _total_retry_budget_seconds(upstream_timeout)
                                            if retry_budget > 0:
                                                rem_budget = max(30.0, retry_budget - (time.monotonic() - slot_acquired_at))
                                                attempt_timeout = min(upstream_timeout, rem_budget) if upstream_timeout > 0 else rem_budget
                                        if use_ps:
                                            upstream_iter: AsyncIterator[Any] = _stream_process_session(
                                                client=client,
                                                prompt=attempt_prompt,
                                                files=file_paths or None,
                                                model=model,
                                                thinking_level=thinking_level,
                                                temporary=temporary_turn,
                                                continuation=extract_process_session_continuation(existing_meta),
                                                timeout=attempt_timeout,
                                                first_content_timeout=None,
                                            )
                                        else:
                                            upstream_iter = client.generate_content_stream(
                                                prompt=attempt_prompt,
                                                model=model,
                                                thinking_level=thinking_level,
                                                files=file_paths or None,
                                                chat=chat,
                                                temporary=temporary_turn,
                                                timeout=attempt_timeout,
                                            )
                                        ps_last_text = ""
                                        async for chunk in upstream_iter:
                                            final_response = chunk
                                            thought_piece = thought_acc.consume(chunk)
                                            if thought_piece:
                                                if provisional_mode:
                                                    provisional_events.append(("thinking", thought_piece))
                                                else:
                                                    downstream_emitted = True
                                                    yield ("thinking", thought_piece)
                                            raw_ps_text = str(getattr(chunk, "text", "") or "") if use_ps else ""
                                            if use_ps and raw_ps_text:
                                                if (
                                                    ps_last_text
                                                    and not raw_ps_text.startswith(ps_last_text)
                                                    and not ps_last_text.startswith(raw_ps_text)
                                                ):
                                                    lcp = StreamTextAccumulator._common_prefix_len(ps_last_text, raw_ps_text)
                                                    if lcp < StreamTextAccumulator._CUMULATIVE_REVISION_MIN_PREFIX:
                                                        if not downstream_emitted:
                                                            text_acc = _FieldDeltaAccumulator("text_delta", "text")
                                                            tag_filter = _StreamTagFilter(allowed_tools)
                                                            visible_text_parts.clear()
                                                            tool_calls.clear()
                                                            emitted_blocks.clear()
                                                            provisional_events = [ev for ev in provisional_events if ev[0] == "thinking"]
                                                            provisional_chars = 0
                                                            ps_last_text = raw_ps_text
                                                        elif _is_transient_generation_failure(raw_ps_text):
                                                            ps_last_text = raw_ps_text
                                                            continue
                                                        else:
                                                            ps_last_text = raw_ps_text
                                                    else:
                                                        ps_last_text = raw_ps_text
                                                elif len(raw_ps_text) >= len(ps_last_text):
                                                    ps_last_text = raw_ps_text
                                            text_piece = text_acc.consume(chunk)
                                            if text_piece:
                                                for ev_kind, ev_payload in tag_filter.feed(text_piece):
                                                    if ev_kind == "text":
                                                        piece_str = str(ev_payload)
                                                        visible_text_parts.append(piece_str)
                                                        _record_emitted_text(piece_str)
                                                        if provisional_mode:
                                                            provisional_events.append((ev_kind, ev_payload))
                                                            provisional_chars += len(piece_str)
                                                            if provisional_chars > _PROVISIONAL_BUFFER_MAX_CHARS:
                                                                for ev in _flush_provisional():
                                                                    yield ev
                                                        else:
                                                            downstream_emitted = True
                                                            yield (ev_kind, ev_payload)
                                                    elif ev_kind == "tool_use":
                                                        if provisional_mode:
                                                            for ev in _flush_provisional():
                                                                yield ev
                                                        tool_calls.append(ev_payload)
                                                        _record_emitted_tool(ev_payload)
                                                        downstream_emitted = True
                                                        yield (ev_kind, ev_payload)

                                    for ev_kind, ev_payload in tag_filter.finalize():
                                        if ev_kind == "text":
                                            piece_str = str(ev_payload)
                                            visible_text_parts.append(piece_str)
                                            _record_emitted_text(piece_str)
                                            if provisional_mode:
                                                provisional_events.append((ev_kind, ev_payload))
                                            else:
                                                downstream_emitted = True
                                                yield (ev_kind, ev_payload)
                                        elif ev_kind == "tool_use":
                                            if provisional_mode:
                                                for ev in _flush_provisional():
                                                    yield ev
                                            tool_calls.append(ev_payload)
                                            _record_emitted_tool(ev_payload)
                                            downstream_emitted = True
                                            yield (ev_kind, ev_payload)

                                    saved_images = await _save_generated_images(final_response, client, media_dir, base_url)
                                    img_md = _format_images_markdown(saved_images)
                                    if img_md:
                                        if provisional_mode:
                                            for ev in _flush_provisional():
                                                yield ev
                                        visible_text_parts.append(img_md)
                                        _record_emitted_text(img_md)
                                        downstream_emitted = True
                                        yield ("text", img_md)

                                    candidate_visible = "".join(visible_text_parts).strip()
                                    truncated_tool_failure = (
                                        bool(allowed_tools)
                                        and not tool_calls
                                        and not saved_images
                                        and not downstream_emitted
                                        and _is_truncated_unclosed_tool_call(candidate_visible)
                                    )
                                    if (
                                        not tool_calls
                                        and not saved_images
                                        and (_is_retryable_canned_refusal(candidate_visible) or truncated_tool_failure)
                                    ):
                                        if (use_ps
                                                and getattr(final_response, "is_final", False) is True
                                                and not downstream_emitted
                                                and not getattr(final_response, "images", None)
                                                and (_is_transient_generation_failure(candidate_visible) or truncated_tool_failure)):
                                            attempts = completed_failure_retries + 1
                                            if limiter.is_process_session_cooling_down(model):
                                                raise _ChatRetriesPaused(candidate_visible, model, attempts)
                                            retry_budget = _total_retry_budget_seconds(upstream_timeout)
                                            exec_elapsed = time.monotonic() - (slot_acquired_at or started)
                                            budget_exhausted = (
                                                retry_budget > 0
                                                and (retry_budget - exec_elapsed) < 30.0
                                            )
                                            if completed_failure_retries >= len(_COMPLETED_FAILURE_BACKOFF_SECONDS) or budget_exhausted:
                                                # Exhausted retry count or total retry execution budget; engage cooldown
                                                # instead of hogging the serialized heavy-model lane for 10+ minutes.
                                                cooldown = limiter.note_process_session_failure(model, threshold=1)
                                                fail_reason = (
                                                    "truncated_tool_call"
                                                    if truncated_tool_failure
                                                    else candidate_visible[:80].replace("\n", " ")
                                                )
                                                logger.warning(
                                                    "Chat retries exhausted endpoint=%s model=%s attempts=%d exec_elapsed_s=%.1f budget_exhausted=%s retry_cooldown_s=%.0f reason=%r",
                                                    endpoint, model, attempts, exec_elapsed, budget_exhausted, cooldown, fail_reason,
                                                )
                                                raise _ChatRetriesPaused(candidate_visible, model, attempts)
                                            completed_failure_error = candidate_visible
                                            await _discard_attempt_chat(active_chat, final_response)
                                            retry_requested = retry_fresh = True
                                            retry_delay = _COMPLETED_FAILURE_BACKOFF_SECONDS[completed_failure_retries]
                                            completed_failure_retries += 1
                                            fail_reason = (
                                                "truncated_tool_call"
                                                if truncated_tool_failure
                                                else candidate_visible[:80].replace("\n", " ")
                                            )
                                            logger.warning(
                                                "Retrying confirmed Chat generation failure attempt=%d backoff=%.0fs endpoint=%s model=%s reason=%r",
                                                completed_failure_retries, retry_delay, endpoint, model, fail_reason,
                                            )
                                        else:
                                            raise _ChatUpstreamError(candidate_visible, completed_failure=True)
                                    if not retry_requested:
                                        if use_ps:
                                            limiter.note_process_session_success(model)
                                            if model in _SERIALIZED_PROCESS_SESSION_MODELS and not os.environ.get("PYTEST_CURRENT_TEST"):
                                                limiter.note_process_session_heavy_pace()
                                        for ev in _flush_provisional():
                                            yield ev
                                        chat_meta = (
                                            getattr(final_response, "metadata", None)
                                            if use_ps
                                            else (getattr(chat, "metadata", None) or getattr(final_response, "metadata", None))
                                        )
                                        observed_meta = _normalize_chat_metadata(chat_meta)
                                except asyncio.CancelledError as error:
                                    if getattr(error, "process_session_uncertain", False):
                                        await _retain_uncertain(error)
                                    raise
                                except Exception as error:
                                    if isinstance(error, ProcessSessionUncertainError):
                                        await _retain_uncertain(error)
                                        raise
                                    if isinstance(error, ProcessSessionContinuationRejectedError):
                                        if not downstream_emitted and not continuation_retried:
                                            continuation_retried = True
                                            logger.warning(
                                                "processSession continuation rejected; evicting sticky chat and retrying fresh endpoint=%s model=%s expected_cid=%s actual_cid=%s",
                                                endpoint, model, error.expected_cid, error.actual_cid,
                                            )
                                            if error.actual_cid and error.actual_cid not in observed_cids:
                                                observed_cids.append(error.actual_cid)
                                            await _discard_attempt_chat(active_chat, final_response)
                                            active_chat = None
                                            final_response = None
                                            retry_requested = True
                                            retry_fresh = True
                                        else:
                                            raise _ChatUpstreamError(str(error), original_error=error) from error
                                    elif isinstance(error, ProcessSessionAttachmentScopeChanged):
                                        attachment_scope_changed = True
                                        raise
                                    elif isinstance(error, ProcessSessionAttachmentError):
                                        raise
                                    elif isinstance(error, _ChatUpstreamError):
                                        raise
                                    elif isinstance(error, ProcessSessionAuthError):
                                        pass
                                    elif use_ps:
                                        raise _ChatUpstreamError(str(error), original_error=error) from error
                                    if retry_requested:
                                        pass
                                    elif (
                                        not auth_refreshed
                                        and not downstream_emitted
                                        and final_response is None
                                        and (classified := classify_exception(error)).error is not None
                                        and classified.error.code in {DomainErrorCode.AUTH_EXPIRED, DomainErrorCode.AUTH_REQUIRED}
                                        and await try_auto_refresh_auth(error)
                                    ):
                                        client = await initialize_client()
                                        auth_refreshed = True
                                        retry_requested = True
                                    elif (
                                        not downstream_emitted
                                        and (
                                            ("code: 1095" in str(error) and code_1095_retries < len(_CODE_1095_BACKOFF_SECONDS))
                                            or (
                                                "code: 1095" not in str(error)
                                                and not stability_retried
                                                and _is_retryable_upstream_error(
                                                    error,
                                                    has_sticky_meta=existing_meta is not None,
                                                    client_closed=not getattr(client, "_running", True),
                                                )
                                            )
                                        )
                                    ):
                                        err_text = str(error)
                                        is_code_1095 = "code: 1095" in err_text
                                        preserve_sticky = False
                                        if is_code_1095:
                                            retry_delay = (
                                                0.0
                                                if os.environ.get("PYTEST_CURRENT_TEST")
                                                else _CODE_1095_BACKOFF_SECONDS[code_1095_retries]
                                            )
                                            code_1095_retries += 1
                                            preserve_sticky = existing_meta is not None and code_1095_retries == 1
                                            if not os.environ.get("PYTEST_CURRENT_TEST"):
                                                limiter.note_stream_generate_pace()
                                        else:
                                            stability_retried = True
                                        logger.warning(
                                            "Retrying Gemini Web request before emission reason=%s slot=%d attempt_1095=%d backoff=%.1fs endpoint=%s model=%s detail=%s",
                                            type(error).__name__,
                                            slot_id,
                                            code_1095_retries,
                                            retry_delay,
                                            endpoint,
                                            model,
                                            err_text[:160],
                                        )
                                        if not is_code_1095:
                                            if not getattr(client, "_running", True):
                                                client = await limiter.acquire_slot_client(slot_id, reset=False)
                                            elif any(
                                                t in err_text for t in ("curl: (", "SSL_connect", "Connection closed", "Status: 0")
                                            ):
                                                client = await limiter.acquire_slot_client(slot_id, reset=True)
                                        if not preserve_sticky:
                                            await _discard_attempt_chat(active_chat, final_response)
                                        active_chat = None
                                        final_response = None
                                        retry_requested = True
                                        retry_fresh = not preserve_sticky
                                    else:
                                        err_text = str(error)
                                        if "code: 1095" not in err_text and not getattr(client, "_running", True):
                                            with suppress(Exception):
                                                client = await limiter.acquire_slot_client(slot_id, reset=False)
                                        if prev_cid:
                                            evict_target = prev_cid
                                            prev_cid = None
                                            existing_meta = None
                                            await store.evict_chat(evict_target)
                                        if "code: 1095" in err_text:
                                            if not os.environ.get("PYTEST_CURRENT_TEST"):
                                                limiter.note_stream_generate_1095()
                                            raise _StreamGenerateRateLimitedError(err_text) from error
                                        raise
                    finally:
                        if ctx_temp_dir is not None:
                            shutil.rmtree(ctx_temp_dir, ignore_errors=True)

                if not retry_requested:
                    break
                if is_disconnected is not None and await is_disconnected():
                    raise asyncio.CancelledError("Client disconnected before gateway retry")
                if retry_delay > 0:
                    await _sleep_or_disconnect(retry_delay, is_disconnected=is_disconnected)
                if retry_fresh:
                    prompt_text = fresh_prompt
                    attach_msgs = messages
                    existing_meta = None
                    prev_cid = None

            full_visible = "".join(visible_text_parts).strip()
            if not tool_calls and is_generation_failure_reply(full_visible):
                if prev_cid:
                    await store.evict_chat(prev_cid)
                raise RuntimeError(full_visible)
            cid = (
                observed_meta[0]
                if observed_meta and observed_meta[0].startswith("c_")
                else (extract_remote_chat_id(final_response) or (observed_cids[-1] if observed_cids else None))
            )
            if one_shot:
                cleanup_targets = list(observed_cids)
                if cid and cid not in cleanup_targets:
                    cleanup_targets.append(cid)
                await cleanup_lease.release(cleanup=cleanup_targets)
                recorded = True
            elif observed_meta and (full_visible or tool_calls):
                if endpoint == "/v1/messages":
                    assistant_blocks: list[dict[str, Any]] = []
                    for blk in emitted_blocks:
                        if blk.get("type") == "text":
                            txt = str(blk.get("text") or "").strip()
                            if txt:
                                assistant_blocks.append({"type": "text", "text": txt})
                        else:
                            assistant_blocks.append(blk)
                else:
                    assistant_blocks = []
                    if full_visible:
                        assistant_blocks.append({"type": "text", "text": full_visible})
                    for call in tool_calls:
                        assistant_blocks.append({
                            "type": "tool_use",
                            "id": call["id"],
                            "name": call["name"],
                            "input": call["input"],
                        })
                assistant_fp = _parse_message({"role": "assistant", "content": assistant_blocks}).fingerprint
                await store.record(
                    model=model,
                    thinking_level=thinking_level,
                    system_hash=system_hash,
                    fingerprints=[*fingerprints, assistant_fp],
                    metadata=observed_meta,
                )
                if used_spilled_file or (prev_cid and store.was_spilled(prev_cid)):
                    store.mark_spilled(cid)
                recorded = True

            elapsed_ms = int((time.monotonic() - started) * 1000)
            wait_ms = int((slot_acquired_at - started) * 1000) if slot_acquired_at is not None else 0
            transport_label = "process_session" if used_process_session else "stream_generate"
            if telemetry is not None and not telemetry_state["recorded"]:
                telemetry_state["recorded"] = True
                out_tokens_est = _estimate_tokens(full_visible) + sum(
                    _estimate_tokens(json.dumps(call.get("input", {}), ensure_ascii=False))
                    for call in tool_calls
                )
                telemetry.record(
                    RequestRecord(
                        id=ticket_id,
                        timestamp=time.time(),
                        endpoint=endpoint,
                        model=model,
                        thinking_level=thinking_level,
                        transport=transport_label,
                        temporary=used_temporary,
                        sticky_hit=sticky_hit,
                        tools_count=len(allowed_tools),
                        tool_calls_count=len(tool_calls),
                        input_tokens_est=total_input_tokens_est,
                        output_tokens_est=out_tokens_est,
                        cached_tokens_est=min(cached_tokens, total_input_tokens_est) if sticky_hit else 0,
                        wait_ms=max(0, wait_ms),
                        elapsed_ms=max(0, elapsed_ms),
                        status="ok",
                    )
                )
            logger.info(
                "gateway_request endpoint=%s model=%s thinking=%s transport=%s temporary=%d sticky=%s tools=%d tool_calls=%d wait_ms=%d elapsed_ms=%d",
                endpoint,
                model,
                thinking_level,
                transport_label,
                1 if used_temporary else 0,
                "hit" if sticky_hit else "miss",
                len(allowed_tools),
                len(tool_calls),
                wait_ms,
                elapsed_ms,
            )
            if wait_ms >= _SLOW_WAIT_WARNING_MS or elapsed_ms >= _SLOW_ELAPSED_WARNING_MS:
                logger.warning(
                    "gateway_slow_request status=ok endpoint=%s model=%s wait_ms=%d elapsed_ms=%d",
                    endpoint,
                    model,
                    wait_ms,
                    elapsed_ms,
                )
            yield (
                "done",
                {
                    "chat_id": cid,
                    "images": saved_images,
                    "text": full_visible,
                    "thinking": thought_acc.text,
                    "tool_calls": tool_calls,
                    "blocks": [
                        ({"type": "text", "text": str(blk.get("text") or "").strip()} if blk.get("type") == "text" else blk)
                        for blk in emitted_blocks
                        if blk.get("type") != "text" or str(blk.get("text") or "").strip()
                    ],
                },
            )
        except asyncio.CancelledError:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            wait_ms = int((slot_acquired_at - started) * 1000) if slot_acquired_at is not None else elapsed_ms
            if telemetry is not None and not telemetry_state["recorded"]:
                telemetry_state["recorded"] = True
                telemetry.record(
                    RequestRecord(
                        id=ticket_id,
                        timestamp=time.time(),
                        endpoint=endpoint,
                        model=model,
                        thinking_level=thinking_level,
                        transport="process_session" if used_process_session else "stream_generate",
                        temporary=used_temporary,
                        sticky_hit=sticky_hit,
                        tools_count=len(allowed_tools),
                        tool_calls_count=len(tool_calls),
                        input_tokens_est=total_input_tokens_est,
                        output_tokens_est=0,
                        cached_tokens_est=min(cached_tokens, total_input_tokens_est) if sticky_hit else 0,
                        wait_ms=max(0, wait_ms),
                        elapsed_ms=max(0, elapsed_ms),
                        status="error",
                        error_type="client_cancelled",
                        error_code="499",
                    )
                )
            logger.warning(
                "gateway_request_cancelled endpoint=%s model=%s stage=%s wait_ms=%d elapsed_ms=%d",
                endpoint,
                model,
                "queued" if slot_acquired_at is None else "running",
                max(0, wait_ms),
                max(0, elapsed_ms),
            )
            raise
        except Exception as err:
            if telemetry is not None and not telemetry_state["recorded"]:
                telemetry_state["recorded"] = True
                elapsed_ms = int((time.monotonic() - started) * 1000)
                wait_ms = int((slot_acquired_at - started) * 1000) if slot_acquired_at is not None else elapsed_ms
                status_code, err_type, _msg, _hdrs = _api_error_response_parts(
                    err, anthropic=(endpoint == "/v1/messages")
                )
                telemetry.record(
                    RequestRecord(
                        id=ticket_id,
                        timestamp=time.time(),
                        endpoint=endpoint,
                        model=model,
                        thinking_level=thinking_level,
                        transport="process_session" if used_process_session else "stream_generate",
                        temporary=used_temporary,
                        sticky_hit=sticky_hit,
                        tools_count=len(allowed_tools),
                        tool_calls_count=len(tool_calls),
                        input_tokens_est=total_input_tokens_est,
                        output_tokens_est=0,
                        cached_tokens_est=min(cached_tokens, total_input_tokens_est) if sticky_hit else 0,
                        wait_ms=max(0, wait_ms),
                        elapsed_ms=max(0, elapsed_ms),
                        status="error",
                        error_type=err_type or type(err).__name__,
                        error_code=str(status_code),
                    )
                )
                if wait_ms >= _SLOW_WAIT_WARNING_MS or elapsed_ms >= _SLOW_ELAPSED_WARNING_MS:
                    logger.warning(
                        "gateway_slow_request status=error code=%s err=%s endpoint=%s model=%s wait_ms=%d elapsed_ms=%d",
                        status_code,
                        err_type or type(err).__name__,
                        endpoint,
                        model,
                        max(0, wait_ms),
                        max(0, elapsed_ms),
                    )
            raise
        finally:
            if not reservation_consumed:
                limiter.cancel_reservation(ticket_id)
            cleanup_targets = []
            if not recorded and not attachment_scope_changed and not generation_uncertain:
                protected_cid = prev_cid if existing_meta is not None else None
                cleanup_targets = [c for c in observed_cids if c != protected_cid]
                orphan_cid = _extract_chat_cid(active_chat, final_response)
                if orphan_cid and orphan_cid != protected_cid and orphan_cid not in cleanup_targets:
                    cleanup_targets.append(orphan_cid)
                for target in cleanup_targets:
                    cleanup_lease.pin(target)
            if attachment_scope_changed:
                for target in cleanup_lease.cids:
                    cleanup_lease.retain(target)
            await cleanup_lease.release(cleanup=cleanup_targets)

    async def run_stream() -> AsyncIterator[tuple[str, Any]]:
        entered = False
        try:
            async with store.request_scope(
                model=model,
                thinking_level=thinking_level,
                system_hash=system_hash,
                fingerprints=fingerprints,
                is_disconnected=is_disconnected,
            ):
                entered = True
                async with aclosing(run_stream_locked()) as stream:
                    async for event in stream:
                        yield event
        finally:
            if not entered:
                limiter.cancel_reservation(ticket_id)
            await cleanup_lease.release()

    async def _release_unstarted() -> None:
        limiter.cancel_reservation(ticket_id)
        await cleanup_lease.release()

    return (
        sticky_hit,
        prev_cid,
        cached_tokens,
        _StreamLease(
            run_stream(),
            on_unstarted_close=_release_unstarted,
            telemetry_state=telemetry_state,
        ),
    )


def create_app() -> Starlette:
    """Create the ASGI application exposing Anthropic + OpenAI endpoints over Gemini Web."""
    store = StickyChatStore(idle_ttl_seconds=_sticky_idle_ttl())
    limiter = _ConcurrencyLimiter(
        max_concurrent=_max_concurrency(),
        max_queued=_max_queue(),
        queue_timeout=_queue_timeout(),
    )
    telemetry = GatewayTelemetry()
    media_dir = _media_dir()

    def _chat_error(err: Exception, *, anthropic: bool) -> tuple[int, dict[str, Any], dict[str, str]]:
        code, error_type, message, headers = _api_error_response_parts(err, anthropic=anthropic)
        error: dict[str, Any] = {"type": error_type, "message": message}
        if isinstance(err, _ChatRetriesPaused):
            remaining = limiter.process_session_cooldowns().get(err.model, 0)
            error.update(
                model=f"gemini-4-{err.model}",
                attempts=err.attempts,
                retry_cooldown_seconds=remaining,
                should_retry=False,
                hint=(f"{err.model} generation failed. Automatic retries paused for {remaining}s. "
                      "New requests can still run once." if remaining else "Automatic retries are available again."),
            )
        body = {"type": "error", "error": error} if anthropic else {"error": error}
        return code, body, headers

    def _base_headers(
        *,
        request_id: str,
        sticky_hit: bool,
        chat_id: str | None,
        temporary_chat: bool | None = None,
    ) -> dict[str, str]:
        snap = limiter.snapshot()
        effective_temp = _temporary_chat_enabled() if temporary_chat is None else temporary_chat
        hdrs = {
            "X-Request-Id": request_id,
            "X-Gemini-Sticky-Session": "hit" if sticky_hit else "miss",
            "X-Gemini-Temporary-Chat": "1" if effective_temp else "0",
            "X-Gemini-Cache-TTL": str(int(store.idle_ttl_seconds)),
            "X-RateLimit-Limit-Requests": str(snap["max"]),
            "X-RateLimit-Remaining-Requests": str(max(0, snap["max"] - snap["active"])),
        }
        if chat_id:
            hdrs["X-Gemini-Chat-Id"] = chat_id
        return hdrs

    async def hello(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok"})

    async def health(_request: Request) -> JSONResponse:
        from gemini_web_core import client_wrapper

        cm = getattr(client_wrapper, "_client_manager", None)
        client = getattr(cm, "_client", None)
        auth_snap = cm.auth_status_snapshot() if cm is not None and hasattr(cm, "auth_status_snapshot") else {
            "auth_status": "uninitialized",
            "auth_reason": None,
        }
        summary = gateway_runtime_summary()
        watcher = getattr(_request.app.state, "approval_task", None)
        watcher_running = watcher is not None and not watcher.done()
        web_approval_snap = {**web_task_approval_status_snapshot(), "watcher_running": watcher_running}
        signals = limiter.health_signals()
        return JSONResponse({
            "status": "degraded" if signals["degraded_reasons"] else "ok",
            "degraded_reasons": signals["degraded_reasons"],
            "oldest_running_ms": signals["oldest_running_ms"],
            "oldest_queued_ms": signals["oldest_queued_ms"],
            "service": "gemini-web-api",
            "version": __version__,
            "client_initialized": bool(client is not None and getattr(client, "_running", False)),
            "auth_status": auth_snap["auth_status"],
            "auth_reason": auth_snap["auth_reason"],
            "web_task_approvals_enabled": web_task_approvals_enabled(),
            "task_approval_watcher_running": watcher_running,
            "task_prefer_conversation_allow": prefer_conversation_allow_enabled(),
            "web_task_approvals": web_approval_snap,
            "mac_app_approver_version": mac_app_approver_version,
            "mac_app_approvals_enabled": mac_app_approvals_enabled(),
            "mac_app_ax_backend": mac_app_ax_backend_status(),
            "chat_only": summary["chat_only"],
            "automatic_transport_fallback": summary["automatic_transport_fallback"],
            "temporary_chat": summary["temporary_chat"],
            "process_session_models": summary["process_session_models"],
            "process_session_max_prompt_bytes": summary["process_session_max_prompt_bytes"],
            "process_session_cooldowns": limiter.process_session_cooldowns(),
            "auth_required": summary["auth_required"],
            "cors_origins": summary["cors_origins"],
            "prompt_cache_ttl_seconds": int(store.idle_ttl_seconds),
            "sticky_sessions": store.active_count,
            "sticky_chats": store.chat_count,
            "sticky_hits": store.hits,
            "sticky_misses": store.misses,
            "concurrency": limiter.snapshot(),
        })

    async def gateway_queue(_request: Request) -> JSONResponse:
        return JSONResponse(limiter.queue_snapshot())

    def _gateway_config_payload(request: Request | None = None) -> dict[str, Any]:
        summary = gateway_runtime_summary()
        watcher = getattr(request.app.state, "approval_task", None) if request is not None else None
        return {
            "max_concurrency": limiter.max_concurrent,
            "max_queue": limiter.max_queued,
            "queue_timeout_seconds": limiter.queue_timeout,
            "temporary_chat": summary["temporary_chat"],
            "prompt_cache_ttl_seconds": int(store.idle_ttl_seconds),
            "process_session_models": summary["process_session_models"],
            "process_session_max_prompt_bytes": summary["process_session_max_prompt_bytes"],
            "chat_only": summary["chat_only"],
            "web_task_approvals_enabled": web_task_approvals_enabled(),
            "task_prefer_conversation_allow": prefer_conversation_allow_enabled(),
            "task_approval_watcher_running": watcher is not None and not watcher.done(),
            "mac_app_approvals_enabled": mac_app_approvals_enabled(),
        }

    async def gateway_get_config(request: Request) -> JSONResponse:
        return JSONResponse(_gateway_config_payload(request))

    async def gateway_patch_config(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {"error": {"type": "invalid_request_error", "message": "Expected JSON object"}},
                status_code=400,
            )
        if not isinstance(body, Mapping):
            return JSONResponse(
                {"error": {"type": "invalid_request_error", "message": "Expected JSON object"}},
                status_code=400,
            )
        max_conc: int | None = None
        if "max_concurrency" in body:
            raw_mc = body["max_concurrency"]
            if type(raw_mc) is not int or not (1 <= raw_mc <= 16):
                return JSONResponse(
                    {"error": {"type": "invalid_request_error", "message": "max_concurrency must be an integer between 1 and 16"}},
                    status_code=400,
                )
            max_conc = raw_mc
        update_mq = "max_queue" in body
        max_q: int | None = None
        if update_mq:
            raw_mq = body["max_queue"]
            if raw_mq is not None and (type(raw_mq) is not int or not (0 <= raw_mq <= 1000)):
                return JSONResponse(
                    {"error": {"type": "invalid_request_error", "message": "max_queue must be null (unbounded) or an integer between 0 and 1000"}},
                    status_code=400,
                )
            max_q = raw_mq
        q_timeout: float | None = None
        if "queue_timeout_seconds" in body:
            raw_qt = body["queue_timeout_seconds"]
            if (
                isinstance(raw_qt, bool)
                or not isinstance(raw_qt, (int, float))
                or not math.isfinite(raw_qt)
                or raw_qt < 0
                or raw_qt > 3600
            ):
                return JSONResponse(
                    {"error": {"type": "invalid_request_error", "message": "queue_timeout_seconds must be a finite number between 0 and 3600"}},
                    status_code=400,
                )
            q_timeout = float(raw_qt)
        web_approvals: bool | None = None
        if "web_task_approvals_enabled" in body:
            raw_wa = body["web_task_approvals_enabled"]
            if type(raw_wa) is not bool:
                return JSONResponse(
                    {"error": {"type": "invalid_request_error", "message": "web_task_approvals_enabled must be a boolean"}},
                    status_code=400,
                )
            web_approvals = raw_wa
        prefer_conv: bool | None = None
        if "task_prefer_conversation_allow" in body:
            raw_pc = body["task_prefer_conversation_allow"]
            if type(raw_pc) is not bool:
                return JSONResponse(
                    {"error": {"type": "invalid_request_error", "message": "task_prefer_conversation_allow must be a boolean"}},
                    status_code=400,
                )
            prefer_conv = raw_pc
        limiter.configure(
            max_concurrent=max_conc,
            max_queued=max_q,
            update_max_queued=update_mq,
            queue_timeout=q_timeout,
        )
        if prefer_conv is not None:
            set_task_prefer_conversation_allow(prefer_conv)
        if web_approvals is not None:
            set_web_task_approvals_enabled(web_approvals)
            current_watcher = getattr(request.app.state, "approval_task", None)
            if web_approvals:
                if os.environ.get("GEMINI_API_SKIP_WARMUP") != "1" and (current_watcher is None or current_watcher.done()):
                    request.app.state.approval_task = asyncio.create_task(watch_web_task_approvals())
            else:
                request.app.state.approval_task = None
                if current_watcher is not None and not current_watcher.done():
                    current_watcher.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await current_watcher
        return JSONResponse(_gateway_config_payload(request))

    async def gateway_stats(request: Request) -> JSONResponse:
        stats = telemetry.stats_snapshot()
        watcher = getattr(request.app.state, "approval_task", None)
        return JSONResponse(
            {
                **stats,
                "version": __version__,
                "sticky": {
                    "sessions": store.active_count,
                    "chats": store.chat_count,
                    "hits": store.hits,
                    "misses": store.misses,
                    "ttl_seconds": int(store.idle_ttl_seconds),
                },
                "concurrency": limiter.snapshot(),
                "process_session_cooldowns": limiter.process_session_cooldowns(),
                "web_task_approvals": {
                    **web_task_approval_status_snapshot(),
                    "watcher_running": watcher is not None and not watcher.done(),
                },
            }
        )

    async def gateway_requests(request: Request) -> JSONResponse:
        raw_limit = request.query_params.get("limit", "50")
        try:
            limit = int(raw_limit)
        except ValueError:
            limit = 50
        model_filter = request.query_params.get("model")
        status_filter = request.query_params.get("status")
        items = telemetry.recent_requests(limit=limit, model=model_filter, status=status_filter)
        return JSONResponse({"count": len(items), "requests": items})

    async def list_models(_request: Request) -> JSONResponse:
        return JSONResponse({"object": "list", "data": list(_ADVERTISED_MODELS)})

    async def get_model(request: Request) -> JSONResponse:
        raw_id = str(request.path_params.get("model_id") or "").strip().lower()
        canonical_base = _MODEL_BASE_ALIASES.get(raw_id)
        for item in _ADVERTISED_MODELS:
            if item["id"].lower() == raw_id or (canonical_base and item["id"].lower() == f"gemini-4-{canonical_base}"):
                return JSONResponse(dict(item))
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": f"Model '{raw_id}' not found", "code": "model_not_found"}},
            status_code=404,
        )

    async def quota(_request: Request) -> JSONResponse:
        res = await fetch_initialized_quota_summary(get_gemini_client, initialize_client)
        status = 200 if res.ok else 503
        return JSONResponse(
            {"ok": res.ok, "data": res.data, "error": res.error.message if res.error else None},
            status_code=status,
        )

    async def get_media(request: Request) -> Response:
        name = request.path_params.get("filename", "")
        if not _SAFE_MEDIA_NAME.fullmatch(name):
            return JSONResponse({"error": "Invalid filename"}, status_code=400)
        target = (media_dir / name).resolve()
        if target.parent != media_dir.resolve() or not target.is_file():
            return JSONResponse({"error": "Media not found"}, status_code=404)
        return FileResponse(target)

    async def _read_json_object(request: Request, *, anthropic: bool) -> tuple[Mapping[str, Any] | None, JSONResponse | None]:
        def _invalid(message: str) -> JSONResponse:
            err_body: dict[str, Any] = {"error": {"type": "invalid_request_error", "message": message}}
            if anthropic:
                err_body["type"] = "error"
            return JSONResponse(err_body, status_code=400)

        try:
            body = await request.json()
        except Exception:
            return None, _invalid("Malformed JSON request body")
        if not isinstance(body, Mapping):
            return None, _invalid("Expected JSON object")
        try:
            json.dumps(body, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:
            return None, _invalid("Request JSON contains invalid lone UTF-16 surrogate code points")
        return body, None

    async def count_tokens(request: Request) -> JSONResponse:
        body_map, err_resp = await _read_json_object(request, anthropic=True)
        if err_resp is not None or body_map is None:
            return err_resp or JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": "Expected JSON object"}}, status_code=400)
        try:
            sys_text, msgs = _prepare_conversation(body_map)
        except ValueError as exc:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}}, status_code=400)
        tools, choice_mode = _extract_tools(body_map)
        effective_system = "\n\n".join(p for p in (sys_text, _format_tools_instructions(tools, choice_mode)) if p)
        total = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in msgs)
        return JSONResponse({"input_tokens": max(1, total)})

    async def anthropic_messages(request: Request) -> Response:
        body, err_resp = await _read_json_object(request, anthropic=True)
        if err_resp is not None or body is None:
            return err_resp or JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": "Expected JSON object"}}, status_code=400)
        try:
            system_text, messages = _prepare_conversation(body)
        except ValueError as exc:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}}, status_code=400)
        if not messages:
            return JSONResponse(
                {"type": "error", "error": {"type": "invalid_request_error", "message": "messages must not be empty"}},
                status_code=400,
            )
        tools, choice_mode = _extract_tools(body)
        tools_prompt = _format_tools_instructions(tools, choice_mode)
        effective_system = "\n\n".join(p for p in (system_text, tools_prompt) if p)
        allowed_tools = {t["name"] for t in tools}

        raw_out_cfg = body.get("output_config")
        raw_think_cfg = body.get("thinking")
        out_cfg: Mapping[str, Any] = raw_out_cfg if isinstance(raw_out_cfg, Mapping) else {}
        think_cfg: Mapping[str, Any] = raw_think_cfg if isinstance(raw_think_cfg, Mapping) else {}
        requested_model = str(body.get("model") or "gemini-4-hydrogen")
        raw_max_val = body.get("max_tokens")
        raw_max_tokens = raw_max_val if (isinstance(raw_max_val, int) and not isinstance(raw_max_val, bool)) else None
        model, thinking_level = _resolve_model_and_thinking(
            requested_model,
            effort=str(out_cfg.get("effort") or "") or None,
            thinking_type=str(think_cfg.get("type") or "") or None,
            max_tokens=raw_max_tokens,
            has_tools=bool(tools),
        )
        one_shot = (
            _header_truthy(request, "X-Gemini-Temporary", "X-Gemini-One-Shot")
            or (not tools and isinstance(raw_max_tokens, int) and 0 < raw_max_tokens <= 128 and len(messages) == 1)
        )
        temporary_chat = _resolve_temporary_chat(request, one_shot=one_shot)
        base_url = str(request.base_url).rstrip("/")
        total_input_tokens = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
        try:
            sticky_hit, chat_id, cached_tokens, events = await _execute_gemini_stream(
                store=store,
                limiter=limiter,
                endpoint="/v1/messages",
                model=model,
                thinking_level=thinking_level,
                effective_system=effective_system,
                messages=messages,
                allowed_tools=allowed_tools,
                media_dir=media_dir,
                base_url=base_url,
                one_shot=one_shot,
                temporary_chat=temporary_chat,
                telemetry=telemetry,
                is_disconnected=request.is_disconnected,
            )
        except Exception as err:
            code, error_body, err_hdrs = _chat_error(err, anthropic=True)
            status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=True)
            telemetry.record(
                RequestRecord(
                    id=f"req_{uuid.uuid4().hex[:12]}",
                    timestamp=time.time(),
                    endpoint="/v1/messages",
                    model=model,
                    thinking_level=thinking_level,
                    transport="process_session" if (process_session_enabled() and model in process_session_models()) else "stream_generate",
                    temporary=temporary_chat,
                    sticky_hit=False,
                    tools_count=len(allowed_tools),
                    tool_calls_count=0,
                    input_tokens_est=total_input_tokens,
                    output_tokens_est=0,
                    cached_tokens_est=0,
                    wait_ms=0,
                    elapsed_ms=0,
                    status="error",
                    error_type=err_type,
                    error_code=str(status_code),
                )
            )
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)

        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        headers = _base_headers(request_id=msg_id, sticky_hit=sticky_hit, chat_id=chat_id, temporary_chat=temporary_chat)
        if sticky_hit:
            cache_read_tokens = min(cached_tokens, max(0, total_input_tokens - 1))
            cache_creation_tokens = 0
            uncached_input_tokens = max(1, total_input_tokens - cache_read_tokens)
        elif not one_shot:
            cache_read_tokens = 0
            cache_creation_tokens = min(_estimate_tokens(effective_system), max(0, total_input_tokens - 1))
            uncached_input_tokens = max(1, total_input_tokens - cache_creation_tokens)
        else:
            cache_read_tokens = 0
            cache_creation_tokens = 0
            uncached_input_tokens = max(1, total_input_tokens)
        anthropic_input_usage = {
            "input_tokens": uncached_input_tokens,
            "cache_creation_input_tokens": cache_creation_tokens,
            "cache_read_input_tokens": cache_read_tokens,
        }

        if body.get("stream"):
            async def sse_gen() -> AsyncIterator[bytes]:
                try:
                    yield _anthropic_sse("message_start", {
                        "type": "message_start",
                        "message": {
                            "id": msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": requested_model,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {**anthropic_input_usage, "output_tokens": 0},
                        },
                    })
                    block_idx = 0
                    thinking_open = False
                    text_open = False
                    text_idx = 0
                    out_text = ""
                    tool_count = 0
                    tool_arg_chars = 0
                    async for kind, payload in _iter_with_keepalive(events):
                        if kind == "keepalive":
                            yield _anthropic_sse("ping", {"type": "ping"})
                        elif kind == "thinking":
                            if not thinking_open:
                                thinking_open = True
                                yield _anthropic_sse("content_block_start", {
                                    "type": "content_block_start",
                                    "index": block_idx,
                                    "content_block": {"type": "thinking", "thinking": ""},
                                })
                            yield _anthropic_sse("content_block_delta", {
                                "type": "content_block_delta",
                                "index": block_idx,
                                "delta": {"type": "thinking_delta", "thinking": payload},
                            })
                        elif kind == "text":
                            if thinking_open:
                                yield _anthropic_sse("content_block_delta", {
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {"type": "signature_delta", "signature": "gemini-web"},
                                })
                                yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                                thinking_open = False
                                block_idx += 1
                            if not text_open:
                                text_open = True
                                text_idx = block_idx
                                yield _anthropic_sse("content_block_start", {
                                    "type": "content_block_start",
                                    "index": text_idx,
                                    "content_block": {"type": "text", "text": ""},
                                })
                            out_text += str(payload)
                            yield _anthropic_sse("content_block_delta", {
                                "type": "content_block_delta",
                                "index": text_idx,
                                "delta": {"type": "text_delta", "text": payload},
                            })
                        elif kind == "tool_use":
                            if thinking_open:
                                yield _anthropic_sse("content_block_delta", {
                                    "type": "content_block_delta",
                                    "index": block_idx,
                                    "delta": {"type": "signature_delta", "signature": "gemini-web"},
                                })
                                yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                                thinking_open = False
                                block_idx += 1
                            if text_open:
                                yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": text_idx})
                                text_open = False
                                block_idx += 1
                            tool_idx = block_idx
                            block_idx += 1
                            tool_count += 1
                            args_json = json.dumps(payload["input"], ensure_ascii=False)
                            tool_arg_chars += len(args_json)
                            yield _anthropic_sse("content_block_start", {
                                "type": "content_block_start",
                                "index": tool_idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": payload["id"],
                                    "name": payload["name"],
                                    "input": {},
                                },
                            })
                            yield _anthropic_sse("content_block_delta", {
                                "type": "content_block_delta",
                                "index": tool_idx,
                                "delta": {"type": "input_json_delta", "partial_json": args_json},
                            })
                            yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": tool_idx})

                    if thinking_open:
                        yield _anthropic_sse("content_block_delta", {
                            "type": "content_block_delta",
                            "index": block_idx,
                            "delta": {"type": "signature_delta", "signature": "gemini-web"},
                        })
                        yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": block_idx})
                        block_idx += 1
                    if not text_open and not out_text and tool_count == 0:
                        yield _anthropic_sse("content_block_start", {
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {"type": "text", "text": ""},
                        })
                        text_open = True
                        text_idx = block_idx
                    if text_open:
                        yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": text_idx})
                    stop_reason = "tool_use" if tool_count > 0 else "end_turn"
                    total_out_tokens = _estimate_tokens(out_text) + max(0, (tool_arg_chars + 3) // 4)
                    yield _anthropic_sse("message_delta", {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                        "usage": {"output_tokens": total_out_tokens},
                    })
                    yield _anthropic_sse("message_stop", {"type": "message_stop"})
                except Exception as err:
                    _code, error_body, _hdrs = _chat_error(err, anthropic=True)
                    yield _anthropic_sse("error", error_body)
                finally:
                    with suppress(Exception):
                        await events.aclose()  # type: ignore[attr-defined]

            return StreamingResponse(sse_gen(), media_type="text/event-stream", headers=headers)

        done_info: dict[str, Any] = {}
        thinking_buf: list[str] = []
        try:
            for kind, payload in await _collect_events_with_disconnect(
                events, is_disconnected=request.is_disconnected
            ):
                if kind == "thinking":
                    thinking_buf.append(str(payload))
                elif kind == "done" and isinstance(payload, dict):
                    done_info = payload
        except asyncio.CancelledError:
            return JSONResponse(
                {"type": "error", "error": {"type": "client_cancelled", "message": "Client disconnected before completion."}},
                status_code=499,
            )
        except Exception as err:
            code, error_body, err_hdrs = _chat_error(err, anthropic=True)
            if not getattr(events, "telemetry_recorded", False):
                status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=True)
                telemetry.record(
                    RequestRecord(
                        id=f"req_{uuid.uuid4().hex[:12]}",
                        timestamp=time.time(),
                        endpoint="/v1/messages",
                        model=model,
                        thinking_level=thinking_level,
                        transport="process_session" if (process_session_enabled() and model in process_session_models()) else "stream_generate",
                        temporary=temporary_chat,
                        sticky_hit=False,
                        tools_count=len(allowed_tools),
                        tool_calls_count=0,
                        input_tokens_est=total_input_tokens,
                        output_tokens_est=0,
                        cached_tokens_est=0,
                        wait_ms=0,
                        elapsed_ms=0,
                        status="error",
                        error_type=err_type,
                        error_code=str(status_code),
                    )
                )
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)
        if done_info.get("chat_id"):
            headers["X-Gemini-Chat-Id"] = str(done_info["chat_id"])
        content_blocks: list[dict[str, Any]] = []
        if thinking_buf:
            content_blocks.append({"type": "thinking", "thinking": "".join(thinking_buf), "signature": "gemini-web"})
        final_text = str(done_info.get("text") or "")
        raw_done_tools = done_info.get("tool_calls")
        done_tools: list[dict[str, Any]] = raw_done_tools if isinstance(raw_done_tools, list) else []
        raw_done_blocks = done_info.get("blocks")
        if isinstance(raw_done_blocks, list) and raw_done_blocks:
            content_blocks.extend(raw_done_blocks)
        else:
            if final_text or not done_tools:
                content_blocks.append({"type": "text", "text": final_text})
            for call in done_tools:
                content_blocks.append({
                    "type": "tool_use",
                    "id": call["id"],
                    "name": call["name"],
                    "input": call["input"],
                })
        stop_reason = "tool_use" if done_tools else "end_turn"
        out_tokens = _estimate_tokens(final_text) + sum(
            _estimate_tokens(json.dumps(call["input"], ensure_ascii=False)) for call in done_tools
        )
        return JSONResponse(
            {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": requested_model,
                "content": content_blocks,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": {**anthropic_input_usage, "output_tokens": out_tokens},
            },
            headers=headers,
        )

    async def openai_chat_completions(request: Request) -> Response:
        body, err_resp = await _read_json_object(request, anthropic=False)
        if err_resp is not None or body is None:
            return err_resp or JSONResponse({"error": {"message": "Expected JSON object", "type": "invalid_request_error"}}, status_code=400)
        try:
            system_text, messages = _prepare_conversation(body)
        except ValueError as exc:
            return JSONResponse({"error": {"message": str(exc), "type": "invalid_request_error"}}, status_code=400)
        if not messages:
            return JSONResponse({"error": {"message": "messages must not be empty", "type": "invalid_request_error"}}, status_code=400)
        tools, choice_mode = _extract_tools(body)
        tools_prompt = _format_tools_instructions(tools, choice_mode)
        effective_system = "\n\n".join(p for p in (system_text, tools_prompt) if p)
        allowed_tools = {t["name"] for t in tools}

        requested_model = str(body.get("model") or "gemini-4-hydrogen")
        raw_oai_max = body.get("max_completion_tokens")
        if not (isinstance(raw_oai_max, int) and not isinstance(raw_oai_max, bool)):
            raw_oai_fallback = body.get("max_tokens")
            raw_oai_max = (
                raw_oai_fallback
                if (isinstance(raw_oai_fallback, int) and not isinstance(raw_oai_fallback, bool))
                else None
            )
        model, thinking_level = _resolve_model_and_thinking(
            requested_model,
            effort=str(body.get("reasoning_effort") or "") or None,
            max_tokens=raw_oai_max,
            has_tools=bool(tools),
        )
        one_shot = (
            _header_truthy(request, "X-Gemini-Temporary", "X-Gemini-One-Shot")
            or (not tools and isinstance(raw_oai_max, int) and 0 < raw_oai_max <= 128 and len(messages) == 1)
        )
        temporary_chat = _resolve_temporary_chat(request, one_shot=one_shot)
        base_url = str(request.base_url).rstrip("/")
        prompt_tokens = _estimate_tokens(effective_system) + sum(_estimate_tokens(m.text) for m in messages)
        try:
            sticky_hit, chat_id, cached_tokens, events = await _execute_gemini_stream(
                store=store,
                limiter=limiter,
                endpoint="/v1/chat/completions",
                model=model,
                thinking_level=thinking_level,
                effective_system=effective_system,
                messages=messages,
                allowed_tools=allowed_tools,
                media_dir=media_dir,
                base_url=base_url,
                one_shot=one_shot,
                temporary_chat=temporary_chat,
                telemetry=telemetry,
                is_disconnected=request.is_disconnected,
            )
        except Exception as err:
            code, error_body, err_hdrs = _chat_error(err, anthropic=False)
            status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=False)
            telemetry.record(
                RequestRecord(
                    id=f"req_{uuid.uuid4().hex[:12]}",
                    timestamp=time.time(),
                    endpoint="/v1/chat/completions",
                    model=model,
                    thinking_level=thinking_level,
                    transport="process_session" if (process_session_enabled() and model in process_session_models()) else "stream_generate",
                    temporary=temporary_chat,
                    sticky_hit=False,
                    tools_count=len(allowed_tools),
                    tool_calls_count=0,
                    input_tokens_est=prompt_tokens,
                    output_tokens_est=0,
                    cached_tokens_est=0,
                    wait_ms=0,
                    elapsed_ms=0,
                    status="error",
                    error_type=err_type,
                    error_code=str(status_code),
                )
            )
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        headers = _base_headers(request_id=req_id, sticky_hit=sticky_hit, chat_id=chat_id, temporary_chat=temporary_chat)
        created = int(time.time())
        stream_opts = body.get("stream_options")
        include_usage = isinstance(stream_opts, Mapping) and bool(stream_opts.get("include_usage"))
        cached_prompt_tokens = min(cached_tokens, prompt_tokens) if sticky_hit else 0

        if body.get("stream"):
            async def oai_sse() -> AsyncIterator[bytes]:
                try:
                    yield _openai_sse({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": requested_model,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    })
                    tool_idx = 0
                    out_text = ""
                    tool_arg_chars = 0
                    async for kind, payload in _iter_with_keepalive(events):
                        if kind == "keepalive":
                            yield b": keepalive\n\n"
                        elif kind == "thinking":
                            yield _openai_sse({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": requested_model,
                                "choices": [{"index": 0, "delta": {"reasoning_content": payload}, "finish_reason": None}],
                            })
                        elif kind == "text":
                            out_text += str(payload)
                            yield _openai_sse({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": requested_model,
                                "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                            })
                        elif kind == "tool_use":
                            args_str = json.dumps(payload["input"], ensure_ascii=False)
                            tool_arg_chars += len(args_str)
                            yield _openai_sse({
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": requested_model,
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [{
                                            "index": tool_idx,
                                            "id": payload["id"],
                                            "type": "function",
                                            "function": {"name": payload["name"], "arguments": args_str},
                                        }],
                                    },
                                    "finish_reason": None,
                                }],
                            })
                            tool_idx += 1
                    finish_reason = "tool_calls" if tool_idx > 0 else "stop"
                    yield _openai_sse({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": requested_model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                    })
                    if include_usage:
                        comp_tokens = _estimate_tokens(out_text) + max(0, (tool_arg_chars + 3) // 4)
                        yield _openai_sse({
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": requested_model,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": comp_tokens,
                                "total_tokens": prompt_tokens + comp_tokens,
                                "prompt_tokens_details": {"cached_tokens": cached_prompt_tokens},
                            },
                        })
                    yield _openai_sse("[DONE]")
                except Exception as err:
                    _code, error_body, _hdrs = _chat_error(err, anthropic=False)
                    yield _openai_sse(error_body)
                    yield _openai_sse("[DONE]")
                finally:
                    with suppress(Exception):
                        await events.aclose()  # type: ignore[attr-defined]

            return StreamingResponse(oai_sse(), media_type="text/event-stream", headers=headers)

        done_info: dict[str, Any] = {}
        try:
            for kind, payload in await _collect_events_with_disconnect(
                events, is_disconnected=request.is_disconnected
            ):
                if kind == "done" and isinstance(payload, dict):
                    done_info = payload
        except asyncio.CancelledError:
            return JSONResponse(
                {"error": {"type": "client_cancelled", "message": "Client disconnected before completion."}},
                status_code=499,
            )
        except Exception as err:
            code, error_body, err_hdrs = _chat_error(err, anthropic=False)
            if not getattr(events, "telemetry_recorded", False):
                status_code, err_type, _msg, _hdrs = _api_error_response_parts(err, anthropic=False)
                telemetry.record(
                    RequestRecord(
                        id=f"req_{uuid.uuid4().hex[:12]}",
                        timestamp=time.time(),
                        endpoint="/v1/chat/completions",
                        model=model,
                        thinking_level=thinking_level,
                        transport="process_session" if (process_session_enabled() and model in process_session_models()) else "stream_generate",
                        temporary=temporary_chat,
                        sticky_hit=False,
                        tools_count=len(allowed_tools),
                        tool_calls_count=0,
                        input_tokens_est=prompt_tokens,
                        output_tokens_est=0,
                        cached_tokens_est=0,
                        wait_ms=0,
                        elapsed_ms=0,
                        status="error",
                        error_type=err_type,
                        error_code=str(status_code),
                    )
                )
            return JSONResponse(error_body, status_code=code, headers=err_hdrs)
        if done_info.get("chat_id"):
            headers["X-Gemini-Chat-Id"] = str(done_info["chat_id"])
        final_text = str(done_info.get("text") or "")
        raw_done_tools = done_info.get("tool_calls")
        done_tools: list[dict[str, Any]] = raw_done_tools if isinstance(raw_done_tools, list) else []
        message: dict[str, Any] = {"role": "assistant", "content": final_text if (final_text or not done_tools) else None}
        if done_tools:
            message["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": json.dumps(call["input"], ensure_ascii=False)},
                }
                for call in done_tools
            ]
        if done_info.get("thinking"):
            message["reasoning_content"] = done_info["thinking"]
        if done_info.get("images"):
            message["images"] = done_info["images"]
        finish_reason = "tool_calls" if done_tools else "stop"
        comp_tokens = _estimate_tokens(final_text) + sum(
            _estimate_tokens(json.dumps(call["input"], ensure_ascii=False)) for call in done_tools
        )
        return JSONResponse(
            {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": requested_model,
                "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tokens + comp_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_prompt_tokens},
                },
            },
            headers=headers,
        )

    async def openai_images_generations(request: Request) -> JSONResponse:
        body, err_resp = await _read_json_object(request, anthropic=False)
        if err_resp is not None or body is None:
            return err_resp or JSONResponse({"error": {"message": "Expected JSON object", "type": "invalid_request_error"}}, status_code=400)
        if not str(body.get("prompt") or "").strip():
            return JSONResponse({"error": {"message": "prompt must not be empty"}}, status_code=400)
        prompt = f"Generate an image: {str(body['prompt']).strip()}"
        model, _ = _resolve_model_and_thinking(str(body.get("model") or "gemini-4-hydrogen"))
        base_url = str(request.base_url).rstrip("/")
        try:
            client = await initialize_client()
            async with limiter.slot(model=model, serialized=True) as slot_id:
                if not getattr(client, "_running", True):
                    client = await limiter.acquire_slot_client(slot_id)
                chat = client.start_chat(model=model)
                response = await client.generate_content(
                    prompt=prompt,
                    model=model,
                    chat=chat,
                    temporary=_temporary_chat_enabled(),
                    timeout=_upstream_timeout(model=model),
                )
        except Exception as err:
            code, err_type, msg, err_hdrs = _api_error_response_parts(err, anthropic=False)
            return JSONResponse({"error": {"message": msg, "type": err_type}}, status_code=code, headers=err_hdrs)
        saved = await _save_generated_images(response, client, media_dir, base_url)
        cid = extract_remote_chat_id(response)
        if cid:
            await _cleanup_chat_ids([cid], retry_delay=1.5)
        if not saved:
            return JSONResponse({"error": {"message": getattr(response, "text", None) or "No image generated"}}, status_code=502)
        items: list[dict[str, str]] = []
        for entry in saved:
            item: dict[str, str] = {"url": entry["url"]}
            if body.get("response_format") == "b64_json":
                item["b64_json"] = base64.b64encode(Path(entry["local_path"]).read_bytes()).decode("ascii")
            items.append(item)
        return JSONResponse({"created": int(time.time()), "data": items})

    async def _warmup_client() -> None:
        try:
            await initialize_client()
            with suppress(Exception):
                await cleanup_due_remote_chats()
            logger.info("Gemini Web client warmup complete.")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gemini Web client warmup failed: %s", exc)

    async def _cleanup_if_due() -> None:
        pending = list_pending_remote_chat_cleanup()
        if any(item["delete_at"] <= time.time() for item in pending.values()):
            await asyncio.wait_for(cleanup_due_remote_chats(), timeout=30.0)

    async def _sweep_loop(interval: float) -> None:
        await asyncio.sleep(min(5.0, interval))
        with suppress(Exception):
            await _cleanup_if_due()
        while True:
            await asyncio.sleep(interval)
            with suppress(Exception):
                await store.prune_expired()
            with suppress(Exception):
                await _cleanup_if_due()

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        warmup_task: asyncio.Task[None] | None = None
        sweep_task: asyncio.Task[None] | None = None
        approval_task: asyncio.Task[None] | None = None
        register_active_request_probe(lambda: (snap := limiter.snapshot())["active"] > 0 or snap["queued"] > 0)
        if os.environ.get("GEMINI_API_SKIP_WARMUP") != "1":
            warmup_task = asyncio.create_task(_warmup_client())
            if web_task_approvals_enabled():
                approval_task = asyncio.create_task(watch_web_task_approvals())
        _app.state.approval_task = approval_task
        sweep_interval = _sweep_interval()
        if sweep_interval > 0:
            sweep_task = asyncio.create_task(_sweep_loop(sweep_interval))
        try:
            yield
        finally:
            current_approval = getattr(_app.state, "approval_task", None)
            _app.state.approval_task = None
            register_active_request_probe(None)
            for bg_task in {approval_task, current_approval, sweep_task, warmup_task}:
                if bg_task is not None and not bg_task.done():
                    bg_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await bg_task
            await limiter.close()
            await store.close()

    class _GatewayAuthMiddleware:
        _PUBLIC_PATHS = frozenset({"/health", "/api/hello"})

        def __init__(self, app: Any) -> None:
            self.app = app

        async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
            if scope.get("type") != "http":
                await self.app(scope, receive, send)
                return
            if scope.get("method") == "OPTIONS" or scope.get("path") in self._PUBLIC_PATHS:
                await self.app(scope, receive, send)
                return
            keys = _gateway_api_keys()
            if not keys:
                await self.app(scope, receive, send)
                return
            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1").strip()
                for k, v in (scope.get("headers") or ())
            }
            candidate = headers.get("x-api-key", "")
            if not candidate:
                auth_header = headers.get("authorization", "")
                if auth_header.lower().startswith("bearer "):
                    candidate = auth_header[7:].strip()
            if not candidate or not any(hmac.compare_digest(candidate, expected) for expected in keys):
                resp = JSONResponse(
                    {
                        "error": {
                            "type": "authentication_error",
                            "message": "Invalid or missing gateway API key",
                        }
                    },
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await resp(scope, receive, send)
                return
            await self.app(scope, receive, send)

    middlewares: list[Middleware] = [Middleware(_GatewayAuthMiddleware)]
    allow_origins, allow_origin_regex, _ = _cors_policy()
    if allow_origins or allow_origin_regex:
        middlewares.insert(
            0,
            Middleware(
                CORSMiddleware,
                allow_origins=allow_origins,
                allow_origin_regex=allow_origin_regex,
                allow_methods=["*"],
                allow_headers=["*"],
                expose_headers=[
                    "X-Request-Id",
                    "X-Gemini-Sticky-Session",
                    "X-Gemini-Temporary-Chat",
                    "X-Gemini-Chat-Id",
                    "X-Gemini-Cache-TTL",
                    "X-RateLimit-Limit-Requests",
                    "X-RateLimit-Remaining-Requests",
                ],
            ),
        )

    return Starlette(
        routes=[
            Route("/api/hello", hello, methods=["GET", "HEAD"]),
            Route("/health", health, methods=["GET"]),
            Route("/v1/gateway/queue", gateway_queue, methods=["GET"]),
            Route("/v1/gateway/config", gateway_get_config, methods=["GET"]),
            Route("/v1/gateway/config", gateway_patch_config, methods=["PATCH"]),
            Route("/v1/gateway/stats", gateway_stats, methods=["GET"]),
            Route("/v1/gateway/requests", gateway_requests, methods=["GET"]),
            Route("/v1/models", list_models, methods=["GET"]),
            Route("/v1/models/{model_id:path}", get_model, methods=["GET"]),
            Route("/v1/quota", quota, methods=["GET"]),
            Route("/v1/media/{filename}", get_media, methods=["GET"]),
            Route("/v1/messages/count_tokens", count_tokens, methods=["POST"]),
            Route("/v1/messages", anthropic_messages, methods=["POST"]),
            Route("/v1/chat/completions", openai_chat_completions, methods=["POST"]),
            Route("/v1/images/generations", openai_images_generations, methods=["POST"]),
        ],
        middleware=middlewares,
        lifespan=lifespan,
    )
