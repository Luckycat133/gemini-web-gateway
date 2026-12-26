"""Gateway concurrency limiter, disconnect-aware waiters, and upstream error mapping."""

from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import aclosing, asynccontextmanager, suppress
import logging
import math
import os
import random
import sys
import time
from typing import Any, TypedDict
import uuid

from gemini_webapi.exceptions import (
    APIError as SDKAPIError,
    AuthError as SDKAuthError,
    ModelInvalidError as SDKModelInvalidError,
    TemporarilyBlockedError as SDKTemporarilyBlockedError,
    TimeoutError as SDKTimeoutError,
    UsageLimitExceededError as SDKUsageLimitExceededError,
)
from gemini_web_core.client_wrapper import initialize_client, recover_client_connection
from gemini_web_core.constants import is_generation_failure_reply
from gemini_web_core.domain.results import DomainErrorCode, classify_exception
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentError,
    ProcessSessionUncertainError,
)

from .telemetry import QueueEntry

_DEFAULT_MAX_CONCURRENCY = 6
_DEFAULT_NEON_CONCURRENCY = 3
_DEFAULT_CARBON_CONCURRENCY = 2
_DEFAULT_MAX_QUEUE: int | None = None
_DEFAULT_QUEUE_TIMEOUT_SECONDS = 0.0
_SERIALIZED_STREAM_MODELS = frozenset({"neon", "carbon"})
_SERIALIZED_PROCESS_SESSION_MODELS: frozenset[str] = frozenset()
_DISCONNECT_POLL_SECONDS = 1.0
_HEALTH_DEGRADED_QUEUED_MS = 120_000
_HEALTH_DEGRADED_RUNNING_MS = 240_000
_CODE_1095_PACE_SECONDS = 4.0
_CODE_1095_COOLDOWN_SECONDS = 20.0
_PS_FAILURE_THRESHOLD = 2
_PS_COOLDOWN_SECONDS = 120.0
_PS_HEAVY_PACE_SECONDS = 2.0
_ABUSE_PAUSE_SECONDS = 1800.0
_UPSTREAM_BLOCK_THRESHOLD = 3
_UPSTREAM_BLOCK_PAUSE_SECONDS = 300.0
_SOFT_REFUSAL_WINDOW_SECONDS = 120.0
_SOFT_REFUSAL_BURST_THRESHOLD = 4
_DEFAULT_JITTER_MIN_MS = 150
_DEFAULT_JITTER_MAX_MS = 650

logger = logging.getLogger(__name__)


def _http_api_attr(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _time_mod() -> Any:
    return _http_api_attr("time", time)


def _disconnect_poll_seconds() -> float:
    return float(_http_api_attr("_DISCONNECT_POLL_SECONDS", _DISCONNECT_POLL_SECONDS))


async def _await_or_disconnect(
    awaitable: Awaitable[Any],
    *,
    deadline: float | None = None,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
    on_cancel_result: Callable[[Any], None] | None = None,
) -> Any:
    """Await a semaphore/queue acquisition while checking for client disconnect and deadline."""
    tmod = _time_mod()
    if is_disconnected is None:
        if deadline is None:
            return await awaitable
        task = asyncio.ensure_future(awaitable)
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=max(0.001, deadline - tmod.monotonic()))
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
            poll_s = _disconnect_poll_seconds()
            if deadline is not None:
                remaining = deadline - tmod.monotonic()
                if remaining <= 0:
                    raise asyncio.TimeoutError()
                wait_s = min(poll_s, remaining)
            else:
                wait_s = poll_s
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
    tmod = _time_mod()
    end = tmod.monotonic() + seconds
    while True:
        if await is_disconnected():
            raise asyncio.CancelledError("Client disconnected during gateway backoff")
        remaining = end - tmod.monotonic()
        if remaining <= 0:
            return
        await asyncio.sleep(min(_disconnect_poll_seconds(), remaining))


async def _collect_events_with_disconnect(
    events: AsyncIterator[tuple[str, Any]],
    *,
    is_disconnected: Callable[[], Awaitable[bool]] | None = None,
) -> list[tuple[str, Any]]:
    """Consume non-streaming events while cancelling promptly if the HTTP caller disconnects."""
    collected: list[tuple[str, Any]] = []

    async def _consume() -> None:
        async with aclosing(events) as stream:  # type: ignore[type-var]
            async for item in stream:
                collected.append(item)

    if is_disconnected is None:
        await _consume()
        return collected

    consumer = asyncio.create_task(_consume())
    try:
        while True:
            done, _ = await asyncio.wait({consumer}, timeout=_disconnect_poll_seconds())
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


def _ps_heavy_pace_seconds() -> float:
    raw = os.environ.get("GEMINI_API_PS_HEAVY_PACE_SECONDS", "").strip()
    if not raw:
        return _PS_HEAVY_PACE_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return _PS_HEAVY_PACE_SECONDS
    return max(0.0, parsed) if math.isfinite(parsed) else _PS_HEAVY_PACE_SECONDS


def _abuse_pause_seconds() -> float:
    raw = os.environ.get("GEMINI_API_ABUSE_PAUSE_SECONDS", "").strip()
    if not raw:
        return _ABUSE_PAUSE_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return _ABUSE_PAUSE_SECONDS
    return max(0.0, parsed) if math.isfinite(parsed) else _ABUSE_PAUSE_SECONDS


def _request_jitter_seconds() -> float:
    """Return a small randomized launch delay (seconds) to break robotic request pulses."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return 0.0
    raw = os.environ.get("GEMINI_API_REQUEST_JITTER_MS", "").strip()
    lo_ms, hi_ms = _DEFAULT_JITTER_MIN_MS, _DEFAULT_JITTER_MAX_MS
    if raw:
        if raw.lower() in {"0", "off", "false", "none"}:
            return 0.0
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        try:
            if len(parts) == 1:
                hi_ms = max(0, int(parts[0]))
                lo_ms = hi_ms // 3
            elif len(parts) >= 2:
                lo_ms = max(0, int(parts[0]))
                hi_ms = max(lo_ms, int(parts[1]))
        except ValueError:
            lo_ms, hi_ms = _DEFAULT_JITTER_MIN_MS, _DEFAULT_JITTER_MAX_MS
    if hi_ms <= 0:
        return 0.0
    return random.uniform(lo_ms, hi_ms) / 1000.0


class _AccountAbusePausedError(RuntimeError):
    """Hard circuit-breaker raised when Google reports a non-clean account abuse status or repeated blocks."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: int = 300,
        reason: str = "account_abuse_flagged",
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(1, int(retry_after))
        self.reason = reason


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
        self._ps_model_limits: dict[str, int] = {
            "neon": _ps_model_concurrency("neon", _DEFAULT_NEON_CONCURRENCY),
            "carbon": _ps_model_concurrency("carbon", _DEFAULT_CARBON_CONCURRENCY),
        }
        self._ps_model_sems: dict[str, asyncio.Semaphore] = {
            model: asyncio.Semaphore(limit)
            for model, limit in self._ps_model_limits.items()
        }
        self._reinit_lock = asyncio.Lock()
        self._sg_1095_cooldown_until = 0.0
        self._sg_pace_until = 0.0
        self._ps_heavy_pace_until = 0.0
        self._soft_refusal_pace_until = 0.0
        self._canned_refusal_times: deque[float] = deque()
        self._abuse_status: dict[str, Any] | None = None
        self._abuse_pause_until = 0.0
        self._abuse_pause_reason: str | None = None
        self._upstream_block_streak = 0
        self._ps_failure_streak: dict[str, int] = {}
        self._ps_cooldown_until: dict[str, float] = {}
        self._active = 0
        self._queued = 0
        self._rejected = 0
        self._entries: OrderedDict[str, QueueEntry] = OrderedDict()

    def note_client_abuse_status(self, abuse_status: Mapping[str, Any] | None) -> None:
        """Inspect Google's abuse_status flag and hard-pause traffic immediately if non-clean."""
        if not isinstance(abuse_status, Mapping):
            return
        is_clean = abuse_status.get("is_clean")
        if not isinstance(is_clean, bool):
            return
        self._abuse_status = {
            "is_clean": is_clean,
            "status_code": abuse_status.get("status_code"),
            "signal": abuse_status.get("signal"),
        }
        if is_clean:
            if self._abuse_pause_reason == "account_abuse_flagged":
                self._abuse_pause_until = 0.0
                self._abuse_pause_reason = None
            return
        pause_s = _abuse_pause_seconds()
        if pause_s > 0:
            self._abuse_pause_until = max(self._abuse_pause_until, _time_mod().monotonic() + pause_s)
            self._abuse_pause_reason = "account_abuse_flagged"
            logger.error(
                "Abuse circuit-breaker TRIPPED: pausing gateway traffic for %.0fs status_code=%s signal=%s",
                pause_s,
                self._abuse_status.get("status_code"),
                self._abuse_status.get("signal"),
            )

    def note_upstream_block(self, status_code: int | None = None, reason: str = "") -> float:
        """Track consecutive 403/429/TemporarilyBlocked responses and engage a protective cooldown."""
        self._upstream_block_streak += 1
        if self._upstream_block_streak >= _UPSTREAM_BLOCK_THRESHOLD:
            pause_s = _UPSTREAM_BLOCK_PAUSE_SECONDS
            self._abuse_pause_until = max(self._abuse_pause_until, _time_mod().monotonic() + pause_s)
            if self._abuse_pause_reason != "account_abuse_flagged":
                self._abuse_pause_reason = "upstream_block_cooldown"
            logger.error(
                "Upstream block circuit-breaker TRIPPED after %d consecutive blocks (status=%s reason=%r); pausing %.0fs",
                self._upstream_block_streak,
                status_code,
                reason[:80],
                pause_s,
            )
            return pause_s
        return 0.0

    def abuse_pause_remaining(self) -> float:
        if self._abuse_pause_until <= 0.0:
            return 0.0
        rem = self._abuse_pause_until - _time_mod().monotonic()
        if rem <= 0.0:
            self._abuse_pause_until = 0.0
            self._abuse_pause_reason = None
            return 0.0
        return rem

    def check_abuse_guard(self) -> None:
        rem = self.abuse_pause_remaining()
        if rem <= 0.0:
            return
        reason = self._abuse_pause_reason or "account_abuse_flagged"
        detail = (
            "Gateway traffic paused: Google reported a non-clean account abuse status; "
            f"protecting account for {int(rem + 0.99)}s."
            if reason == "account_abuse_flagged"
            else f"Gateway traffic paused after repeated upstream blocks (403/429); retry in {int(rem + 0.99)}s."
        )
        raise _AccountAbusePausedError(detail, retry_after=max(1, int(rem + 0.99)), reason=reason)

    def abuse_guard_snapshot(self) -> dict[str, Any]:
        rem = self.abuse_pause_remaining()
        status = self._abuse_status or {}
        return {
            "checked": bool(self._abuse_status),
            "is_clean": status.get("is_clean"),
            "status_code": status.get("status_code"),
            "signal": status.get("signal"),
            "paused": rem > 0.0,
            "pause_reason": self._abuse_pause_reason if rem > 0.0 else None,
            "pause_remaining_seconds": int(rem + 0.99) if rem > 0.0 else 0,
            "upstream_block_streak": self._upstream_block_streak,
        }

    def note_canned_refusal(self, attempt: int = 1) -> float:
        """Record a soft canned refusal, return jittered retry delay, and gently pace bursts."""
        now = _time_mod().monotonic()
        cutoff = now - _SOFT_REFUSAL_WINDOW_SECONDS
        while self._canned_refusal_times and self._canned_refusal_times[0] < cutoff:
            self._canned_refusal_times.popleft()
        self._canned_refusal_times.append(now)
        burst = len(self._canned_refusal_times) >= _SOFT_REFUSAL_BURST_THRESHOLD
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return 0.0
        base = 2.0 if attempt <= 1 else 4.0
        jitter = random.uniform(0.3, 1.2)
        delay = min(12.0, (base + jitter) * (2.0 if burst else 1.0))
        if burst:
            pace = random.uniform(2.0, 3.5)
            self._soft_refusal_pace_until = max(self._soft_refusal_pace_until, now + pace)
        return round(delay, 2)

    def note_process_session_heavy_pace(self, seconds: float | None = None) -> None:
        pace_fn = _http_api_attr("_ps_heavy_pace_seconds", _ps_heavy_pace_seconds)
        wait = pace_fn() if seconds is None else seconds
        if wait > 0:
            self._ps_heavy_pace_until = max(self._ps_heavy_pace_until, _time_mod().monotonic() + wait)

    def note_stream_generate_1095(self, cooldown_seconds: float = _CODE_1095_COOLDOWN_SECONDS) -> None:
        if cooldown_seconds > 0:
            self._sg_1095_cooldown_until = max(self._sg_1095_cooldown_until, _time_mod().monotonic() + cooldown_seconds)

    def note_stream_generate_pace(self, seconds: float = _CODE_1095_PACE_SECONDS) -> None:
        if seconds > 0:
            self._sg_pace_until = max(self._sg_pace_until, _time_mod().monotonic() + seconds)

    def stream_generate_cooldown_remaining(self) -> float:
        return max(0.0, self._sg_1095_cooldown_until - _time_mod().monotonic())

    def note_process_session_success(self, model: str) -> None:
        self._ps_failure_streak.pop(model, None)
        self._ps_cooldown_until.pop(model, None)
        self._upstream_block_streak = 0

    def note_process_session_failure(
        self,
        model: str,
        *,
        threshold: int = _PS_FAILURE_THRESHOLD,
        cooldown_seconds: float = _PS_COOLDOWN_SECONDS,
    ) -> float:
        tmod = _time_mod()
        streak = self._ps_failure_streak.get(model, 0) + 1
        if streak >= max(1, threshold) and cooldown_seconds > 0:
            until = max(self._ps_cooldown_until.get(model, 0.0), tmod.monotonic() + cooldown_seconds)
            self._ps_cooldown_until[model] = until
            # Keep streak at threshold - 1 so if the post-cooldown half-open probe fails,
            # cooldown re-engages immediately without burning two more attempts.
            self._ps_failure_streak[model] = max(0, threshold - 1)
            return max(0.0, until - tmod.monotonic())
        self._ps_failure_streak[model] = streak
        return 0.0

    def is_process_session_cooling_down(self, model: str) -> bool:
        until = self._ps_cooldown_until.get(model, 0.0)
        if until <= 0.0:
            return False
        if _time_mod().monotonic() >= until:
            self._ps_cooldown_until.pop(model, None)
            return False
        return True

    def process_session_cooldowns(self) -> dict[str, int]:
        now = _time_mod().monotonic()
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
        self.check_abuse_guard()
        if self.max_queued is not None and self._active + self._queued >= self.max_concurrent + self.max_queued:
            self._rejected += 1
            raise _GatewayOverloadedError()
        tmod = _time_mod()
        ticket_id = request_id or f"req_{uuid.uuid4().hex[:12]}"
        if ticket_id in self._entries:
            raise ValueError(f"Duplicate reservation ticket_id: {ticket_id}")
        self._queued += 1
        self._entries[ticket_id] = QueueEntry(
            id=ticket_id,
            endpoint=endpoint,
            model=model,
            thinking_level=thinking_level,
            state="queued",
            enqueued_at=tmod.time(),
            enqueued_mono=tmod.monotonic(),
        )
        return ticket_id

    def cancel_reservation(self, ticket_id: str | None = None) -> None:
        if ticket_id is None:
            if self._queued > 0:
                self._queued -= 1
            return
        if self._entries.pop(ticket_id, None) is not None and self._queued > 0:
            self._queued -= 1

    def model_concurrency_limits(self) -> dict[str, int]:
        """Return effective per-model processSession concurrency limits (capped by global max_concurrent)."""
        return {
            model: min(self.max_concurrent, limit)
            for model, limit in self._ps_model_limits.items()
        }

    def health_signals(self) -> dict[str, Any]:
        now = _time_mod().monotonic()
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
        if self.abuse_pause_remaining() > 0.0 and self._abuse_pause_reason:
            degraded_reasons.append(self._abuse_pause_reason)
        return {
            "oldest_running_ms": oldest_running_ms,
            "oldest_queued_ms": oldest_queued_ms,
            "degraded_reasons": degraded_reasons,
        }

    def queue_snapshot(self) -> dict[str, Any]:
        now = _time_mod().monotonic()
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
        init_fn = _http_api_attr("initialize_client", initialize_client)
        if not reset:
            return await init_fn()
        recover_fn = _http_api_attr("recover_client_connection", recover_client_connection)
        async with self._reinit_lock:
            with suppress(Exception):
                await recover_fn(refresh_browser_cookie=False)
            return await init_fn()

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
        # while Helium /v1/processSession runs safely in parallel in the remaining slot.
        need_serial = serialized if serialized is not None else bool(model and model in _SERIALIZED_STREAM_MODELS)
        need_sg_cooldown = need_serial if check_sg_cooldown is None else check_sg_cooldown
        model_sem = None if need_serial or not model else self._ps_model_sems.get(model)
        heavy_acquired = False
        model_sem_acquired = False
        slot_id: int | None = None
        tmod = _time_mod()
        deadline = (tmod.monotonic() + self.queue_timeout) if self.queue_timeout > 0 else None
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
                    pace_rem = self._sg_pace_until - tmod.monotonic()
                    if pace_rem > 0:
                        if deadline is not None:
                            rem_wait = deadline - tmod.monotonic()
                            if rem_wait <= 0:
                                raise asyncio.TimeoutError()
                            await _sleep_or_disconnect(min(pace_rem, rem_wait), is_disconnected=is_disconnected)
                        else:
                            await _sleep_or_disconnect(pace_rem, is_disconnected=is_disconnected)
                else:
                    ps_pace_rem = self._ps_heavy_pace_until - tmod.monotonic()
                    if ps_pace_rem > 0:
                        if deadline is not None:
                            rem_wait = deadline - tmod.monotonic()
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
                    on_cancel_result=(lambda _res: model_sem.release() if model_sem is not None else None) if model_sem is not None else None,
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
                entry.started_at = tmod.time()
                entry.started_mono = tmod.monotonic()
            soft_rem = max(0.0, self._soft_refusal_pace_until - tmod.monotonic())
            launch_wait = max(soft_rem, _request_jitter_seconds())
            if launch_wait > 0.0:
                await _sleep_or_disconnect(launch_wait, is_disconnected=is_disconnected)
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


def _api_error_response_parts(err: Exception, *, anthropic: bool) -> tuple[int, str, str, dict[str, str]]:
    """Map exceptions to cloud-compatible HTTP status, error type, message, and headers."""
    retry_headers = {"x-should-retry": "false"} if isinstance(err, ProcessSessionUncertainError) else {}
    if isinstance(err, _AccountAbusePausedError):
        return (
            503,
            "overloaded_error" if anthropic else "server_error",
            str(err),
            {"Retry-After": str(err.retry_after_seconds), "x-should-retry": "false"},
        )
    if isinstance(err, _GatewayOverloadedError):
        status = 529 if anthropic else 429
        err_type = "overloaded_error" if anthropic else "rate_limit_error"
        return status, err_type, str(err), {"Retry-After": str(max(1, err.retry_after_seconds))}
    if isinstance(err, _StreamGenerateRateLimitedError):
        return 429, "rate_limit_error", str(err), {"Retry-After": str(max(1, err.retry_after_seconds))}
    if isinstance(err, _ChatUpstreamError) and err.completed_failure:
        return 502, "api_error", str(err), {"x-should-retry": "false"}
    gen_fail_fn = _http_api_attr("is_generation_failure_reply", is_generation_failure_reply)
    if gen_fail_fn(str(err)):
        return 502, "api_error", str(err), retry_headers
    raw_upstream = isinstance(err, (_ChatUpstreamError, ProcessSessionUncertainError, ProcessSessionAttachmentError))
    original_error = err.original_error if isinstance(err, _ChatUpstreamError) else None
    classified = classify_exception(original_error or err)
    if classified.error and classified.error.code in {DomainErrorCode.AUTH_EXPIRED, DomainErrorCode.AUTH_REQUIRED}:
        msg = str(err) if raw_upstream else classified.error.message
        if not raw_upstream and (
            getattr(err, "auth_reason", None) == "BROWSER_COOKIE_ACCESS_DENIED"
            or getattr(err, "browser_auth_reason", None) == "BROWSER_COOKIE_ACCESS_DENIED"
        ):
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
