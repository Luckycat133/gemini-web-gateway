"""Abuse circuit-breaker, cooldown pacing, and health/queue snapshot mixin for _ConcurrencyLimiter."""

from __future__ import annotations

from collections.abc import Mapping
import logging
import os
import random
from typing import Any, TypedDict

from .concurrency_errors import (
    _CODE_1095_COOLDOWN_SECONDS,
    _CODE_1095_PACE_SECONDS,
    _AccountAbusePausedError,
    _abuse_pause_seconds,
    _http_api_attr,
    _ps_heavy_pace_seconds,
    _time_mod,
)

_HEALTH_DEGRADED_QUEUED_MS = 120_000
_HEALTH_DEGRADED_RUNNING_MS = 240_000
_PS_FAILURE_THRESHOLD = 2
_PS_COOLDOWN_SECONDS = 120.0
_UPSTREAM_BLOCK_THRESHOLD = 3
_UPSTREAM_BLOCK_PAUSE_SECONDS = 300.0
_SOFT_REFUSAL_WINDOW_SECONDS = 120.0
_SOFT_REFUSAL_BURST_THRESHOLD = 4

logger = logging.getLogger(__name__)


class _LimiterSnapshot(TypedDict):
    max: int
    active: int
    queued: int
    max_queue: int | None
    rejected: int


class _LimiterGuardsMixin:
    """Abuse/block circuit-breakers, per-model cooldowns, refusal pacing, and health snapshots."""

    max_concurrent: int
    max_queued: int | None
    _active: int
    _queued: int
    _rejected: int
    _entries: Any
    _ps_model_limits: dict[str, int]
    _sg_1095_cooldown_until: float
    _sg_pace_until: float
    _ps_heavy_pace_until: float
    _soft_refusal_pace_until: float
    _canned_refusal_times: Any
    _abuse_status: dict[str, Any] | None
    _abuse_pause_until: float
    _abuse_pause_reason: str | None
    _upstream_block_streak: int
    _ps_failure_streak: dict[str, int]
    _ps_cooldown_until: dict[str, float]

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

    def model_concurrency_limits(self) -> dict[str, int]:
        """Return effective per-model processSession concurrency limits (capped by global max_concurrent)."""
        return {model: min(self.max_concurrent, limit) for model, limit in self._ps_model_limits.items()}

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

    def snapshot(self) -> _LimiterSnapshot:
        return {
            "max": self.max_concurrent,
            "active": self._active,
            "queued": self._queued,
            "max_queue": self.max_queued,
            "rejected": self._rejected,
        }
