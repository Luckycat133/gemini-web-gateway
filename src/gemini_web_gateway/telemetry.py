"""In-memory gateway telemetry, queue snapshots, and per-model usage statistics.

Stores only sanitized request metadata (never prompts, responses, or credentials)
so local dashboards, TUI/Web clients, and desktop apps can inspect live queue
state and usage without parsing text logs.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
import time
from typing import Any

from .protocol import _MODEL_BASE_ALIASES

_MAX_MODEL_BUCKETS = 256


def _canonical_model_key(raw: str) -> str:
    cleaned = raw.strip().lower()
    if not cleaned:
        return ""
    if cleaned in _MODEL_BASE_ALIASES:
        return _MODEL_BASE_ALIASES[cleaned]
    if cleaned.startswith("gemini-4-"):
        tail = cleaned[len("gemini-4-") :]
        return _MODEL_BASE_ALIASES.get(tail, tail)
    return cleaned


@dataclass
class QueueEntry:
    """One live request tracked while queued or executing in the concurrency limiter."""

    id: str
    endpoint: str
    model: str
    thinking_level: str
    state: str
    enqueued_at: float
    enqueued_mono: float
    started_at: float | None = None
    started_mono: float | None = None

    def to_dict(self, now_mono: float) -> dict[str, Any]:
        if self.started_mono is not None:
            wait_ms = max(0, int((self.started_mono - self.enqueued_mono) * 1000))
            elapsed_ms = max(0, int((now_mono - self.started_mono) * 1000))
        else:
            wait_ms = max(0, int((now_mono - self.enqueued_mono) * 1000))
            elapsed_ms = 0
        return {
            "id": self.id,
            "endpoint": self.endpoint,
            "model": self.model,
            "thinking_level": self.thinking_level,
            "state": self.state,
            "enqueued_at": round(self.enqueued_at, 3),
            "started_at": round(self.started_at, 3) if self.started_at is not None else None,
            "wait_ms": wait_ms,
            "elapsed_ms": elapsed_ms,
        }


@dataclass(frozen=True)
class RequestRecord:
    """Sanitized completion record for one gateway inference request."""

    id: str
    timestamp: float
    endpoint: str
    model: str
    thinking_level: str
    transport: str
    temporary: bool
    sticky_hit: bool
    tools_count: int
    tool_calls_count: int
    input_tokens_est: int
    output_tokens_est: int
    cached_tokens_est: int
    wait_ms: int
    elapsed_ms: int
    status: str
    ttft_ms: int | None = None
    error_type: str | None = None
    error_code: str | None = None
    retry_count: int = 0
    retry_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": round(self.timestamp, 3),
            "endpoint": self.endpoint,
            "model": self.model,
            "thinking_level": self.thinking_level,
            "transport": self.transport,
            "temporary": self.temporary,
            "sticky_hit": self.sticky_hit,
            "tools_count": self.tools_count,
            "tool_calls_count": self.tool_calls_count,
            "input_tokens_est": self.input_tokens_est,
            "output_tokens_est": self.output_tokens_est,
            "cached_tokens_est": self.cached_tokens_est,
            "wait_ms": self.wait_ms,
            "elapsed_ms": self.elapsed_ms,
            "ttft_ms": self.ttft_ms,
            "status": self.status,
            "error_type": self.error_type,
            "error_code": self.error_code,
            "retry_count": self.retry_count,
            "retry_reason": self.retry_reason,
        }


def _empty_counters() -> dict[str, int]:
    return {
        "requests_total": 0,
        "requests_ok": 0,
        "requests_failed": 0,
        "sticky_hits": 0,
        "sticky_misses": 0,
        "tool_calls_total": 0,
        "input_tokens_est": 0,
        "output_tokens_est": 0,
        "cached_tokens_est": 0,
        "total_elapsed_ms": 0,
        "total_ttft_ms": 0,
        "ttft_samples": 0,
        "tool_amnesia_retries": 0,
        "canned_refusal_retries": 0,
    }


def _finalize_counters(raw: dict[str, int]) -> dict[str, Any]:
    total = raw["requests_total"]
    ttft_samples = raw["ttft_samples"]
    return {
        **raw,
        "avg_latency_ms": int(raw["total_elapsed_ms"] / total) if total > 0 else 0,
        "avg_ttft_ms": int(raw["total_ttft_ms"] / ttft_samples) if ttft_samples > 0 else None,
    }


class GatewayTelemetry:
    """Bounded in-memory ring buffer and per-model usage counters."""

    def __init__(self, *, max_recent: int = 200) -> None:
        self.started_at = time.time()
        self._started_mono = time.monotonic()
        self._lock = threading.Lock()
        self._recent: deque[RequestRecord] = deque(maxlen=max(1, max_recent))
        self._totals = _empty_counters()
        self._by_model: dict[str, dict[str, int]] = {}

    def record(
        self,
        entry: RequestRecord,
        *,
        tool_amnesia_retries: int | None = None,
        canned_refusal_retries: int | None = None,
    ) -> None:
        ta_retries = (
            max(0, tool_amnesia_retries)
            if tool_amnesia_retries is not None
            else (max(0, entry.retry_count) if entry.retry_reason == "tool_amnesia" else 0)
        )
        cr_retries = (
            max(0, canned_refusal_retries)
            if canned_refusal_retries is not None
            else (max(0, entry.retry_count) if entry.retry_reason == "canned_refusal" else 0)
        )
        with self._lock:
            self._recent.append(entry)
            model_key = entry.model
            if model_key not in self._by_model and len(self._by_model) >= _MAX_MODEL_BUCKETS:
                model_key = "__other__"
            buckets = [self._totals, self._by_model.setdefault(model_key, _empty_counters())]
            for bucket in buckets:
                bucket["requests_total"] += 1
                if entry.status == "ok":
                    bucket["requests_ok"] += 1
                else:
                    bucket["requests_failed"] += 1
                if entry.sticky_hit:
                    bucket["sticky_hits"] += 1
                else:
                    bucket["sticky_misses"] += 1
                bucket["tool_calls_total"] += max(0, entry.tool_calls_count)
                bucket["input_tokens_est"] += max(0, entry.input_tokens_est)
                bucket["output_tokens_est"] += max(0, entry.output_tokens_est)
                bucket["cached_tokens_est"] += max(0, entry.cached_tokens_est)
                bucket["total_elapsed_ms"] += max(0, entry.elapsed_ms)
                if entry.ttft_ms is not None and entry.ttft_ms >= 0:
                    bucket["total_ttft_ms"] += entry.ttft_ms
                    bucket["ttft_samples"] += 1
                bucket["tool_amnesia_retries"] += ta_retries
                bucket["canned_refusal_retries"] += cr_retries

    def stats_snapshot(self) -> dict[str, Any]:
        with self._lock:
            totals = _finalize_counters(self._totals)
            by_model = {
                model: _finalize_counters(counters)
                for model, counters in sorted(self._by_model.items())
            }
        return {
            "started_at": round(self.started_at, 3),
            "uptime_seconds": max(0, int(time.monotonic() - self._started_mono)),
            "totals": totals,
            "by_model": by_model,
        }

    def recent_requests(
        self,
        *,
        limit: int = 50,
        model: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock:
            maxlen = self._recent.maxlen or 200
            capped = max(1, min(limit, maxlen))
            norm_model = _canonical_model_key(model) if isinstance(model, str) and model.strip() else None
            norm_status = status.strip().lower() if isinstance(status, str) and status.strip() else None
            matched: list[RequestRecord] = []
            for entry in reversed(self._recent):
                if norm_model and _canonical_model_key(entry.model) != norm_model:
                    continue
                if norm_status and entry.status.lower() != norm_status:
                    continue
                matched.append(entry)
                if len(matched) >= capped:
                    break
        return [entry.to_dict() for entry in matched]
