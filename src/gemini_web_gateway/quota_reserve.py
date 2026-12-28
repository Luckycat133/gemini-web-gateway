"""Low-quota reserve guard to protect Gemini.app from over-quota model downgrades."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
import sys
import time
from typing import Any

_DEFAULT_RESERVE_PERCENT = 10.0
_MIN_RESERVE_PERCENT = 0.0
_MAX_RESERVE_PERCENT = 50.0
_DEFAULT_RETRY_AFTER_SECONDS = 60
_MAX_RETRY_AFTER_SECONDS = 3600
_DISABLED_VALUES = frozenset({"0", "off", "false", "no", "none"})


@dataclass(frozen=True)
class QuotaReserveStatus:
    """Snapshot of the low-quota reserve guard evaluation."""

    enabled: bool
    reserve_percent: float
    protected: bool
    remaining_percent: float | None
    reset_at: str | None
    retry_after_seconds: int = _DEFAULT_RETRY_AFTER_SECONDS
    source: str | None = None


class QuotaReserveExceededError(RuntimeError):
    """Raised when remaining 5-hour quota is at or below the configured reserve floor."""

    def __init__(
        self,
        message: str,
        *,
        retry_after: int = _DEFAULT_RETRY_AFTER_SECONDS,
        remaining_percent: float | None = None,
        reserve_percent: float = _DEFAULT_RESERVE_PERCENT,
        reset_at: str | None = None,
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(1, min(int(retry_after), _MAX_RETRY_AFTER_SECONDS))
        self.remaining_percent = remaining_percent
        self.reserve_percent = reserve_percent
        self.reset_at = reset_at


def quota_reserve_percent_config() -> tuple[bool, float]:
    """Parse ``GEMINI_API_QUOTA_RESERVE_PERCENT`` into ``(enabled, reserve_percent)``."""
    raw = os.environ.get("GEMINI_API_QUOTA_RESERVE_PERCENT", "").strip().lower()
    if not raw:
        return True, _DEFAULT_RESERVE_PERCENT
    if raw in _DISABLED_VALUES:
        return False, 0.0
    try:
        parsed = float(raw)
    except ValueError:
        return True, _DEFAULT_RESERVE_PERCENT
    if not math.isfinite(parsed):
        return True, _DEFAULT_RESERVE_PERCENT
    clamped = max(_MIN_RESERVE_PERCENT, min(parsed, _MAX_RESERVE_PERCENT))
    if clamped <= 0.0:
        return False, 0.0
    return True, clamped


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    with suppress(TypeError, ValueError):
        f = float(str(value).strip())
        return f if math.isfinite(f) else None
    return None


def _parse_reset_timestamp(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ts = float(value)
        if not math.isfinite(ts) or ts <= 0:
            return None
        if ts > 1e12:
            ts /= 1000.0
        return ts
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    text = str(value).strip()
    if not text:
        return None
    numeric = _to_float(text)
    if numeric is not None and numeric > 0:
        return numeric / 1000.0 if numeric > 1e12 else numeric
    with suppress(ValueError):
        norm = text.replace("Z", "+00:00")
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    return None


def _format_reset_iso(reset_ts: float | None) -> str | None:
    if reset_ts is None or not math.isfinite(reset_ts) or reset_ts <= 0:
        return None
    with suppress(ValueError, OSError):
        return datetime.fromtimestamp(reset_ts, tz=timezone.utc).isoformat()
    return None


def _extract_mapping_or_attr(obj: Any, *names: str) -> Any:
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj:
                return obj[name]
        return None
    for name in names:
        if hasattr(obj, name):
            return getattr(obj, name)
    return None


def _extract_window_remaining_percent(window: Any) -> tuple[float | None, float | None]:
    """Return ``(remaining_percent, reset_ts)`` from a quota/usage window object or mapping."""
    if window is None or not isinstance(window, (Mapping, object)):
        return None, None
    reset_raw = _extract_mapping_or_attr(
        window,
        "reset_timestamp",
        "reset_at",
        "reset_time",
        "resets_at",
        "resetAt",
    )
    reset_ts = _parse_reset_timestamp(reset_raw)

    remaining_credits = _to_float(
        _extract_mapping_or_attr(window, "remaining_credits", "remaining", "credits_remaining")
    )
    total_credits = _to_float(
        _extract_mapping_or_attr(window, "total_credits", "total", "limit", "credits_total")
    )
    if remaining_credits is not None and total_credits is not None and total_credits > 0:
        pct = max(0.0, min(100.0, (remaining_credits / total_credits) * 100.0))
        return pct, reset_ts

    usage_pct = _to_float(
        _extract_mapping_or_attr(window, "usage_percentage", "used_percentage", "usage_percent")
    )
    if usage_pct is not None:
        pct = max(0.0, min(100.0, 100.0 - usage_pct))
        return pct, reset_ts

    return None, reset_ts


def _extract_from_usage_info(usage_info: Any) -> tuple[float | None, float | None]:
    if usage_info is None:
        return None, None
    current_5h = _extract_mapping_or_attr(usage_info, "current_5h", "five_hour", "window_5h")
    if current_5h is not None:
        return _extract_window_remaining_percent(current_5h)
    return _extract_window_remaining_percent(usage_info)


def _extract_from_quota_info(quota_info: Any) -> tuple[float | None, float | None]:
    if quota_info is None:
        return None, None
    entries: list[Any] = []
    if isinstance(quota_info, Mapping):
        for key in ("pools", "windows", "buckets", "models", "items", "entries"):
            val = quota_info.get(key)
            if isinstance(val, (list, tuple)):
                entries.extend(val)
        if not entries:
            pct, reset_ts = _extract_window_remaining_percent(quota_info)
            if pct is not None:
                return pct, reset_ts
    elif isinstance(quota_info, (list, tuple)):
        entries.extend(quota_info)
    else:
        for attr in ("pools", "windows", "buckets", "models", "items", "entries"):
            val = getattr(quota_info, attr, None)
            if isinstance(val, (list, tuple)):
                entries.extend(val)
        if not entries:
            pct, reset_ts = _extract_window_remaining_percent(quota_info)
            if pct is not None:
                return pct, reset_ts

    min_pct: float | None = None
    earliest_reset: float | None = None
    for entry in entries:
        pct, reset_ts = _extract_window_remaining_percent(entry)
        if pct is not None:
            min_pct = pct if min_pct is None else min(min_pct, pct)
        if reset_ts is not None:
            earliest_reset = reset_ts if earliest_reset is None else min(earliest_reset, reset_ts)
    return min_pct, earliest_reset


def _extract_from_snapshot(snapshot: Any) -> tuple[float | None, float | None]:
    if not isinstance(snapshot, Mapping):
        return None, None
    data = snapshot.get("data") if isinstance(snapshot.get("data"), Mapping) else snapshot
    if not isinstance(data, Mapping):
        return None, None
    pct, reset_ts = _extract_from_usage_info(data)
    if pct is not None:
        return pct, reset_ts
    return _extract_from_quota_info(data)


def evaluate_quota_reserve(
    client: Any | None = None,
    *,
    cached_quota_snapshot: Any | None = None,
    now_ts: float | None = None,
    monotonic_now: float | None = None,
) -> QuotaReserveStatus:
    """Evaluate cached quota without issuing any upstream or init calls.

    Fails open when quota data is absent or when ``reset_timestamp`` is already in the past.
    """
    enabled, reserve_percent = quota_reserve_percent_config()
    if not enabled:
        return QuotaReserveStatus(
            enabled=False,
            reserve_percent=0.0,
            protected=False,
            remaining_percent=None,
            reset_at=None,
            retry_after_seconds=_DEFAULT_RETRY_AFTER_SECONDS,
            source=None,
        )

    now = time.time() if now_ts is None else now_ts
    candidates: list[tuple[str, float | None, float | None]] = []

    if client is not None:
        usage_info = getattr(client, "usage_info", None)
        if usage_info is None:
            usage_info = getattr(client, "_usage_info", None)
        if usage_info is not None:
            pct, reset_ts = _extract_from_usage_info(usage_info)
            candidates.append(("client.usage_info", pct, reset_ts))

        quota_info = getattr(client, "quota_info", None)
        if quota_info is not None:
            pct, reset_ts = _extract_from_quota_info(quota_info)
            candidates.append(("client.quota_info", pct, reset_ts))

    if cached_quota_snapshot is None:
        routes_mod = sys.modules.get("gemini_web_gateway.routes_gateway")
        snapshot = getattr(routes_mod, "_latest_quota_snapshot", None) if routes_mod else None
        if snapshot is not None:
            recorded_account = getattr(routes_mod, "_latest_quota_account", None)
            current_account = None
            if client is not None:
                for attr in ("account_key", "account_id", "account", "active_account", "email"):
                    val = getattr(client, attr, None)
                    if isinstance(val, str) and val.strip():
                        current_account = val.strip()
                        break
                if current_account is None:
                    acct_fn = getattr(routes_mod, "_current_quota_account", None) if routes_mod else None
                    if callable(acct_fn):
                        with suppress(Exception):
                            val = acct_fn()
                            if isinstance(val, str) and val.strip():
                                current_account = val.strip()
            recorded_account_clean = recorded_account.strip() if isinstance(recorded_account, str) else ""
            account_mismatch = bool(
                recorded_account_clean
                and (current_account is None or recorded_account_clean != current_account)
            )
            captured_at = getattr(routes_mod, "_latest_quota_captured_at", None) if routes_mod else None
            ttl_seconds = 60.0
            if routes_mod is not None:
                ttl_fn = getattr(routes_mod, "_quota_cache_ttl_seconds", None)
                if callable(ttl_fn):
                    with suppress(Exception):
                        ttl_val = float(ttl_fn())
                        if math.isfinite(ttl_val) and ttl_val > 0:
                            ttl_seconds = ttl_val
            mono_now = time.monotonic() if monotonic_now is None else monotonic_now
            is_stale = True
            if (
                isinstance(captured_at, (int, float))
                and not isinstance(captured_at, bool)
                and math.isfinite(captured_at)
            ):
                age = mono_now - float(captured_at)
                is_stale = age < 0 or age > ttl_seconds
            if not account_mismatch and not is_stale:
                cached_quota_snapshot = snapshot
    if cached_quota_snapshot is not None:
        pct, reset_ts = _extract_from_snapshot(cached_quota_snapshot)
        candidates.append(("quota_snapshot", pct, reset_ts))

    chosen_source: str | None = None
    chosen_pct: float | None = None
    chosen_reset: float | None = None

    for source, pct, reset_ts in candidates:
        if pct is None:
            continue
        if reset_ts is not None and reset_ts <= now:
            continue
        if chosen_pct is None or pct < chosen_pct:
            chosen_source = source
            chosen_pct = pct
            chosen_reset = reset_ts

    reset_iso = _format_reset_iso(chosen_reset)
    retry_after = _DEFAULT_RETRY_AFTER_SECONDS
    if chosen_reset is not None and chosen_reset > now:
        retry_after = max(1, min(int(math.ceil(chosen_reset - now)), _MAX_RETRY_AFTER_SECONDS))

    protected = bool(chosen_pct is not None and chosen_pct <= reserve_percent)
    return QuotaReserveStatus(
        enabled=True,
        reserve_percent=reserve_percent,
        protected=protected,
        remaining_percent=round(chosen_pct, 2) if chosen_pct is not None else None,
        reset_at=reset_iso,
        retry_after_seconds=retry_after,
        source=chosen_source,
    )


def check_quota_reserve(
    client: Any | None = None,
    *,
    cached_quota_snapshot: Any | None = None,
    now_ts: float | None = None,
    monotonic_now: float | None = None,
) -> QuotaReserveStatus:
    """Check cached quota reserve and raise :class:`QuotaReserveExceededError` if protected."""
    status = evaluate_quota_reserve(
        client=client,
        cached_quota_snapshot=cached_quota_snapshot,
        now_ts=now_ts,
        monotonic_now=monotonic_now,
    )
    if status.protected:
        rem_display = f"{status.remaining_percent:.1f}%" if status.remaining_percent is not None else "low"
        raise QuotaReserveExceededError(
            f"Quota reserve guard active ({rem_display} remaining <= {status.reserve_percent:.1f}% floor) "
            "to protect Gemini.app from model downgrade.",
            retry_after=status.retry_after_seconds,
            remaining_percent=status.remaining_percent,
            reserve_percent=status.reserve_percent,
            reset_at=status.reset_at,
        )
    return status
