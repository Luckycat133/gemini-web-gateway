"""Concurrency exceptions, disconnect-aware async helpers, and upstream error mapping."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
import math
import os
import random
import sys
import time
from typing import Any

from gemini_webapi.exceptions import (  # type: ignore[import-untyped]
    APIError as SDKAPIError,
    AuthError as SDKAuthError,
    ModelInvalidError as SDKModelInvalidError,
    TemporarilyBlockedError as SDKTemporarilyBlockedError,
    TimeoutError as SDKTimeoutError,
    UsageLimitExceededError as SDKUsageLimitExceededError,
)
from gemini_web_core.constants import is_generation_failure_reply
from gemini_web_core.domain.results import DomainErrorCode, classify_exception
from gemini_web_core.services.process_session_transport import (
    ProcessSessionAttachmentError,
    ProcessSessionUncertainError,
)

from .bard_errors import classify_gateway_bard_error
from .quota_reserve import QuotaReserveExceededError
from .redaction import redact_gateway_text

_DISCONNECT_POLL_SECONDS = 1.0
_CODE_1095_PACE_SECONDS = 4.0
_CODE_1095_COOLDOWN_SECONDS = 20.0
_PS_HEAVY_PACE_SECONDS = 2.0
_ABUSE_PAUSE_SECONDS = 1800.0
_DEFAULT_JITTER_MIN_MS = 150
_DEFAULT_JITTER_MAX_MS = 650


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

    def __init__(
        self, message: str = "Gateway concurrency limit reached; retry shortly.", *, retry_after: int = 5
    ) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after


class _ChatUpstreamError(RuntimeError):
    """HTTP Chat preserves its upstream failure without dispatching another turn."""

    def __init__(
        self, message: str, *, original_error: Exception | None = None, completed_failure: bool = False
    ) -> None:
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
    bard_info = classify_gateway_bard_error(error)
    if bard_info is not None:
        if bard_info.bucket in {"quota_exhausted", "auth_expired", "activity_required", "account_gate"}:
            return False
        if bard_info.bucket in {"throttle_overload", "transient_service", "session_evict"}:
            return True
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
            redact_gateway_text(str(err)),
            {"Retry-After": str(err.retry_after_seconds), "x-should-retry": "false"},
        )
    if isinstance(err, _GatewayOverloadedError):
        status = 529 if anthropic else 429
        err_type = "overloaded_error" if anthropic else "rate_limit_error"
        return status, err_type, redact_gateway_text(str(err)), {"Retry-After": str(max(1, err.retry_after_seconds))}
    if isinstance(err, _StreamGenerateRateLimitedError):
        return (
            429,
            "rate_limit_error",
            redact_gateway_text(str(err)),
            {"Retry-After": str(max(1, err.retry_after_seconds))},
        )
    if isinstance(err, QuotaReserveExceededError):
        return (
            429,
            "rate_limit_error",
            redact_gateway_text(str(err)),
            {"Retry-After": str(max(1, err.retry_after_seconds))},
        )
    if isinstance(err, _ChatUpstreamError) and err.completed_failure:
        return 502, "api_error", redact_gateway_text(str(err)), {"x-should-retry": "false"}
    gen_fail_fn = _http_api_attr("is_generation_failure_reply", is_generation_failure_reply)
    if gen_fail_fn(str(err)):
        return 502, "api_error", redact_gateway_text(str(err)), retry_headers
    raw_upstream = isinstance(err, (_ChatUpstreamError, ProcessSessionUncertainError, ProcessSessionAttachmentError))
    original_error = err.original_error if isinstance(err, _ChatUpstreamError) else None
    bard_info = classify_gateway_bard_error(original_error or err)
    if bard_info is not None:
        if bard_info.bucket == "auth_expired":
            msg = str(err) if raw_upstream else (bard_info.action_hint or str(err))
            return 401, "authentication_error", redact_gateway_text(msg), retry_headers
        if bard_info.bucket == "activity_required":
            msg = bard_info.action_hint or (
                "Gemini Apps Activity must be enabled at https://myactivity.google.com/product/gemini to use this feature."
            )
            return (
                403,
                "permission_error" if anthropic else "permission_denied",
                redact_gateway_text(msg),
                {**retry_headers, "x-should-retry": "false"},
            )
        if bard_info.bucket == "quota_exhausted":
            msg = (
                f"Gemini Web quota exhausted ({bard_info.name}, code {bard_info.code}). {bard_info.action_hint}".strip()
            )
            return 429, "rate_limit_error", redact_gateway_text(msg), {**retry_headers, "Retry-After": "60"}
        if bard_info.bucket == "throttle_overload":
            return (
                429,
                "rate_limit_error",
                redact_gateway_text(str(err)),
                {**retry_headers, "Retry-After": str(int(_CODE_1095_COOLDOWN_SECONDS))},
            )
        if bard_info.bucket == "transient_service":
            return (
                503,
                "overloaded_error" if anthropic else "server_error",
                redact_gateway_text(str(err)),
                {**retry_headers, "Retry-After": "5"},
            )
        if bard_info.bucket == "account_gate":
            msg = bard_info.action_hint or str(err)
            return (
                403,
                "permission_error" if anthropic else "permission_denied",
                redact_gateway_text(msg),
                {**retry_headers, "x-should-retry": "false"},
            )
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
        return 401, "authentication_error", redact_gateway_text(msg), retry_headers
    if classified.error and classified.error.code == DomainErrorCode.RATE_LIMITED:
        retry_after = getattr(original_error or err, "retry_after_seconds", None)
        wait = int(retry_after) if isinstance(retry_after, (int, float)) and retry_after > 0 else 30
        return (
            429,
            "rate_limit_error",
            redact_gateway_text(str(err) if raw_upstream else classified.error.message),
            {**retry_headers, "Retry-After": str(wait)},
        )
    msg = str(err) if raw_upstream else (classified.error.message if classified.error else str(err))
    return 502, "api_error", redact_gateway_text(msg), retry_headers


def _api_error_status_and_message(err: Exception) -> tuple[int, str]:
    status, _err_type, msg, _hdrs = _api_error_response_parts(err, anthropic=True)
    return status, msg
