"""Quota caching, rate-limit shielding, and /v1/quota route handler."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import suppress
import inspect
import math
import os
import sys
import time
from typing import Any

from starlette.requests import Request
from starlette.responses import JSONResponse

from gemini_web_core.client_wrapper import get_gemini_client, initialize_client
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.services.quota import fetch_initialized_quota_summary

from .concurrency import _ConcurrencyLimiter

_DEFAULT_QUOTA_CACHE_TTL_SECONDS = 60.0
_QUOTA_ERROR_BACKOFF_BASE_SECONDS = 15.0
_QUOTA_ERROR_BACKOFF_MAX_SECONDS = 120.0


def _rg_mod() -> Any:
    return sys.modules.get("gemini_web_gateway.routes_gateway")


def _rg_attr(name: str, default: Any) -> Any:
    mod = _rg_mod()
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)
    return default


def _quota_cache_ttl_seconds() -> float:
    raw = os.environ.get("GEMINI_API_QUOTA_CACHE_SECONDS", "").strip()
    if not raw:
        return _DEFAULT_QUOTA_CACHE_TTL_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return _DEFAULT_QUOTA_CACHE_TTL_SECONDS
    if not math.isfinite(parsed) or parsed < 0:
        return _DEFAULT_QUOTA_CACHE_TTL_SECONDS
    return parsed


def _is_quota_rate_limited(
    limiter: _ConcurrencyLimiter,
    get_client_fn: Any,
    init_client_fn: Any,
) -> bool:
    with suppress(Exception):
        if float(limiter.abuse_pause_remaining()) > 0:
            return True
    if get_client_fn is get_gemini_client and init_client_fn is initialize_client:
        from gemini_web_core import client_wrapper

        cm = getattr(client_wrapper, "_client_manager", None)
        is_rl = getattr(cm, "is_rate_limited", None)
        if callable(is_rl):
            with suppress(Exception):
                if bool(is_rl()):
                    return True
    return False


def _is_rate_limit_error(error: Any) -> bool:
    if error is None:
        return False
    code = getattr(error, "code", None)
    code_val = getattr(code, "value", code)
    if str(code_val or "").strip().lower() == "rate_limited":
        return True
    msg = str(getattr(error, "message", error) or "").lower()
    return any(
        tok in msg
        for tok in ("rate limit", "rate_limit", "http 429", "status 429", "temporarily limited", "temporarily blocked")
    )


def build_quota_handler(
    *,
    limiter: _ConcurrencyLimiter,
    http_api_attr: Callable[[str, Any], Any],
) -> Callable[[Request], Any]:
    """Create the /v1/quota handler while respecting routes_gateway & http_api monkeypatches."""
    quota_lock = asyncio.Lock()
    quota_cached_data: Any = None
    quota_cached_at: float | None = None
    quota_cached_account: str | None = None
    quota_err_failures = 0
    quota_err_backoff_until = 0.0
    quota_err_account: str | None = None
    quota_err_last_msg: str | None = None

    async def quota(request: Request) -> JSONResponse:
        nonlocal quota_cached_data, quota_cached_at, quota_cached_account
        nonlocal quota_err_failures, quota_err_backoff_until, quota_err_account, quota_err_last_msg
        get_client_fn = http_api_attr("get_gemini_client", _rg_attr("get_gemini_client", get_gemini_client))
        init_client_fn = http_api_attr("initialize_client", _rg_attr("initialize_client", initialize_client))
        fetch_quota_fn = http_api_attr(
            "fetch_initialized_quota_summary",
            _rg_attr("fetch_initialized_quota_summary", fetch_initialized_quota_summary),
        )
        acct_fn = http_api_attr("current_account_key", _rg_attr("current_account_key", current_account_key))
        is_rl_fn = _rg_attr("_is_quota_rate_limited", _is_quota_rate_limited)
        ttl_fn = _rg_attr("_quota_cache_ttl_seconds", _quota_cache_ttl_seconds)

        account_key = acct_fn()
        refresh_raw = request.query_params.get("refresh", "").strip().lower()
        force_refresh = refresh_raw in {"1", "true", "yes"}
        ttl = ttl_fn()

        def _matching_cached_data() -> Any:
            if quota_cached_data is not None and quota_cached_account == account_key:
                return quota_cached_data
            return None

        def _shielded_response() -> JSONResponse:
            cached = _matching_cached_data()
            if cached is not None:
                return JSONResponse(
                    {
                        "ok": True,
                        "data": cached,
                        "error": None,
                        "cached": True,
                        "stale": True,
                        "rate_limited": True,
                    },
                    status_code=200,
                )
            return JSONResponse(
                {
                    "ok": False,
                    "data": None,
                    "error": "Gemini rate-limit cooldown active; skipped upstream quota probe.",
                    "rate_limited": True,
                },
                status_code=503,
            )

        def _error_backoff_response() -> JSONResponse:
            cached = _matching_cached_data()
            if cached is not None:
                return JSONResponse(
                    {"ok": True, "data": cached, "error": None, "cached": True, "stale": True},
                    status_code=200,
                )
            return JSONResponse(
                {
                    "ok": False,
                    "data": None,
                    "error": quota_err_last_msg or "Upstream quota probe backing off after transient error.",
                },
                status_code=503,
            )

        if is_rl_fn(limiter, get_client_fn, init_client_fn):
            return _shielded_response()

        now = time.monotonic()
        cached_now = _matching_cached_data()
        if not force_refresh and ttl > 0 and cached_now is not None and quota_cached_at is not None:
            if (now - quota_cached_at) < ttl:
                return JSONResponse(
                    {"ok": True, "data": cached_now, "error": None, "cached": True},
                    status_code=200,
                )
        if not force_refresh and ttl > 0 and quota_err_account == account_key and now < quota_err_backoff_until:
            return _error_backoff_response()

        async with quota_lock:
            account_key = acct_fn()
            if is_rl_fn(limiter, get_client_fn, init_client_fn):
                return _shielded_response()
            now = time.monotonic()
            cached_locked = _matching_cached_data()
            if not force_refresh and ttl > 0 and cached_locked is not None and quota_cached_at is not None:
                if (now - quota_cached_at) < ttl:
                    return JSONResponse(
                        {"ok": True, "data": cached_locked, "error": None, "cached": True},
                        status_code=200,
                    )
            if not force_refresh and ttl > 0 and quota_err_account == account_key and now < quota_err_backoff_until:
                return _error_backoff_response()

            accepts_wait_on_cooldown = False
            with suppress(TypeError, ValueError):
                sig = inspect.signature(fetch_quota_fn)
                param = sig.parameters.get("wait_on_cooldown")
                if param is not None or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    accepts_wait_on_cooldown = True

            if accepts_wait_on_cooldown:
                res = await fetch_quota_fn(get_client_fn, init_client_fn, wait_on_cooldown=False)
            else:
                res = await fetch_quota_fn(get_client_fn, init_client_fn)

            if res.ok and res.data is not None:
                quota_cached_data = res.data
                quota_cached_at = time.monotonic()
                quota_cached_account = acct_fn()
                quota_err_failures = 0
                quota_err_backoff_until = 0.0
                quota_err_account = None
                quota_err_last_msg = None
                rg = _rg_mod()
                if rg is not None:
                    rg._latest_quota_snapshot = res.data
                    rg._latest_quota_account = quota_cached_account
                    rg._latest_quota_captured_at = quota_cached_at
                return JSONResponse(
                    {"ok": True, "data": res.data, "error": None, "cached": False},
                    status_code=200,
                )

            cached_fallback = _matching_cached_data()
            if _is_rate_limit_error(res.error) and cached_fallback is not None:
                return JSONResponse(
                    {
                        "ok": True,
                        "data": cached_fallback,
                        "error": None,
                        "cached": True,
                        "stale": True,
                        "rate_limited": True,
                    },
                    status_code=200,
                )

            err_msg = res.error.message if res.error else None
            if ttl > 0:
                if quota_err_account != account_key:
                    quota_err_failures = 0
                quota_err_failures += 1
                quota_err_account = account_key
                quota_err_last_msg = err_msg
                delay = min(
                    _QUOTA_ERROR_BACKOFF_MAX_SECONDS,
                    _QUOTA_ERROR_BACKOFF_BASE_SECONDS * (2 ** (quota_err_failures - 1)),
                )
                quota_err_backoff_until = time.monotonic() + delay

            return JSONResponse(
                {"ok": False, "data": res.data, "error": err_msg},
                status_code=503,
            )

    return quota
