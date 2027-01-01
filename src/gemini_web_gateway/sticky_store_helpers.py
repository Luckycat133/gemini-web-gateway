"""Top-level configuration, hook, and remote chat cleanup helpers for sticky_store."""

from __future__ import annotations

import asyncio
from contextlib import suppress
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
from gemini_web_core.infrastructure.account_identity import current_account_key
from gemini_web_core.remote_chat_cleanup_manager import default_cleanup_guard
from gemini_web_core.services.web_context_transport import delete_task_metadata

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
    return parsed if math.isfinite(parsed) and parsed > 0 else _STICKY_IDLE_TTL_SECONDS


def _sweep_interval() -> float:
    raw = os.environ.get("GEMINI_API_SWEEP_INTERVAL", "").strip()
    if not raw:
        return _SWEEP_INTERVAL_SECONDS
    try:
        parsed = float(raw)
    except ValueError:
        return _SWEEP_INTERVAL_SECONDS
    if not math.isfinite(parsed):
        return _SWEEP_INTERVAL_SECONDS
    return parsed if parsed > 0 else 0.0


async def _cleanup_chat_ids(
    cids: list[str],
    *,
    retry_delay: float = 0.0,
    owner_account: str | None = None,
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


__all__ = [
    "_STICKY_IDLE_TTL_SECONDS",
    "_STICKY_MAX_CHECKPOINTS_PER_CHAT",
    "_STICKY_MAX_SESSIONS",
    "_SWEEP_INTERVAL_SECONDS",
    "_UNCERTAIN_REQUEST_TTL_SECONDS",
    "_cleanup_chat_ids",
    "_http_api_attr",
    "_sticky_idle_ttl",
    "_sweep_interval",
    "_time_mod",
    "_uncertain_fence_ttl_seconds",
]
