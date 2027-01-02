"""Bridge helpers for core BardErrorCode classification and best-effort NkpXw AbortGeneration."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
import importlib
import logging
from typing import Any

from gemini_web_core.utils import extract_remote_chat_id

logger = logging.getLogger(__name__)

_ABORT_TIMEOUT_SECONDS = 1.5
_BACKGROUND_ABORT_TASKS: set[asyncio.Task[Any]] = set()

_FALLBACK_THROTTLE_CODES = frozenset({1088, 1095, 1155, 1159})
_FALLBACK_TRANSIENT_CODES = frozenset({1162, 1186})
_FALLBACK_QUOTA_CODES = frozenset(
    {1023, 1030, 1031, 1032, 1036, 1037, 1053, 1055, 1056, 1068, 1069, 1071, 1075, 1087, 1093, 1173}
)
_FALLBACK_AUTH_CODES = frozenset({1016})
_FALLBACK_ACTIVITY_CODES = frozenset({1041})
_FALLBACK_SESSION_EVICT_CODES = frozenset({1050, 1097, 1156, 1157, 1174, 1181, 1185, 1196, 1281})


@dataclass(frozen=True)
class GatewayBardError:
    """Normalized BardErrorCode classification used across gateway retry & HTTP mapping."""

    code: int
    name: str
    bucket: str
    http_status: int
    retryable: bool
    evict_sticky: bool
    action_hint: str


def _load_core_bard_module() -> Any:
    try:
        return importlib.import_module("gemini_web_core.infrastructure.bard_error_codes")
    except Exception:
        return None


def classify_gateway_bard_error(error: Any) -> GatewayBardError | None:
    """Extract and classify a numeric Gemini Web BardErrorCode from an error or message."""
    if error is None:
        return None
    core_mod = _load_core_bard_module()
    if core_mod is not None:
        extract_fn = getattr(core_mod, "extract_bard_error_code", None)
        classify_fn = getattr(core_mod, "classify_bard_error_code", None)
        if callable(extract_fn) and callable(classify_fn):
            code = extract_fn(error)
            if code is None and isinstance(error, BaseException):
                orig = getattr(error, "original_error", None)
                if orig is not None:
                    code = extract_fn(orig)
            if isinstance(code, int):
                info = classify_fn(code)
                return GatewayBardError(
                    code=int(info.code),
                    name=str(info.name),
                    bucket=str(info.bucket),
                    http_status=int(info.http_status),
                    retryable=bool(info.retryable),
                    evict_sticky=bool(info.evict_sticky),
                    action_hint=str(info.action_hint),
                )
            return None

    # Minimal fallback when running against an older gemini-web-core without bard_error_codes.
    text = str(error)
    for code in (
        *_FALLBACK_THROTTLE_CODES,
        *_FALLBACK_TRANSIENT_CODES,
        *_FALLBACK_QUOTA_CODES,
        *_FALLBACK_AUTH_CODES,
        *_FALLBACK_ACTIVITY_CODES,
        *_FALLBACK_SESSION_EVICT_CODES,
    ):
        if f"code: {code}" in text or f"code={code}" in text or f"[{code}]" in text:
            if code in _FALLBACK_THROTTLE_CODES:
                return GatewayBardError(code, f"BARD_ERROR_{code}", "throttle_overload", 429, True, False, "")
            if code in _FALLBACK_TRANSIENT_CODES:
                return GatewayBardError(code, f"BARD_ERROR_{code}", "transient_service", 503, True, False, "")
            if code in _FALLBACK_QUOTA_CODES:
                return GatewayBardError(code, f"BARD_ERROR_{code}", "quota_exhausted", 429, False, False, "")
            if code in _FALLBACK_AUTH_CODES:
                return GatewayBardError(code, "UNAUTHENTICATED", "auth_expired", 401, False, True, "")
            if code in _FALLBACK_ACTIVITY_CODES:
                return GatewayBardError(
                    code,
                    "REQUIRES_ACTIVITY_ON",
                    "activity_required",
                    403,
                    False,
                    False,
                    "Enable Gemini Apps Activity at myactivity.google.com/product/gemini and retry.",
                )
            return GatewayBardError(code, f"BARD_ERROR_{code}", "session_evict", 409, True, True, "")
    return None


def extract_stream_abort_ids(response: Any, fallback_cid: str | None = None) -> tuple[str | None, str | None]:
    """Extract (chat_id, response_id) from a partial stream chunk/response for NkpXw abort."""
    cid: str | None = None
    rid: str | None = None
    if response is not None:
        raw_cid = getattr(response, "cid", None)
        if isinstance(raw_cid, str) and raw_cid.startswith("c_"):
            cid = raw_cid
        raw_rid = getattr(response, "rid", None)
        if isinstance(raw_rid, str) and raw_rid.startswith("r_"):
            rid = raw_rid
        meta = getattr(response, "metadata", None)
        if isinstance(meta, (list, tuple)):
            if not cid and len(meta) >= 1 and isinstance(meta[0], str) and meta[0].startswith("c_"):
                cid = meta[0]
            if not rid and len(meta) >= 2 and isinstance(meta[1], str) and meta[1].startswith("r_"):
                rid = meta[1]
        if not cid:
            extracted = extract_remote_chat_id(response)
            if isinstance(extracted, str) and extracted.startswith("c_"):
                cid = extracted
    if not cid and isinstance(fallback_cid, str) and fallback_cid.startswith("c_"):
        cid = fallback_cid
    return cid, rid


def schedule_abort_generation(
    client: Any,
    *,
    chat_id: str | None,
    response_id: str | None = None,
    timeout: float = _ABORT_TIMEOUT_SECONDS,
) -> asyncio.Task[Any] | None:
    """Fire a non-blocking, short-bounded best-effort NkpXw AbortGeneration call."""
    if not client or not chat_id:
        return None
    method = getattr(client, "abort_generation", None)
    core_fn: Any = None
    if not callable(method):
        if not callable(getattr(client, "_batch_execute", None)):
            return None
        try:
            ext_mod = importlib.import_module("gemini_web_core.infrastructure.extended_rpcs")
            core_fn = getattr(ext_mod, "abort_generation", None)
        except Exception:
            return None
        if not callable(core_fn):
            return None

    async def _run() -> None:
        with suppress(Exception, asyncio.CancelledError):
            if callable(method):
                coro = method(chat_id, response_id=response_id, timeout=timeout)
            else:
                coro = core_fn(client, chat_id, response_id=response_id, timeout=timeout)
            await asyncio.wait_for(coro, timeout=timeout + 0.5)

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    task = loop.create_task(_run())
    _BACKGROUND_ABORT_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_ABORT_TASKS.discard)
    return task
