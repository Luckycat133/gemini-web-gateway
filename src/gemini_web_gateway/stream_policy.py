"""Stream routing, timeout, retry-budget, and hook-resolution policy helpers."""

from __future__ import annotations

import math
import os
import sys
from typing import Any

from gemini_web_core.services.process_session_transport import (
    is_process_session_metadata,
    process_session_enabled,
    process_session_models,
    supports_process_session_files,
)

from .protocol import _MODEL_BASE_ALIASES
from .routes_gateway import _ps_max_prompt_bytes

_CODE_1095_BACKOFF_SECONDS = (2.0,)
_COMPLETED_FAILURE_BACKOFF_SECONDS = (2.0, 5.0)
_LARGE_TOOL_RESULT_ANCHOR_BYTES = 16_000
_SLOW_WAIT_WARNING_MS = 60_000
_SLOW_ELAPSED_WARNING_MS = 180_000


def _resolve_hook(name: str, default: Any) -> Any:
    mod = sys.modules.get("gemini_web_gateway.http_api")
    if mod is not None:
        return getattr(mod, name, default)
    return default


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
    if not _resolve_hook("process_session_enabled", process_session_enabled)():
        return False
    canonical_model = _MODEL_BASE_ALIASES.get((model or "").strip().lower(), model)
    if (
        canonical_model not in _resolve_hook("process_session_models", process_session_models)()
        or thinking_level not in {"low", "medium", "high"}
        or not _resolve_hook("supports_process_session_files", supports_process_session_files)(file_paths)
    ):
        return False
    max_bytes = _ps_max_prompt_bytes()
    if max_bytes > 0 and prompt_bytes > max_bytes:
        return False
    if existing_meta is not None and not _resolve_hook("is_process_session_metadata", is_process_session_metadata)(
        existing_meta
    ):
        return False
    return bool(getattr(client, "_running", False) and getattr(client, "build_label", None))


def _upstream_timeout(thinking_level: str = "medium", model: str = "helium") -> float:
    """Leave generation uncapped unless an explicit positive budget is configured."""
    raw = os.environ.get("GEMINI_API_UPSTREAM_TIMEOUT", "").strip()
    if not raw:
        return 0.0
    try:
        parsed = float(raw)
    except ValueError:
        return 0.0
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
