"""Local Anthropic + OpenAI HTTP API gateway over Gemini Web."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

try:
    __version__ = version("gemini-web-gateway")
except PackageNotFoundError:
    __version__ = "0.1.43"

if TYPE_CHECKING:
    from .http_api import create_app, gateway_runtime_summary

__all__ = ["__version__", "create_app", "gateway_runtime_summary"]


def __getattr__(name: str) -> Any:
    if name in ("create_app", "gateway_runtime_summary"):
        from . import http_api

        val = getattr(http_api, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
