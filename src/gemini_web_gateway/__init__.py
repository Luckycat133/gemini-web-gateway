"""Local Anthropic + OpenAI HTTP API gateway over Gemini Web."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("gemini-web-gateway")
except PackageNotFoundError:
    __version__ = "0.1.31"

from .http_api import create_app, gateway_runtime_summary

__all__ = ["__version__", "create_app", "gateway_runtime_summary"]
