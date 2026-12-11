"""CLI entrypoint for gemini-web-gateway (local Anthropic + OpenAI HTTP API)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import sys

import uvicorn
from gemini_web_core.client_wrapper import init_startup_infrastructure

from . import __version__
from .http_api import create_app, gateway_runtime_summary


def load_mcp_env_defaults(config_path: Path | None = None) -> None:
    """Populate unset GEMINI_* defaults from local mcp_config.json if present."""
    if os.environ.get("GEMINI_WEB_CLI_NO_CONFIG") == "1":
        return
    path = config_path or (Path.home() / ".gemini/config/mcp_config.json")
    if not path.is_file():
        return
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    servers = raw.get("mcpServers") if isinstance(raw, dict) else None
    if not isinstance(servers, dict):
        return
    for server_key in ("gemini-web-mcp", "gemini-function", "gemini-account"):
        entry = servers.get(server_key)
        env = entry.get("env") if isinstance(entry, dict) else None
        if isinstance(env, dict):
            for k, v in env.items():
                if k.startswith("GEMINI_") and isinstance(v, str) and k not in os.environ:
                    os.environ[k] = v


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemini-web-gateway",
        description="Local Anthropic + OpenAI HTTP API gateway over Gemini Web.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=18090, help="Bind port (default: 18090).")
    parser.add_argument("--log-level", default="info", help="Uvicorn log level (default: info).")
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer / x-api-key secret for gateway auth (or set GEMINI_GATEWAY_API_KEY).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    load_mcp_env_defaults()
    if args.api_key:
        os.environ["GEMINI_GATEWAY_API_KEY"] = args.api_key
    init_startup_infrastructure()
    summary = gateway_runtime_summary()
    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    base_url = f"http://{display_host}:{args.port}"
    ps_models = ", ".join(summary["process_session_models"]) or "stream_generate only"
    lines = [
        f"gemini-web-gateway v{__version__} listening on http://{args.host}:{args.port}",
        f"  Anthropic base URL : {base_url}",
        f"  OpenAI base URL    : {base_url}/v1",
        f"  Health / Models    : {base_url}/health  |  {base_url}/v1/models",
        f"  Temporary chat     : {'on' if summary['temporary_chat'] else 'off'}",
        f"  Chat transport     : {ps_models}",
        f"  Gateway auth       : {'required' if summary['auth_required'] else 'open (localhost)'}",
    ]
    print("\n".join(lines), file=sys.stderr, flush=True)
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
