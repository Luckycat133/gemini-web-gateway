"""CLI entrypoint for gemini-web-gateway (local Anthropic + OpenAI HTTP API)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import fcntl
import ipaddress
import json
import logging
import os
from pathlib import Path
import shutil
import stat
import sys
import time
from typing import Any

from . import __version__

logger = logging.getLogger(__name__)


def __getattr__(name: str) -> Any:
    if name == "uvicorn":
        import uvicorn as _uvicorn

        globals()["uvicorn"] = _uvicorn
        return _uvicorn
    if name in ("create_app", "gateway_runtime_summary"):
        from . import http_api

        val = getattr(http_api, name)
        globals()[name] = val
        return val
    if name == "init_startup_infrastructure":
        from gemini_web_core.client_wrapper import init_startup_infrastructure as _init

        globals()["init_startup_infrastructure"] = _init
        return _init
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_DEFAULT_LOG_MAX_BYTES = 5 * 1024 * 1024
_DEFAULT_LOG_BACKUPS = 2
_LOG_ROTATION_WARN_INTERVAL_SECONDS = 300.0
_last_log_rotation_warn_at: float = 0.0


def _log_rotation_warning(message: str, exc: OSError) -> None:
    """Emit a throttled warning log so repeated OSError rotation failures stay visible."""
    global _last_log_rotation_warn_at
    now = time.monotonic()
    if now - _last_log_rotation_warn_at >= _LOG_ROTATION_WARN_INTERVAL_SECONDS:
        _last_log_rotation_warn_at = now
        logger.warning("%s: %s", message, exc)


def _resolve_log_max_bytes(override: int | None = None) -> int:
    if override is not None:
        return max(0, int(override))
    raw = os.environ.get("GEMINI_API_LOG_MAX_BYTES", "").strip()
    if not raw:
        return _DEFAULT_LOG_MAX_BYTES
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_LOG_MAX_BYTES


def _discover_redirected_log_path() -> Path | None:
    """Return the regular file path behind stderr/stdout when redirected (e.g. launchd).

    Checks GEMINI_API_LOG_PATH first, then inspects redirected stdio descriptors,
    and finally falls back to ~/.local/state/crouter/logs/gemini-web-api.log.
    """
    explicit = os.environ.get("GEMINI_API_LOG_PATH", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    f_getpath = getattr(fcntl, "F_GETPATH", None)
    default_candidate = Path.home() / ".local" / "state" / "crouter" / "logs" / "gemini-web-api.log"
    for stream in (sys.stderr, sys.stdout):
        try:
            fd = stream.fileno()
            st = os.fstat(fd)
        except (OSError, ValueError, AttributeError):
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        if f_getpath is not None:
            try:
                raw_path = fcntl.fcntl(fd, f_getpath, b"\x00" * 1024)
                decoded = raw_path.split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
                if decoded:
                    return Path(decoded)
            except OSError:
                pass
        try:
            cand_st = default_candidate.stat()
            if cand_st.st_dev == st.st_dev and cand_st.st_ino == st.st_ino:
                return default_candidate
        except OSError:
            pass
    return default_candidate if default_candidate.is_file() else None


def rotate_gateway_log_if_needed(
    log_path: Path | None = None,
    *,
    max_bytes: int | None = None,
    backups: int = _DEFAULT_LOG_BACKUPS,
) -> bool:
    """Copy-truncate the gateway log when it exceeds max_bytes (safe with launchd open FDs)."""
    limit = _resolve_log_max_bytes(max_bytes)
    if limit <= 0:
        return False
    target = log_path or _discover_redirected_log_path()
    if target is None or not target.is_file():
        return False
    try:
        st = target.stat()
    except OSError as exc:
        _log_rotation_warning("Failed to stat gateway log for rotation", exc)
        return False
    if st.st_size <= limit:
        return False
    keep = max(0, int(backups))
    try:
        if keep > 0:
            for idx in range(keep, 1, -1):
                src = target.with_name(f"{target.name}.{idx - 1}")
                dst = target.with_name(f"{target.name}.{idx}")
                if src.is_file():
                    os.replace(src, dst)
            shutil.copy2(target, target.with_name(f"{target.name}.1"))
        with target.open("r+b") as handle:
            handle.truncate(0)
        for stream in (sys.stderr, sys.stdout):
            try:
                stream.flush()
                fd = stream.fileno()
                fd_st = os.fstat(fd)
                if stat.S_ISREG(fd_st.st_mode) and fd_st.st_dev == st.st_dev and fd_st.st_ino == st.st_ino:
                    os.ftruncate(fd, 0)
                    os.lseek(fd, 0, os.SEEK_SET)
            except (OSError, ValueError, AttributeError):
                pass
        return True
    except OSError as exc:
        _log_rotation_warning("Failed to rotate gateway log", exc)
        return False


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


def _is_loopback_bind_host(host: str) -> bool:
    normalized = host.strip().lower()
    if not normalized:
        return False
    if normalized == "localhost":
        return True
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    if "%" in normalized:
        normalized = normalized.split("%", 1)[0]
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _validate_port(value: int) -> int:
    if not (1 <= value <= 65535):
        raise argparse.ArgumentTypeError(f"Port must be in 1..65535, got {value}")
    return value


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
    parser.add_argument(
        "--allow-unauthenticated-remote",
        action="store_true",
        default=False,
        help="Allow binding to a non-loopback host without GEMINI_GATEWAY_API_KEY.",
    )
    return parser


def _configure_gateway_logging(log_level: str) -> None:
    """Install timestamped stderr logging for gateway/core loggers if root has no handlers."""
    root = logging.getLogger()
    if root.handlers:
        return
    level_name = str(log_level or "info").strip().upper()
    level = getattr(logging, level_name, logging.INFO)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root.addHandler(handler)
    root.setLevel(level)


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    _validate_port(args.port)
    _configure_gateway_logging(args.log_level)
    rotate_gateway_log_if_needed()
    load_mcp_env_defaults()
    # Always run a fresh bootstrap + abuse_status check on long-lived gateway startup.
    os.environ.setdefault("GEMINI_API_FRESH_INIT", "1")
    if args.api_key:
        os.environ["GEMINI_GATEWAY_API_KEY"] = args.api_key
    init_fn = globals().get("init_startup_infrastructure") or __getattr__("init_startup_infrastructure")
    summary_fn = globals().get("gateway_runtime_summary") or __getattr__("gateway_runtime_summary")
    create_app_fn = globals().get("create_app") or __getattr__("create_app")
    uvicorn_mod = globals().get("uvicorn") or __getattr__("uvicorn")
    init_fn()
    summary = summary_fn()
    allow_remote_unauth = args.allow_unauthenticated_remote or (
        os.environ.get("GEMINI_GATEWAY_ALLOW_UNAUTHENTICATED_REMOTE", "").strip().lower() in {"1", "true", "yes", "on"}
    )
    if not _is_loopback_bind_host(args.host) and not summary["auth_required"] and not allow_remote_unauth:
        raise SystemExit(
            f"Refusing to bind to non-loopback host {args.host!r} without gateway authentication. "
            "Set GEMINI_GATEWAY_API_KEY (or --api-key), or pass --allow-unauthenticated-remote / "
            "GEMINI_GATEWAY_ALLOW_UNAUTHENTICATED_REMOTE=1 to opt in."
        )
    display_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    base_url = f"http://{display_host}:{args.port}"
    ps_models = ", ".join(summary["process_session_models"]) or "stream_generate only"
    lines = [
        f"gemini-web-gateway v{__version__} listening on http://{args.host}:{args.port}",
        f"  Anthropic base URL : {base_url}",
        f"  OpenAI base URL    : {base_url}/v1",
        f"  Responses API      : {base_url}/v1/responses  (alias: {base_url}/responses)",
        f"  Health / Models    : {base_url}/health  |  {base_url}/v1/models",
        f"  Temporary chat     : {'on' if summary['temporary_chat'] else 'off'}",
        f"  Chat transport     : {ps_models}",
        f"  Gateway auth       : {'required' if summary['auth_required'] else 'open (localhost)'}",
    ]
    print("\n".join(lines), file=sys.stderr, flush=True)
    uvicorn_mod.run(create_app_fn(), host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
