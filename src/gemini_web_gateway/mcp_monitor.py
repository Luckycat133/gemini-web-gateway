"""Read-only SQLite monitor for MCP product-line operations, guards, and cleanup."""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import suppress
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

_DEFAULT_LIMIT = 30
_MIN_LIMIT = 1
_MAX_LIMIT = 100
_SQLITE_TIMEOUT_SECONDS = 1.5
_OPERATION_STATES = ("running", "partial", "completed", "failed", "cancelled")


def _candidate_db_paths(*, db_name: str) -> list[Path]:
    """Canonical MCP ledger lives at the state root; `dsh/` is a legacy DeepSeek
    Harness location kept as fallback so pre-fix gateways still read it."""
    home = Path.home()
    return [
        home / ".local" / "state" / "gemini-web-mcp" / db_name,
        home / ".local" / "state" / "gemini-web-mcp" / "dsh" / db_name,
    ]


def _default_operation_db_paths() -> list[Path]:
    env_path = os.environ.get("GEMINI_OPERATION_DB_PATH", "").strip()
    if env_path:
        return [Path(env_path).expanduser()]
    return _candidate_db_paths(db_name="operations.sqlite3")


def _default_cleanup_db_paths() -> list[Path]:
    env_path = os.environ.get("GEMINI_CLEANUP_DB_PATH", "").strip()
    if env_path:
        return [Path(env_path).expanduser()]
    return _candidate_db_paths(db_name="cleanup.sqlite3")


def _resolve_existing_paths(paths: Iterable[str | Path] | None, fallback: list[Path]) -> list[Path]:
    raw_paths = list(fallback) if paths is None else [Path(p).expanduser() for p in paths]
    resolved: list[Path] = []
    seen: set[Path] = set()
    for path in raw_paths:
        try:
            if not path.is_file():
                continue
            real = path.resolve()
        except OSError:
            continue
        if real in seen:
            continue
        seen.add(real)
        resolved.append(real)
    return resolved


def _open_readonly(path: Path) -> sqlite3.Connection | None:
    """Open a SQLite database read-only, handling idle and active WAL databases safely."""
    uri = f"{path.as_uri()}?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=_SQLITE_TIMEOUT_SECONDS)
        conn.row_factory = sqlite3.Row
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.Error:
        with suppress(Exception):
            conn.close()  # type: ignore[possibly-undefined]

    wal_path = Path(f"{path}-wal")
    has_nonempty_wal = False
    try:
        has_nonempty_wal = wal_path.is_file() and wal_path.stat().st_size > 0
    except OSError:
        has_nonempty_wal = False

    if not has_nonempty_wal:
        imm_uri = f"{path.as_uri()}?mode=ro&immutable=1"
        try:
            conn = sqlite3.connect(imm_uri, uri=True, timeout=_SQLITE_TIMEOUT_SECONDS)
            conn.row_factory = sqlite3.Row
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
            return conn
        except sqlite3.Error:
            with suppress(Exception):
                conn.close()

    try:
        conn = sqlite3.connect(str(path), timeout=_SQLITE_TIMEOUT_SECONDS)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.Error:
        with suppress(Exception):
            conn.close()
        return None


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    try:
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
            (table_name,),
        ).fetchone()
        return row is not None
    except sqlite3.Error:
        return False


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    try:
        rows = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
        return {str(r["name"]) for r in rows if r["name"] is not None}
    except sqlite3.Error:
        return set()


def _to_float(value: Any, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return num if num == num and num not in (float("inf"), float("-inf")) else default


def _normalize_state(raw_state: Any) -> str:
    state = str(raw_state or "").strip().lower()
    if state in {"running", "in_progress", "active", "queued", "pending"}:
        return "running"
    if state in {"partial", "degraded"}:
        return "partial"
    if state in {"completed", "complete", "succeeded", "done", "ok"}:
        return "completed"
    if state in {"failed", "error"}:
        return "failed"
    if state in {"cancelled", "canceled", "aborted"}:
        return "cancelled"
    return state or "unknown"


def read_mcp_monitor_snapshot(
    operation_db_paths: Iterable[str | Path] | None = None,
    cleanup_db_paths: Iterable[str | Path] | None = None,
    limit: int = _DEFAULT_LIMIT,
) -> dict[str, Any]:
    """Aggregate read-only MCP operation, guard, artifact, and cleanup telemetry."""
    clamped_limit = max(_MIN_LIMIT, min(_MAX_LIMIT, int(limit))) if not isinstance(limit, bool) else _DEFAULT_LIMIT
    now = time.time()

    op_paths = _resolve_existing_paths(operation_db_paths, _default_operation_db_paths())
    cl_paths = _resolve_existing_paths(cleanup_db_paths, _default_cleanup_db_paths())

    ops_by_id: dict[str, dict[str, Any]] = {}
    artifact_counts: dict[str, int] = {}
    artifact_first_meta: dict[str, tuple[str | None, str | None]] = {}
    artifacts_total = 0
    active_cooldowns: list[dict[str, Any]] = []
    active_slots: list[dict[str, Any]] = []
    web_approval_claims = 0
    mac_attached_task_chats = 0
    any_db_readable = False

    for path in op_paths:
        conn = _open_readonly(path)
        if conn is None:
            continue
        any_db_readable = True
        try:
            if _table_exists(conn, "operations"):
                cols = _table_columns(conn, "operations")
                select_cols = [
                    c
                    for c in (
                        "operation_id",
                        "operation",
                        "state",
                        "phase",
                        "requested_model",
                        "effective_backend",
                        "error_code",
                        "artifact_state",
                        "created_at",
                        "updated_at",
                    )
                    if c in cols
                ]
                if "operation_id" in select_cols:
                    rows = conn.execute(f"SELECT {', '.join(select_cols)} FROM operations").fetchall()
                    for row in rows:
                        op_id = str(row["operation_id"] or "").strip()
                        if not op_id:
                            continue
                        updated_at = _to_float(row["updated_at"] if "updated_at" in cols else 0.0)
                        created_at = _to_float(row["created_at"] if "created_at" in cols else 0.0)
                        existing = ops_by_id.get(op_id)
                        if existing is not None and existing["_updated_raw"] > updated_at:
                            continue
                        ops_by_id[op_id] = {
                            "operation_id": op_id,
                            "operation": str(row["operation"] if "operation" in cols else "") or "unknown",
                            "state": _normalize_state(row["state"] if "state" in cols else ""),
                            "phase": str(row["phase"] if "phase" in cols else "") or None,
                            "requested_model": str(row["requested_model"] if "requested_model" in cols else "") or None,
                            "effective_backend": str(row["effective_backend"] if "effective_backend" in cols else "")
                            or None,
                            "error_code": str(row["error_code"] if "error_code" in cols else "") or None,
                            "artifact_state": str(row["artifact_state"] if "artifact_state" in cols else "") or None,
                            "created_at": created_at,
                            "updated_at": updated_at,
                            "_updated_raw": updated_at,
                        }

            if _table_exists(conn, "operation_artifacts"):
                art_cols = _table_columns(conn, "operation_artifacts")
                has_op_id = "operation_id" in art_cols
                path_col = "local_path" if "local_path" in art_cols else ("path" if "path" in art_cols else None)
                has_mime = "mime_type" in art_cols
                if has_op_id:
                    proj = ["operation_id"]
                    proj.append(f"{path_col} AS path" if path_col else "NULL AS path")
                    proj.append("mime_type" if has_mime else "NULL AS mime_type")
                    art_rows = conn.execute(f"SELECT {', '.join(proj)} FROM operation_artifacts").fetchall()
                    for r in art_rows:
                        artifacts_total += 1
                        op_id = str(r["operation_id"] or "").strip()
                        if not op_id:
                            continue
                        artifact_counts[op_id] = artifact_counts.get(op_id, 0) + 1
                        raw_p = str(r["path"] or "").strip() if path_col else ""
                        raw_m = str(r["mime_type"] or "").strip() if has_mime else ""
                        if op_id not in artifact_first_meta and (raw_p or raw_m):
                            artifact_first_meta[op_id] = (raw_p or None, raw_m or None)
                else:
                    cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM operation_artifacts").fetchone()
                    if cnt_row is not None:
                        artifacts_total += int(cnt_row["cnt"] or 0)

            if _table_exists(conn, "media_quota_cooldowns"):
                cd_cols = _table_columns(conn, "media_quota_cooldowns")
                if {"media_type", "expires_at"}.issubset(cd_cols):
                    cd_rows = conn.execute(
                        "SELECT media_type, expires_at FROM media_quota_cooldowns WHERE expires_at > ?",
                        (now,),
                    ).fetchall()
                    for r in cd_rows:
                        exp = _to_float(r["expires_at"])
                        active_cooldowns.append(
                            {
                                "media_type": str(r["media_type"] or "unknown"),
                                "expires_at": exp,
                                "remaining_seconds": max(0.0, round(exp - now, 3)),
                            }
                        )

            if _table_exists(conn, "media_concurrency_slots"):
                sl_cols = _table_columns(conn, "media_concurrency_slots")
                if {"media_type", "operation_id", "expires_at"}.issubset(sl_cols):
                    sl_rows = conn.execute(
                        "SELECT media_type, operation_id, expires_at FROM media_concurrency_slots WHERE expires_at > ?",
                        (now,),
                    ).fetchall()
                    for r in sl_rows:
                        active_slots.append(
                            {
                                "media_type": str(r["media_type"] or "unknown"),
                                "operation_id": str(r["operation_id"] or ""),
                                "expires_at": _to_float(r["expires_at"]),
                            }
                        )

            if _table_exists(conn, "web_task_approval_claims"):
                row = conn.execute("SELECT COUNT(*) AS cnt FROM web_task_approval_claims").fetchone()
                if row is not None:
                    web_approval_claims += int(row["cnt"] or 0)

            if _table_exists(conn, "mac_attached_task_chats"):
                row = conn.execute("SELECT COUNT(*) AS cnt FROM mac_attached_task_chats").fetchone()
                if row is not None:
                    mac_attached_task_chats += int(row["cnt"] or 0)
        except sqlite3.Error:
            continue
        finally:
            conn.close()

    cleanup_pending = 0
    cleanup_due_pending = 0
    cleanup_completed = 0
    cleanup_retained = 0

    for path in cl_paths:
        conn = _open_readonly(path)
        if conn is None:
            continue
        any_db_readable = True
        try:
            if _table_exists(conn, "cleanup"):
                cl_cols = _table_columns(conn, "cleanup")
                state_col = "state" if "state" in cl_cols else "status" if "status" in cl_cols else None
                if state_col is not None:
                    has_due = "delete_at" in cl_cols
                    if has_due:
                        sql = (
                            f"SELECT LOWER(TRIM(COALESCE({state_col}, ''))) AS st, "
                            "COUNT(*) AS cnt, "
                            "SUM(CASE WHEN delete_at IS NOT NULL AND delete_at <= ? THEN 1 ELSE 0 END) AS due_cnt "
                            "FROM cleanup GROUP BY st"
                        )
                        rows = conn.execute(sql, (now,)).fetchall()
                    else:
                        sql = (
                            f"SELECT LOWER(TRIM(COALESCE({state_col}, ''))) AS st, "
                            "COUNT(*) AS cnt, "
                            "0 AS due_cnt "
                            "FROM cleanup GROUP BY st"
                        )
                        rows = conn.execute(sql).fetchall()
                    for r in rows:
                        status = str(r["st"] or "")
                        cnt = int(r["cnt"] or 0)
                        due_cnt = int(r["due_cnt"] or 0)
                        if status in {"pending", "queued"}:
                            cleanup_pending += cnt
                            cleanup_due_pending += due_cnt
                        elif status in {"completed", "done", "deleted"}:
                            cleanup_completed += cnt
                        elif status in {"retained", "kept", "pinned"}:
                            cleanup_retained += cnt
        except sqlite3.Error:
            continue
        finally:
            conn.close()

    ops_summary = {state: 0 for state in _OPERATION_STATES}
    ops_summary["total"] = 0
    tool_counts: dict[str, dict[str, Any]] = {}

    for op in ops_by_id.values():
        ops_summary["total"] += 1
        state = op["state"]
        if state in ops_summary:
            ops_summary[state] += 1
        tool_name = op["operation"]
        bucket = tool_counts.setdefault(
            tool_name,
            {"operation": tool_name, "total": 0, "completed": 0, "partial": 0, "running": 0, "failed": 0},
        )
        bucket["total"] += 1
        if state in bucket:
            bucket[state] += 1

    by_tool = sorted(
        tool_counts.values(),
        key=lambda item: (-int(item["total"]), str(item["operation"])),
    )

    ordered_ops = sorted(
        ops_by_id.values(),
        key=lambda item: (-float(item["_updated_raw"]), str(item["operation_id"])),
    )[:clamped_limit]

    recent_operations: list[dict[str, Any]] = []
    for op in ordered_ops:
        op_id = op["operation_id"]
        art_path, art_mime = artifact_first_meta.get(op_id, (None, None))
        entry: dict[str, Any] = {
            "operation_id": op_id,
            "operation": op["operation"],
            "state": op["state"],
            "phase": op["phase"],
            "requested_model": op["requested_model"],
            "effective_backend": op["effective_backend"],
            "error_code": op["error_code"],
            "artifact_state": op["artifact_state"],
            "created_at": op["created_at"],
            "updated_at": op["updated_at"],
            "artifact_count": artifact_counts.get(op_id, 0),
        }
        if art_path:
            entry["artifact_path"] = art_path
            if art_mime:
                entry["artifact_mime"] = art_mime
        recent_operations.append(entry)

    return {
        "available": any_db_readable,
        "operations_summary": ops_summary,
        "by_tool": by_tool,
        "recent_operations": recent_operations,
        "media_guards": {
            "active_cooldowns": active_cooldowns,
            "active_slots": active_slots,
        },
        "cleanup_queue": {
            "pending": cleanup_pending,
            "due_pending": cleanup_due_pending,
            "completed": cleanup_completed,
            "retained": cleanup_retained,
        },
        "web_approval_claims": web_approval_claims,
        "mac_attached_task_chats": mac_attached_task_chats,
        "artifacts_total": artifacts_total,
    }
