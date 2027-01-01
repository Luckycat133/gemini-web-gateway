"""Tests for read-only MCP product-line monitor and /v1/gateway/mcp-status."""

from __future__ import annotations

import sqlite3
import time

from starlette.testclient import TestClient

from gemini_web_gateway.http_api import create_app
from gemini_web_gateway.mcp_monitor import (
    _resolve_existing_paths,
    read_mcp_monitor_snapshot,
)


def _create_ops_db(path, *, now: float) -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE operations (
                operation_id TEXT,
                operation TEXT,
                state TEXT,
                phase TEXT,
                requested_model TEXT,
                effective_backend TEXT,
                error_code TEXT,
                artifact_state TEXT,
                created_at REAL,
                updated_at REAL
            );
            CREATE TABLE operation_artifacts (
                operation_id TEXT,
                path TEXT,
                mime_type TEXT
            );
            CREATE TABLE media_quota_cooldowns (
                media_type TEXT,
                expires_at REAL
            );
            CREATE TABLE media_concurrency_slots (
                media_type TEXT,
                operation_id TEXT,
                expires_at REAL
            );
            CREATE TABLE web_task_approval_claims (
                claim_id TEXT
            );
            CREATE TABLE mac_attached_task_chats (
                chat_id TEXT
            );
            """
        )
        conn.executemany(
            "INSERT INTO operations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("op-1", "generate-image", "running", "render", "neon", "web", None, "pending", now - 20, now - 10),
                ("op-1", "generate-image", "completed", "done", "neon", "web", None, "ready", now - 20, now - 2),
                (
                    "op-2",
                    "generate-video",
                    "partial",
                    "mux",
                    "helium",
                    "ps",
                    "PARTIAL_MUX",
                    "partial",
                    now - 50,
                    now - 5,
                ),
                ("op-3", "generate-image", "failed", "error", "neon", "web", "QUOTA_ERR", None, now - 90, now - 30),
                ("op-4", "ask-gemini", "cancelled", "abort", "auto", "web", None, None, now - 120, now - 60),
            ],
        )
        conn.executemany(
            "INSERT INTO operation_artifacts VALUES (?, ?, ?)",
            [
                ("op-1", "/tmp/out-1.png", "image/png"),
                ("op-1", "/tmp/out-1-thumb.png", "image/png"),
                ("op-2", "/tmp/out-2.mp4", "video/mp4"),
            ],
        )
        conn.executemany(
            "INSERT INTO media_quota_cooldowns VALUES (?, ?)",
            [
                ("video", now + 120.0),
                ("image", now - 10.0),
            ],
        )
        conn.executemany(
            "INSERT INTO media_concurrency_slots VALUES (?, ?, ?)",
            [
                ("video", "op-2", now + 60.0),
                ("image", "op-old", now - 5.0),
            ],
        )
        conn.executemany("INSERT INTO web_task_approval_claims VALUES (?)", [("c-1",), ("c-2",)])
        conn.executemany("INSERT INTO mac_attached_task_chats VALUES (?)", [("chat-1",)])
        conn.commit()
    finally:
        conn.close()


def _create_cleanup_db(path, *, now: float, state_col: str = "state") -> None:
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            f"""
            CREATE TABLE cleanup (
                id TEXT,
                {state_col} TEXT,
                delete_at REAL
            );
            """
        )
        conn.executemany(
            "INSERT INTO cleanup VALUES (?, ?, ?)",
            [
                ("cl-1", "pending", now - 5.0),
                ("cl-2", "pending", now + 300.0),
                ("cl-3", "completed", now - 100.0),
                ("cl-4", "retained", now + 1000.0),
            ],
        )
        conn.commit()
    finally:
        conn.close()


def test_snapshot_missing_dbs_graceful(tmp_path) -> None:
    snap = read_mcp_monitor_snapshot(
        operation_db_paths=[tmp_path / "missing_ops.sqlite3"],
        cleanup_db_paths=[tmp_path / "missing_cleanup.sqlite3"],
    )
    assert snap["available"] is False
    assert snap["operations_summary"] == {
        "total": 0,
        "running": 0,
        "partial": 0,
        "completed": 0,
        "failed": 0,
        "cancelled": 0,
    }
    assert snap["by_tool"] == []
    assert snap["recent_operations"] == []
    assert snap["media_guards"] == {"active_cooldowns": [], "active_slots": []}
    assert snap["cleanup_queue"] == {"pending": 0, "due_pending": 0, "completed": 0, "retained": 0}
    assert snap["web_approval_claims"] == 0
    assert snap["mac_attached_task_chats"] == 0
    assert snap["artifacts_total"] == 0


def test_snapshot_aggregation_and_dedup(tmp_path) -> None:
    now = time.time()
    ops_db = tmp_path / "operations.sqlite3"
    cleanup_db = tmp_path / "cleanup.sqlite3"
    _create_ops_db(ops_db, now=now)
    _create_cleanup_db(cleanup_db, now=now)

    snap = read_mcp_monitor_snapshot(
        operation_db_paths=[ops_db, ops_db],
        cleanup_db_paths=[cleanup_db],
        limit=2,
    )
    assert snap["available"] is True
    assert snap["operations_summary"] == {
        "total": 4,
        "running": 0,
        "partial": 1,
        "completed": 1,
        "failed": 1,
        "cancelled": 1,
    }
    assert snap["by_tool"][0] == {
        "operation": "generate-image",
        "total": 2,
        "completed": 1,
        "partial": 0,
        "running": 0,
        "failed": 1,
    }
    assert len(snap["recent_operations"]) == 2
    assert snap["recent_operations"][0]["operation_id"] == "op-1"
    assert snap["recent_operations"][0]["state"] == "completed"
    assert snap["recent_operations"][0]["artifact_count"] == 2
    assert snap["recent_operations"][0]["artifact_path"] == "/tmp/out-1.png"
    assert snap["recent_operations"][0]["artifact_mime"] == "image/png"
    assert snap["recent_operations"][1]["operation_id"] == "op-2"
    assert snap["recent_operations"][1]["artifact_path"] == "/tmp/out-2.mp4"
    assert snap["recent_operations"][1]["artifact_mime"] == "video/mp4"

    assert len(snap["media_guards"]["active_cooldowns"]) == 1
    assert snap["media_guards"]["active_cooldowns"][0]["media_type"] == "video"
    assert snap["media_guards"]["active_cooldowns"][0]["remaining_seconds"] > 0

    assert snap["media_guards"]["active_slots"] == [
        {
            "media_type": "video",
            "operation_id": "op-2",
            "expires_at": snap["media_guards"]["active_slots"][0]["expires_at"],
        }
    ]
    assert snap["cleanup_queue"] == {
        "pending": 2,
        "due_pending": 1,
        "completed": 1,
        "retained": 1,
    }
    assert snap["web_approval_claims"] == 2
    assert snap["mac_attached_task_chats"] == 1
    assert snap["artifacts_total"] == 3


def test_gateway_mcp_status_endpoint_and_auth(monkeypatch, tmp_path) -> None:
    now = time.time()
    ops_db = tmp_path / "operations.sqlite3"
    cleanup_db = tmp_path / "cleanup.sqlite3"
    _create_ops_db(ops_db, now=now)
    _create_cleanup_db(cleanup_db, now=now)

    monkeypatch.setenv("GEMINI_API_SKIP_WARMUP", "1")
    monkeypatch.setenv("GEMINI_OPERATION_DB_PATH", str(ops_db))
    monkeypatch.setenv("GEMINI_CLEANUP_DB_PATH", str(cleanup_db))
    monkeypatch.setenv("GEMINI_GATEWAY_API_KEY", "secret-key")

    app = create_app()
    with TestClient(app) as client:
        unauth = client.get("/v1/gateway/mcp-status")
        assert unauth.status_code == 401

        authed = client.get(
            "/v1/gateway/mcp-status?limit=5",
            headers={"Authorization": "Bearer secret-key"},
        )
        assert authed.status_code == 200
        payload = authed.json()
        assert payload["available"] is True
        assert payload["operations_summary"]["total"] == 4
        assert payload["artifacts_total"] == 3


def test_snapshot_cleanup_legacy_status_column_fallback(tmp_path) -> None:
    now = time.time()
    cleanup_db = tmp_path / "cleanup_legacy.sqlite3"
    _create_cleanup_db(cleanup_db, now=now, state_col="status")

    snap = read_mcp_monitor_snapshot(
        operation_db_paths=[tmp_path / "missing_ops.sqlite3"],
        cleanup_db_paths=[cleanup_db],
    )
    assert snap["cleanup_queue"] == {
        "pending": 2,
        "due_pending": 1,
        "completed": 1,
        "retained": 1,
    }


def test_default_db_paths_prefer_state_root_over_legacy_dsh_subdir(monkeypatch, tmp_path) -> None:
    from pathlib import Path

    from gemini_web_gateway.mcp_monitor import _candidate_db_paths, _default_cleanup_db_paths

    state_root = tmp_path / ".local" / "state" / "gemini-web-mcp"
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("GEMINI_OPERATION_DB_PATH", raising=False)
    monkeypatch.delenv("GEMINI_CLEANUP_DB_PATH", raising=False)

    candidates = _candidate_db_paths(db_name="cleanup.sqlite3")
    assert candidates[0] == state_root / "cleanup.sqlite3"
    assert candidates[1] == state_root / "dsh" / "cleanup.sqlite3"

    # Neither file exists yet: both candidate locations stay in the ordered
    # fallback list so a fresh gateway keeps working during migration.
    missing = _resolve_existing_paths(None, _default_cleanup_db_paths())
    assert missing == []

    root_cleanup = state_root / "cleanup.sqlite3"
    dsh_cleanup = state_root / "dsh" / "cleanup.sqlite3"
    root_cleanup.parent.mkdir(parents=True, exist_ok=True)
    dsh_cleanup.parent.mkdir(parents=True, exist_ok=True)
    root_cleanup.touch()

    root_only = _resolve_existing_paths(None, _default_cleanup_db_paths())
    assert root_only == [root_cleanup]

    dsh_cleanup.touch()
    both = _resolve_existing_paths(None, _default_cleanup_db_paths())
    assert both == [root_cleanup, dsh_cleanup], (
        "the state-root ledger is checked first; the legacy dsh/ copy only adds "
        "data that was never migrated out of it, not duplicate reads of itself."
    )


def test_snapshot_reads_wal_db_without_shm_and_local_path_artifacts(tmp_path) -> None:
    """Idle WAL DBs without -shm and live operation_artifacts.local_path schema must both work."""
    now = time.time()
    ops_db = tmp_path / "operations_wal.sqlite3"
    conn = sqlite3.connect(ops_db)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """CREATE TABLE operations (
                operation_id TEXT PRIMARY KEY,
                operation TEXT,
                state TEXT,
                phase TEXT,
                requested_model TEXT,
                effective_backend TEXT,
                error_code TEXT,
                artifact_state TEXT,
                created_at REAL,
                updated_at REAL
            )"""
        )
        conn.execute(
            """CREATE TABLE operation_artifacts (
                operation_id TEXT,
                artifact_id TEXT,
                kind TEXT,
                mime_type TEXT,
                local_path TEXT,
                size_bytes INTEGER,
                sha256 TEXT
            )"""
        )
        conn.execute(
            "INSERT INTO operations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            ("op_wal_1", "gemini_generate_image", "completed", "done", "neon", "web", None, "local", now - 5, now - 1),
        )
        conn.execute(
            "INSERT INTO operation_artifacts VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("op_wal_1", "art_1", "image", "image/png", "/tmp/out/wal_img.png", 1234, "abc"),
        )
        conn.commit()
    finally:
        conn.close()

    # Simulate an idle WAL database whose -shm/-wal sidecars were cleaned up on close.
    for suffix in ("-shm", "-wal"):
        sidecar = tmp_path / f"operations_wal.sqlite3{suffix}"
        if sidecar.exists():
            sidecar.unlink()

    # Make the directory read-only briefly? No need; even read-only URI fails on idle WAL without immutable=1.
    snap = read_mcp_monitor_snapshot(
        operation_db_paths=[ops_db],
        cleanup_db_paths=[tmp_path / "missing_cleanup.sqlite3"],
    )
    assert snap["available"] is True
    assert snap["operations_summary"]["completed"] == 1
    assert snap["artifacts_total"] == 1
    assert len(snap["recent_operations"]) == 1
    assert snap["recent_operations"][0]["artifact_path"] == "/tmp/out/wal_img.png"
    assert snap["recent_operations"][0]["artifact_mime"] == "image/png"


def test_snapshot_reads_active_wal_db_with_uncheckpointed_writes(tmp_path) -> None:
    """Active WAL DB with an open writer (uncheckpointed -wal) must be read without modifying it."""
    now = time.time()
    ops_db = tmp_path / "operations_active_wal.sqlite3"
    writer = sqlite3.connect(ops_db)
    try:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute(
            """CREATE TABLE operations (
                operation_id TEXT PRIMARY KEY,
                operation TEXT,
                state TEXT,
                created_at REAL,
                updated_at REAL
            )"""
        )
        writer.execute(
            "INSERT INTO operations VALUES (?, ?, ?, ?, ?)",
            ("op_live_wal", "gemini_run_task", "running", now - 2, now - 1),
        )
        writer.commit()

        snap = read_mcp_monitor_snapshot(
            operation_db_paths=[ops_db],
            cleanup_db_paths=[tmp_path / "missing_cleanup.sqlite3"],
        )
        assert snap["available"] is True
        assert snap["operations_summary"]["running"] == 1
        assert snap["recent_operations"][0]["operation_id"] == "op_live_wal"
    finally:
        writer.close()
