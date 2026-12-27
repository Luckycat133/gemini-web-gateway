import pytest


@pytest.fixture(autouse=True)
def isolated_gateway_dbs(monkeypatch, tmp_path):
    monkeypatch.setenv("GEMINI_BROWSER_AUTO_LOAD", "false")
    monkeypatch.setenv("GEMINI_AUTO_REFRESH", "false")
    monkeypatch.setenv("GEMINI_OPERATION_DB_PATH", str(tmp_path / "operations.sqlite3"))
    monkeypatch.setenv("GEMINI_CLEANUP_DB_PATH", str(tmp_path / "cleanup.sqlite3"))
    monkeypatch.setattr("gemini_web_core.remote_chat_cleanup_manager.default_account_key", lambda: "test-account")
    from gemini_web_core import client_wrapper
    from gemini_web_core.remote_chat_cleanup_manager import RemoteChatCleanupManager

    monkeypatch.setattr(
        client_wrapper,
        "_cleanup_manager",
        RemoteChatCleanupManager(
            store_path=tmp_path / "cleanup.sqlite3",
            account_key_provider=lambda: "test-account",
            client_provider=lambda: client_wrapper._client_manager.get_client(),
            retention_provider=client_wrapper.get_default_chat_retention_seconds,
        ),
    )
