# gemini-web-gateway

Local Anthropic (`/v1/messages`) + OpenAI (`/v1/chat/completions`) HTTP API gateway backed by
Gemini Web sessions via `gemini-web-core`.

## Installation

Use matching local checkouts or wheels for `gemini-auto-approver` 0.1.1 and `gemini-web-core` 0.1.2 or compatible later 0.1.x versions.

```bash
uv venv
uv pip install --python .venv/bin/python -e ../gemini-auto-approver -e ../gemini-web-core -e ".[dev]"
```

## Usage

```bash
gemini-web-gateway --host 127.0.0.1 --port 18090
```

## Task approvals

Set `GEMINI_TASK_PREFER_CONVERSATION_ALLOW=true` in the gateway environment to prefer a verified conversation grant, falling back to a one-time grant. Leave just one approval watcher running. A local Mac action requires Gemini.app to be open.

Check `GET /health` to distinguish the configured policy from the current watcher state.

| Field | Meaning |
| --- | --- |
| `web_task_approvals_enabled` | The current configuration enables Web Task approval. |
| `task_approval_watcher_running` | The gateway started its watcher and the task has not exited. |
| `task_prefer_conversation_allow` | The conversation grant preference is enabled. |
| `mac_app_approver_version` | Version of the loaded standalone approval library. |

A running watcher can still be waiting for authentication or a readable Mac window. The backend field identifies the selected driver. Use `gemini-auto-approve doctor --backend cua-driver` to check window access when that driver is selected.
