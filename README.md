# gemini-web-gateway

**English** · [简体中文](README.zh-CN.md)

> [!NOTE]
> **Unofficial research & local-only gateway:** Not affiliated with Google. Interacts with reverse-engineered Gemini Web behavior, which may violate Google Terms of Service (use the official Gemini / Vertex AI API for production or ToS-compliant workloads). Binds to `127.0.0.1` with zero telemetry—cookies and requests stay on your machine.

Local **Anthropic** (`/v1/messages`) and **OpenAI** (`/v1/chat/completions`, `/v1/images/generations`, `/v1/images/edits`, `/v1/models`) HTTP API gateway backed by Gemini Web sessions via [`gemini-web-core`](https://github.com/Luckycat133/gemini-web-core).

## Highlights

- **Anthropic & OpenAI API compatible**: Plug directly into Claude Code, Codex, Cherry Studio, OpenWebUI, LobeChat, or any standard Anthropic/OpenAI SDK (`http://127.0.0.1:18090`).
- **Gemini 4 Web Chat (`/v1/processSession`)**: Supports `gemini-4-helium` (default; legacy `gemini-4-hydrogen` aliased cleanly), `gemini-4-neon`, `gemini-4-carbon`, and `gemini-4-auto` (plus live account discovery, zero official Gemini API key needed) with native Temporary Chat, sticky-session prompt caching + sticky tool-reminder continuity, bounded per-model concurrency lanes, and automatic 2-retry fresh canned-refusal recovery without lane cooldown.
- **Nano Banana 3 Image Generation & Editing**:
  - `POST /v1/images/generations` — Gemini Web Mode `14` with `size`, `aspect_ratio` (`1:1`, `9:16`, `3:4`, `4:3`, `16:9`), `resolution` (`1K`/`2K`), and `output_format` (`image`/`gif`).
  - `POST /v1/images/edits` — Supports both `multipart/form-data` (`image` / `image[]`, up to 10 images) and JSON base64/data URLs.
- **Open Control Plane HTTP API v1**: Built-in `/health`, `/v1/gateway/stats`, `/v1/gateway/queue`, `/v1/gateway/config` (hot-reload `max_concurrency`, `max_queue`, `queue_timeout_seconds`, auto-approval controls), and `/v1/gateway/logs` — powering [**Gemini Web Studio**](https://github.com/Luckycat133/gemini-web-app) (macOS SwiftUI app) and open to community **Windows / Web / TUI** clients ([Control Plane Spec](https://github.com/Luckycat133/gemini-web-app/blob/main/docs/CONTROL_PLANE_SPEC.md)).
- **Local-only & Privacy-first**: Binds to `127.0.0.1`, zero telemetry, zero prompt/cookie logging.

## Installation

Use matching checkouts or wheels for `gemini-auto-approver>=0.1.7,<0.2` and `gemini-web-core>=0.1.18,<0.2`:

```bash
uv venv
uv pip install --python .venv/bin/python -e ../gemini-auto-approver -e ../gemini-web-core -e ".[dev]"
```

## Usage

```bash
gemini-web-gateway --host 127.0.0.1 --port 18090
```

### Multi-Device LAN Sharing

Run the gateway on one host machine (which keeps your Gemini Web browser session and refreshes cookies) and connect other Macs, Windows PCs, Linux boxes, or mobile apps over your LAN:

```bash
GEMINI_GATEWAY_API_KEY="$(openssl rand -hex 16)" gemini-web-gateway --host 0.0.0.0 --port 18090
```

> Do not sign in and refresh cookies for the same Google account independently across multiple machines — share one host gateway with Bearer API key authentication instead.

Connect **Claude Code**:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18090 ANTHROPIC_API_KEY=local claude
```

## Task Approvals

Set `GEMINI_TASK_PREFER_CONVERSATION_ALLOW=true` in the gateway environment to prefer a verified conversation grant, falling back to a one-time grant. Leave just one approval watcher running. A local Mac action requires Gemini.app to be open.

Check `GET /health` to distinguish the configured policy from the current watcher state.

| Field | Meaning |
| --- | --- |
| `web_task_approvals_enabled` | The current configuration enables Web Task approval. |
| `task_approval_watcher_running` | The gateway started its watcher and the task has not exited. |
| `task_prefer_conversation_allow` | The conversation grant preference is enabled. |
| `mac_app_approver_version` | Version of the loaded standalone approval library. |

A running watcher can still be waiting for authentication or a readable Mac window. The backend field identifies the selected driver. Use `gemini-auto-approve doctor --backend cua-driver` to check window access when that driver is selected.

## Gemini Web Ecosystem

- [**Gemini Web Studio** (`gemini-web-app`)](https://github.com/Luckycat133/gemini-web-app/releases/latest) — Native macOS SwiftUI desktop & menu bar control center ([source](https://github.com/Luckycat133/gemini-web-app)) + Open Control Plane API v1 Spec (`docs/CONTROL_PLANE_SPEC.md`) for Windows/Web/TUI clients
- [**gemini-web-mcp**](https://github.com/Luckycat133/gemini-web-mcp) — Official MCP Python SDK v2 server (8 tools) + account CLI
- [**gemini-web-core**](https://github.com/Luckycat133/gemini-web-core) — Shared Gemini Web protocol, auth, and transport core
- [**gemini-auto-approver**](https://github.com/Luckycat133/gemini-auto-approver) — macOS Accessibility auto-approver for Gemini.app confirmation cards

## FAQ & Protocol Support Matrix

| Protocol / Feature | Endpoint / Support | Notes |
| --- | --- | --- |
| Anthropic Messages | `POST /v1/messages` | Streaming & tool-call normalization |
| OpenAI Chat Completions | `POST /v1/chat/completions` | Streaming, vision, & tools |
| OpenAI Responses | `POST /v1/responses` (`/responses`) | SSE item state machine & `response.completed` |
| Models & Codex Catalog | `GET /v1/models?client_version=...` | Tier-filtered list + Codex catalog compatibility |
| Images & Edits | `POST /v1/images/generations`, `/v1/images/edits` | Nano Banana 3 (`1K`/`2K`, ratios, GIF) |
| Control Plane | `/health`, `/v1/gateway/*` | Stats, queue, hot-reload config, logs |

### Frequently Asked Questions

- **Which coding agents work out of the box?** Claude Code, Codex, OpenCode, Zed, Grok Build, Devin Desktop, and any Anthropic/OpenAI SDK pointing at `http://127.0.0.1:18090`.
- **Which Gemini subscription tiers are supported?** Free, Plus, Pro, and Ultra accounts, with tier-filtered `/v1/models` availability.
- **How do I share one session across multiple machines?** Run one host gateway with `GEMINI_GATEWAY_API_KEY` and `--host 0.0.0.0 --port 18090`; avoid independent cookie refreshes on the same Google account.
- **Is any data sent to third-party telemetry servers?** No. The gateway binds locally by default with zero telemetry or prompt/cookie logging.

## Roadmap, Contributing & Security

- **Ecosystem Roadmap:** [ROADMAP.md](https://github.com/Luckycat133/gemini-web-app/blob/main/ROADMAP.md)
- **Contributing:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Security & Privacy:** [SECURITY.md](SECURITY.md)
- **Discussions & Q&A:** [Gemini Web Ecosystem Discussions](https://github.com/Luckycat133/gemini-web-app/discussions)

## License

[`AGPL-3.0-only`](LICENSE)
