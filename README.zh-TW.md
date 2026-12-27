# gemini-web-gateway

[English](README.md) · [简体中文](README.zh-CN.md) · **繁體中文** · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

> [!NOTE]
> **非官方本地研究閘道：** 與 Google 無關，基於逆向工程的 Gemini Web 行為實作，可能違反 Google 服務條款並存在帳號受限風險（生產或合規場景請使用官方 Gemini / Vertex AI API）。預設僅監聽 `127.0.0.1`、零遙測，Cookie 與請求資料僅保留在本機。

基於 [`gemini-web-core`](https://github.com/Luckycat133/gemini-web-core) 的本地 **Anthropic**（`/v1/messages`）與 **OpenAI**（`/v1/chat/completions`、`/v1/images/generations`、`/v1/images/edits`、`/v1/models`）HTTP API 閘道。

## 核心特性

- **相容 Anthropic & OpenAI 介面**：可直接接入 Claude Code、Codex、Cherry Studio、OpenWebUI、LobeChat 或任意標準 Anthropic / OpenAI SDK（預設 `http://127.0.0.1:18090`）。
- **Gemini 4 Web Chat（`/v1/processSession`）**：支援 `gemini-4-helium`（預設；相容舊 `gemini-4-hydrogen` 別名）、`gemini-4-neon`、`gemini-4-carbon` 與 `gemini-4-auto`（結合帳號即時發現，無需官方 Gemini API Key），內建原生暫存對話、黏性工作階段提示詞快取與工具呼叫連續性、依模型分道並行控制，以及自動 2 次鮮活重試恢復（不觸發車道冷卻）。
- **Nano Banana 3 圖像生成與編輯**：
  - `POST /v1/images/generations` — Gemini Web Mode `14`，支援 `size`、`aspect_ratio`（`1:1`、`9:16`、`3:4`、`4:3`、`16:9`）、`resolution`（`1K`/`2K`）與 `output_format`（`image`/`gif`）。
  - `POST /v1/images/edits` — 支援 `multipart/form-data`（`image` / `image[]`，最多 10 張圖）與 JSON base64 / data URL。
- **開放 Control Plane HTTP API v1**：內建 `/health`、`/v1/gateway/stats`、`/v1/gateway/queue`、`/v1/gateway/config`（支援熱更新 `max_concurrency`、`max_queue`、`queue_timeout_seconds` 及自動核准設定）與 `/v1/gateway/logs`，驅動 [**Gemini Web Studio**](https://github.com/Luckycat133/gemini-web-app)（macOS SwiftUI 應用程式）並向社群 **Windows / Web / TUI** 用戶端開放。
- **純本機與隱私優先**：僅繫結 `127.0.0.1`，零遙測、不記錄提示詞與 Cookie。

## 安裝

請使用相容的 `gemini-auto-approver>=0.1.7,<0.2` 與 `gemini-web-core>=0.1.25,<0.2` 原始碼或 wheel：

```bash
uv venv
uv pip install --python .venv/bin/python -e ../gemini-auto-approver -e ../gemini-web-core -e ".[dev]"
```

## 快速啟動

```bash
gemini-web-gateway --host 127.0.0.1 --port 18090
```

### 多裝置區域網路共用

建議只在**一台主機**上保持瀏覽器工作階段並重新整理 Cookie，其他 Mac、Windows、Linux 或手機裝置透過區域網路加 API Key 接入這台主機閘道：

```bash
GEMINI_GATEWAY_API_KEY="$(openssl rand -hex 16)" gemini-web-gateway --host 0.0.0.0 --port 18090
```

> 請勿在多台裝置上同時獨立重新整理同一個 Google 帳號的 Cookie（容易觸發工作階段互踢）；統一走一台主閘道 + Bearer Key 更穩定。

接入 **Claude Code**：

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18090 ANTHROPIC_API_KEY=local claude
```

## Task 自動核准

在閘道環境中設定 `GEMINI_TASK_PREFER_CONVERSATION_ALLOW=true` 可優先選擇已驗證的對話層級授權，無符合項目時回退至單次授權。同一時間請僅保留一個核准 watcher 執行；本機 Mac 操作需要保持 `Gemini.app` 開啟。

透過 `GET /health` 查看設定原則與即時 watcher 狀態：

| 欄位 | 說明 |
| --- | --- |
| `web_task_approvals_enabled` | 目前設定是否啟用 Web Task 自動核准。 |
| `task_approval_watcher_running` | 閘道是否已啟動 watcher 且工作仍在執行。 |
| `task_prefer_conversation_allow` | 是否開啟對話層級授權優先原則。 |
| `mac_app_approver_version` | 目前載入的獨立自動核准函式庫版本。 |

## Gemini Web 生態

- [**Gemini Web Studio**（`gemini-web-app`）](https://github.com/Luckycat133/gemini-web-app/releases/latest) — 原生 macOS SwiftUI 桌面端與選單列控制中心（[原始碼](https://github.com/Luckycat133/gemini-web-app)）與開放 Control Plane API v1 規範
- [**gemini-web-mcp**](https://github.com/Luckycat133/gemini-web-mcp) — 官方 MCP Python SDK v2 伺服器（8 個統一工具）與帳號 CLI
- [**gemini-web-core**](https://github.com/Luckycat133/gemini-web-core) — 共用 Gemini Web 通訊協定、驗證與傳輸核心
- [**gemini-auto-approver**](https://github.com/Luckycat133/gemini-auto-approver) — `Gemini.app` macOS 輔助使用確認卡片自動核准器

## 貢獻與安全

- **參與貢獻：** [CONTRIBUTING.md](CONTRIBUTING.md)
- **安全與隱私：** [SECURITY.md](SECURITY.md)
- **社群討論與問答：** [Gemini Web Ecosystem Discussions](https://github.com/Luckycat133/gemini-web-app/discussions)

## 授權條款

[`AGPL-3.0-only`](LICENSE)
