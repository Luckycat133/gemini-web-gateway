# gemini-web-gateway

[English](README.md) · **简体中文** · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · [Español](README.es.md)

> [!NOTE]
> **非官方本地研究网关：** 与 Google 无关，基于逆向工程的 Gemini Web 行为实现，可能违反 Google 服务条款并存在账号受限风险（生产或合规场景请使用官方 Gemini / Vertex AI API）。默认仅监听 `127.0.0.1`、零遥测，Cookie 与请求数据仅保留在本机。

基于 [`gemini-web-core`](https://github.com/Luckycat133/gemini-web-core) 的本地 **Anthropic**（`/v1/messages`）与 **OpenAI**（`/v1/chat/completions`、`/v1/images/generations`、`/v1/images/edits`、`/v1/models`）HTTP API 网关。

## 核心特性

- **兼容 Anthropic & OpenAI 接口**：可直接接入 Claude Code、Codex、Cherry Studio、OpenWebUI、LobeChat 或任意标准 Anthropic / OpenAI SDK（默认 `http://127.0.0.1:18090`）。
- **Gemini 4 Web Chat（`/v1/processSession`）**：支持 `gemini-4-helium`（默认；兼容旧 `gemini-4-hydrogen` 别名）、`gemini-4-neon`、`gemini-4-carbon` 与 `gemini-4-auto`（结合账号实时发现，无需官方 Gemini API Key），内置原生临时对话、粘性会话提示词缓存与工具调用连续性、按模型分道并发控制，以及自动 2 次鲜活重试恢复（不触发车道冷却）。
- **Nano Banana 3 图像生成与编辑**：
  - `POST /v1/images/generations` — Gemini Web Mode `14`，支持 `size`、`aspect_ratio`（`1:1`、`9:16`、`3:4`、`4:3`、`16:9`）、`resolution`（`1K`/`2K`）与 `output_format`（`image`/`gif`）。
  - `POST /v1/images/edits` — 支持 `multipart/form-data`（`image` / `image[]`，最多 10 张图）与 JSON base64 / data URL。
- **开放 Control Plane HTTP API v1**：内置 `/health`、`/v1/gateway/stats`、`/v1/gateway/queue`、`/v1/gateway/config`（支持热更新 `max_concurrency`、`max_queue`、`queue_timeout_seconds` 及自动批准配置）与 `/v1/gateway/logs`，驱动 [**Gemini Web Studio**](https://github.com/Luckycat133/gemini-web-app)（macOS SwiftUI 应用）并向社区 **Windows / Web / TUI** 客户端开放。
- **纯本地与隐私优先**：仅绑定 `127.0.0.1`，零遥测、不记录提示词与 Cookie。

## 模块结构

- 并发与粘性存储：`concurrency.py`、`concurrency_errors.py`、`concurrency_limiter.py`、`sticky_store.py`、`sticky_store_helpers.py`
- 流式过滤：`stream_filter.py`、`stream_filter_scanner.py`、`stream_filter_tools.py`、`refusal_detector.py`
- 工具协议：`tool_protocol.py`、`tool_protocol_media.py`、`tool_protocol_schemas.py`、`protocol.py`
- 流式执行：`stream_runner.py`、`stream_runner_helpers.py`, `stream_runner_events.py`、`stream_execution.py`、`stream_execution_attempts.py`、`stream_execution_helpers.py`、`stream_policy.py`、`stream_prompt_prep.py`、`stream_retry.py`、`stream_telemetry.py`

## 安装

请使用匹配的 `gemini-auto-approver>=0.1.7,<0.2` 与 `gemini-web-core>=0.1.25,<0.2` 源码或 wheel：

```bash
uv venv
uv pip install --python .venv/bin/python -e ../gemini-auto-approver -e ../gemini-web-core -e ".[dev]"
```

## 快速启动

```bash
gemini-web-gateway --host 127.0.0.1 --port 18090
```

### 多设备局域网共享

推荐只在**一台主机**上保持浏览器会话并刷新 Cookie，其他 Mac、Windows、Linux 或手机设备通过局域网加 API Key 接入这台主机网关：

```bash
GEMINI_GATEWAY_API_KEY="$(openssl rand -hex 16)" gemini-web-gateway --host 0.0.0.0 --port 18090
```

> 请勿在多台设备上同时独立刷新同一个 Google 账号的 Cookie（容易触发会话互踢）；统一走一台主网关 + Bearer Key 更稳定。

接入 **Claude Code**：

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18090 ANTHROPIC_API_KEY=local claude
```

## Task 自动批准

在网关环境中设置 `GEMINI_TASK_PREFER_CONVERSATION_ALLOW=true` 可优先选择已验证的对话级授权，无匹配项时回退到单次授权。同一时间请仅保留一个批准 watcher 运行；本地 Mac 操作需要保持 `Gemini.app` 打开。

通过 `GET /health` 查看配置策略与实时 watcher 状态：

| 字段 | 说明 |
| --- | --- |
| `web_task_approvals_enabled` | 当前配置是否启用 Web Task 自动批准。 |
| `task_approval_watcher_running` | 网关是否已启动 watcher 且任务仍在运行。 |
| `task_prefer_conversation_allow` | 是否开启对话级授权优先策略。 |
| `mac_app_approver_version` | 当前加载的独立自动批准库版本。 |

## Gemini Web 生态

- [**Gemini Web Studio**（`gemini-web-app`）](https://github.com/Luckycat133/gemini-web-app/releases/latest) — 原生 macOS SwiftUI 桌面端与菜单栏控制中心（[源码](https://github.com/Luckycat133/gemini-web-app)）与开放 Control Plane API v1 规范
- [**gemini-web-mcp**](https://github.com/Luckycat133/gemini-web-mcp) — 官方 MCP Python SDK v2 服务器（8 个统一工具）与账号 CLI
- [**gemini-web-core**](https://github.com/Luckycat133/gemini-web-core) — 共享 Gemini Web 协议、认证与传输核心
- [**gemini-auto-approver**](https://github.com/Luckycat133/gemini-auto-approver) — `Gemini.app` macOS 辅助功能确认卡片自动批准器
- [**flow-music-mcp**](https://github.com/Luckycat133/flow-music-mcp) — 独立 Google Flow Music MCP 服务器与 CLI（Lyria 4 完整歌曲、Producer Chat、分轨、音频上传、项目/歌单、AI 音乐视频，支持 Studio 零感 Chrome Cookie 自动同步）
- [**google-flow-mcp**](https://github.com/Luckycat133/google-flow-mcp) — 独立 Google Flow MCP 服务器与 CLI（`flow.google.com` 额度、221 模型目录、项目/场景/合集管理、媒体检索下载、状态轮询与 Applets）

## 贡献与安全

- **参与贡献：** [CONTRIBUTING.md](CONTRIBUTING.md)
- **安全与隐私：** [SECURITY.md](SECURITY.md)
- **社区讨论与问答：** [Gemini Web Ecosystem Discussions](https://github.com/Luckycat133/gemini-web-app/discussions)

## 许可证

[`AGPL-3.0-only`](LICENSE)
