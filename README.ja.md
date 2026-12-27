# gemini-web-gateway

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · **日本語** · [한국어](README.ko.md) · [Español](README.es.md)

> [!NOTE]
> **非公式ローカル研究ゲートウェイ：** Googleとは無関係であり、リバースエンジニアリングされたGemini Webの挙動を利用しています。Google利用規約に違反する可能性があり、アカウント制限のリスクがあります（本番環境やコンプライアンス要件では公式Gemini / Vertex AI APIをご利用ください）。既定で `127.0.0.1` にバインドし、テレメトリやCookie・リクエストの記録は行いません。

[`gemini-web-core`](https://github.com/Luckycat13https://github.com/Luckycat133/gemini-web-core) を基盤とするローカル **Anthropic**（`/v1/messages`）および **OpenAI**（`/v1/chat/completions`、`/v1/images/generations`、`/v1/images/edits`、`/v1/models`）HTTP APIゲートウェイです。

## 主な特徴

- **Anthropic / OpenAI API互換**：Claude Code、Codex、Cherry Studio、OpenWebUI、LobeChat、または標準SDK（`http://127.0.0.1:18090`）から直接利用可能。
- **Gemini 4 Web Chat（`/v1/processSession`）**：`gemini-4-helium`（既定・旧 `gemini-4-hydrogen` 別名互換）、`gemini-4-neon`、`gemini-4-carbon`、`gemini-4-auto` に対応（公式APIキー不要・アカウント自動検出）。ネイティブ一時チャット、スティッキーセッションのプロンプトキャッシュとツール継続、モデル別並行レーン、レーンクールダウンなしの自動2回リトライ復旧を備えます。
- **Nano Banana 3 画像生成・編集**：
  - `POST /v1/images/generations` — Gemini Web Mode `14`（`size`、`aspect_ratio`：`1:1` / `9:16` / `3:4` / `4:3` / `16:9`、`resolution`：`1K`/`2K`、`output_format`：`image`/`gif`）。
  - `POST /v1/images/edits` — `multipart/form-data`（`image` / `image[]`、最大10枚）およびJSON base64 / data URLに対応。
- **オープン Control Plane HTTP API v1**：`/health`、`/v1/gateway/stats`、`/v1/gateway/queue`、`/v1/gateway/config`（`max_concurrency`、`max_queue`、`queue_timeout_seconds`、自動承認のホットリロード）、`/v1/gateway/logs` を提供し、[**Gemini Web Studio**](https://github.com/Luckycat133/gemini-web-app)（macOS SwiftUIアプリ）やコミュニティ製 **Windows / Web / TUI** クライアントを支えます。
- **ローカル完結・プライバシー重視**：`127.0.0.1` のみにバインドし、テレメトリやプロンプト・Cookieの保存は行いません。

## インストール

対応する `gemini-auto-approver>=0.1.7,<0.2` と `gemini-web-core>=0.1.25,<0.2` を使用してください。

```bash
uv venv
uv pip install --python .venv/bin/python -e ../gemini-auto-approver -e ../gemini-web-core -e ".[dev]"
```

## 使い方

```bash
gemini-web-gateway --host 127.0.0.1 --port 18090
```

**Claude Code** との接続：

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18090 ANTHROPIC_API_KEY=local claude
```

## タスク承認

ゲートウェイ環境で `GEMINI_TASK_PREFER_CONVERSATION_ALLOW=true` を設定すると、検証済みの会話単位許可を優先し、なければ単発許可にフォールバックします。承認ウォッチャーは1つだけ起動してください。ローカルMac操作には `Gemini.app` を開いた状態が必要です。

`GET /health` でポリシー設定とウォッチャー状態を確認できます。

| フィールド | 意味 |
| --- | --- |
| `web_task_approvals_enabled` | Webタスク自動承認が有効かどうか。 |
| `task_approval_watcher_running` | ウォッチャーが起動中で稼働中かどうか。 |
| `task_prefer_conversation_allow` | 会話単位許可の優先が有効かどうか。 |
| `mac_app_approver_version` | 読み込まれているスタンドアロン承認ライブラリのバージョン。 |

## Gemini Web エコシステム

- [**Gemini Web Studio**（`gemini-web-app`）](https://github.com/Luckycat133/gemini-web-app/releases/latest) — ネイティブmacOS SwiftUIデスクトップ＆メニューバーコントロールセンター（[ソース](https://github.com/Luckycat133/gemini-web-app)）
- [**gemini-web-mcp**](https://github.com/Luckycat133/gemini-web-mcp) — 公式MCP Python SDK v2サーバー（8ツール）とアカウントCLI
- [**gemini-web-core**](https://github.com/Luckycat133/gemini-web-core) — 共有Gemini Webプロトコル・認証・トランスポートコア
- [**gemini-auto-approver**](https://github.com/Luckycat133/gemini-auto-approver) — `Gemini.app` 向けmacOSアクセシビリティ自動承認ツール

## コントリビューションとセキュリティ

- **コントリビューション：** [CONTRIBUTING.md](CONTRIBUTING.md)
- **セキュリティとプライバシー：** [SECURITY.md](SECURITY.md)
- **ディスカッション：** [Gemini Web Ecosystem Discussions](https://github.com/Luckycat133/gemini-web-app/discussions)

## ライセンス

[`AGPL-3.0-only`](LICENSE)
