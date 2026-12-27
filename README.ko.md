# gemini-web-gateway

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md) · **한국어** · [Español](README.es.md)

> [!NOTE]
> **비공식 로컬 연구 게이트웨이:** Google과 무관하며 리버스 엔지니어링된 Gemini Web 동작을 사용합니다. Google 서비스 약관을 위반할 수 있으며 계정 제한 위험이 있습니다(프로덕션 또는 규정 준수 환경에서는 공식 Gemini / Vertex AI API를 사용하세요). 기본적으로 `127.0.0.1`에만 바인딩하며 텔레메트리나 쿠키·요청 기록을 남기지 않습니다.

[`gemini-web-core`](https://github.com/Luckycat133/gemini-web-core) 기반의 로컬 **Anthropic**(`/v1/messages`) 및 **OpenAI**(`/v1/chat/completions`, `/v1/images/generations`, `/v1/images/edits`, `/v1/models`) HTTP API 게이트웨이입니다.

## 주요 특징

- **Anthropic & OpenAI API 호환**: Claude Code, Codex, Cherry Studio, OpenWebUI, LobeChat 또는 표준 SDK(`http://127.0.0.1:18090`)에 바로 연결할 수 있습니다.
- **Gemini 4 Web Chat (`/v1/processSession`)**: `gemini-4-helium`(기본값, 기존 `gemini-4-hydrogen` 별칭 호환), `gemini-4-neon`, `gemini-4-carbon`, `gemini-4-auto`를 지원하며(공식 API 키 불필요, 계정 자동 탐색), 네이티브 임시 채팅, 스티키 세션 프롬프트 캐시 및 도구 연속성, 모델별 동시성 레인, 레인 쿨다운 없는 자동 2회 재시도 복구를 제공합니다.
- **Nano Banana 3 이미지 생성 및 편집**:
  - `POST /v1/images/generations` — Gemini Web Mode `14` (`size`, `aspect_ratio`: `1:1`, `9:16`, `3:4`, `4:3`, `16:9`, `resolution`: `1K`/`2K`, `output_format`: `image`/`gif`).
  - `POST /v1/images/edits` — `multipart/form-data` (`image` / `image[]`, 최대 10장) 및 JSON base64 / data URL 지원.
- **오픈 Control Plane HTTP API v1**: `/health`, `/v1/gateway/stats`, `/v1/gateway/queue`, `/v1/gateway/config`(`max_concurrency`, `max_queue`, `queue_timeout_seconds`, 자동 승인 핫리로드), `/v1/gateway/logs`를 제공하며 [**Gemini Web Studio**](https://github.com/https://github.com/Luckycat133/gemini-web-app)(macOS SwiftUI 앱) 및 커뮤니티 **Windows / Web / TUI** 클라이언트를 지원합니다.
- **로컬 전용 및 프라이버시 우선**: `127.0.0.1`에만 바인딩하며 텔레메트리와 프롬프트·쿠키 로깅이 없습니다.

## 설치

호환되는 `gemini-auto-approver>=0.1.7,<0.2` 및 `gemini-web-core>=0.1.25,<0.2` 소스 또는 wheel을 사용하세요.

```bash
uv venv
uv pip install --python .venv/bin/python -e ../gemini-auto-approver -e ../gemini-web-core -e ".[dev]"
```

## 사용법

```bash
gemini-web-gateway --host 127.0.0.1 --port 18090
```

**Claude Code** 연결:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18090 ANTHROPIC_API_KEY=local claude
```

## 작업 승인

게이트웨이 환경에서 `GEMINI_TASK_PREFER_CONVERSATION_ALLOW=true`를 설정하면 검증된 대화 단위 허용을 우선 적용하고 없으면 일회성 허용으로 폴백합니다. 승인 워처는 하나만 실행하세요. 로컬 Mac 작업에는 `Gemini.app`이 열려 있어야 합니다.

`GET /health`에서 정책 설정과 워처 상태를 확인할 수 있습니다.

| 필드 | 의미 |
| --- | --- |
| `web_task_approvals_enabled` | Web 작업 자동 승인이 활성화되어 있는지 여부. |
| `task_approval_watcher_running` | 워처가 시작되어 실행 중인지 여부. |
| `task_prefer_conversation_allow` | 대화 단위 허용 우선 정책 활성화 여부. |
| `mac_app_approver_version` | 로드된 독립형 자동 승인 라이브러리 버전. |

## Gemini Web 생태계

- [**Gemini Web Studio** (`gemini-web-app`)](https://github.com/Luckycat133/gemini-web-app/releases/latest) — 네이티브 macOS SwiftUI 데스크톱 및 메뉴 막대 컨트롤 센터([소스](https://github.com/Luckycat133/gemini-web-app))
- [**gemini-web-mcp**](https://github.com/Luckycat133/gemini-web-mcp) — 공식 MCP Python SDK v2 서버(8개 도구) 및 계정 CLI
- [**gemini-web-core**](https://github.com/Luckycat133/gemini-web-core) — 공유 Gemini Web 프로토콜, 인증 및 전송 코어
- [**gemini-auto-approver**](https://github.com/Luckycat133/gemini-auto-approver) — `Gemini.app`용 macOS 접근성 확인 카드 자동 승인기

## 기여 및 보안

- **기여:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **보안 및 개인정보 보호:** [SECURITY.md](SECURITY.md)
- **토론:** [Gemini Web Ecosystem Discussions](https://github.com/Luckycat133/gemini-web-app/discussions)

## 라이선스

[`AGPL-3.0-only`](LICENSE)
