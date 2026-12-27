# gemini-web-gateway

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md) · [한국어](README.ko.md) · **Español**

> [!NOTE]
> **Gateway local y no oficial de investigación:** No afiliado a Google. Interactúa con comportamientos de Gemini Web mediante ingeniería inversa, lo que puede infringir los Términos de Servicio de Google (para producción o cargas compatibles, usa la API oficial de Gemini / Vertex AI). Se enlaza a `127.0.0.1` sin telemetría; las cookies y solicitudes permanecen en tu equipo.

Gateway HTTP API local compatible con **Anthropic** (`/v1/messages`) y **OpenAI** (`/v1/chat/completions`, `/v1/images/generations`, `/v1/images/edits`, `/v1/models`) respaldado por sesiones de Gemini Web mediante [`gemini-web-core`](https://github.com/Luckycat133/gemini-web-corehttps://github.com/Luckycat133/gemini-web-core).

## Aspectos destacados

- **Compatible con Anthropic y OpenAI**: Conecta directamente Claude Code, Codex, Cherry Studio, OpenWebUI, LobeChat o cualquier SDK estándar (`http://127.0.0.1:18090`).
- **Gemini 4 Web Chat (`/v1/processSession`)**: Admite `gemini-4-helium` (predeterminado; alias heredado `gemini-4-hydrogen` compatible), `gemini-4-neon`, `gemini-4-carbon` y `gemini-4-auto` (descubrimiento en vivo de cuenta, sin clave API oficial), con chat temporal nativo, caché de prompts en sesiones adhesivas y continuidad de herramientas, carriles de concurrencia por modelo y recuperación automática de hasta 2 reintentos sin enfriamiento de carril.
- **Generación y edición de imágenes Nano Banana 3**:
  - `POST /v1/images/generations` — Gemini Web Mode `14` con `size`, `aspect_ratio` (`1:1`, `9:16`, `3:4`, `4:3`, `16:9`), `resolution` (`1K`/`2K`) y `output_format` (`image`/`gif`).
  - `POST /v1/images/edits` — Admite `multipart/form-data` (`image` / `image[]`, hasta 10 imágenes) y JSON base64 / data URL.
- **Control Plane HTTP API v1 abierto**: Incluye `/health`, `/v1/gateway/stats`, `/v1/gateway/queue`, `/v1/gateway/config` (recarga en caliente de `max_concurrency`, `max_queue`, `queue_timeout_seconds` y controles de autoaprobación) y `/v1/gateway/logs`, impulsando [**Gemini Web Studio**](https://github.com/Luckycat133/gemini-web-app) (app SwiftUI para macOS) y clientes comunitarios de **Windows / Web / TUI**.
- **Solo local y privacidad primero**: Se enlaza a `127.0.0.1`, sin telemetría ni registro de prompts o cookies.

## Instalación

Usa versiones compatibles de `gemini-auto-approver>=0.1.7,<0.2` y `gemini-web-core>=0.1.25,<0.2`:

```bash
uv venv
uv pip install --python .venv/bin/python -e ../gemini-auto-approver -e ../gemini-web-core -e ".[dev]"
```

## Uso

```bash
gemini-web-gateway --host 127.0.0.1 --port 18090
```

Conectar **Claude Code**:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:18090 ANTHROPIC_API_KEY=local claude
```

## Aprobación de tareas

Define `GEMINI_TASK_PREFER_CONVERSATION_ALLOW=true` en el entorno del gateway para priorizar un permiso verificado a nivel de conversación, con respaldo a un permiso de un solo uso. Mantén solo un watcher de aprobación en ejecución. Las acciones locales en Mac requieren que `Gemini.app` esté abierta.

Consulta `GET /health` para distinguir la política configurada del estado actual del watcher:

| Campo | Significado |
| --- | --- |
| `web_task_approvals_enabled` | La configuración actual habilita la aprobación automática de tareas Web. |
| `task_approval_watcher_running` | El gateway inició su watcher y la tarea no ha finalizado. |
| `task_prefer_conversation_allow` | La preferencia de permiso por conversación está habilitada. |
| `mac_app_approver_version` | Versión de la biblioteca independiente de aprobación cargada. |

## Ecosistema Gemini Web

- [**Gemini Web Studio** (`gemini-web-app`)](https://github.com/Luckycat133/gemini-web-app/releases/latest) — Centro de control nativo en macOS SwiftUI y barra de menú ([código fuente](https://github.com/Luckycat133/gemini-web-app))
- [**gemini-web-mcp**](https://github.com/Luckycat133/gemini-web-mcp) — Servidor oficial MCP Python SDK v2 (8 herramientas) y CLI de cuenta
- [**gemini-web-core**](https://github.com/Luckycat133/gemini-web-core) — Núcleo compartido de protocolo, autenticación y transporte de Gemini Web
- [**gemini-auto-approver**](https://github.com/Luckycat133/gemini-auto-approver) — Autoaprobador por accesibilidad en macOS para tarjetas de confirmación de `Gemini.app`

## Contribución y seguridad

- **Contribuir:** [CONTRIBUTING.md](CONTRIBUTING.md)
- **Seguridad y privacidad:** [SECURITY.md](SECURITY.md)
- **Debates y preguntas:** [Gemini Web Ecosystem Discussions](https://github.com/Luckycat133/gemini-web-app/discussions)

## Licencia

[`AGPL-3.0-only`](LICENSE)
