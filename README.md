# gemini-web-gateway

Local Anthropic (`/v1/messages`) + OpenAI (`/v1/chat/completions`) HTTP API gateway backed by
Gemini Web sessions via `gemini-web-core`.

## Installation

```bash
uv venv
uv pip install --python .venv/bin/python -e ../gemini-web-core -e ".[dev]"
```

## Usage

```bash
gemini-web-gateway --host 127.0.0.1 --port 18090
```
