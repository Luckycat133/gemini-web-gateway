# Contributing to `gemini-web-gateway`

Thank you for your interest in contributing! `gemini-web-gateway` is part of the modular local-first **Gemini Web Ecosystem** (see the [Ecosystem Roadmap](https://github.com/Luckycat133/gemini-web-app/blob/main/ROADMAP.md) and [Discussions](https://github.com/Luckycat133/gemini-web-app/discussions)).

## Scope Boundaries

- **Strictly reverse-engineered Gemini Web only:** Do not introduce official Gemini API / Vertex AI keys, SDKs, or official API models.
- **Local-only & privacy-first:** Zero telemetry, zero prompt/cookie logging, and no secret or personal machine paths in commits, tests, or fixtures.
- **Keep changes focused:** Prefer small, well-tested pull requests scoped to a single bugfix or feature.

## Development Setup

Requirements: Python 3.11+ and [`uv`](https://docs.astral.sh/uv/) (or standard `venv` + `pip`).

```bash
uv venv
uv pip install --python .venv/bin/python -e ../gemini-auto-approver -e ../gemini-web-core -e '.[dev]'
```

## Running Lint & Tests

Run these checks before opening a pull request:

```bash
.venv/bin/python -m ruff check src tests
.venv/bin/python -m pytest -q
```

## Branch & Pull Request Conventions

1. Base your work on `main` via short-lived feature/fix branches.
2. Use a descriptive branch name (e.g., `fix/stream-retry-guard` or `feat/control-plane-metric`).
3. Include regression tests for bug fixes and new behaviors.
4. Fill out the [Pull Request template](.github/PULL_REQUEST_TEMPLATE.md) with exact test evidence.
5. Never include cookies, account emails, or real user session captures in diffs or PR comments.

## Security Issues

Do **not** open a public issue or PR for security vulnerabilities. Follow [SECURITY.md](SECURITY.md) instead.
