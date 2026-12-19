# Security Policy

## Local-Only Privacy Architecture

`gemini-web-gateway` is designed to run **100% locally** on your own machine:

- **Zero telemetry:** No analytics, crash reporting, or third-party tracking endpoints.
- **Local credentials:** Gemini Web session cookies (`__Secure-1PSID`, `__Secure-1PSIDTS`, etc.) remain on your local host and are sent only to Google's Gemini Web endpoints on your behalf.
- Bind the gateway to `127.0.0.1` unless you explicitly put it behind your own authenticated reverse proxy and set `GEMINI_GATEWAY_API_KEY`.

## Never Share Credentials Publicly

When filing issues, discussions, or pull requests:

- **NEVER** paste `__Secure-1PSID`, `__Secure-1PSIDTS`, raw `Cookie` headers, `cookies.json`, `.cli_browser_session.json`, or `GEMINI_GATEWAY_API_KEY` values.
- Redact account emails, local usernames/paths, and private prompt content from logs before sharing.
- If you accidentally post a live session cookie, sign out of Gemini Web immediately in your browser to invalidate the session and rotate cookies.

## Reporting a Vulnerability

Please report suspected security vulnerabilities **privately** via GitHub Security Advisories:

- https://github.com/Luckycat133/gemini-web-gateway/security/advisories/new

Include:
1. Affected repository and version / commit SHA
2. Minimal reproduction steps and impact assessment
3. Suggested mitigation (if known)

Please allow maintainers time to investigate and coordinate a fix before public disclosure.
