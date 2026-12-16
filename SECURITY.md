# Security Policy

## Reporting a Vulnerability

Report security vulnerabilities privately via [GitHub Security Advisories](https://github.com/ml-rust/gliderun/security/advisories/new) or email `security@ml-rust.dev`. Do not open public issues for security reports.

Include:
- Affected component and version
- Reproduction steps or proof of concept
- Potential impact

We acknowledge reports within 48 hours and provide a remediation timeline after triage.

## Supported Versions

Only the latest `0.x` release and `main` receive security fixes.

## Credential Storage

API keys and provider secrets are stored in your operating system's native keyring:
- **macOS:** Keychain
- **Windows:** Credential Manager / DPAPI
- **Linux:** Secret Service (via D-Bus)

On headless Linux environments without an active Secret Service daemon, Gliderun falls back to `credentials.env` with `0600` file permissions (`0700` parent directory).
