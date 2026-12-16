# Changelog

All notable changes to Gliderun are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-16

### Added
- **Core desktop engine (`gliderun-core`):** Pure-Rust (`unsafe_code = "deny"`) harness built on `axp-cu 0.8` with native Linux, macOS, and Windows backends plus an offline `demo` backend.
- **Tiered reactive execution:** `<1 ms` Tier-0 deterministic rules, `<100 µs` UI scene compartmentalization (`analyze_scene`), pure-Rust PP-OCRv6 local OCR (`qppocr`) with 1-click installer (`gliderun ocr install` and Settings button), `LabelMatchPolicy` Tier-0 offloading, `TrajectoryLogger` JSONL export, and incremental SSE `plan_stream` action dispatch.
- **Pluggable safe model & voice harness:** `PlannerRegistry` supporting Demo, OpenAI, Anthropic, Gemini, OpenRouter, Ollama, Blazr, Codex CLI, and custom endpoints via `~/.config/gliderun/providers.toml` with configurable `ThinkingLevel`. Native OS Keyring credential storage (macOS Keychain, Windows Credential Manager, Linux Secret Service) with `0600` file fallback.
- **Voice & realtime streaming:** `VoiceRegistry` (`whisper-http`, `gemini-voice`, optional `axp-cu-plugin-voice`), concrete `GeminiLiveProvider` and `OpenAiRealtimeProvider` WebSockets wired end-to-end with 200 ms PCM16 streaming and 1 fps change-gated JPEG frames, `AddressingMode` (`always` / `smart` / `wake_word`), language selector, and configurable TTS (`SpeakOptions`).
- **Desktop app (`gliderun-desktop`, Tauri v2):** Floating command bar, movable circular pulsing orb badge, toggleable top-center status & reply HUD overlay, System Tray, `Start at login` autostart, first-run onboarding card, in-UI provider/key setup + **Test Connection**, real OS permission probes (`gliderun doctor`) with System Settings deep-links, macOS `Info.plist` TCC usage descriptions, and Windows Start Menu `.lnk` app resolution.
- **Safety guardrails:** Interactive inline `Confirm` (`Allow` / `Allow All` / `Cancel`), unconditional `Blocked` command gate, `>48 px` user pointer-takeover interrupt, ref-counted active-run global double-`Escape` kill-switch, and post-action `wait_for_frame_settle` verification.
- **Pointer actions:** `Click`, `Drag`, `TypeText`, `Hotkey`, `Scroll`, `OpenTarget`, `Wait`, `Label`, `AskUser`, and `Done`.
