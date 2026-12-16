# Changelog

All notable changes to Gliderun are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-16

First public release of **Gliderun** — a fast, open-source voice and text desktop agent for macOS, Windows, and Linux.

### Highlights
- **Floating command bar & movable orb:** Press `Ctrl+Space` to summon Gliderun anywhere, or collapse it into a compact pulsing orb you can drag to any corner of your screen.
- **Voice & realtime control:** Speak naturally using turn-based transcription (local Whisper or Gemini) or live bidirectional voice + screen sessions (Gemini Live, OpenAI Realtime), with configurable voice replies, style, speed, language selection, and wake-word / smart addressing.
- **Fast local screen understanding:** Built-in local OCR (1-click 6.2 MB install in Settings or `gliderun ocr install`) and instant local commands let routine clicks, scrolling, app launches, and shortcuts run in milliseconds without waiting on the cloud.
- **Your choice of AI provider:** Works offline out of the box in Demo mode, or connect your own OpenAI, Anthropic, Gemini, OpenRouter, Ollama, Blazr, Codex CLI, or any custom OpenAI/Anthropic/Gemini-compatible endpoint directly in Settings.
- **Safe by default:** Choose between **Preview** (dry-run), **Confirm** (inline Allow / Allow All / Cancel prompt before risky actions), or **Live** mode. Destructive commands are always blocked, moving your mouse pauses execution automatically, and double-pressing `Escape` stops any active run immediately.
- **Native desktop polish:** System tray menu, Start at login toggle, toggleable live status & reply HUD overlay, OS Keychain / Credential Manager secret storage, and built-in `gliderun doctor` permission checks with System Settings shortcuts.
