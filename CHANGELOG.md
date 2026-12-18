# Changelog

All notable changes to Gliderun are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.3] - 2026-12-18

### Added
- **Dedicated Settings → Logs Tab:** Replaced the ad-hoc General export box with a first-class **Logs** tab featuring session list browsing, inline `Readable` (`[+0.0s]` relative timestamps) and `JSONL` viewer, 1-click **Copy**, native OS **Save As…** dialog (remembering last saved directory via `tauri-plugin-dialog`), **Export All…**, and per-session **Delete** + macOS-safe inline **Clear All → Confirm Clear?**.
- **Explicit Run & Session Trace Boundaries:** Added `RunStarted`, `RunFinished` (`completed` / `cancelled` / `user_takeover` / `failed` / `aborted`), and `SessionRotated` (`new_chat` / `idle_timeout` / `manual_reset`) events across Core, Desktop, and Live sessions via RAII `RunTraceGuard` / `LiveRunTraceGuard`.
- **Native Pill & Orb Context Menu:** Right-clicking the Pill or Orb now opens a native Gliderun-only menu (`Hide to Tray`, `Collapse to Orb / Expand Pill`, `Settings`, `Quit`), suppresses default browser menus (`Save as`, `Print`, `Back`, `Refresh`), and provides native `Cut / Copy / Paste / Select All` on text fields and `Copy` on selected text.

### Fixed
- **Windows Dual-Monitor Flicker & WebView2 Environment Parity:** Disabled WebView2 GPU compositing (`--disable-gpu-compositing`) across all Windows webview windows (`main`, `settings`, `hud`, `overlay`) so transparent always-on-top surfaces no longer trigger DWM Multi-Plane Overlay (MPO) flashes, and removed idle background `xcap::Window::all()` focus polling.
- **Smooth Web Safety (`Balanced` / `Smooth`) & Hardened Spoof Detection:** Split `WebUrlOrigin::OpenTargetNavigation` from `EmbeddedTextInput`, allowing clean, zero-query HTTPS browsing (e.g. `play2048.co`) without `ConfirmStrict` nagging in `Balanced` and `Smooth` while blocking integer/hex/octal IPs, percent-encoded sensitive paths (`/auth`, `/sso`, `/login`, `/billing`, `/wallet`), and brand/subdomain spoofs; removed internal `(Jarvis)` label from Settings.
- **Smooth Batched Execution & User Takeover:** Stabilized Turn-1 focus before observing, switched window-change detection from volatile `<title>` diffs to OS window identity, deferred `RepeatGuard` and skipped per-key 120ms settle polling on intra-batch hotkeys, disarmed cursor-drift takeover during LLM inference waits, wired `"Paused — you took control"` end-to-end, and removed noisy `click(x, y)` overlay bubbles on routine clicks.
- **Voice Echo Suppression & Pill Stability:** Added `VoiceLock` (`RunningMuted` + 1500ms post-TTS cooldown + acoustic echo dedupe) to prevent YouTube/TTS ghost runs, fixed `main` staying always-on-top when switching from Settings to Chrome, and prevented `"Speech detected"` status truncation next to session turns.

## [0.2.2] - 2026-12-17

### Added
- **Bundled Orlo Typography:** Bundled `Orlo Sans` (`119 KB`) and `Orlo Mono` (`77 KB`) variable WOFF2 fonts (SIL OFL) across Pill, HUD, and Settings for crisp, consistent cross-OS typography on Windows, macOS, and Linux.

### Fixed
- **Pill First-Open Clipping (`100vh` Deadlock):** Replaced `max-height: calc(100vh - 24px)` with `max-height: 654px` and `scrollHeight`-based `resizePill()` so the Pill never collapses or slices the status row on first open.
- **Dedicated HUD vs. Click Overlay Windows & Tauri v2 ACL:** Split the top-center live HUD (`hud`, `420×168` with 4-line caption clamp) from the click/label indicator (`overlay`), added `"hud"` to `capabilities/default.json`, and wired `emit_overlay` for `Action::Label`.
- **Offline Demo, Preview & Onboarding Flow:** Fixed **Try offline demo** to force `demo` provider without mutating user settings, rendered Preview (`dry_run`) step lists cleanly, removed competing dual onboarding windows, hid onboarding above Confirm/AskUser bars, and excluded optional add-ons from required Setup counts.
- **Provider Sync, Gemini Models/Credentials & Anthropic Thinking:** Synced auto-selected providers between Pill and Settings, fixed Gemini `Fetch Models` URL normalization (`/v1beta/models`) and `api_override` routing, fixed Gemini **Clear saved key** clearing both `GEMINI_API_KEY` and `GOOGLE_API_KEY`, and wired `thinking` budgets on custom Anthropic planners.
- **Voice, Live Audio & Settings Polish:** Defaulted mic OFF on first launch until enabled, expanded wake words (`"hey gliderun"`, `"hey glide"`, `"hey computer"`, `"computer"`), wired Live `reply_audio` playback with `AudioContext.resume()` and watchdog recovery, tailored Live safety block notices by risk level, raised hidden Pill on `Confirm`/`AskUser` and unfocused `Ctrl+Space`, and polished Provider modal `640×480` layout, scroll reset, Orb collapse focus ring, and `Open Releases Page`.

## [0.2.1] - 2026-12-17

### Architecture & Runtime
- **TaskSupervisor & Exclusive `DesktopControlLease`:** Separated conversation control from background execution with an exclusive `Semaphore(1)` desktop lease for `ComputerUse` workers, concurrent non-GUI `Background` workers (AXP/MCP/search), and a semantic `EventReducer` so the Pill only receives clean `WorkerEvent`s (including `StepSummary` overlays) instead of raw internal debug traces.
- **Configurable `TrustPolicy` (`Smooth` / `Balanced` / `Strict`):** Replaced hardcoded web-search nagging with user-configurable safety presets and trusted HTTPS domains (`safety.toml`, Settings → Execution) while tightening hard security floors (blocking `javascript:`/`data:text/html` in typed input, gating UNC paths, unlisted URI schemes, private/loopback IPv4+IPv6 hosts, and open redirects).
- **Session Continuity & Voice-Aware Context:** Preserved `InputSource::Voice` end-to-end, recorded cancelled/failed runs with partial steps into `0600`-protected session JSONL so follow-ups and spoken spellings have full context, and added voice-transcript normalization guidance to the planner.

### Voice & Audio
- **Decoupled Voice Pipeline & Silero VAD Pre-Gate:** Removed raw-RMS `stop_run()` barge-in, fixed `sttInFlight` lockups so mid-run spoken `"stop"`/`"cancel"`, voice `Confirm`, and voice `AskUser` work reliably, added RIFF WAV chunk parsing + mono/16kHz resampling + `AddressingMode` (`Smart`/`WakeWord`) in STT, and silently dropped empty/noise/hallucination transcripts.

### Desktop UI & Polish
- **Unified Pill & Opt-In Conversation Drawer:** Removed the duplicate `AskUser` text input (both typing and voice answer in the single top bar), hid the Conversation drawer by default with an opt-in Settings toggle, fixed flex-column `max-height` & `96×96` compact orb sizing, added WCAG light/dark `--primary` & `--danger` contrast tokens, fixed `overlay.html` contrast/bounds clamping, and polished Settings (`Updates` banner placement, system-TTS field states, `Esc ×2` shortcut, and clean `doctor` labels).

## [0.2.0] - 2026-12-17

### Layered Control Plane (`axp-cu 0.13`)
- **Explicit Working Memory & Graduated Recovery (`L0–L4`):** Added structured `RunState` tracking (phase, action journal, TTL-bounded dead-ends, user clarifications) and `RecoveryEngine` that escalates `L1 Nudge → L2 Pivot → L3 AskUser → L4 Abort` over real frame-hash oscillation and rate-limit signals instead of looping or blindly aborting.
- **Interactive `AskUser` Pause & Stateful Resume:** When Gliderun needs clarification mid-run, it pauses cleanly (suspending takeover checks), prompts inline in the Pill or CLI, and resumes from saved `RunState` instead of restarting.
- **Opt-In L2 Escalation & `SemanticSafetyJudge`:** Added configurable `RunConfig::{l2_thinking_override, fallback_provider}` (off by default) and optional `SemanticSafetyJudge` hook for ambiguous UI interactions.

### Added
- **Pill Activity Drawer & Session Log Export:** Added a collapsible Activity trace drawer to the Pill showing live step progress, safety verdicts, recovery level, and step latency, plus auto-persisted `.jsonl` session traces and **Export `.jsonl` / `.txt`** buttons in Settings (and CLI `--trace-file`).
- **Voice, Live Audio & Model Discovery Parity:** Added Whisper GPU/CPU compute diagnostics to `gliderun doctor` and Settings → Voice, wired `AskUser` & tracing into voice/live sessions, added `Fetch Models` support for Gemini, Anthropic, and Codex (`~/.codex/models_cache.json`), and updated installed model buttons to `Installed ✓` / `Reinstall`.
- **Headless AXP Dev Server (`--features dev-server`):** Added an opt-in, loopback-only, bearer-authenticated AXP/MCP dev server exposing 33 capabilities and 5 `gliderun://*` state URIs for headless E2E testing (`scripts/e2e-dev-server.mjs`).

### Security
- **Target-Aware `ConfirmStrict` & Prompt-Injection Hardening:** Upgraded safety evaluation to inspect target A11y/OCR labels and surrounding text (`nearby_text`), promoted cross-window paste, file-manager drag, ungrounded modal clicks, and non-HTTP schemes to `ConfirmStrict` (enforced even in Live mode and CLI `--yes`), fenced on-screen text in `<untrusted_screen_text>`, and sanitized second-order prompt inputs.
- **Desktop Attack-Surface Lockdown:** Added CSPRNG bearer-token authentication + HTTP-prefix rejection to the local UI bridge, enabled a strict Tauri v2 Content Security Policy (CSP), and switched microphone capture to random-nonce `create_new` temp files.

### Fixed
- **Instant Stop & Cancellation:** Wired `CancelSignal` (`AtomicBool` + `tokio::sync::Notify`) across `observe`, `plan_stream`, and `transcribe` with `CodexPlanner::kill_on_drop(true)` and `release_all_inputs()` for immediate cancellation and instant Pill reset.
- **HiDPI / Retina & Multi-Monitor Grounding:** Fixed HiDPI/Retina A11y-vs-OCR coordinate transforms, negative-origin multi-monitor OCR hit-testing, redundant pre-action captures, and false-positive `RepeatGuard` triggers on valid repeated hotkeys.
- **Capturable Pill & Overlay by Default:** Made the Pill and Overlay visible to Flameshot, Snipping Tool, OBS, QuickTime, and screen recordings by default across Windows, macOS, and Linux, with an opt-in **Hide Gliderun from screen capture** toggle in Settings.
- **Human-Readable Action Labels & Thinking Parsers:** Replaced raw hex A11y IDs with readable element names/roles in UI & traces, fixed Anthropic extended-thinking `max_tokens > budget_tokens` + HTTP 400 fallback, and filtered Gemini `"thought": true` parts from JSON responses.

## [0.1.8] - 2026-12-17

### Fixed
- **Setup Checklist Stuck on "Checking…":** Fixed a JavaScript `ReferenceError` (`doctor` vs `checks`) in Settings that prevented the Guided Setup checklist from rendering and caused **Recheck All** to silently do nothing.
- **Setup Progress & Error Visibility:** Excluded optional **Local Silero VAD** from OS permission failure counts, added live **Checking…** button state on **Recheck All**, and surfaced any diagnostic error directly on the Setup screen.

## [0.1.7] - 2026-12-17

### Fixed
- **Windows startup & Settings freeze (WebView2 main-thread deadlock):** Made `open_settings`, `close_settings`, `clear_overlay`, `stop_run`, and `set_pill_collapsed` asynchronous and moved tray/shortcut window creation & destruction off the Win32 main thread so opening Settings or collapsing the pill never freezes the app or tray menu on Windows.

## [0.1.6] - 2026-12-17

### One-Click Quantized Voice & Speech Gating
- **1-click Quantized Whisper GGUF models (4.4× smaller):** Choose your preferred local Whisper model right in **Settings → Voice**, **Guided Setup**, or `gliderun whisper install --model <id>`:
  - **`base.en-q6`** (~63 MB, **Recommended**) — English-only `Q6_K` GGUF for fast GPU transcription with zero foreign-language hallucination.
  - **`base-q6`** (~63 MB) — Multilingual `Q6_K` GGUF.
  - **`tiny.en-q8`** (~42 MB) — Fastest English-only `Q8_0` GGUF for CPU-only machines.
  - Standard SafeTensors models (`base.en`, `base`, `tiny`, `small`) and custom local `.gguf` paths remain supported.
- **1-click Local Silero VAD (~1.2 MB):** Install Silero VAD directly from **Settings → Voice**, **Guided Setup**, or `gliderun vad install` (SHA-256 verified, hot-reloads immediately with no restart) so background noise and non-speech are filtered out locally before entering Whisper or Realtime Live voice streams.

## [0.1.5] - 2026-12-17

### Performance & Voice Speed
- **GPU-accelerated Local Whisper (`wgpu`) + in-memory model caching:** Local Whisper now automatically uses your GPU on Windows (DX12/Vulkan), macOS (Metal), and Linux (Vulkan) with automatic CPU fallback, stays cached in memory across utterances instead of reloading from disk each time, and transcribes 16 kHz audio directly in memory without temp WAV files.
- **Quantized GGUF Whisper support:** Point Gliderun's Local Whisper model path at any `.gguf` file or folder containing a single `.gguf` model alongside standard SafeTensors models.
- **Silero VAD pre-stream speech gate:** When a local `silero_vad_16k.safetensors` model is present, non-speech audio and background clicks are filtered out locally before entering Whisper or Realtime Live voice streams.
- **Smarter voice endpointing & barge-in:** Added adaptive noise-floor VAD with 300 ms pre-roll, pause-aware silence commit, and barge-in utterance coalescing, plus native `semantic_vad` (OpenAI Realtime) and `proactiveAudio` (Gemini Live) so mid-sentence pauses aren't cut off.
- **Lower idle memory & faster desktop turns:** Settings and Overlay windows are now created lazily on demand and destroyed on close (dropping idle renderers from 3 to 1), Local OCR and the desktop backend are cached across runs, and screenshot capture + accessibility reads run in parallel.

### Cross-Platform Desktop Engine (`axp-cu 0.12.1`)
- **Focus-free semantic accessibility actions:** Gliderun can now invoke buttons and set field values directly through native accessibility trees across Windows, macOS, and Linux without needing OS keyboard focus.
- **Event-driven window tracking & faster focus handoff:** Uses native OS window-activation push events (eliminating idle focus polling where supported) and immediate cache invalidation after window focus switches.
- **Multi-monitor capture & Linux Wayland diagnostics:** Added monitor enumeration/targeting and Wayland XDG Desktop Portal readiness checks in `gliderun doctor`.

## [0.1.4] - 2026-12-16

### Added
- **Multi-turn Conversation Memory:** Gliderun now remembers your recent conversation turns, questions, and actions across follow-up voice and text commands (persisted locally per session with sensitive text redacted), plus a **New chat** button and turn counter on the command pill.
- **Whisper Model Picker (`base.en`, `base`, `tiny`, `small`):** Choose your local offline Whisper model in **Settings → Voice** or via `gliderun whisper install --model base.en` — defaulting to English-only `whisper-base.en` for accurate short commands with zero foreign-language misdetection.

### Fixed
- **Whisper decode accuracy (`generation_config.json`):** The 1-click Whisper installer now includes `generation_config.json` so token suppression works properly and eliminates short-utterance hallucinations.
- **Clean Pill vs. Badge vs. Overlay separation:** Removed the duplicate overlapping reply boxes at the top-left of the screen — expanded Pill mode shows replies solely inside the pill, collapsed Badge/Orb mode anchors a single compact caption next to the orb, and the overlay stays reserved for click/drag targets.
- **Pill stays visible during runs without stealing focus:** Excluded Gliderun's pill and overlay from screen capture and switched to smart target-window focus restoration instead of hiding the pill on every command.
- **Ready to act out of the box & Windows Chrome launch:** Switched the default execution mode to **Confirm** (with clear **Preview only** feedback when in Preview mode), fixed voice runs hiding the planned action behind `Heard: "..."`, and added Windows `App Paths` registry lookup so apps like Chrome launch reliably.

## [0.1.3] - 2026-12-16

### Added
- **In-place Desktop Auto-Updater:** Check for, download, verify (Minisign Ed25519), and install updates directly from **Settings → General → Updates** or the **System Tray → Check for Updates…** menu — no manual uninstall/reinstall required, while preserving all settings, Keychain secrets, Local OCR, and Local Whisper models.
- **CLI Self-Updater (`gliderun update`):** Run `gliderun update` (or `gliderun update --check`) to verify SHA-256 checksums against `SHA256SUMS.txt` and update `gliderun-cli` in-place across Windows, macOS, and Linux.

### Fixed
- **Windows Codex App binary discovery:** Automatically discovers versioned `codex.exe` installations under `%LOCALAPPDATA%\OpenAI\Codex\bin\` at runtime (while honoring explicit **Binary path** settings first), so Codex works out of the box without launcher workarounds and stays working across Codex updates.
- **Upgraded desktop automation engine (`axp-cu 0.10`):** Native zero-spawn Windows UI Automation (`uiautomation`), improved physical-vs-synthetic user takeover detection, cancellation-safe input cleanup, and smarter stuck-loop protection.

## [0.1.2] - 2026-12-16

### Added
- **Per-provider Configure dialog:** Every provider row in **Settings → Connection** now includes a **Configure** button opening a tailored setup modal (binary path & auth directory for Codex CLI; endpoint URL for local servers like Ollama and Blazr; API key, Keychain clear, and endpoint override for cloud providers; plus **Test**, **Disable/Enable**, **Reset / Delete**, and **+ Add Custom Provider**).
- **Separated Provider and Model selection:** Pick your provider and model independently with per-provider model memory and a live **Fetch Models** button that queries your provider's `/models` endpoint.

### Fixed
- **Honest local server availability:** Ollama, Blazr, and local OpenAI-compatible endpoints now verify an actual HTTP `/models` (or Ollama `/api/tags`) response before reporting **Ready**, preventing false positives when unrelated apps use port 8080 or 11434, and every provider row now shows the exact reason when unavailable.
- **Reliable Windows Codex detection and execution:** Automatically searches common Windows install locations (`npm`, `pnpm`, `bun`, `cargo`, `volta`, `scoop`, `WinGet`, `where.exe`) and multi-path auth locations, allows manual binary/home path overrides saved in config, injects saved credentials cleanly, validates `auth.json`, and pipes prompts via stdin so Windows `.cmd` shims never break on quotes, newlines, or long screen context.

## [0.1.1] - 2026-12-16

### Added
- **Built-in Local Offline Whisper (1-click install):** Gliderun Desktop now bundles pure-Rust local Whisper transcription with a 1-click installer in **Setup** and **Settings → Voice** (and `gliderun whisper install` in the CLI) — no external Whisper server required.
- **Guided First-Run Setup:** Opens automatically on first launch with a live 4-step checklist (Permissions, AI Provider, Local OCR, and Local Whisper) showing what is already ready in green and what is left to configure. Re-open anytime from the **Setup** tab or **General → Quick setup**.
- **Custom Voice, TTS, and Model Overrides:** Configure any OpenAI-compatible TTS/STT endpoint (OpenAI, Kokoro, local servers, etc.), custom local Whisper model directory, any BCP-47 speech language, and per-provider / live model overrides directly in Settings.

### Fixed
- **Prevented typing into Gliderun's own command bar:** Gliderun now yields focus back to your target app before observing or running actions (and guards against sending keystrokes to its own window).
- **Improved Preview & Codex planning:** Natural-language typing instructions with a target app now route cleanly to your AI provider instead of typing the prompt text literally, and Codex CLI now receives screen captures directly.
- **Native Windows Codex detection & zero console flashes:** Automatically discovers Codex CLI and sign-in on Windows without needing `CODEX_HOME`, resolves `.exe`/`.cmd`/`.bat` shims, and eliminates blank console windows flashing during connection tests, system checks, and app launches.
- **Cleaner Settings inputs & Windows reliability:** Replaced default inset field borders with crisp unified inputs across light and dark themes, fixed Windows OCR re-install file replacement, and improved offline Whisper error guidance.

## [0.1.0] - 2026-12-16

First public release of **Gliderun** — a fast, open-source voice and text desktop agent for macOS, Windows, and Linux.

### Highlights
- **Floating command bar & movable orb:** Press `Ctrl+Space` to summon Gliderun anywhere, or collapse it into a compact pulsing orb you can drag to any corner of your screen.
- **Voice & realtime control:** Speak naturally using turn-based transcription (local Whisper or Gemini) or live bidirectional voice + screen sessions (Gemini Live, OpenAI Realtime), with configurable voice replies, style, speed, language selection, and wake-word / smart addressing.
- **Fast local screen understanding:** Built-in local OCR (1-click 6.2 MB install in Settings or `gliderun ocr install`) and instant local commands let routine clicks, scrolling, app launches, and shortcuts run in milliseconds without waiting on the cloud.
- **Your choice of AI provider:** Works offline out of the box in Demo mode, or connect your own OpenAI, Anthropic, Gemini, OpenRouter, Ollama, Blazr, Codex CLI, or any custom OpenAI/Anthropic/Gemini-compatible endpoint directly in Settings.
- **Safe by default:** Choose between **Preview** (dry-run), **Confirm** (inline Allow / Allow All / Cancel prompt before risky actions), or **Live** mode. Destructive commands are always blocked, moving your mouse pauses execution automatically, and double-pressing `Escape` stops any active run immediately.
- **Native desktop polish:** System tray menu, Start at login toggle, toggleable live status & reply HUD overlay, OS Keychain / Credential Manager secret storage, and built-in `gliderun doctor` permission checks with System Settings shortcuts.
