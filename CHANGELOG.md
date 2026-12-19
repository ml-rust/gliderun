# Changelog

All notable changes to Gliderun are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-19

### Added
- **Multi-Monitor & Multi-Window Screen Capture (`axp-cu 0.17.1`):** Dedicated **Settings → Screen** picker with Chrome-Meet-style **Entire Screen** and **Window** tabs, live masked thumbnails, multi-select combinations, explicit **Apply / Reset**, and **Multi-Display Quality** modes (**Foveated** default: full-res active screen + 1024 px peripheral previews; **Full-Res** separate frames per monitor; **Stitched** single virtual desktop).
- **Guide Mode & Visual Screen Annotations:** Read-only **Guide** execution mode (`Preview`, `Guide`, `Confirm`, `Live`) with click-through SVG overlays (`point`, `circle`, `box`, `highlight`, `arrow`, `step`), multi-monitor coordinate routing, OS-visible capture for screen sharing/recording, and 1-click **Clear Drawings** in the right-click menu, system tray, and `Esc`.
- **Background Window Pinning:** Pin one or more background application windows for isolated per-window capture and accessibility targeting without stealing focus. Window pins are session-only (reset to default on restart) and automatically prune/revert when closed.
- **Pure-Rust Local Neural TTS (`Kokoro-82M`, `VITS/MMS-TTS`, `VoxCPM2`):** On-device streaming speech synthesis with 1-click model installation and voice discovery in **Settings → Local Models** (`gliderun tts install`).
- **System-1 Local Fast-Path, Drift Guard & Mid-Utterance Speculation:** Deterministic multi-signal System-1 policy (`CompositeSystem1Policy`), act-time pixel drift verification, speech-onset speculative A11y prefetch, and opt-in safe mid-utterance execution with compound-utterance tail reconciliation.
- **Fail-Closed Secure-Field Masking & Safety Hardening:** Automatic masking of password/sensitive fields across A11y, CDP, OCR, and live streams; Unicode IDN/homoglyph spoof detection; and wired `HeuristicSemanticSafetyJudge`.
- **AXP-Native Tool Server & Stdio MCP Bridge:** Expanded AXP server (39 tools including `gliderun.observe`, `gliderun.act`, and batched `gliderun.annotate`) plus `gliderun axp --stdio` / `gliderun mcp` stdio transport and opt-in loopback Chromium CDP grounding.
- **Redesigned Settings & Floating Bar Controls:** Split Settings into focused sidebar groups (**Core**, **Voice**, **Engine**, **System**), raised default `max_turns` to `30` (configurable in **Settings → Execution**), added direct clickable **Mode** and **Capture Target** pills on the floating bar, and updated display branding to **GlideRun**.

### Fixed
- **Windows WebView2 Deadlock & Single-Instance Protection:** Moved Settings window creation off the sync IPC thread to eliminate UI freezes when clicking the capture target pill, and added `tauri-plugin-single-instance` so relaunching focuses the running instance instead of spawning duplicate tray icons.
- **Instant Windows App Launching (`axp-cu 0.17.1`):** Eliminated the 15–17 s hang and console window flash when launching built-in Windows apps (such as Calculator) via `open_target`.
- **Multi-Monitor A11y & Annotation Accuracy:** Fixed negative-origin and mixed-DPI secondary monitor annotation routing, prevented false-positive `a11y_unavailable_fail_closed` holds on multi-display runs, normalized Windows MSIX package paths in target labels, and escaped `&` in tray menu items.

## [0.3.2] - 2026-12-18

### Added
- **Smart Turn v3 in First-Time Setup:** The Setup checklist now checks Smart Turn v3 directly (showing **Missing** with a 1-click **Install Smart Turn v3** button until installed) so voice pause detection is easy to discover and set up.
- **Easy New Chat Access:** Start a fresh conversation anytime via right-click **New Chat** on the command bar or floating orb, clicking the message count pill, or saying `"start a new chat"` (including with a wake word like `"Hey Gliderun, start a new chat"`).

### Fixed
- **Eliminated Ghost Runs & Whisper Hallucinations:** Added a 45-second idle timeout on follow-up questions, tightened short-burst and low-confidence noise gating, filtered common Whisper subtitle hallucinations and ambient filler words (`"Haha!"`, `"Okay."`, `"Thank you."`) so background typing and silence no longer trigger unwanted actions.
- **Reliable Windows App Launching & Multi-Monitor Control:** Launching built-in Windows apps like Calculator, Settings, Notepad, Explorer, and Terminal now resolves cleanly without flashing a console window, invalid shortcut attempts recover cleanly instead of aborting the run, and actions on secondary or mixed-DPI monitors verify against the right display.
- **Clean Session Log Rotation:** Clicking **New Chat** now starts a fresh session log file in **Settings → Logs** instead of appending into the previous conversation's log, while skipping empty rotations on repeated clicks.
- **Consistent Voice Settings & Pill Layout:** Unified the **Local Voice Models** card (Local Whisper, Silero VAD, and Smart Turn v3) with stacked titles, aligned status badges, and consistent button styles; hid Live-only overrides in Turn-based mode; and fixed status bar truncation when message counts are shown.

## [0.3.1] - 2026-12-18

### Fixed
- **Immediate Crash When Opening Microphone:** Fixed a startup crash that closed the desktop app immediately when clicking the microphone button to start voice recording.
- **Unicode & Audio Stability Hardening:** Fixed an edge-case crash when typing international characters alongside web links, and hardened microphone device handling and audio playback against empty or malformed audio streams.

## [0.3.0] - 2026-12-18

### Added
- **Smart Turn v3 Neural End-of-Turn Detection:** Powered by `axp-cu 0.15`, Gliderun can now tell natural mid-sentence pauses from finished thoughts (~40 ms on CPU, optional ~31 MB local model installable in **Settings → Voice** or via `gliderun smart-turn install`), paired with a dual-path noise-suppression pipeline for cleaner live voice detection and transcription.
- **Persistent AI Sessions & Prompt Caching:** Codex now runs as a warm persistent session across turns instead of cold-starting a new process every turn; Anthropic adds streaming responses and prompt caching; OpenAI and Ollama sessions reuse server-side prompt/model caches; and provider credentials are cached in memory for faster startup.
- **Mid-Run Voice Stop & Full Voice Log Visibility:** Spoken `"stop"` / `"cancel"` commands now interrupt active runs cleanly without letting background or YouTube audio spawn ghost tasks, and **Settings → Logs** records voice activity (VAD, Smart Turn, transcripts, and stop commands) alongside run steps.
- **Formatted Release Notes in Updates:** The **Settings → General → Updates** banner now renders release notes with clean headings, bullet lists, bold text, and inline code instead of raw Markdown.

### Fixed
- **Draggable Floating Orb & Snug Live HUD:** You can now drag the collapsed Orb anywhere on screen without accidentally dragging its icon image, and the live status HUD stays anchored snugly above or below the Orb with clean high-level status instead of raw keystroke labels.
- **Friendly Error Messages Everywhere:** Microphone permission/device errors and unexpected runtime failures now display clear, human-readable guidance across the command bar and Settings instead of raw technical error text.
- **Accurate Run & Session Telemetry:** Fixed turn counts on cancelled runs, accurate window-identity detection on Windows and macOS, cleaner status bar spacing for long provider names, and reliable 16 kHz resampling for Realtime Live voice sessions.

## [0.2.3] - 2026-12-18

### Added
- **Dedicated Settings → Logs Tab:** Browse recorded sessions in one place with an inline **Readable** and **JSONL** viewer, 1-click **Copy**, a native **Save As…** dialog (remembering your last saved folder), **Export All…**, and per-session **Delete** or **Clear All**.
- **Clear Run & Session Markers in Logs:** Session logs now clearly mark when each run starts, how it ended (completed, cancelled, paused by user takeover, or failed), and why a conversation rotated (New chat, idle timeout, or manual reset).
- **Native Pill & Orb Context Menu:** Right-clicking the command bar or floating orb now shows a clean Gliderun-only menu (**Hide to Tray**, **Collapse to Orb / Expand Pill**, **Settings**, **Quit**) with standard **Cut / Copy / Paste / Select All** on text fields instead of default browser menus.

### Fixed
- **Windows Dual-Monitor Flicker:** Fixed screen flashing on Windows dual-monitor setups when the floating command bar is visible over other apps, and removed unnecessary idle background window polling.
- **Smoother Web Safety & Stronger Spoof Protection:** Opening clean websites in **Balanced** and **Smooth** safety presets no longer triggers unnecessary confirmation prompts, while lookalike domain spoofs, private/encoded IP addresses, and sensitive sign-in or payment links still require explicit approval.
- **Faster, Smoother Multi-Step Actions:** Fixed redundant pauses and premature resets during multi-key sequences, prevented false user-takeover pauses while waiting on an AI response, surfaced a clear **"Paused — you took control"** status when you do take over, and removed distracting coordinate popups on routine clicks.
- **Voice Echo Suppression & Pill Stability:** Prevented speaker/YouTube audio from triggering unintended follow-up voice runs, kept the command bar on top when switching from Settings back to your browser, and fixed truncated **"Speech detected"** status text.

## [0.2.2] - 2026-12-17

### Added
- **Bundled Orlo Typography:** Added bundled **Orlo Sans** and **Orlo Mono** fonts across the command bar, HUD, and Settings for crisp, consistent text rendering across Windows, macOS, and Linux.

### Fixed
- **Command Bar First-Open Sizing:** Fixed a layout bug that could collapse or clip the bottom status row of the command bar on first open.
- **Dedicated Live HUD & Screen Labels:** Separated the top-center live status HUD from on-screen indicators so multi-line replies stay readable and on-screen labels draw reliably.
- **Offline Demo, Preview & Setup Flow:** Fixed **Try offline demo** to run cleanly offline without changing your saved provider or mode, displayed planned step lists clearly in **Preview** mode, removed duplicate onboarding windows, and stopped optional add-ons from inflating required Setup steps.
- **Provider Sync, Gemini Models & Anthropic Reasoning:** Kept the selected AI provider in sync between the command bar and Settings, fixed Gemini model discovery and saved-key clearing, and enabled reasoning budgets on custom Anthropic providers.
- **Voice, Live Audio & Settings Polish:** Kept the microphone off by default on first launch until enabled, expanded wake words (`"Hey Gliderun"`, `"Hey Glide"`, `"Hey Computer"`, `"Computer"`), restored spoken replies in Realtime Live mode, brought a hidden command bar forward when confirmation or input is needed, and polished the Provider dialog and release-page links.

## [0.2.1] - 2026-12-17

### Added
- **Configurable Web & Safety Trust Policy:** Choose between **Smooth**, **Balanced**, and **Strict** safety presets and manage your trusted HTTPS domains right in **Settings → Execution**, while keeping hard protections against unsafe scripts, local network targets, and open redirects.
- **Background Task Coordination:** Separated conversation handling from active desktop control so the command bar stays responsive while tasks run.
- **Stronger Conversation Continuity:** Preserved voice input context and recorded stopped or failed attempts in your local conversation history so follow-up corrections and spoken spellings work naturally.

### Fixed
- **Cleaner Voice Gating & Noise Filtering:** Stopped keyboard clicks and brief ambient noise from interrupting active runs, kept spoken `"stop"` / `"cancel"` and voice replies working reliably, and silently ignored empty or noise-only transcripts.
- **Unified Command Bar & Opt-In Conversation Drawer:** Consolidated replies into the single top command bar (removing the duplicate input box when Gliderun asks a question), hid the Conversation drawer by default with a Settings toggle, improved light/dark button contrast, and polished Settings layout and diagnostics.

## [0.2.0] - 2026-12-17

### Added
- **Smarter Stuck-Loop Recovery & Mid-Run Questions:** Instead of looping endlessly or giving up silently, Gliderun now tracks what it has tried, switches tactics when stuck, and pauses to ask you for clarification inline before resuming right where it left off.
- **Opt-In Model Escalation:** Optionally configure a higher reasoning level or fallback provider when a task gets stuck.
- **Session Logs & Diagnostics:** Added automatic local session trace recording and export in Settings and the CLI, Whisper GPU/CPU status in **Settings → Voice** and `gliderun doctor`, and model discovery for Gemini, Anthropic, and Codex.

### Security
- **Prompt-Injection & Action Safety Hardening:** Gliderun now inspects the actual button or field label and surrounding screen text before acting, enforces strict confirmation on risky cross-app actions and suspicious web prompts (even in Live mode), and treats on-screen text as untrusted data.
- **Local Desktop Hardening:** Tightened local bridge authentication, enabled a strict desktop Content Security Policy, and hardened temporary audio file handling.

### Fixed
- **Instant Stop:** Clicking **Stop** or pressing **Esc** twice now cancels in-flight planning, transcription, and external CLI processes immediately and releases any held keys or buttons.
- **HiDPI / Retina & Multi-Monitor Accuracy:** Fixed coordinate scaling across Retina displays and negative-origin multi-monitor setups, and reduced redundant screen captures.
- **Visible in Screenshots & Recordings by Default:** Made the command bar and overlay visible to Flameshot, Snipping Tool, OBS, QuickTime, and screen recordings by default across Windows, macOS, and Linux, with an opt-in **Hide Gliderun from screen capture** toggle in Settings.
- **Readable Action Labels & Thinking Models:** Replaced raw accessibility IDs with human-readable control names, and fixed response parsing for Anthropic and Gemini reasoning models.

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
