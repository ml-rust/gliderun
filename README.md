<p align="center">
  <img src="apps/desktop/ui/icons/app.svg" width="72" alt="">
</p>

<h1 align="center">Gliderun</h1>

<p align="center"><strong>Give your desktop a command bar.</strong><br>
Press <kbd>Ctrl</kbd> + <kbd>Space</kbd>, say or type a task, and see what happens next.</p>

<p align="center">
  <strong><a href="https://github.com/ml-rust/gliderun/releases">Download Gliderun</a></strong> ·
  <a href="#supported-providers">Supported providers</a> ·
  <a href="#first-run">First run</a> ·
  <a href="docs/setup.md">Configuration</a> ·
  <a href="docs/demo/desktop.mp4">Watch the 15-second tour</a>
</p>

![Gliderun previewing the command “scroll down” with the offline demo provider and the microphone off](docs/design/command-bar.svg)

Gliderun is an open-source desktop agent for macOS, Windows and Linux. It runs familiar commands like `scroll down` locally. For a request like “Find the export button in this window,” a model can use the screen and accessibility tree to plan the next action.

**You choose how far it goes.** Preview the first turn, let safe actions run, or give the agent more control. The floating bar keeps the current mode visible while it works.

## Architecture

| Tier | Engine | Latency | Role |
| --- | --- | --- | --- |
| **Tier 0** | Rule engine + `LabelMatchPolicy` | `<1ms` | Instant local commands (`scroll`, `press`, `label`) without a model |
| **Tier 1** | System 1 local / JEPA + `qppocr` + `analyze_scene` | `<100us` | Fast local scene analysis and OCR grounding |
| **Tier 2** | System 2 streaming vision planner | Model-bound | Multi-step planning over screen + accessibility tree |

## Download

Open [Gliderun Releases](https://github.com/ml-rust/gliderun/releases) and choose a version. Under **Assets**, look for the installer for your computer.

| Platform | File | How to install |
| --- | --- | --- |
| macOS | `.dmg` | Open the disk image and drag Gliderun into Applications. |
| Windows | `.exe` or `.msi` | Run one installer and follow the prompts. |
| Linux | `.AppImage` or `.deb` | Make the AppImage executable and open it, or install the Debian package with your software manager. |

If a release lists only source code archives, check another version for a desktop installer.

## Supported providers

Choose a model in **Settings → Connection**. You can switch providers without changing how you give commands.

| Provider | What you need |
| --- | --- |
| **Demo** | Nothing to set up. Try scripted plans offline. |
| **OpenAI Codex** | An existing sign-in through the Codex CLI. |
| **OpenAI** | An OpenAI API key. |
| **Anthropic Claude** | An Anthropic API key. |
| **Google Gemini** | A Gemini or Google API key. |
| **OpenRouter** | An OpenRouter API key. |
| **Ollama** | A running Ollama server and a local model. |
| **Blazr** | A running Blazr server. |

**Already running your own model?** Gliderun also supports [custom endpoints](docs/development.md#custom-endpoints) that speak the OpenAI, Gemini or Anthropic API. See [provider setup](docs/setup.md#model-providers) for credentials and local server addresses.

### Voice and spoken replies

Choose transcription separately in **Settings → Voice**. For example, you can pair local Whisper transcription with Claude for planning.

| **Highlight** | **Details** |
| --- | --- |
| **Local OCR** | 1-click `gliderun ocr install` (6.2 MB pure-Rust PP-OCRv6 Tiny) |
| **Pointer & UI** | `Action::Drag` for UI controls, sliders, and window resizing |
| **Realtime Live WS** | Streaming `gemini-live` and `openai-realtime` voice sessions |
| **Desktop Presence** | Movable orb, toggleable HUD, configurable TTS, System Tray, and Start at login |
| **Credential Security** | OS Keyring storage (Keychain / DPAPI / Secret Service) with `0600` fallback |

| Voice option | How it works |
| --- | --- |
| **Whisper HTTP** | Transcribes audio on your computer through a local Whisper server. |
| **Gemini Voice** | Sends audio to Google for transcription using your Gemini credentials. |
| **Read replies aloud** | Uses your device’s speech synthesis where available. |

Prefer typing? Commands like `scroll down`, `press ctrl+t` and `label Hello` work without a model or microphone. [Set up voice commands](docs/setup.md#voice).

## First run

Launch Gliderun. You can try the first command without an account or API key.

1. **Open the bar** with <kbd>Ctrl</kbd> + <kbd>Space</kbd> if it’s hidden. Gliderun requests microphone access by default. You can decline and type.
2. **Try a command.** Choose **demo** and **Preview** in Settings, type `press ctrl+t` and press <kbd>Enter</kbd>. Expand **Activity** to inspect the planned shortcut.
3. **Connect a model** under **Settings → Connection** for open-ended tasks. Choose a transcription engine under **Voice** if you want to speak.

The **mic switch** stays on or off when you collapse the bar. The waveform appears when Gliderun detects speech. Use **Stop** during a run, or press <kbd>Esc</kbd> while the bar has focus.

<details>
<summary>Watch Preview, compact mode and Settings in action</summary>

![Gliderun previewing a shortcut and switching themes in Settings](docs/demo/desktop.gif)

[View all desktop screenshots](docs/demo/README.md)

</details>

## Choose how actions run

| Mode | What happens |
| --- | --- |
| **Preview** · default | Plans the first turn without sending desktop input. |
| **Confirm** | Executes safe actions and stops when an action requires approval. |
| **Live** | Also executes actions that would require approval in Confirm. |

Blocked actions stay blocked in every mode. Preview controls execution. A remote model can still receive screen context, and a cloud transcription engine receives audio. To try Gliderun without sharing either, turn the mic off and type a command in Demo with Preview selected.

## Go further

| I want to… | Start here |
| --- | --- |
| Set up local or hosted models | [Providers and credentials](docs/setup.md#model-providers) |
| Set up voice commands | [Voice setup](docs/setup.md#voice) |
| Check permissions or troubleshoot a run | [Diagnostics](docs/setup.md#diagnostics) |
| Explore the current interface | [Desktop tour and screenshots](docs/demo/README.md) |

[Developer guide and CLI](docs/development.md)

Gliderun uses [axp-cu](https://github.com/ml-rust/axp-cu) for native desktop access. Released under [Apache 2.0](LICENSE).
