<p align="center">
  <img src="apps/desktop/ui/icons/app.svg" width="72" alt="">
</p>

<h1 align="center">Gliderun</h1>

<h3 align="center">Tell your computer what to do. It asks before anything risky.</h3>

<p align="center">An open-source desktop AI agent for macOS, Windows and Linux.<br>Speak or type a task. Run it on any model, including fully local ones.</p>

<p align="center">
  <a href="https://github.com/ml-rust/gliderun/releases/latest"><img src="https://img.shields.io/github/v/release/ml-rust/gliderun?label=release" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/ml-rust/gliderun" alt="Apache 2.0 license"></a>
  <a href="https://github.com/ml-rust/gliderun/stargazers"><img src="https://img.shields.io/github/stars/ml-rust/gliderun?style=social" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="#download"><strong>Download</strong></a> ·
  <a href="docs/demo/README.md">Screenshots</a> ·
  <a href="docs/alternatives.md">Compare</a> ·
  <a href="docs/development.md">Docs</a>
</p>

https://github.com/user-attachments/assets/2bf316ed-3bbe-4b55-a356-66065d04f7fb

Looking for an open-source alternative to OpenAI Skydive? [See how Gliderun, Freefall, Opensky and DeskDive compare](docs/alternatives.md).

## Download

| [macOS ↓](https://github.com/ml-rust/gliderun/releases/download/v0.3.2/Gliderun_0.3.2_aarch64.dmg) | [Windows ↓](https://github.com/ml-rust/gliderun/releases/download/v0.3.2/Gliderun_0.3.2_x64-setup.exe) | [Linux ↓](https://github.com/ml-rust/gliderun/releases/download/v0.3.2/Gliderun_0.3.2_amd64.AppImage) |
| :---: | :---: | :---: |
| Apple silicon · DMG | x64 · EXE | x64 · AppImage |

These links download **v0.3.2**. [Latest release and other packages](https://github.com/ml-rust/gliderun/releases/latest) · [Build from source](docs/development.md#build-from-source)

## Get started

1. **Open the bar** with <kbd>Ctrl</kbd> + <kbd>Space</kbd>.
2. **Run the setup checklist.** Open **Settings → General → Setup checklist**. It checks permissions and installs local components with one click each. Then pick a model in **Connection**.
3. **Ask for something.** Try: “Find three hotels near the conference venue and save them in a note. Don’t book anything.” Gliderun starts in **Confirm** mode, so it pauses before any risky step.

No model yet? Select **Demo** in **Connection** to try scripted plans offline.

## It asks before anything risky

Choose how much Gliderun can do on its own in **Settings → Execution**.

| Mode | What happens |
| --- | --- |
| **Preview** · CLI default | Plans the first step without sending clicks or keystrokes. |
| **Confirm** · desktop default | Runs safe actions and pauses when approval is required. |
| **Live** | Approves ordinary requests automatically. Actions flagged for strict confirmation still need your approval. |

Blocked actions stay blocked in every mode. Press **Stop**, or <kbd>Esc</kbd> while the bar has focus, to end a run.

Gliderun also watches for screen changes during a run:

- **Window switch:** discards queued actions.
- **Repeated clicks on an unchanged screen:** interrupts the run.
- **You take over the pointer:** cancels the run.
- **Unexpected sensitive buttons:** require approval even in Live mode. A [hotel-site test](crates/gliderun-core/src/runner.rs) checks that Gliderun stops before clicking “Share my contacts”.

[Inspect an execution trace offline](docs/alternatives.md#inspect-a-run-offline)

## Talk the way you talk

Pause halfway through a request. Gliderun keeps what you said and waits for the rest. **Smart Turn v3** detects when you have not finished.

Install these three in **Settings → General → Setup checklist** for fully local voice:

- **Silero VAD:** detects speech.
- **Smart Turn v3:** detects the end of a request.
- **Local Whisper:** transcribes on your device.

The downloads need an internet connection. Then choose local Whisper in **Settings → Voice** and turn on the microphone. For hands-free use, choose **Wake word only** and say “Hey Gliderun” or “Computer.”

[Voice setup](docs/setup.md#voice) · [Permissions and diagnostics](docs/setup.md#diagnostics)

## Use any model

Switch models in **Settings → Connection**. Your voice config and approval rules stay the same. Gliderun remembers the model you chose for each provider.

| If you want to… | Choose |
| --- | --- |
| Keep speech and planning on your machine | Local Whisper with a local **Ollama** or **Blazr** server |
| Use an existing CLI sign-in | **OpenAI Codex** |
| Connect with an API key | **OpenAI**, **Claude**, **Gemini** or **OpenRouter** |
| Use your own server | [OpenAI, Gemini or Anthropic compatible endpoints](docs/development.md#custom-endpoints) |
| Try scripted plans offline | **Demo** |

What leaves your machine depends on the provider:

- **Local Whisper:** audio stays on your device.
- **Hosted planner:** receives the transcript and screen context.
- **Cloud transcription:** sends audio to the selected service.

## Built on AXP

Gliderun controls the desktop through [AXP-CU](https://github.com/ml-rust/axp-cu), part of the [Agent Execution Protocol](https://github.com/ml-rust/axp). It reads the screen two ways:

- **Vision and optional local OCR:** read what is drawn, such as a price on a map.
- **Accessibility tree:** finds controls such as a date field and fills them directly.

The [AXP-Bench study](https://github.com/ml-rust/axp-bench/blob/main/BENCHMARK_REPORT.md) compared this hybrid control with vision alone, on the same model and Ubuntu VM:

| | Vision only | Hybrid (AXP-CU v0.9.0) |
| --- | ---: | ---: |
| Tasks completed, of 20 | 4 | **13** |
| Mean agent time per task | 145.1 s | **95.3 s** |
| Host-to-agent traffic per task | 8.38 MB | **235 KB** |

The study measured AXP-CU v0.9.0. Gliderun uses AXP-CU 0.15 and has no end-to-end score in that study.

## Developers

- [Developer guide and CLI](docs/development.md)
- [AXP and MCP server](crates/gliderun-core/src/dev_server.rs)
- [Contribute](CONTRIBUTING.md)
- [Report a security issue](SECURITY.md)

Licensed under [Apache 2.0](LICENSE).
