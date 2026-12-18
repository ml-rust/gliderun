<h1 align="center"><img src="apps/desktop/ui/icons/app.svg" width="40" align="absmiddle" alt="">&nbsp;Gliderun</h1>

<p align="center"><strong>Tell your computer what to do. It asks before anything risky.</strong></p>

https://github.com/user-attachments/assets/740aeaa8-d8e0-4209-af33-aa49b90d9af4

<p align="center">
  An open-source desktop AI agent for macOS, Windows and Linux. Speak or type a task. Run it on any model, including fully local ones.
</p>

<p align="center">
  <a href="#download"><strong>Download</strong></a> ·
  <a href="docs/alternatives.md">Compare</a> ·
  <a href="docs/development.md">Docs</a> ·
  <a href="https://discord.gg/dnQUF3wkQP">Discord</a>
  &nbsp;&nbsp;
  <a href="https://github.com/ml-rust/gliderun/releases/latest"><img src="https://img.shields.io/github/v/release/ml-rust/gliderun?label=release" alt="Latest release" align="absmiddle"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/ml-rust/gliderun" alt="Apache 2.0 license" align="absmiddle"></a>
  <a href="https://discord.gg/dnQUF3wkQP"><img src="https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white" alt="Join the Discord" align="absmiddle"></a>
  <a href="https://github.com/ml-rust/gliderun/stargazers"><img src="https://img.shields.io/github/stars/ml-rust/gliderun?style=social" alt="GitHub stars" align="absmiddle"></a>
</p>

Looking for an open-source alternative to OpenAI Skydive? [See how Gliderun, Freefall, Opensky and DeskDive compare](docs/alternatives.md).

## Download

| [macOS ↓](https://github.com/ml-rust/gliderun/releases/latest/download/Gliderun_macOS_aarch64.dmg) | [Windows ↓](https://github.com/ml-rust/gliderun/releases/latest/download/Gliderun_Windows_x64-setup.exe) | [Linux ↓](https://github.com/ml-rust/gliderun/releases/latest/download/Gliderun_Linux_x86_64.AppImage) |
| :---: | :---: | :---: |
| Apple silicon · DMG | x64 · EXE | x64 · AppImage |

These links always download the latest release. [Release notes and other packages](https://github.com/ml-rust/gliderun/releases/latest) · [Build from source](docs/development.md#build-from-source)

## Get started

1. **Open the bar** with <kbd>Ctrl</kbd> + <kbd>Space</kbd>.
2. **Run the setup checklist.** Open **Settings → General → Setup checklist**. It checks permissions and installs local components with one click each. Then pick a model in **Connection**.
3. **Ask for something.** Try: “Find three hotels near the conference venue and save them in a note. Don’t book anything.” Gliderun starts in **Confirm** mode, so it pauses before any risky step.

No model yet? Select **Demo** in **Connection** to try scripted plans offline.

## How it works

<p align="center"><img src="docs/hero/flow.png" width="880" alt="How a request runs. You speak or type a task. Your model plans the next step. A safety check sorts it: Safe runs, Confirm asks you, Strict asks even in Live mode, Blocked never runs. AXP-CU reads the screen through vision with OCR and the accessibility tree. The desktop receives clicks, typing and scrolling. Gliderun looks again after every step and stops if the window changes or you take the mouse."></p>

## It asks before anything risky

<p align="center"><img src="docs/hero/modes.png" width="880" alt="The four modes in Settings, Execution. Preview plans only and is the CLI default. Guide highlights targets and you click. Confirm acts and asks on risky steps, and is the app default. Live acts on its own, but strict actions still need your OK. Blocked actions stay blocked in every mode."></p>

Press **Stop**, or <kbd>Esc</kbd> while the bar has focus, to end a run.

Gliderun also watches for screen changes during a run:

- **Window switch:** discards queued actions.
- **Repeated clicks on an unchanged screen:** interrupts the run.
- **You take over the pointer:** cancels the run.
- **Unexpected sensitive buttons:** require approval even in Live mode. A [hotel-site test](crates/gliderun-core/src/runner.rs) checks that Gliderun stops before clicking “Share my contacts”.

[Inspect an execution trace offline](docs/alternatives.md#inspect-a-run-offline)

## Talk the way you talk

<p align="center"><img src="docs/hero/voice.png" width="880" alt="A spoken request with a pause in the middle. Smart Turn v3 marks it as not finished and keeps listening, so both halves arrive as one request. Silero VAD hears speech, Smart Turn v3 knows when you are done, and Local Whisper writes it down on your device. Say Hey Gliderun or Computer to start, and stop to end a run."></p>

Install Silero VAD, Smart Turn v3 and Local Whisper from **Settings → General → Setup checklist**. The downloads need an internet connection. Then choose local Whisper in **Settings → Voice** and turn on the microphone. For hands-free use, choose **Wake word only**.

[Voice setup](docs/setup.md#voice) · [Permissions and diagnostics](docs/setup.md#diagnostics)

## Use any model

<p align="center"><img src="docs/hero/models.png" width="880" alt="Settings, Connection. On your machine: Ollama, Blazr, and Demo for offline use. Hosted: Claude, OpenAI, Gemini and OpenRouter with an API key, OpenAI Codex with a CLI sign-in, or your own server with a compatible API. Your voice config and approval rules stay the same when you switch."></p>

Gliderun remembers the model you chose for each provider. Your own server can use an [OpenAI, Gemini or Anthropic compatible endpoint](docs/development.md#custom-endpoints).

What leaves your machine depends on the provider:

- **Local Whisper:** audio stays on your device.
- **Hosted planner:** receives the transcript and screen context.
- **Cloud transcription:** sends audio to the selected service.

## Built on AXP

Gliderun controls the desktop through [AXP-CU](https://github.com/ml-rust/axp-cu), part of the [Agent Execution Protocol](https://github.com/ml-rust/axp). It reads the screen two ways:

- **Vision and optional local OCR:** read what is drawn, such as a price on a map.
- **Accessibility tree:** finds controls such as a date field and fills them directly.

<p align="center"><img src="docs/hero/bench.png" width="880" alt="AXP-Bench, same model and Ubuntu VM. Tasks completed out of 20: vision only 4, hybrid 13. Mean agent time per task: 145.1 seconds against 95.3. Host-to-agent traffic per task: 8.38 MB against 235 KB. Measured with AXP-CU Hybrid v0.9.0. Gliderun uses AXP-CU 0.15 and has no end-to-end score in this study."></p>

[Read the AXP-Bench report](https://github.com/ml-rust/axp-bench/blob/main/BENCHMARK_REPORT.md)

## Community and developers

- [Join the Gliderun channel on Discord](https://discord.gg/dnQUF3wkQP)

- [Developer guide and CLI](docs/development.md)
- [AXP and MCP server](crates/gliderun-core/src/dev_server.rs)
- [Contribute](CONTRIBUTING.md)
- [Report a security issue](SECURITY.md)

Licensed under [Apache 2.0](LICENSE).
