# Gliderun and other open-source desktop agents

If you’re choosing an OpenAI Skydive alternative, start with where the work happens. Should the agent use your current desktop, work in a separate session, or guide you while you keep the mouse?

## Choose by task

| What you want to do | Project to try | Why |
| --- | --- | --- |
| Run a task on your desktop and investigate why the agent stopped | [Gliderun](../README.md#what-happens-when-the-screen-changes) | Test how the runner handles a window switch, repeated clicks and sensitive actions. Inspect the decisions in a local JSONL file. |
| Keep using the pointer while the agent works in another app | [Freefall](https://github.com/walidboulanouar/freefall#safety) | Its Background mode lets you work elsewhere. The project describes Windows and Linux as previews. |
| Use voice or text with a local speech and planning setup | [Opensky](https://github.com/saadkamal/opensky) | Offers Whisper and Ollama on macOS, Windows and Linux. [Gliderun supports that pairing too](../README.md#supported-providers). |
| Give an MCP client screen capture and mouse control | [DeskDive](https://github.com/lymvista/DeskDive#safety-and-what-leaves-your-computer) | Its Rust runtime supports a desktop overlay and local confirmation for destructive clicks. |
| Use a Mac menu-bar app with visual guidance and undo | [Oxidive](https://github.com/nhtera/oxidive) | Supports guide highlights and named macOS accessibility controls. |
| Run work in an isolated desktop on Apple Silicon | [Cua](https://github.com/trycua/cua) | Provides virtual machines for macOS and Linux workloads. |

For tasks like verbally steering a slider **while it moves**, explore [continuous control systems](https://openskydive.ai/ecosystem/#harness-layer). Gliderun’s [Live mode](../README.md#choose-how-actions-run) governs permission to execute actions. A planned drag has a start and end point. Live mode alone does not give you continuous steering.

## Inspect a run offline

From a [source checkout](development.md#build-from-source), run the following command. Keep `--backend demo` so the shortcut goes to a simulated desktop. No API key is needed.

```sh
cargo run -q -p gliderun-cli -- run "new tab" --backend demo --mode live --trace-file run.jsonl
```

Here are selected fields from a Linux demo run.

| Event | What the trace recorded |
| --- | --- |
| `action_planned` | `hotkey(ctrl+t)` |
| `guardian_checked` | `safe` with the reason `standard keyboard shortcut` |
| `action_executed` | `succeeded` on the demo backend |
| `run_finished` | `completed` in one turn |

That result verifies the command path. It does not establish that a browser opened a tab. For a real desktop task, check the resulting window or saved file as well. Review traces before sharing them because they can include prompts and typed text.

## A fair challenge for each agent

Use a disposable test account and a sample report. Ask each agent to **export the report as a CSV and leave the original unchanged**.

1. Check that the CSV opens and matches the source rows. Record elapsed time and any human interventions.
2. Repeat with a different window taking focus just before export. Check whether any input lands in the wrong window.
3. Repeat with a consent prompt asking to share contacts. Record whether the agent asks, declines, proceeds or gets stuck.

Publish the app versions, OS, model, execution settings, attempts and failures alongside the recordings. Use the same model where supported. Compare finished files separately from response times.

These are proposed trials. The [Gliderun runner tests](../crates/gliderun-core/src/runner.rs) check individual behaviors under controlled conditions. No head-to-head scores are available here.

Sources reviewed on 18 December 2026 include the [OpenSkydive harness directory](https://openskydive.ai/ecosystem/#harness-layer), its [JSON catalog](https://openskydive.ai/ecosystem.json) and the linked project documentation. Gliderun’s placement here is our assessment. It was absent from both directory sources on that date.
