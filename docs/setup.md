# Set up Gliderun

[Back to Gliderun](../README.md) · [Model providers](#model-providers) · [Voice](#voice) · [Diagnostics](#diagnostics)

Start with **demo** and **Preview**. They let you check the command bar and inspect a plan before connecting a model or sending input to a real window.

## First run

[Download Gliderun](https://github.com/ml-rust/gliderun/releases) and follow the [installation steps for your platform](../README.md#download). Open the app and choose the sliders button to open **Settings**.

1. Under **Connection**, select **demo**.
2. Under **Execution**, choose **Preview**.
3. Return to the bar, type `press ctrl+t` and press **Enter**. Open **Activity** to see the planned shortcut. Your browser stays unchanged.

### Find your way around

Settings save automatically. [See the complete desktop tour](demo/README.md).

![Gliderun Settings showing appearance, provider, execution mode and system checks](demo/settings.png)

| Section | What to do here |
| --- | --- |
| General | Match your system theme or choose Light or Dark. Check the active provider and execution mode. |
| Connection | Choose the model provider for open-ended requests. |
| Voice | Select a transcription engine, set the launch mic preference and enable spoken replies where supported. |
| Execution | Choose [Preview, Confirm or Live](../README.md#choose-how-actions-run) for the next run. |
| Permissions | Review host diagnostics and rerun checks after changing system settings. |
| Shortcuts | Review the global shortcut and the keys that work while the bar has focus. |

Press **Ctrl + Space** to show or hide the bar. Drag the wing to move it. The minus button collapses it to a compact companion. Click the wing there to expand it again.

## Model providers

A command like `scroll down` uses the built-in parser. A request like “Where is the search field in this window?” needs a planner that can interpret the desktop. Demo returns scripted plans.

Choose a provider in **Settings → Connection**. The app shows its default model and availability.

| Provider ID | Setup |
| --- | --- |
| `demo` | Built in. No account or model download. |
| `codex` | Install the Codex CLI, sign in and make sure `codex` is on the app’s PATH. |
| `ollama` | Start Ollama with a suitable model. The default host is `http://127.0.0.1:11434`. Override it with `OLLAMA_HOST`. |
| `blazr` | Start the compatible server. Set `BLAZR_HOST` if it uses a different address from `http://127.0.0.1:8080`. |
| `openai` | Set `OPENAI_API_KEY`. |
| `anthropic` | Set `ANTHROPIC_API_KEY`. |
| `gemini` | Set `GEMINI_API_KEY` or `GOOGLE_API_KEY`. |
| `openrouter` | Set `OPENROUTER_API_KEY`. |

Launch Gliderun from the environment containing your credentials. Restart the app after changing them. A local adapter may appear ready before its server is running.

To try a model, choose **Preview**, open a window you’re comfortable sharing and ask “Where is the search field in this window?” Preview can still capture screen content and accessibility data for planning.

For a custom endpoint, see [provider configuration](development.md#custom-endpoints).

## Voice

The **microphone switch** controls whether voice input is enabled for this session. **Turn on microphone at launch** sets the preference for the next launch. Collapsing the bar preserves the switch state. To turn the microphone off, use the switch even if you plan to hide the bar.

When Gliderun detects speech, the waveform appears. Pause for about a second to submit the utterance. While a task runs, the app pauses voice command processing. Use **Stop** to interrupt the task.

Choose a transcription engine in **Settings → Voice**. This choice is independent of the model in **Connection**. For local voice and planning, pair Whisper HTTP with a locally hosted Ollama or Blazr model.

- **Local Whisper** uses `whisper-http`. Start a compatible service at `http://127.0.0.1:8080/inference` or set `WHISPER_HTTP_URL` to its local inference endpoint. If Blazr also uses port 8080, move one service to another port.
- **Gemini Voice** uses `gemini-voice` and the Gemini credentials above. Audio is sent to Google for transcription.
- **Automatic** picks the first registered engine reporting availability. Select an explicit engine to control where audio goes.

Enable **Read replies aloud** to hear results through the device’s speech synthesis where available. This setting works independently of the microphone switch.

## Diagnostics

| Symptom | What to check |
| --- | --- |
| The demo works but no window changes | The offline demo simulates a desktop. Preview also suppresses desktop input. Check both the backend and mode before changing either. |
| The bar reports microphone access failed | Check the selected input device and OS microphone permission. Turn the switch on again after granting access. |
| Speech is detected but transcription fails | Check the engine in **Voice**. For Whisper, confirm the server is running and the URL includes the inference path. |
| The agent stops for approval | Confirm mode halts the run at that action. Review the request and its target before deciding how to proceed. |
| No display session is detected | Launch from a graphical desktop session. On Linux, check that the process can access X11 or Wayland. |
| Screen capture or input fails on macOS | Review Screen Recording and Accessibility under **System Settings → Privacy & Security**. |
| A provider is missing | Check **Settings → Connection** and restart Gliderun after updating the provider credentials. |
