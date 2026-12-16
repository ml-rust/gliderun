# Gliderun development and CLI

Looking for the desktop app? [Download a release](https://github.com/ml-rust/gliderun/releases) and follow the [first-run guide](../README.md#first-run).

## Build from source

Run commands in this guide from the repository root unless a step changes directories. Use Rust 1.95 or newer.

```sh
cargo run -q -p gliderun-cli -- doctor
cargo run -q -p gliderun-cli -- demo "press ctrl+t"
```

Look for `plan` and `dry-run (not executed)` in the second command’s output. The demo works even if the doctor reports a missing display.

To launch the desktop app, install the [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/) and run the desktop crate in a graphical session.

```sh
cargo run --manifest-path apps/desktop/src-tauri/Cargo.toml
```

For development with the Tauri CLI, you can also use Bun from the repository root.

```sh
cd apps/desktop
bun install
bun run tauri dev
```

## CLI examples

The CLI defaults to `--mode dry-run` (Preview). The other [execution modes](../README.md#choose-how-actions-run) are `--mode confirm` and `--mode live`.

```sh
cargo run -q -p gliderun-cli -- providers
cargo run -q -p gliderun-cli -- voice list
cargo run -q -p gliderun-cli -- doctor --json
```

To test a local model against the current desktop, open a window you’re comfortable sharing with that model. Replace `qwen2.5vl` with the model you have installed.

```sh
cargo run -q -p gliderun-cli -- run "Where is the search field in this window?" --provider ollama:qwen2.5vl --mode dry-run
```

Preview can still capture screen content and accessibility data for planning. Choose a local provider if you want that context processed locally.

### Custom endpoints

Generate a starter file for an OpenAI-compatible endpoint or other custom provider.

```sh
cargo run -q -p gliderun-cli -- providers --init
```

The CLI prints the file path and preserves an existing file unless you pass `--force`. Set `GLIDERUN_CONFIG` to use a specific file. Otherwise Gliderun looks under the Windows app data directory, `$XDG_CONFIG_HOME` or `~/.config`, in `gliderun/providers.toml`. Reference credentials by environment variable name. Keep raw keys out of the file.

## Transcribe a file

Test transcription separately from execution with your own WAV file. This prints the transcript without running the spoken command.

```sh
cargo run -q -p gliderun-cli -- voice transcribe command.wav --engine whisper-http
```

## Project layout

- [Rust engine](../crates/gliderun-core/src)
- [CLI](../crates/gliderun-cli/src/main.rs)
- [Desktop app](../apps/desktop)

## Desktop icons

Edit [app.svg](../apps/desktop/ui/icons/app.svg) to change the launcher artwork. The app and Settings use this SVG directly. Generate the PNG, ICO and ICNS files for native builds from the same source.

```sh
cd apps/desktop
bun install --frozen-lockfile
bun run icons
```

The release workflow repeats this step before bundling. Check the packaged launcher and the Settings title bar when updating artwork. Keep the [desktop tour](demo/README.md) in sync with the shipping UI.
