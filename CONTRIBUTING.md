# Contributing to Gliderun

## Prerequisites

- Rust 1.95+ (edition 2024)
- Bun (for desktop UI bundling and icon generation)
- Linux desktop builds: `libwebkit2gtk-4.1-dev libappindicator3-dev librsvg2-dev patchelf`

## Local Checks

Run before opening a PR:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

For desktop changes:

```bash
cargo clippy --manifest-path apps/desktop/src-tauri/Cargo.toml --all-targets -- -D warnings
```

## Rules

- `unsafe_code = "deny"` across all crates.
- No `unwrap()`, `expect()`, or `panic!` in non-test code.
- Keep changes focused and include tests for new behavior.
