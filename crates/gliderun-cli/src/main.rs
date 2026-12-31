//! `gliderun` CLI binary.

mod update;

use clap::{Parser, Subcommand, ValueEnum};
use gliderun_core::{
    BackendKind, CheckStatus, ConfirmDecision, ConfirmHandler, ConfirmRequest, DesktopBackend,
    ExecutionMode, GlideError, GlideResult, GlideRunner, PlannerRegistry, ProviderSpec,
    TranscribeRequest, VoiceRegistry, default_config_path, detect_providers, detect_voice_engines,
    install_ocr_dir, install_tiny_ocr_models, run_doctor_async_with_registry,
    sample_providers_toml,
};

#[derive(Parser, Debug)]
#[command(
    name = "gliderun",
    version,
    about = "Native desktop agent harness powered by axp-cu"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Check host OS backend, display session, providers, and voice engines
    Doctor {
        /// Output machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// List registered model providers or initialize providers.toml
    Providers {
        /// Output machine-readable JSON (when listing)
        #[arg(long, default_value_t = false)]
        json: bool,

        /// Write a starter providers.toml to ~/.config/gliderun/providers.toml (or --path)
        #[arg(long, default_value_t = false)]
        init: bool,

        /// Explicit config path for --init
        #[arg(long)]
        path: Option<std::path::PathBuf>,

        /// Overwrite existing config file when used with --init
        #[arg(long, default_value_t = false)]
        force: bool,
    },
    /// List, inspect, or transcribe audio using registered voice engines
    Voice {
        #[command(subcommand)]
        action: VoiceCommand,
    },
    /// Check or install local PP-OCRv6 Tiny OCR models
    Ocr {
        #[command(subcommand)]
        command: OcrCommand,
    },
    /// Check or install local Whisper STT models
    Whisper {
        #[command(subcommand)]
        action: WhisperAction,
    },
    /// Check or install local Silero VAD model
    Vad {
        #[command(subcommand)]
        action: VadAction,
    },
    /// Check or install local Smart Turn v3 end-of-turn model
    SmartTurn {
        #[command(subcommand)]
        action: SmartTurnAction,
    },
    /// Manage local neural TTS models and list voices
    Tts {
        #[command(subcommand)]
        action: TtsAction,
    },
    /// Inspect local System-1 policy configuration and status
    System1 {
        #[command(subcommand)]
        action: System1Action,
    },
    /// Check for or install a self-update from GitHub Releases
    Update {
        /// Only check if a newer release is available without installing
        #[arg(long)]
        check: bool,

        /// Install a specific release version (e.g. 0.1.3 or v0.1.3)
        #[arg(long)]
        version: Option<String>,
    },
    /// Run a zero-API-key dry-run demo on the offline backend
    Demo {
        /// Optional prompt to test in demo mode
        #[arg(default_value = "label Hello from GlideRun")]
        prompt: String,
    },
    /// Run a text command, natural-language request, or audio file
    Run {
        /// Prompt or instant local command (omit if passing --voice-file)
        prompt: Option<String>,

        /// Audio file to transcribe and execute via the voice harness
        #[arg(long)]
        voice_file: Option<String>,

        /// Voice engine ID (e.g. "axp-voice" or "whisper-http")
        #[arg(long)]
        voice_engine: Option<String>,

        /// Optional local speech model directory (for axp-voice)
        #[arg(long)]
        voice_model_dir: Option<String>,

        /// Optional BCP-47 speech language code (e.g. "en", "es")
        #[arg(long)]
        voice_language: Option<String>,

        /// Execution safety mode
        #[arg(long, value_enum, default_value_t = ModeArg::DryRun)]
        mode: ModeArg,

        /// Planner provider spec (demo, gemini[:model], anthropic[:model], codex[:model], openai[:model], openrouter[:model], ollama[:model])
        #[arg(long, default_value = "demo")]
        provider: String,

        /// Desktop backend override
        #[arg(long, value_enum, default_value_t = BackendArg::Auto)]
        backend: BackendArg,

        /// Maximum observe -> plan -> act turns for multi-turn prompts (defaults to config.toml or 30)
        #[arg(long)]
        max_turns: Option<usize>,

        /// Automatically approve Confirm-risk actions without prompting
        #[arg(short = 'y', long, default_value_t = false)]
        yes: bool,

        /// Output machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,

        /// Write JSONL trace events to this file path
        #[arg(long)]
        trace_file: Option<std::path::PathBuf>,

        /// Multi-display capture mode (foveated, full, stitched)
        #[arg(long)]
        all_displays_mode: Option<String>,

        /// Disable local Tier-1 System-1 policy for this run
        #[arg(long, default_value_t = false)]
        no_system1: bool,

        /// Pin execution to a specific window ID (background window mode)
        #[arg(long)]
        window: Option<String>,

        /// Scope execution to a monitor ID, or `all`/`__all__` for all monitors stitched
        #[arg(long)]
        monitor: Option<String>,

        /// Allow falling back to focusing the pinned window if background delivery is unsupported
        #[arg(long, default_value_t = false)]
        allow_focus_fallback: bool,

        /// Action pacing speed override
        #[arg(long, value_enum)]
        speed: Option<SpeedArg>,
    },
    /// Run a headless AXP / MCP dev server for GlideRun.
    #[cfg(feature = "dev-server")]
    DevServer {
        #[arg(long, default_value = "127.0.0.1:0")]
        bind: std::net::SocketAddr,
        #[arg(long)]
        token: Option<String>,
        #[arg(long, default_value_t = false)]
        publish_discovery: bool,
        #[arg(long, hide = true, default_value_t = false)]
        no_discovery: bool,
        #[arg(long, value_enum, default_value_t = ModeArg::Confirm)]
        max_mode: ModeArg,
        #[arg(long, default_value_t = false)]
        allow_live: bool,
        #[arg(long, default_value_t = false)]
        allow_config_write: bool,
    },
    /// Run a thin AXP / MCP stdio JSON-RPC 2.0 adapter for GlideRun.
    #[cfg(feature = "dev-server")]
    #[command(alias = "mcp")]
    Axp {
        /// Serve MCP/AXP JSON-RPC 2.0 over stdin/stdout
        #[arg(long, default_value_t = true)]
        stdio: bool,
        /// Maximum execution mode permitted on this adapter
        #[arg(long, value_enum, default_value_t = ModeArg::Confirm)]
        mode: ModeArg,
        /// Allow ExecutionMode::Live
        #[arg(long, default_value_t = false)]
        allow_live: bool,
        /// Allow config-mutating and model-install tools
        #[arg(long, default_value_t = false)]
        allow_config_write: bool,
    },
}

#[derive(Subcommand, Debug)]
enum OcrCommand {
    /// Show resolved local OCR model directory or installation hint
    Status,
    /// Download and verify PP-OCRv6 Tiny ONNX models
    Install {
        /// Optional target directory (defaults to ~/.local/share/gliderun/ocr)
        #[arg(long)]
        dir: Option<std::path::PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
enum WhisperAction {
    /// Show resolved local Whisper model directory or installation hint
    Status,
    /// Download OpenAI Whisper weights for local voxr STT
    Install {
        /// Whisper model variant (base.en-q6, base-q6, tiny.en-q8, base.en, base, tiny, small)
        #[arg(long, default_value = "base.en-q6")]
        model: String,
        /// Optional target directory (defaults to ~/.local/share/gliderun/whisper/<model>)
        #[arg(long)]
        dir: Option<std::path::PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
enum VadAction {
    /// Show resolved local Silero VAD model path or installation hint
    Status,
    /// Download Silero VAD model for local speech pre-gating
    Install {
        /// Optional target directory (defaults to ~/.local/share/gliderun/vad)
        #[arg(long)]
        dir: Option<std::path::PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
enum SmartTurnAction {
    /// Show resolved local Smart Turn v3 model path or installation hint
    Status,
    /// Download Smart Turn v3 (.safetensors) model for semantic turn-end detection
    Install {
        /// Optional target directory (defaults to ~/.local/share/gliderun/voice/smart-turn)
        #[arg(long)]
        dir: Option<std::path::PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
enum TtsAction {
    /// Print local neural TTS compilation and model status
    Status {
        /// Output machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Download and install a local neural TTS model
    Install {
        /// Model variant: kokoro-82m, vits-en, or voxcpm2
        #[arg(long, default_value = "kokoro-82m")]
        model: String,
        /// Optional target directory (defaults to local TTS models dir)
        #[arg(long)]
        dir: Option<std::path::PathBuf>,
    },
    /// List available voices for a TTS engine
    Voices {
        /// Optional engine ID (defaults to first available TTS engine)
        #[arg(long)]
        engine: Option<String>,
        /// Output machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
enum System1Action {
    /// Show System-1 policy status and thresholds
    Status {
        /// Output machine-readable JSON
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

#[derive(ValueEnum, Clone, Copy, Debug)]
enum SpeedArg {
    Deliberate,
    Balanced,
    Fast,
}

impl From<SpeedArg> for gliderun_core::ActionSpeed {
    fn from(value: SpeedArg) -> Self {
        match value {
            SpeedArg::Deliberate => Self::Deliberate,
            SpeedArg::Balanced => Self::Balanced,
            SpeedArg::Fast => Self::Fast,
        }
    }
}

#[derive(Subcommand, Debug)]
enum VoiceCommand {
    /// List registered voice engines
    List {
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Inspect an audio file (requires an engine with audio inspection, e.g. axp-voice)
    Inspect {
        path: String,
        #[arg(long, default_value = "axp-voice")]
        engine: String,
    },
    /// Transcribe an audio file to text
    Transcribe {
        path: String,
        #[arg(long)]
        engine: Option<String>,
        #[arg(long)]
        model_dir: Option<String>,
        #[arg(long)]
        language: Option<String>,
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Synthesize text to a WAV file using a voice engine (e.g. gemini-voice)
    Speak {
        text: String,
        #[arg(long)]
        out: String,
        #[arg(long, default_value = "gemini-voice")]
        engine: String,
        #[arg(long)]
        voice: Option<String>,
    },
}

#[derive(ValueEnum, Clone, Copy, Debug)]
enum ModeArg {
    DryRun,
    Confirm,
    Guide,
    Live,
}

impl From<ModeArg> for ExecutionMode {
    fn from(value: ModeArg) -> Self {
        match value {
            ModeArg::DryRun => Self::DryRun,
            ModeArg::Confirm => Self::Confirm,
            ModeArg::Guide => Self::Guide,
            ModeArg::Live => Self::Live,
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug)]
enum BackendArg {
    Auto,
    Linux,
    Macos,
    Windows,
    Demo,
}

impl From<BackendArg> for BackendKind {
    fn from(value: BackendArg) -> Self {
        match value {
            BackendArg::Auto => Self::Auto,
            BackendArg::Linux => Self::Linux,
            BackendArg::Macos => Self::Macos,
            BackendArg::Windows => Self::Windows,
            BackendArg::Demo => Self::Demo,
        }
    }
}

#[tokio::main]
async fn main() {
    update::cleanup_old_exe();
    if let Err(err) = run_cli().await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

async fn run_cli() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Doctor { json } => {
            let registry = PlannerRegistry::with_defaults();
            let voice = VoiceRegistry::with_defaults();
            let report = run_doctor_async_with_registry(&registry, &voice).await;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("GlideRun doctor ({})", report.host_os);
                println!("Backend: {}", report.backend);
                for check in &report.checks {
                    let badge = match check.status {
                        CheckStatus::Ok => "OK  ",
                        CheckStatus::Warn => "WARN",
                        CheckStatus::Error => "ERR ",
                    };
                    println!("  [{badge}] {}: {}", check.name, check.detail);
                }
            }
        }
        Commands::Providers {
            json,
            init,
            path,
            force,
        } => {
            if init {
                #[cfg(windows)]
                let hint = "could not determine default config path (set %APPDATA% or --path)";
                #[cfg(not(windows))]
                let hint = "could not determine default config path (set HOME or --path)";
                let target = path.or_else(default_config_path).ok_or(hint)?;
                if target.exists() && !force {
                    return Err(format!(
                        "`{}` already exists (pass --force to overwrite)",
                        target.display()
                    )
                    .into());
                }
                if let Some(parent) = target.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&target, sample_providers_toml())?;
                println!("Wrote starter config to {}", target.display());
                return Ok(());
            }

            let providers = detect_providers();
            if json {
                println!("{}", serde_json::to_string_pretty(&providers)?);
            } else {
                if let Some(cfg_path) = default_config_path() {
                    let state = if cfg_path.exists() {
                        "loaded"
                    } else {
                        "not created — run `gliderun providers --init`"
                    };
                    println!("Config: {} ({state})", cfg_path.display());
                }
                for p in &providers {
                    let status = if p.available { "ready" } else { "missing" };
                    println!(
                        "  {:<12} [{:<7}] default={:<20} {}",
                        p.id, status, p.default_model, p.source
                    );
                }
            }
        }
        Commands::Voice { action } => match action {
            VoiceCommand::List { json } => {
                let engines = detect_voice_engines();
                if json {
                    println!("{}", serde_json::to_string_pretty(&engines)?);
                } else {
                    for e in &engines {
                        let status = if e.available { "ready" } else { "off" };
                        println!("  {:<14} [{:<5}] {}", e.id, status, e.detail);
                    }
                }
            }
            VoiceCommand::Inspect { path, engine } => {
                let reg = VoiceRegistry::with_defaults();
                let provider = reg.get(&engine)?;
                let info = provider.inspect_audio(&path).await?;
                println!("{}", serde_json::to_string_pretty(&info)?);
            }
            VoiceCommand::Transcribe {
                path,
                engine,
                model_dir,
                language,
                json,
            } => {
                let reg = VoiceRegistry::with_defaults();
                let provider = match engine {
                    Some(id) => reg.get(&id)?,
                    None => reg.default_stt_engine().ok_or_else(|| {
                        GlideError::InvalidInput("no available STT voice engine".into())
                    })?,
                };
                let res = provider
                    .transcribe(&TranscribeRequest {
                        audio_path: path,
                        model_dir,
                        language,
                        preferred_languages: gliderun_core::load_runtime_config(None)
                            .ok()
                            .flatten()
                            .map(|c| c.voice.preferred_languages)
                            .unwrap_or_default(),
                    })
                    .await?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&res)?);
                } else {
                    println!("[{}] {}", res.engine, res.text);
                }
            }
            VoiceCommand::Speak {
                text,
                out,
                engine,
                voice,
            } => {
                let reg = VoiceRegistry::with_defaults();
                let provider = reg.get(&engine)?;
                let written = provider.speak(&text, voice.as_deref(), &out).await?;
                println!("Wrote speech WAV to {written}");
            }
        },
        Commands::Ocr { command } => match command {
            OcrCommand::Status => {
                if let Some(dir) = gliderun_core::runner::default_ocr_models_dir() {
                    println!("Local OCR models installed at {}", dir.display());
                } else {
                    let hint = install_ocr_dir()
                        .map(|d| d.display().to_string())
                        .unwrap_or_else(|_| "~/.local/share/gliderun/ocr".to_string());
                    println!(
                        "Local OCR models not installed (expected in {hint}). Run `gliderun ocr install`."
                    );
                }
            }
            OcrCommand::Install { dir } => {
                let installed = install_tiny_ocr_models(dir.as_deref()).await?;
                println!(
                    "Installed PP-OCRv6 Tiny OCR models to {}",
                    installed.display()
                );
            }
        },
        Commands::Whisper { action } => match action {
            WhisperAction::Status => {
                if let Some(dir) = gliderun_core::default_whisper_models_dir() {
                    println!("Local Whisper models installed at {}", dir.display());
                } else {
                    let hint = gliderun_core::install_whisper_dir()
                        .map(|d| d.display().to_string())
                        .unwrap_or_else(|_| {
                            "~/.local/share/gliderun/whisper/whisper-tiny".to_string()
                        });
                    println!(
                        "Local Whisper models not installed (expected in {hint}). Run `gliderun whisper install`."
                    );
                }
            }
            WhisperAction::Install { model, dir } => {
                let kind = gliderun_core::WhisperModelKind::from_str_loose(&model);
                let installed = gliderun_core::install_whisper_model(kind, dir.as_deref()).await?;
                println!(
                    "Installed {} ({}) to {}",
                    kind.id(),
                    kind.display_name(),
                    installed.display()
                );
            }
        },
        Commands::Vad { action } => match action {
            VadAction::Status => {
                if let Some(path) = gliderun_core::default_vad_model_path() {
                    println!("Local Silero VAD model installed at {}", path.display());
                } else {
                    let hint = gliderun_core::default_vad_model_dir()
                        .map(|d| d.display().to_string())
                        .unwrap_or_else(|_| "~/.local/share/gliderun/vad".to_string());
                    println!(
                        "Local Silero VAD model not installed (expected in {hint}). Run `gliderun vad install`."
                    );
                }
            }
            VadAction::Install { dir } => {
                let installed = gliderun_core::install_vad_model(dir.as_deref()).await?;
                println!("Installed Silero VAD model to {}", installed.display());
            }
        },
        Commands::SmartTurn { action } => match action {
            SmartTurnAction::Status => {
                let status = gliderun_core::smart_turn_status();
                if let Some(path) = status.path {
                    println!("Local Smart Turn v3 model installed at {path}");
                } else {
                    println!(
                        "Local Smart Turn v3 model not installed (expected at {}). Run `gliderun smart-turn install`.",
                        status.default_path
                    );
                }
            }
            SmartTurnAction::Install { dir } => {
                let installed = gliderun_core::install_smart_turn(dir.as_deref()).await?;
                println!("Installed Smart Turn v3 model to {}", installed.display());
            }
        },
        Commands::Tts { action } => match action {
            TtsAction::Status { json } => {
                let status = gliderun_core::tts_status();
                if json {
                    println!("{}", serde_json::to_string_pretty(&status)?);
                } else {
                    println!("{}", status.detail);
                }
            }
            TtsAction::Install { model, dir } => {
                let kind =
                    gliderun_core::TtsModelKind::from_str_loose(&model).ok_or_else(|| {
                        GlideError::InvalidInput(format!(
                            "unknown TTS model `{model}` (expected kokoro-82m, vits-en, or voxcpm2)"
                        ))
                    })?;
                let installed =
                    gliderun_core::install_tts_models(kind, dir.as_deref(), |_, _, _| {}).await?;
                println!(
                    "Installed {} ({}) to {}",
                    kind.display_name(),
                    kind.id(),
                    installed.display()
                );
            }
            TtsAction::Voices { engine, json } => {
                let reg = VoiceRegistry::with_defaults();
                let provider = match engine {
                    Some(id) => reg.get(&id)?,
                    None => reg.default_tts_engine().ok_or_else(|| {
                        GlideError::InvalidInput("no available TTS voice engine".into())
                    })?,
                };
                let voices = provider.list_voices().await?;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "engine": provider.id(),
                            "voices": voices,
                        }))?
                    );
                } else {
                    println!("Voices for {} ({}):", provider.id(), voices.len());
                    for v in voices {
                        println!("  {} [{}] — {}", v.id, v.language, v.display_name);
                    }
                }
            }
        },
        Commands::System1 { action } => match action {
            System1Action::Status { json } => {
                let cfg_path = gliderun_core::default_runtime_config_path();
                let runtime_cfg = gliderun_core::load_runtime_config(None)?.unwrap_or_default();
                let sys1 = runtime_cfg.system1;
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "enabled": sys1.enabled,
                            "policy": "composite_calibrated",
                            "act_threshold": sys1.act_threshold,
                            "margin_threshold": sys1.margin_threshold,
                            "model_dir": sys1.model_dir,
                            "action_speed": runtime_cfg.execution.speed,
                            "config_path": cfg_path,
                        }))?
                    );
                } else {
                    let state = if sys1.enabled { "enabled" } else { "disabled" };
                    println!("System-1 policy: {state} (composite calibrated)");
                    println!(
                        "  act_threshold:    {:.2}\n  margin_threshold: {:.2}\n  action_speed:     {:?}",
                        sys1.act_threshold, sys1.margin_threshold, runtime_cfg.execution.speed
                    );
                    if let Some(dir) = &sys1.model_dir {
                        println!("  model_dir:        {}", dir.display());
                    }
                    if let Some(path) = &cfg_path {
                        println!("  config_path:      {}", path.display());
                    }
                }
            }
        },
        Commands::Update { check, version } => {
            update::run_update(check, version.as_deref()).await?;
        }
        #[cfg(feature = "dev-server")]
        Commands::DevServer {
            bind,
            token,
            publish_discovery,
            no_discovery: _,
            max_mode,
            allow_live,
            allow_config_write,
        } => {
            let config = gliderun_axp::dev_server::DevServerConfig {
                bind,
                bootstrap_token: token,
                publish_discovery,
                max_mode: max_mode.into(),
                allow_live,
                allow_config_write,
                ..gliderun_axp::dev_server::DevServerConfig::default()
            };
            gliderun_axp::dev_server::serve_dev_server(config, async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        }
        #[cfg(feature = "dev-server")]
        Commands::Axp {
            stdio,
            mode,
            allow_live,
            allow_config_write,
        } => {
            if !stdio {
                return Err(GlideError::InvalidInput(
                    "only --stdio transport is supported by `gliderun axp`".to_string(),
                )
                .into());
            }
            let config = gliderun_axp::dev_server::DevServerConfig {
                max_mode: mode.into(),
                allow_live,
                allow_config_write,
                ..gliderun_axp::dev_server::DevServerConfig::default()
            };
            gliderun_axp::axp_stdio::serve_stdio(config).await?;
        }
        Commands::Demo { prompt } => {
            let runner = GlideRunner::new(
                DesktopBackend::Demo,
                ProviderSpec::demo(),
                ExecutionMode::DryRun,
            );
            let outcome = runner.run(&prompt).await?;
            print_outcome(&outcome);
        }
        Commands::Run {
            prompt,
            voice_file,
            voice_engine,
            voice_model_dir,
            voice_language,
            mode,
            provider,
            backend,
            max_turns,
            json,
            yes,
            trace_file,
            no_system1,
            window,
            monitor,
            allow_focus_fallback,
            speed,
            all_displays_mode,
        } => {
            let runtime_cfg = gliderun_core::load_runtime_config(None)?.unwrap_or_default();
            let resolved_max_turns = max_turns
                .unwrap_or(runtime_cfg.execution.max_turns)
                .clamp(1, gliderun_core::config::MAX_ALLOWED_TURNS);
            let spec = ProviderSpec::parse(&provider)?;
            let resolved_backend = DesktopBackend::resolve(backend.into())?;
            let raw_scope = if let Some(win_id) = &window {
                gliderun_core::resolve_background_window_scope(
                    &resolved_backend,
                    win_id,
                    allow_focus_fallback,
                )
                .await?
            } else {
                gliderun_core::ExecutionScope::FullDesktop
            };
            let (scope, monitor_id) =
                gliderun_core::normalize_scope_and_monitor(raw_scope, monitor);
            let resolved_all_displays_mode = match all_displays_mode
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase())
                .as_deref()
            {
                Some("full") | Some("full_per_monitor") => {
                    gliderun_core::AllDisplaysMode::FullPerMonitor
                }
                Some("stitched") | Some("stitched_composite") => {
                    gliderun_core::AllDisplaysMode::StitchedComposite
                }
                Some("foveated") => gliderun_core::AllDisplaysMode::Foveated,
                _ => runtime_cfg.execution.all_displays_mode,
            };
            let voice_preferred_languages = runtime_cfg.voice.preferred_languages.clone();
            let mut run_runtime = runtime_cfg;
            if no_system1 {
                run_runtime.system1.enabled = false;
            }
            if let Some(s) = speed {
                run_runtime.execution.speed = s.into();
            }
            run_runtime.execution.max_turns = resolved_max_turns;
            run_runtime.execution.all_displays_mode = resolved_all_displays_mode;
            let input_source = if voice_file.is_some() {
                gliderun_core::InputSource::Voice
            } else {
                gliderun_core::InputSource::Typed
            };
            let run_config = gliderun_core::RunConfig::from_runtime(
                &run_runtime,
                scope,
                monitor_id,
                gliderun_core::TrustPolicy::load_default(),
                input_source,
            );
            let mut runner = GlideRunner::new(resolved_backend, spec, mode.into())
                .with_config(run_config)
                .with_confirm_handler(std::sync::Arc::new(CliConfirmHandler { auto_yes: yes }))
                .with_ask_user_handler(std::sync::Arc::new(CliAskUserHandler))
                .with_semantic_judge(std::sync::Arc::new(
                    gliderun_core::HeuristicSemanticSafetyJudge,
                ));
            #[cfg(feature = "dev-server")]
            {
                runner =
                    runner.with_axp_native(gliderun_axp::build_axp_native_registry(&run_runtime));
            }

            let trace_handle = if let Some(path) = trace_file {
                let bus = gliderun_core::TraceBus::default();
                let handle = gliderun_core::spawn_jsonl_trace_writer(bus.subscribe(), path);
                runner = runner.with_trace_bus(bus);
                Some(handle)
            } else {
                None
            };

            let outcome = if let Some(audio_path) = voice_file {
                runner
                    .run_audio(
                        voice_engine.as_deref(),
                        &TranscribeRequest {
                            audio_path,
                            model_dir: voice_model_dir,
                            language: voice_language,
                            preferred_languages: voice_preferred_languages,
                        },
                    )
                    .await?
            } else if let Some(text) = prompt {
                runner.run(&text).await?
            } else {
                return Err("provide either <PROMPT> or --voice-file <PATH>".into());
            };

            drop(runner);
            if let Some(handle) = trace_handle
                && let Ok(Err(err)) = handle.await
            {
                eprintln!("trace writer error: {err}");
            }

            if json {
                println!("{}", serde_json::to_string_pretty(&outcome)?);
            } else {
                print_outcome(&outcome);
            }
        }
    }

    Ok(())
}

struct CliAskUserHandler;

impl gliderun_core::AskUserHandler for CliAskUserHandler {
    fn ask_user<'a>(
        &'a self,
        req: &'a gliderun_core::AskUserRequest,
    ) -> gliderun_core::BoxFuture<'a, GlideResult<gliderun_core::AskUserReply>> {
        Box::pin(async move {
            use std::io::{IsTerminal, Write};

            if !std::io::stdin().is_terminal() {
                return Ok(gliderun_core::AskUserReply::Cancel);
            }

            let question = req.question.clone();
            let diagnosis = req.diagnosis.clone();
            let turn = req.turn;
            let reply = tokio::task::spawn_blocking(move || {
                let mut stderr = std::io::stderr();
                if let Some(diag) = diagnosis {
                    let _ = writeln!(stderr, "[turn {turn}] Diagnosis: {diag}");
                }
                let _ = write!(
                    stderr,
                    "[turn {turn}] {question} (Enter=resumed, 'cancel'/'q'=abort, or type reply): "
                );
                let _ = stderr.flush();

                let mut line = String::new();
                if std::io::stdin().read_line(&mut line).is_err() {
                    return gliderun_core::AskUserReply::Cancel;
                }
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    gliderun_core::AskUserReply::ResumedAfterManualAction
                } else if trimmed.eq_ignore_ascii_case("cancel")
                    || trimmed.eq_ignore_ascii_case("q")
                {
                    gliderun_core::AskUserReply::Cancel
                } else {
                    gliderun_core::AskUserReply::Reply {
                        text: trimmed.to_string(),
                    }
                }
            })
            .await
            .unwrap_or(gliderun_core::AskUserReply::Cancel);

            Ok(reply)
        })
    }
}

struct CliConfirmHandler {
    auto_yes: bool,
}

impl ConfirmHandler for CliConfirmHandler {
    fn confirm<'a>(
        &'a self,
        req: &'a ConfirmRequest,
    ) -> gliderun_core::BoxFuture<'a, GlideResult<ConfirmDecision>> {
        Box::pin(async move {
            use std::io::{IsTerminal, Write};

            let is_strict = req.safety.risk == gliderun_core::RiskLevel::ConfirmStrict;
            if self.auto_yes && !is_strict {
                return Ok(ConfirmDecision::Approve);
            }
            if !std::io::stdin().is_terminal() {
                let hint = if is_strict {
                    "non-TTY; ConfirmStrict cannot be auto-approved with --yes"
                } else {
                    "non-TTY; pass --yes to approve"
                };
                return Err(GlideError::ConfirmationRequired {
                    action_summary: req.description.clone(),
                    risk: req.safety.risk,
                    reason: format!("{} ({hint})", req.safety.reason),
                });
            }

            let desc = req.description.clone();
            let reason = req.safety.reason.clone();
            let turn = req.turn;
            let decision = tokio::task::spawn_blocking(move || {
                let mut stderr = std::io::stderr();
                let choices = if is_strict { "[y/N]" } else { "[y/N/a(ll)]" };
                let _ = write!(
                    stderr,
                    "[turn {turn}] Confirm action: {desc} ({reason}) {choices}: "
                );
                let _ = stderr.flush();
                let mut line = String::new();
                if std::io::stdin().read_line(&mut line).is_err() {
                    return ConfirmDecision::Deny;
                }
                match line.trim().to_ascii_lowercase().as_str() {
                    "y" | "yes" => ConfirmDecision::Approve,
                    "a" | "all" if !is_strict => ConfirmDecision::ApproveAll,
                    _ => ConfirmDecision::Deny,
                }
            })
            .await
            .unwrap_or(ConfirmDecision::Deny);

            Ok(decision)
        })
    }
}

fn print_outcome(outcome: &gliderun_core::RunOutcome) {
    println!(
        "GlideRun [{:?}] via {} on {} ({} turn(s))",
        outcome.mode, outcome.source, outcome.backend, outcome.turns
    );
    for (idx, step) in outcome.steps.iter().enumerate() {
        let state = if step.executed { "exec" } else { "plan" };
        println!(
            "  {}. [t{} | {} | {:?}] {} -> {}",
            idx + 1,
            step.turn,
            state,
            step.safety.risk,
            step.description,
            step.output
        );
    }
    if let Some(summary) = &outcome.done_summary {
        println!("Summary: {summary}");
    }
}
