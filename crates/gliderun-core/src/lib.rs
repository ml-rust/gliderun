//! Core runtime for Gliderun, built on `axp-cu`.
//!
//! Gliderun provides an extensible desktop-automation harness:
//! - [`backend`]: Native `axp-cu` backends (`linux`, `macos`, `windows`) + offline `Demo`.
//! - [`instant`]: Zero-API-key local command grammar.
//! - [`safety`]: Default-safe action gate (`Safe`, `Confirm`, `Blocked`).
//! - [`provider`]: Pluggable [`Planner`] trait and [`PlannerRegistry`] (official API keys,
//!   local endpoints, and official CLIs only — no consumer subscription scraping).
//! - [`voice`]: Pluggable [`VoiceProvider`] trait and [`VoiceRegistry`] (loopback Whisper HTTP
//!   and optional in-process `axp-cu-plugin-voice`).
//! - [`runner`]: End-to-end [`GlideRunner`] orchestrating voice/text -> instant/planner -> safety -> `axp-cu`.

pub mod action;
#[cfg(feature = "dev-server")]
pub mod axp_stdio;
pub mod backend;
pub mod cdp;
pub mod codex_app_server;
pub mod config;
pub mod config_ops;
#[cfg(feature = "dev-server")]
pub mod dev_server;
pub mod doctor;
pub mod engagement;
pub mod error;
pub mod execution;
pub mod instant;
pub mod live;
pub mod memory;
pub mod ocr_install;
pub mod perception;
pub mod provider;
pub mod router;
pub mod runner;
pub mod safety;
pub mod screen_hub;
pub mod secure_mask;
pub mod session;
pub mod smart_turn_install;
pub mod speculation;
pub mod state;
pub mod supervisor;
pub mod system1;
pub mod task_runtime;
pub mod trace;
pub mod tts_install;
pub mod vad_gate;
pub mod voice;
pub mod voice_pipeline;
pub mod whisper_install;

pub use action::{Action, ActionKind, AnnotationShape};
pub use axp_cu::reactive::OcrEngine;
pub use axp_cu::{
    A11yEvent, A11yEventKind, A11yEventSubscription, A11yFilter, A11yNode, A11yReader,
    A11ySnapshot, BoxFuture, DisplayGeometry, InputCoordSpace, InputInjector, MonitorInfo,
    ScreenCapture, WindowInfo, WindowManager, capture_jpeg, compact_a11y_snapshot,
    encode_resized_jpeg, hash_frame, open_target, window_id_matches,
};
pub use backend::{BackendKind, DesktopBackend};
pub use cdp::{
    CdpExtraction, is_chromium_browser_app, strip_url_secrets, try_extract_cdp_candidates,
    validate_loopback_ws_url,
};
pub use config::{
    ActionSpeed, AllDisplaysMode, CdpConfig, CustomProviderEntry, CustomVoiceConfig,
    ExecutionConfig, PrivacyConfig, ProviderApi, ProvidersConfig, ResponseLanguagePolicy,
    RoutingProfile, RuntimeConfig, SpeculationConfig, System1Config, VoiceConfig,
    default_config_path, default_credentials_path, default_runtime_config_path,
    language_display_name, load_credentials_map, load_providers_config, load_runtime_config,
    normalize_language_code, sample_providers_toml, save_credential, save_providers_config,
    save_runtime_config,
};
pub use doctor::{
    CheckStatus, DoctorCheck, DoctorReport, run_doctor, run_doctor_async_with_registry,
};
pub use engagement::{
    ConversationEngagement, EngagementDecision, EngagementPhase, EngagementUiState,
    is_dismiss_phrase,
};
pub use error::{GlideError, GlideResult};
pub use execution::{
    ActionExecutor, ActionOutcome, ActionProposal, DEFAULT_LEASE_TIMEOUT,
    DEFAULT_LIVE_ACTION_TIMEOUT, DEFAULT_SPECULATIVE_TIMEOUT, ExecutionPolicyInput,
    ExecutionResult, Preconditions, ProposalOrigin,
};
pub use instant::parse_instant;
pub use live::{
    GeminiLiveProvider, LiveEvent, LiveProvider, LiveRegistry, LiveSession, LiveSessionConfig,
    OpenAiRealtimeProvider,
};
pub use memory::{
    TrajectoryLogger, candidate_to_action, candidate_to_actions_for_display,
    default_trajectory_path,
};
pub use ocr_install::{install_ocr_dir, install_tiny_ocr_models};
pub use perception::{
    CompositeMonitorLayout, CompositeMonitorPlacement, CoordTransform, DEFAULT_OCR_CACHE_CAPACITY,
    MultiSurfaceEntry, MultiSurfaceLayout, OcrCacheKey, OcrCacheLookup, OcrResultCache,
    SurfaceKind, compute_structural_hash, decode_screenshot_to_raw_frame,
    detect_foreground_modal_bounds, display_geometry_from_window, format_window_display_title,
    is_shell_noise_window, normalize_app_name, resolve_target_info, stitch_monitors,
    translate_action_from_multi_surface,
};
pub use provider::{
    AnthropicPlanner, CodexPlanner, DemoPlanner, GeminiPlanner, Observation, ObservationFrame,
    OpenAiCompatiblePlanner, PlanContext, Planner, PlannerRegistry, ProviderSpec, ProviderStatus,
    ThinkingLevel, detect_providers, fetch_openai_models, normalize_models_base_url,
    parse_action_plan, probe_local_openai_endpoint,
};
pub use router::{
    AddressingClassifier, AddressingContext, AddressingDecision, AddressingMode, IntentKind,
    RouteDecision, RouteTier, StructuralAddressingScorer, classify_intent,
    filter_addressed_utterance,
};
pub use runner::{
    A11Y_READ_TIMEOUT, ALL_MONITORS_SENTINEL, AskUserHandler, AskUserReply, AskUserRequest,
    CancelSignal, CaptureVisibilityGuard, ConfirmDecision, ConfirmHandler, ConfirmRequest,
    ExecutionMode, ExecutionScope, FOCUSED_NODE_TIMEOUT, GlideRunner, RunConfig, RunEvent,
    RunOutcome, StepReport, capture_all_monitors_composite, is_gliderun_window,
    is_single_monitor_hub_eligible, load_default_ocr_engine, normalize_scope_and_monitor,
    resolve_background_window_scope,
};
pub use safety::{
    HeuristicSemanticSafetyJudge, RiskLevel, SafetyBlockKind, SafetyContext, SafetyDecision,
    SafetyPreset, SemanticJudgeVerdict, SemanticSafetyJudge, TargetInfo, TargetSource, TrustPolicy,
    default_safety_config_path, default_trusted_hosts, evaluate_action,
    evaluate_action_with_context, evaluate_web_url, fence_untrusted_text, host_matches_trusted,
    is_open_redirect_url, load_trust_policy, needs_semantic_review, normalize_host,
    normalize_trusted_host, sanitize_untrusted_text, save_trust_policy,
};
pub use screen_hub::{HubCadence, WarmA11ySnapshot, WarmFrameState, WarmScreenHub};
pub use secure_mask::{
    ClampedMaskRect, MaskedFrameOverlay, TruncationContext, TruncationDecision,
    collect_secure_rects_composite, collect_secure_rects_px, encode_masked_resized_jpeg,
    encode_masked_resized_jpeg_fail_closed, evaluate_truncation_fail_closed, has_any_secure_field,
    is_active_window_safe_for_degraded_a11y, is_remote_provider, is_secure_a11y_node,
    is_secure_role_or_name, mask_raw_frame_arc, mask_raw_frame_cow, mask_raw_frame_rects,
    redact_secure_a11y_snapshot,
};
pub use session::{ConversationSession, ConversationTurn, InputSource, SharedSession, TurnOutcome};
pub use smart_turn_install::{
    SMART_TURN_ENV_VAR, SMART_TURN_MODEL_FILENAME, SMART_TURN_MODEL_SHA256, SMART_TURN_MODEL_URL,
    SharedSmartTurn, SmartTurnPrediction, SmartTurnStatus, default_smart_turn_dir,
    default_smart_turn_path, has_smart_turn_model, install_smart_turn, resolve_smart_turn_path,
    smart_turn_status,
};
pub use speculation::{
    CONSUMED_PREFIX_TTL, ConsumedPrefixLedger, DEFAULT_SAFE_GUI_APPS, IncrementalSpeculator,
    SpeculationBenchReport, SpeculationContext, SpeculationDecision, SpeculationSafety,
    SpeculationSource, TailReconciliation, reconcile_final_utterance, run_speculation_benchmark,
};
pub use state::{
    CoachDirective, DeadEnd, JournalEntry, RecoveryLevel, RunPhase, RunState, StepOutcomeKind,
    format_action_dsl, format_action_human,
};
pub use supervisor::{RecoveryEngine, SupervisorOutcome};
pub use system1::{
    CompositeSystem1Policy, System1NeuralScorer, System1TurnContext, extract_prompt_type_payload,
};
pub use task_runtime::{
    ActionBatchSpec, DesktopControlLease, EventReducer, LiveActionSpec, PriorityLeaseGuard, RunId,
    RunSpec, TaskHandle, TaskKind, TaskPhase, TaskSnapshot, TaskSupervisor, WorkerEvent,
};
pub use trace::{
    TraceBus, TraceEvent, default_sessions_dir, default_traces_dir, export_session_log_to_file,
    format_trace_events_txt, spawn_jsonl_trace_writer,
};
pub use tts_install::{
    TtsModelKind, TtsStatus, default_tts_models_dir, has_tts_model, install_tts_models,
    resolve_tts_model_path, tts_status,
};
pub use vad_gate::{
    BargeInResult, VoicePreGate, default_vad_model_dir, default_vad_model_path, has_vad_model,
    install_vad_model,
};
#[cfg(any(
    feature = "plugin-voice-tts",
    feature = "plugin-voice-kokoro",
    feature = "plugin-voice-voxcpm"
))]
pub use voice::{AxpTtsProvider, prewarm_local_tts, synthesize_local_tts_stream};
#[cfg(feature = "plugin-voice")]
pub use voice::{AxpVoicePluginProvider, register_axp_voice_plugin};
pub use voice::{
    DEFAULT_PRIMARY_LANGUAGE_BIAS, GeminiVoiceProvider, LocalTranscribeOutput,
    OpenAiCompatibleVoiceProvider, SpeakAudioOutput, SpeakOptions, TranscribeRequest,
    TranscribeResult, VoiceInfo, VoiceProvider, VoiceRegistry, VoiceStatus,
    WhisperHttpVoiceProvider, clear_voice_caches, clear_voice_caches_async, detect_voice_engines,
    f32_samples_to_pcm16_wav, is_bare_domain_hallucination, resolve_whisper_allowed_languages,
    to_whisper_language_code, transcribe_local_wav_bytes, transcribe_local_wav_bytes_detailed,
    transcribe_local_wav_bytes_with_prefs,
};
pub use voice_pipeline::{
    PipelineCaptureState, PipelineVadEvent, RAW_TURN_RING_MAX_SAMPLES, RawTurnRing,
    SMART_TURN_MAX_WAIT_MS, STOP_CHECK_DEDUP_WINDOW_MS, STOP_CHECK_RATE_LIMIT_MS,
    STOP_COMMAND_MAX_SAMPLES, STOP_STREAMING_MIN_SAMPLES, TTS_COOLDOWN_MS, TurnEndPredictor,
    VOICE_SAMPLE_RATE, VoiceCapturePipeline, VoiceListenMode, VoiceOutputState, VoiceTurnAction,
    is_strict_stop_command,
};
pub use whisper_install::{
    WhisperModelKind, default_whisper_models_dir, default_whisper_models_dir_for_languages,
    has_whisper_models, install_whisper_dir, install_whisper_dir_for, install_whisper_model,
    install_whisper_tiny, is_whisper_model_installed, set_preferred_whisper_model,
    whisper_model_is_english_only, whisper_model_supports_cantonese,
};
