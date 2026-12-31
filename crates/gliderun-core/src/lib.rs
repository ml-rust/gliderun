//! Core runtime for Gliderun, built on `axp-cu`.
//!
//! Pure domain/config types live in [`gliderun_types`], safety/trust policy in
//! [`gliderun_policy`], and model/voice/provider adapters in [`gliderun_providers`].
//! This crate owns the desktop backend facade, execution pipeline, task supervision,
//! perception/masking, voice capture pipeline, and runtime orchestration.

// Public runtime modules
pub mod axp_native;
pub mod backend;
pub mod doctor;
pub mod execution;
pub mod live_orchestrator;
pub mod runner;
pub mod screen_hub;
pub mod secure_mask;
pub mod session;
pub mod state;
pub mod task_runtime;
pub mod trace;

// Internal runtime modules (intentional public types are re-exported below)
mod cdp;
mod engagement;
mod instant;
mod memory;
mod perception;
mod router;
mod speculation;
mod supervisor;
mod system1;
mod vad_gate;
mod voice_pipeline;

// Crate-internal aliases for modules hoisted to sibling crates
pub(crate) use gliderun_types::{action, error};

// Public re-exports of sibling crate modules (no glob collisions)
pub use gliderun_policy::safety;
pub use gliderun_providers::{
    codex_app_server, config, config_ops, live, ocr_install, provider, smart_turn_install,
    tts_install, vad_install, voice, whisper_install,
};

// Flat re-exports from gliderun-types
pub use axp_native::{
    AxpNativeClient, AxpNativeRegistry, DEFAULT_CAPABILITY_CACHE_TTL,
    DEFAULT_DISCOVERY_CONCURRENCY, DEFAULT_DISCOVERY_TIMEOUT, DEFAULT_NEGATIVE_BACKOFF_BASE,
    DEFAULT_NEGATIVE_BACKOFF_MAX, DiscoveryReport, GenerationInvokeError,
};
pub use gliderun_types::{
    ALL_MONITORS_SENTINEL, Action, ActionKind, ActionOutcome, ActionProposal, ActionSpeed,
    AllDisplaysMode, AnnotationShape, AxpCapabilityDescriptor, AxpEndpointConfig, AxpInvokeResult,
    CdpConfig, CompositeMonitorLayout, CompositeMonitorPlacement, ConversationTurn,
    CustomProviderEntry, CustomVoiceConfig, DEFAULT_MAX_TURNS, EffectClass, ExecutionConfig,
    ExecutionMechanism, ExecutionMode, ExecutionPhase, ExecutionScope, GlideError, GlideResult,
    InputSource, MAX_ALLOWED_TURNS, MAX_PREFERRED_LANGUAGES, Observation, ObservationFrame,
    ObservationIdentity, PinnedWindowTarget, Preconditions, PrivacyConfig, ProposalOrigin,
    ProviderApi, ProviderSpec, ProviderStatus, ProvidersConfig, RecoveryLevel, ResourceRequirement,
    ResponseLanguagePolicy, RiskLevel, RoutingProfile, RunPhase, RuntimeConfig, SafetyBlockKind,
    SafetyDecision, SafetyPreset, SemanticJudgeVerdict, SpeculationConfig, StepOutcomeKind,
    SubmissionPolicy, System1Config, TargetInfo, TargetSource, ThinkingLevel, TurnOutcome,
    VoiceConfig, fence_untrusted_text, format_llm_language_directive_for, language_display_name,
    normalize_language_code, sanitize_untrusted_text, select_best_mechanism, validate_env_var_name,
};

// Flat re-exports from gliderun-policy
pub use gliderun_policy::{
    HeuristicSemanticSafetyJudge, SafetyContext, SemanticSafetyJudge, TrustPolicy, WebUrlOrigin,
    default_safety_config_path, default_trusted_hosts, evaluate_action,
    evaluate_action_with_context, evaluate_web_url, evaluate_web_url_with_origin,
    host_matches_trusted, is_open_redirect_url, is_secure_role_or_name, is_terminal_window,
    load_trust_policy, needs_semantic_review, normalize_host, normalize_trusted_host,
    save_trust_policy,
};

// Flat re-exports from gliderun-providers
pub use gliderun_providers::{
    AnthropicPlanner, CodexPlanner, DEFAULT_PRIMARY_LANGUAGE_BIAS, DemoPlanner, GeminiLiveProvider,
    GeminiPlanner, GeminiVoiceProvider, LiveEvent, LiveProvider, LiveRegistry, LiveSession,
    LiveSessionConfig, LocalTranscribeOutput, OpenAiCompatiblePlanner,
    OpenAiCompatibleVoiceProvider, OpenAiRealtimeProvider, PlanContext, Planner, PlannerRegistry,
    ProviderConfigDetail, SMART_TURN_ENV_VAR, SMART_TURN_MODEL_FILENAME, SMART_TURN_MODEL_SHA256,
    SMART_TURN_MODEL_URL, SaveProviderRequest, SharedSmartTurn, SmartTurnPrediction,
    SmartTurnStatus, SpeakAudioOutput, SpeakOptions, TranscribeRequest, TranscribeResult,
    TtsModelKind, TtsStatus, VoiceInfo, VoiceProvider, VoiceRegistry, VoiceSetupStatus,
    VoiceStatus, WhisperHttpVoiceProvider, WhisperModelKind, apply_providers_config,
    build_planner_from_entry, clear_voice_caches, clear_voice_caches_async, default_config_path,
    default_credentials_path, default_runtime_config_path, default_smart_turn_dir,
    default_smart_turn_path, default_tts_models_dir, default_vad_model_dir, default_vad_model_path,
    default_whisper_models_dir, default_whisper_models_dir_for_languages, detect_providers,
    detect_voice_engines, f32_samples_to_pcm16_wav, fetch_openai_models, has_smart_turn_model,
    has_tts_model, has_vad_model, has_whisper_models, install_ocr_dir, install_smart_turn,
    install_tiny_ocr_models, install_tts_models, install_vad_model, install_whisper_dir,
    install_whisper_dir_for, install_whisper_model, install_whisper_tiny,
    is_bare_domain_hallucination, is_whisper_model_installed, load_credentials_map,
    load_providers_config, load_runtime_config, normalize_models_base_url, parse_action_plan,
    parse_wav_pcm16_16k_mono, probe_local_openai_endpoint, resolve_smart_turn_path,
    resolve_tts_model_path, resolve_whisper_allowed_languages, sample_providers_toml,
    save_credential, save_providers_config, save_runtime_config, set_preferred_whisper_model,
    smart_turn_status, to_whisper_language_code, transcribe_local_wav_bytes,
    transcribe_local_wav_bytes_detailed, transcribe_local_wav_bytes_with_prefs, tts_status,
    whisper_model_is_english_only, whisper_model_supports_cantonese,
};
#[cfg(any(
    feature = "plugin-voice-tts",
    feature = "plugin-voice-kokoro",
    feature = "plugin-voice-voxcpm"
))]
pub use gliderun_providers::{AxpTtsProvider, prewarm_local_tts, synthesize_local_tts_stream};
#[cfg(feature = "plugin-voice")]
pub use gliderun_providers::{AxpVoicePluginProvider, register_axp_voice_plugin};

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
pub use doctor::{
    CheckStatus, DoctorCheck, DoctorReport, run_doctor, run_doctor_async_with_registry,
};
pub use engagement::{
    ConversationEngagement, EngagementDecision, EngagementPhase, EngagementUiState,
    is_dismiss_phrase,
};
pub use execution::{
    ActionExecutor, DEFAULT_LEASE_TIMEOUT, DEFAULT_LIVE_ACTION_TIMEOUT,
    DEFAULT_SPECULATIVE_TIMEOUT, ExecutionPhaseTracker, ExecutionPolicyInput, ExecutionResult,
    ResourcePermit, ResourceScheduler,
};
pub use instant::parse_instant;
pub use live_orchestrator::{
    DEFAULT_SHELL_TYPING_BUFFER_CHARS, LiveFrameGeometry, LiveToolOutcome, LiveUiEffect,
    ShellTypingBuffer, translate_composite_action, translate_scaled_action_to_desktop,
};
pub use memory::{
    TrajectoryLogger, candidate_to_action, candidate_to_actions_for_display,
    default_trajectory_path,
};
pub use perception::{
    CoordTransform, DEFAULT_OCR_CACHE_CAPACITY, MultiSurfaceEntry, MultiSurfaceLayout,
    ObservationRevisionTracker, OcrCacheKey, OcrCacheLookup, OcrResultCache, SurfaceKind,
    compute_structural_hash, decode_screenshot_to_raw_frame, detect_foreground_modal_bounds,
    display_geometry_from_window, format_window_display_title, is_shell_noise_window,
    normalize_app_name, resolve_target_info, stitch_monitors, translate_action_from_multi_surface,
};
pub use router::{
    AddressingClassifier, AddressingContext, AddressingDecision, AddressingMode, IntentKind,
    RouteDecision, RouteTier, StructuralAddressingScorer, classify_intent,
    filter_addressed_utterance,
};
pub use runner::{
    A11Y_READ_TIMEOUT, AskUserHandler, AskUserReply, AskUserRequest, CancelSignal,
    CaptureVisibilityGuard, ConfirmDecision, ConfirmHandler, ConfirmRequest, FOCUSED_NODE_TIMEOUT,
    GlideRunner, RunConfig, RunEvent, RunOutcome, StepReport, capture_all_monitors_composite,
    is_gliderun_window, is_single_monitor_hub_eligible, load_default_ocr_engine,
    normalize_scope_and_monitor, resolve_background_window_scope,
};
pub use screen_hub::{HubCadence, WarmA11ySnapshot, WarmFrameState, WarmScreenHub};
pub use secure_mask::{
    ClampedMaskRect, MaskedFrameOverlay, TruncationContext, TruncationDecision,
    collect_secure_rects_composite, collect_secure_rects_px, encode_masked_resized_jpeg,
    encode_masked_resized_jpeg_fail_closed, evaluate_truncation_fail_closed, has_any_secure_field,
    is_active_window_safe_for_degraded_a11y, is_remote_provider, is_secure_a11y_node,
    mask_raw_frame_arc, mask_raw_frame_cow, mask_raw_frame_rects, redact_secure_a11y_snapshot,
};
pub use session::{ConversationSession, SharedSession};
pub use speculation::{
    CONSUMED_PREFIX_TTL, ConsumedPrefixLedger, DEFAULT_SAFE_GUI_APPS, IncrementalSpeculator,
    SpeculationBenchReport, SpeculationContext, SpeculationDecision, SpeculationSafety,
    SpeculationSource, TailReconciliation, reconcile_final_utterance, run_speculation_benchmark,
};
pub use state::{
    CoachDirective, DeadEnd, JournalEntry, RunState, format_action_dsl, format_action_human,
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
pub use vad_gate::{BargeInResult, VoicePreGate};
pub use voice_pipeline::{
    PipelineCaptureState, PipelineVadEvent, RAW_TURN_RING_MAX_SAMPLES, RawTurnRing,
    SMART_TURN_MAX_WAIT_MS, STOP_CHECK_DEDUP_WINDOW_MS, STOP_CHECK_RATE_LIMIT_MS,
    STOP_COMMAND_MAX_SAMPLES, STOP_STREAMING_MIN_SAMPLES, TTS_COOLDOWN_MS, TurnEndPredictor,
    VOICE_SAMPLE_RATE, VoiceCapturePipeline, VoiceListenMode, VoiceOutputState, VoiceTurnAction,
    is_strict_stop_command,
};
