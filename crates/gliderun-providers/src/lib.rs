//! Planner, realtime live, voice, config IO, and local model-installer adapters for Gliderun.

#[cfg(feature = "plugin-voice")]
pub use axp_cu_plugin_voice;

pub mod codex_app_server;
pub mod config;
pub mod config_ops;
pub mod live;
pub mod ocr_install;
pub mod provider;
pub mod smart_turn_install;
pub mod tts_install;
pub mod vad_install;
pub mod voice;
pub mod whisper_install;

pub use config::{
    ActionSpeed, AllDisplaysMode, CdpConfig, CustomProviderEntry, CustomVoiceConfig,
    DEFAULT_MAX_TURNS, ExecutionConfig, MAX_ALLOWED_TURNS, MAX_PREFERRED_LANGUAGES, PrivacyConfig,
    ProviderApi, ProviderSpec, ProvidersConfig, ResponseLanguagePolicy, RoutingProfile,
    RuntimeConfig, SpeculationConfig, System1Config, ThinkingLevel, VoiceConfig,
    apply_providers_config, build_planner_from_entry, default_config_path,
    default_credentials_path, default_runtime_config_path, format_llm_language_directive_for,
    language_display_name, load_credentials_map, load_providers_config, load_runtime_config,
    normalize_language_code, resolve_secret, sample_providers_toml, save_credential,
    save_providers_config, save_runtime_config, secret_present,
};
pub use config_ops::{
    ProviderConfigDetail, SaveProviderRequest, VoiceSetupStatus, builtin_default_api_key_env,
    clear_key_env_names, delete_provider_config, fetch_provider_models,
    fetch_provider_models_with_api, get_model_thinking, get_model_thinking_at,
    get_provider_config_detail, get_voice_setup_status, install_model_by_kind, parse_provider_api,
    parse_thinking_level, set_model_thinking, set_model_thinking_at, set_or_clear_credential,
    set_provider_disabled, upsert_provider_config, upsert_voice_provider,
};
pub use live::{
    GeminiLiveProvider, LiveEvent, LiveProvider, LiveRegistry, LiveSession, LiveSessionConfig,
    OpenAiRealtimeProvider, append_language_directive,
};
pub use ocr_install::{install_ocr_dir, install_tiny_ocr_models};
pub use provider::{
    AnthropicPlanner, CodexPlanner, ConversationTurn, DemoPlanner, GeminiPlanner, Observation,
    ObservationFrame, OpenAiCompatiblePlanner, PlanContext, Planner, PlannerRegistry,
    ProviderStatus, detect_providers, fetch_openai_models, http_client, normalize_models_base_url,
    parse_action_plan, probe_local_openai_endpoint,
};
pub use smart_turn_install::{
    SMART_TURN_ENV_VAR, SMART_TURN_MODEL_FILENAME, SMART_TURN_MODEL_SHA256, SMART_TURN_MODEL_URL,
    SharedSmartTurn, SmartTurnPrediction, SmartTurnStatus, default_smart_turn_dir,
    default_smart_turn_path, has_smart_turn_model, install_smart_turn, resolve_smart_turn_path,
    smart_turn_status,
};
pub use tts_install::{
    TtsModelKind, TtsStatus, default_tts_models_dir, has_tts_model, install_tts_models,
    resolve_tts_model_path, resolve_tts_model_path_for_engine, tts_status,
};
pub use vad_install::{
    default_vad_model_dir, default_vad_model_path, has_vad_model, install_vad_model,
    parse_wav_pcm16_16k_mono,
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
    f32_samples_to_pcm16_wav, is_bare_domain_hallucination, normalize_for_phrase_match,
    resolve_whisper_allowed_languages, to_whisper_language_code, transcribe_local_wav_bytes,
    transcribe_local_wav_bytes_detailed, transcribe_local_wav_bytes_with_prefs,
};
pub use whisper_install::{
    WhisperModelKind, default_whisper_models_dir, default_whisper_models_dir_for_languages,
    has_whisper_models, install_whisper_dir, install_whisper_dir_for, install_whisper_model,
    install_whisper_tiny, is_whisper_model_installed, set_preferred_whisper_model,
    whisper_model_is_english_only, whisper_model_supports_cantonese,
};
