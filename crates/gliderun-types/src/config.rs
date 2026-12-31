//! Pure serializable configuration structs, defaults, normalization, and validation.
//!
//! Contains zero file IO, keyring, HTTP, or planner-registry logic.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::{GlideError, GlideResult};

/// Per-provider/global reasoning or thinking effort level.
///
/// Defaults to [`ThinkingLevel::Low`] for responsive desktop control loops; users can
/// override globally via `GLIDERUN_THINKING` (`off|minimal|low|medium|high|default`)
/// or per provider in `~/.config/gliderun/providers.toml`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThinkingLevel {
    /// Disable reasoning/thinking tokens where supported.
    Off,
    /// Lowest non-zero thinking tier where supported.
    Minimal,
    /// Low latency control-loop default.
    #[default]
    Low,
    /// Balanced reasoning.
    Medium,
    /// Deep reasoning for complex multi-step tasks.
    High,
    /// Omit any thinking/reasoning parameter and use the upstream model's default.
    Default,
}

impl ThinkingLevel {
    /// Resolves `GLIDERUN_THINKING` from the environment, defaulting to [`ThinkingLevel::Low`].
    #[must_use]
    pub fn from_env() -> Self {
        match std::env::var("GLIDERUN_THINKING")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("off" | "none" | "0" | "false") => Self::Off,
            Some("minimal") => Self::Minimal,
            Some("low") => Self::Low,
            Some("medium") => Self::Medium,
            Some("high") => Self::High,
            Some("default" | "auto") => Self::Default,
            _ => Self::Low,
        }
    }

    #[must_use]
    pub fn as_openai_effort(self) -> Option<&'static str> {
        match self {
            Self::Off => Some("none"),
            Self::Minimal => Some("minimal"),
            Self::Low => Some("low"),
            Self::Medium => Some("medium"),
            Self::High => Some("high"),
            Self::Default => None,
        }
    }

    #[must_use]
    pub fn as_gemini_config(self) -> Option<serde_json::Value> {
        match self {
            Self::Off => Some(serde_json::json!({ "thinkingBudget": 0 })),
            Self::Minimal => Some(serde_json::json!({ "thinkingLevel": "minimal" })),
            Self::Low => Some(serde_json::json!({ "thinkingLevel": "low" })),
            Self::Medium => Some(serde_json::json!({ "thinkingLevel": "medium" })),
            Self::High => Some(serde_json::json!({ "thinkingLevel": "high" })),
            Self::Default => None,
        }
    }
}

/// Identifies a provider and optional model override (e.g. `"gemini:gemini-2.5-flash"`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderSpec {
    pub provider: String,
    pub model: Option<String>,
}

impl ProviderSpec {
    /// Offline zero-key demo provider.
    #[must_use]
    pub fn demo() -> Self {
        Self {
            provider: "demo".to_string(),
            model: Some("scripted".to_string()),
        }
    }

    /// Parses strings like `"demo"`, `"gemini:gemini-2.5-flash"`, `"anthropic"`, `"codex"`,
    /// or any custom registered provider `"vllm:qwen2.5vl"`.
    pub fn parse(raw: &str) -> GlideResult<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(GlideError::InvalidInput(
                "provider spec cannot be empty".into(),
            ));
        }

        let (provider, model) = match trimmed.split_once(':') {
            Some((p, m)) => (
                p.trim().to_ascii_lowercase(),
                Some(m.trim().to_string()).filter(|s| !s.is_empty()),
            ),
            None => (trimmed.to_ascii_lowercase(), None),
        };

        if provider.is_empty() {
            return Err(GlideError::InvalidInput(
                "provider name cannot be empty".into(),
            ));
        }

        Ok(Self { provider, model })
    }
}

/// Wire API format supported by custom provider entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProviderApi {
    #[default]
    OpenaiCompatible,
    Gemini,
    Anthropic,
    #[serde(rename = "codex")]
    Codex,
}

/// One custom or overridden provider entry in `providers.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomProviderEntry {
    /// Wire protocol (`openai_compatible`, `gemini`, `anthropic`, or `codex`).
    #[serde(default)]
    pub api: ProviderApi,
    /// Full endpoint URL (or base URL for `gemini`; unused for `codex`).
    #[serde(default)]
    pub endpoint_url: String,
    /// Default model ID when the caller omits `:model`.
    pub default_model: String,
    /// Environment variable name holding the API key (omit for keyless local servers).
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Optional per-provider thinking level (`off|minimal|low|medium|high|default`).
    #[serde(default)]
    pub thinking: Option<ThinkingLevel>,
    /// Optional custom CLI binary path (used by `api = "codex"`).
    #[serde(default)]
    pub binary_path: Option<String>,
    /// Optional `CODEX_HOME` directory override (used by `api = "codex"`).
    #[serde(default)]
    pub codex_home: Option<String>,
}

impl CustomProviderEntry {
    /// Validates a single custom provider entry against Gliderun's safe-auth rules.
    pub fn validate(&self, id: &str) -> GlideResult<()> {
        if self.api != ProviderApi::Codex {
            let url = self.endpoint_url.trim();
            let has_http_scheme = url
                .get(..7)
                .is_some_and(|s| s.eq_ignore_ascii_case("http://"))
                || url
                    .get(..8)
                    .is_some_and(|s| s.eq_ignore_ascii_case("https://"));
            if url.is_empty() || !has_http_scheme {
                return Err(GlideError::InvalidInput(format!(
                    "provider `{id}` requires a non-empty http:// or https:// endpoint_url"
                )));
            }
        }
        if self.default_model.trim().is_empty() {
            return Err(GlideError::InvalidInput(format!(
                "provider `{id}` requires a non-empty default_model"
            )));
        }
        if let Some(env_name) = &self.api_key_env {
            validate_env_var_name(id, env_name)?;
        }
        Ok(())
    }
}

/// Validates that `env_name` is an uppercase environment variable identifier and never a raw key.
pub fn validate_env_var_name(provider_id: &str, env_name: &str) -> GlideResult<()> {
    let trimmed = env_name.trim();
    if trimmed.is_empty() {
        return Err(GlideError::InvalidInput(format!(
            "provider `{provider_id}` has empty api_key_env (omit the field for keyless local servers)"
        )));
    }
    let looks_like_secret = trimmed.starts_with("sk-")
        || trimmed.starts_with("AIza")
        || trimmed.starts_with("gsk_")
        || trimmed.starts_with("xai-");
    let valid_ident = trimmed
        .chars()
        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');

    if looks_like_secret || !valid_ident {
        return Err(GlideError::InvalidInput(format!(
            "provider `{provider_id}` api_key_env must be an uppercase env var name (e.g. GROQ_API_KEY), never a raw key: `{trimmed}`"
        )));
    }
    Ok(())
}

fn default_true() -> bool {
    true
}

/// Custom OpenAI-compatible voice (TTS/STT) provider entry in `providers.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomVoiceConfig {
    pub id: String,
    pub endpoint: String,
    #[serde(default)]
    pub tts_model: String,
    #[serde(default)]
    pub stt_model: String,
    #[serde(default)]
    pub default_voice: String,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

/// Top-level `providers.toml` schema.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvidersConfig {
    /// Optional default `provider[:model]` used when CLI/UI does not override it.
    #[serde(default)]
    pub default_provider: Option<String>,
    /// Optional global default thinking level (`off|minimal|low|medium|high|default`).
    #[serde(default)]
    pub thinking: Option<ThinkingLevel>,
    /// Provider IDs to remove from availability even if credentials exist.
    #[serde(default)]
    pub disabled_providers: Vec<String>,
    /// Named custom or overridden provider entries (`[providers.<id>]`).
    #[serde(default)]
    pub providers: BTreeMap<String, CustomProviderEntry>,
    /// Per-`(provider_id, model_id)` thinking effort overrides.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub model_thinking: BTreeMap<String, BTreeMap<String, ThinkingLevel>>,
    /// Custom OpenAI-compatible voice (TTS/STT) providers (`[[voice_providers]]`).
    #[serde(default)]
    pub voice_providers: Vec<CustomVoiceConfig>,
}

impl ProvidersConfig {
    /// Parses and validates a `providers.toml` string.
    pub fn from_toml(raw: &str) -> GlideResult<Self> {
        let cfg: Self = toml::from_str(raw)
            .map_err(|err| GlideError::InvalidInput(format!("invalid providers.toml: {err}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Resolves the effective thinking level for `(provider_id, model)`.
    ///
    /// Precedence:
    /// 1. `model_thinking[provider_id][effective_model]` (if non-`Default`)
    /// 2. `providers[provider_id].thinking` (if non-`Default`)
    /// 3. global `self.thinking` (if non-`Default`)
    /// 4. `None`
    #[must_use]
    pub fn resolve_thinking(
        &self,
        provider_id: &str,
        model: Option<&str>,
    ) -> Option<ThinkingLevel> {
        let effective_model = model.map(str::trim).filter(|m| !m.is_empty()).or_else(|| {
            self.providers
                .get(provider_id)
                .map(|e| e.default_model.as_str())
                .map(str::trim)
                .filter(|m| !m.is_empty())
        });
        if let Some(level) = self
            .model_thinking
            .get(provider_id)
            .and_then(|models| effective_model.and_then(|m| models.get(m)))
            && *level != ThinkingLevel::Default
        {
            return Some(*level);
        }
        if let Some(level) = self.providers.get(provider_id).and_then(|e| e.thinking)
            && level != ThinkingLevel::Default
        {
            return Some(level);
        }
        if let Some(level) = self.thinking
            && level != ThinkingLevel::Default
        {
            return Some(level);
        }
        None
    }

    /// Validates all entries against Gliderun's safe-auth rules.
    pub fn validate(&self) -> GlideResult<()> {
        for (id, entry) in &self.providers {
            if id.trim().is_empty() {
                return Err(GlideError::InvalidInput(
                    "provider id in providers.toml cannot be empty".into(),
                ));
            }
            entry.validate(id)?;
        }
        Ok(())
    }
}

/// Controls pacing between injected desktop actions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionSpeed {
    Deliberate,
    #[default]
    Balanced,
    Fast,
}

/// Configuration for the optional fast System-1 action policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct System1Config {
    pub enabled: bool,
    pub act_threshold: f32,
    pub margin_threshold: f32,
    pub model_dir: Option<PathBuf>,
}

impl Default for System1Config {
    fn default() -> Self {
        Self {
            enabled: true,
            act_threshold: 0.82,
            margin_threshold: 0.15,
            model_dir: None,
        }
    }
}

/// Strategy for capturing multiple selected displays.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllDisplaysMode {
    /// Full-res active display + 1024px peripheral previews of other selected displays (~1.25x tokens).
    #[default]
    Foveated,
    /// Full-resolution image per selected display (~Nx tokens, highest sharpness).
    FullPerMonitor,
    /// Single 2560px stitched composite (1x tokens; Live WS uses 1280px composite fallback).
    StitchedComposite,
}

/// Default maximum observe -> plan -> act turns per run.
pub const DEFAULT_MAX_TURNS: usize = 30;

/// Upper bound for configured maximum turns per run.
pub const MAX_ALLOWED_TURNS: usize = 200;

fn default_execution_max_turns() -> usize {
    DEFAULT_MAX_TURNS
}

/// High-level routing profile for local vs. cloud execution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingProfile {
    #[default]
    Hybrid,
    Local,
    Cloud,
}

/// Execution pacing configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExecutionConfig {
    pub speed: ActionSpeed,
    #[serde(default)]
    pub all_displays_mode: AllDisplaysMode,
    #[serde(default = "default_execution_max_turns")]
    pub max_turns: usize,
    #[serde(default)]
    pub routing_profile: RoutingProfile,
    #[serde(default = "default_true")]
    pub progressive_perception: bool,
    #[serde(default)]
    pub system1_provider: Option<String>,
    #[serde(default)]
    pub fallback_provider: Option<String>,
}

impl Default for ExecutionConfig {
    fn default() -> Self {
        Self {
            speed: ActionSpeed::default(),
            all_displays_mode: AllDisplaysMode::default(),
            max_turns: DEFAULT_MAX_TURNS,
            routing_profile: RoutingProfile::default(),
            progressive_perception: true,
            system1_provider: None,
            fallback_provider: None,
        }
    }
}

/// Optional Chrome DevTools Protocol (CDP) bridge configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CdpConfig {
    pub enabled: bool,
    pub port: u16,
    pub rpc_timeout_ms: u64,
    pub max_nodes: usize,
}

impl Default for CdpConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            port: 9222,
            rpc_timeout_ms: 150,
            max_nodes: 80,
        }
    }
}

/// Privacy and secure-field masking configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PrivacyConfig {
    pub mask_secure_fields: bool,
    pub fail_closed_remote_frames: bool,
    pub mask_padding_px: u32,
}

impl Default for PrivacyConfig {
    fn default() -> Self {
        Self {
            mask_secure_fields: true,
            fail_closed_remote_frames: true,
            mask_padding_px: 8,
        }
    }
}

/// Mid-utterance speculation and speech-onset prefetch configuration (`[speculation]` in `config.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeculationConfig {
    pub prefetch_on_speech_onset: bool,
    pub mid_utterance_enabled: bool,
    pub partial_interval_ms: u64,
    pub stability_debounce_ms: u64,
    pub min_margin: f32,
}

impl Default for SpeculationConfig {
    fn default() -> Self {
        Self {
            prefetch_on_speech_onset: true,
            mid_utterance_enabled: true,
            partial_interval_ms: 320,
            stability_debounce_ms: 180,
            min_margin: 0.22,
        }
    }
}

/// Controls which language the assistant uses for replies (`done`, `ask_user`, Live speech).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ResponseLanguagePolicy {
    /// Reply in the language the user actually used; default to #1 primary if ambiguous or mixed.
    #[default]
    MatchUser,
    /// Always reply in the #1 primary preferred language (no-op if `preferred_languages` is empty).
    PrimaryOnly,
}

/// Maximum number of ranked preferred languages allowed in [`VoiceConfig`].
pub const MAX_PREFERRED_LANGUAGES: usize = 10;

/// Normalizes and validates a BCP-47 language tag (e.g. `"en"`, `"ms"`, `"zh_CN"` -> `"zh-cn"`).
///
/// Rejects `"auto"`, empty strings, malformed subtags, and any non-ASCII/punctuation characters.
#[must_use]
pub fn normalize_language_code(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized = trimmed.replace('_', "-").to_ascii_lowercase();
    if normalized == "auto" {
        return None;
    }
    if !(2..=15).contains(&normalized.len()) {
        return None;
    }
    let subtags: Vec<&str> = normalized.split('-').collect();
    if !(1..=3).contains(&subtags.len()) {
        return None;
    }
    let primary = subtags[0];
    if !(2..=3).contains(&primary.len()) || !primary.bytes().all(|b| b.is_ascii_lowercase()) {
        return None;
    }
    for sub in &subtags[1..] {
        if !(2..=4).contains(&sub.len())
            || !sub
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        {
            return None;
        }
    }
    Some(normalized)
}

/// Returns a human-readable display name for a normalized BCP-47 language code,
/// falling back to the bare code when unknown.
#[must_use]
pub fn language_display_name(code: &str) -> String {
    let lower = code.trim().replace('_', "-").to_ascii_lowercase();
    let base = lower.split('-').next().unwrap_or(lower.as_str());
    let name = match base {
        "en" => "English",
        "ms" => "Malay",
        "id" => "Indonesian",
        "zh" => "Chinese",
        "yue" => "Cantonese",
        "ja" => "Japanese",
        "ko" => "Korean",
        "ar" => "Arabic",
        "hi" => "Hindi",
        "ta" => "Tamil",
        "th" => "Thai",
        "vi" => "Vietnamese",
        "es" => "Spanish",
        "fr" => "French",
        "de" => "German",
        "pt" => "Portuguese",
        "it" => "Italian",
        "nl" => "Dutch",
        "ru" => "Russian",
        "tr" => "Turkish",
        "pl" => "Polish",
        "tl" => "Tagalog",
        "sv" => "Swedish",
        "bn" => "Bengali",
        "ur" => "Urdu",
        _ => return lower,
    };
    name.to_string()
}

/// Voice engagement configuration (`[voice]` in `config.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VoiceConfig {
    pub engagement_timeout_secs: u64,
    /// Ranked BCP-47 language codes in priority order (index 0 = #1 Primary).
    /// Empty = unconstrained auto-detect. Normalized, deduplicated, max 10 entries.
    #[serde(default)]
    pub preferred_languages: Vec<String>,
    /// Policy governing assistant reply language when `preferred_languages` is non-empty.
    #[serde(default)]
    pub response_language_policy: ResponseLanguagePolicy,
    /// Optional preferred local Whisper model identifier (e.g. `large-v3-turbo-q6`, `small-q6`).
    #[serde(default)]
    pub whisper_model: Option<String>,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            engagement_timeout_secs: 15,
            preferred_languages: Vec::new(),
            response_language_policy: ResponseLanguagePolicy::default(),
            whisper_model: None,
        }
    }
}

impl VoiceConfig {
    /// Trims, lowercases, replaces `_` with `-`, and deduplicates `preferred_languages`
    /// while preserving rank order. Also trims `whisper_model` and normalizes empty strings to `None`.
    pub fn normalize(&mut self) {
        let mut seen = Vec::with_capacity(self.preferred_languages.len());
        for raw in std::mem::take(&mut self.preferred_languages) {
            let norm = raw.trim().replace('_', "-").to_ascii_lowercase();
            if !seen.contains(&norm) {
                seen.push(norm);
            }
        }
        self.preferred_languages = seen;
        self.whisper_model = self
            .whisper_model
            .take()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }

    /// Returns the #1 primary preferred language code, if any.
    #[must_use]
    pub fn primary_language(&self) -> Option<&str> {
        self.preferred_languages.first().map(String::as_str)
    }

    /// Formats the LLM system/prompt language directive from `preferred_languages`
    /// and `response_language_policy`. Returns `None` when `preferred_languages` is empty.
    #[must_use]
    pub fn format_llm_language_directive(&self) -> Option<String> {
        format_llm_language_directive_for(&self.preferred_languages, self.response_language_policy)
    }
}

/// Formats the LLM system/prompt language directive from `preferred_languages`
/// and `policy`. Returns `None` when `preferred_languages` is empty.
#[must_use]
pub fn format_llm_language_directive_for(
    preferred_languages: &[String],
    policy: ResponseLanguagePolicy,
) -> Option<String> {
    let primary = preferred_languages.first()?;
    let primary_label = format!("{} ({primary})", language_display_name(primary));
    match policy {
        ResponseLanguagePolicy::PrimaryOnly => Some(format!(
            "Language preference: Always respond in {primary_label} (primary language), regardless of input language, unless explicitly asked to translate."
        )),
        ResponseLanguagePolicy::MatchUser => {
            let list: Vec<String> = preferred_languages
                .iter()
                .enumerate()
                .map(|(i, code)| {
                    let label = format!("{} ({code})", language_display_name(code));
                    if i == 0 {
                        format!("{}. {label} [primary]", i + 1)
                    } else {
                        format!("{}. {label}", i + 1)
                    }
                })
                .collect();
            Some(format!(
                "Language preference (priority order): {}. Respond in the same language the user used; if ambiguous, mixed, or unclear, default to {primary_label}. Do not switch to an unlisted language unless explicitly asked.",
                list.join(", ")
            ))
        }
    }
}

/// Configuration for an outbound AXP Native HTTP JSON-RPC 2.0 application endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxpEndpointConfig {
    pub app_id: String,
    pub endpoint_url: String,
    #[serde(default)]
    pub bearer_token_env: Option<String>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
}

/// Top-level runtime configuration (`~/.config/gliderun/config.toml`).
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RuntimeConfig {
    pub system1: System1Config,
    pub execution: ExecutionConfig,
    pub cdp: CdpConfig,
    pub privacy: PrivacyConfig,
    pub speculation: SpeculationConfig,
    pub voice: VoiceConfig,
    #[serde(default)]
    pub axp_endpoints: Vec<AxpEndpointConfig>,
}

impl RuntimeConfig {
    /// Normalizes canonicalized fields (e.g. `voice.preferred_languages`, `axp_endpoints`).
    pub fn normalize(&mut self) {
        self.voice.normalize();
        self.axp_endpoints = self
            .axp_endpoints
            .drain(..)
            .filter_map(|mut ep| {
                ep.app_id = ep.app_id.trim().to_ascii_lowercase();
                ep.endpoint_url = ep.endpoint_url.trim().to_string();
                ep.bearer_token_env = ep
                    .bearer_token_env
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                if ep.app_id.is_empty() || ep.endpoint_url.is_empty() {
                    None
                } else {
                    Some(ep)
                }
            })
            .collect();
    }

    /// Parses a [`RuntimeConfig`] from TOML, normalizes fields, and validates invariants.
    pub fn from_toml(raw: &str) -> GlideResult<Self> {
        let mut cfg: Self = toml::from_str(raw)
            .map_err(|err| GlideError::InvalidInput(format!("invalid config.toml: {err}")))?;
        cfg.normalize();
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates numeric ranges and invariants.
    pub fn validate(&self) -> GlideResult<()> {
        if !self.system1.act_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.system1.act_threshold)
        {
            return Err(GlideError::InvalidInput(
                "system1.act_threshold must be a finite number in [0.0, 1.0]".into(),
            ));
        }
        if !self.system1.margin_threshold.is_finite()
            || !(0.0..=1.0).contains(&self.system1.margin_threshold)
        {
            return Err(GlideError::InvalidInput(
                "system1.margin_threshold must be a finite number in [0.0, 1.0]".into(),
            ));
        }
        if !(1..=MAX_ALLOWED_TURNS).contains(&self.execution.max_turns) {
            return Err(GlideError::InvalidInput(format!(
                "execution.max_turns must be in 1..={MAX_ALLOWED_TURNS}"
            )));
        }
        if self.cdp.port == 0 {
            return Err(GlideError::InvalidInput(
                "cdp.port must be greater than 0".into(),
            ));
        }
        if self.cdp.max_nodes == 0 {
            return Err(GlideError::InvalidInput(
                "cdp.max_nodes must be greater than 0".into(),
            ));
        }
        if self.cdp.rpc_timeout_ms == 0 {
            return Err(GlideError::InvalidInput(
                "cdp.rpc_timeout_ms must be greater than 0".into(),
            ));
        }
        if self.privacy.mask_padding_px > 64 {
            return Err(GlideError::InvalidInput(
                "privacy.mask_padding_px must be <= 64".into(),
            ));
        }
        if !(160..=1000).contains(&self.speculation.partial_interval_ms) {
            return Err(GlideError::InvalidInput(
                "speculation.partial_interval_ms must be in 160..=1000".into(),
            ));
        }
        if self.speculation.stability_debounce_ms > 1000 {
            return Err(GlideError::InvalidInput(
                "speculation.stability_debounce_ms must be <= 1000".into(),
            ));
        }
        if !self.speculation.min_margin.is_finite()
            || !(0.05..=0.80).contains(&self.speculation.min_margin)
        {
            return Err(GlideError::InvalidInput(
                "speculation.min_margin must be a finite number in 0.05..=0.80".into(),
            ));
        }
        if !(5..=60).contains(&self.voice.engagement_timeout_secs) {
            return Err(GlideError::InvalidInput(
                "voice.engagement_timeout_secs must be in 5..=60".into(),
            ));
        }
        if self.voice.preferred_languages.len() > MAX_PREFERRED_LANGUAGES {
            return Err(GlideError::InvalidInput(format!(
                "voice.preferred_languages must contain at most {MAX_PREFERRED_LANGUAGES} entries"
            )));
        }
        let mut seen_langs =
            std::collections::HashSet::with_capacity(self.voice.preferred_languages.len());
        for entry in &self.voice.preferred_languages {
            if normalize_language_code(entry).as_deref() != Some(entry.as_str()) {
                return Err(GlideError::InvalidInput(format!(
                    "voice.preferred_languages contains invalid BCP-47 code: `{entry}`"
                )));
            }
            if !seen_langs.insert(entry.as_str()) {
                return Err(GlideError::InvalidInput(format!(
                    "voice.preferred_languages contains duplicate code: `{entry}`"
                )));
            }
        }
        for ep in &self.axp_endpoints {
            if let Some(env_name) = &ep.bearer_token_env {
                validate_env_var_name("axp_endpoints.bearer_token_env", env_name)?;
            }
            if ep.timeout_ms == Some(0) {
                return Err(GlideError::InvalidInput(format!(
                    "axp_endpoints.{}.timeout_ms must be greater than 0",
                    ep.app_id
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_spec_parse_and_demo() {
        let s = ProviderSpec::parse("  Gemini : gemini-2.5-flash ").expect("parse");
        assert_eq!(s.provider, "gemini");
        assert_eq!(s.model.as_deref(), Some("gemini-2.5-flash"));
        assert_eq!(ProviderSpec::demo().provider, "demo");
        assert!(ProviderSpec::parse("   ").is_err());
    }

    #[test]
    fn runtime_config_from_toml_normalizes_and_validates() {
        let raw = r#"
[execution]
routing_profile = "local"
max_turns = 12
[voice]
preferred_languages = ["EN", "zh_CN", "en"]
"#;
        let cfg = RuntimeConfig::from_toml(raw).expect("valid config");
        assert_eq!(cfg.execution.routing_profile, RoutingProfile::Local);
        assert_eq!(cfg.execution.max_turns, 12);
        assert_eq!(cfg.voice.preferred_languages, vec!["en", "zh-cn"]);
        assert!(cfg.voice.format_llm_language_directive().is_some());
    }

    #[test]
    fn providers_config_validates_env_var_and_thinking_precedence() {
        let raw = r#"
thinking = "medium"
[providers.custom]
api = "openai_compatible"
endpoint_url = "http://127.0.0.1:8080/v1/chat/completions"
default_model = "qwen"
api_key_env = "CUSTOM_API_KEY"
thinking = "low"
[model_thinking.custom]
qwen = "high"
"#;
        let cfg = ProvidersConfig::from_toml(raw).expect("valid providers");
        assert_eq!(
            cfg.resolve_thinking("custom", Some("qwen")),
            Some(ThinkingLevel::High)
        );
        assert_eq!(
            cfg.resolve_thinking("custom", Some("other")),
            Some(ThinkingLevel::Low)
        );
        assert_eq!(
            cfg.resolve_thinking("missing", None),
            Some(ThinkingLevel::Medium)
        );
        assert!(validate_env_var_name("bad", "sk-123456").is_err());
    }

    #[test]
    fn runtime_config_normalizes_and_validates_axp_endpoints() {
        let raw = r#"
[[axp_endpoints]]
app_id = "  Notes  "
endpoint_url = "  http://127.0.0.1:9100/rpc  "
bearer_token_env = "  NOTES_AXP_TOKEN  "
timeout_ms = 2500

[[axp_endpoints]]
app_id = "   "
endpoint_url = "http://127.0.0.1:9101/rpc"
"#;
        let cfg = RuntimeConfig::from_toml(raw).expect("valid runtime config");
        assert_eq!(cfg.axp_endpoints.len(), 1);
        assert_eq!(cfg.axp_endpoints[0].app_id, "notes");
        assert_eq!(
            cfg.axp_endpoints[0].endpoint_url,
            "http://127.0.0.1:9100/rpc"
        );
        assert_eq!(
            cfg.axp_endpoints[0].bearer_token_env.as_deref(),
            Some("NOTES_AXP_TOKEN")
        );
        assert_eq!(cfg.axp_endpoints[0].timeout_ms, Some(2500));

        let bad_timeout = r#"
[[axp_endpoints]]
app_id = "notes"
endpoint_url = "http://127.0.0.1:9100/rpc"
timeout_ms = 0
"#;
        assert!(RuntimeConfig::from_toml(bad_timeout).is_err());

        let bad_env = r#"
[[axp_endpoints]]
app_id = "notes"
endpoint_url = "http://127.0.0.1:9100/rpc"
bearer_token_env = "sk-not-an-env"
"#;
        assert!(RuntimeConfig::from_toml(bad_env).is_err());
    }
}
