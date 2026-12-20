//! User-extensible provider configuration (`~/.config/gliderun/providers.toml`).
//!
//! Allows users to add any OpenAI-compatible, Gemini, or Anthropic endpoint,
//! customize local servers (`blazr`, `ollama`, `lm-studio`, `vllm`), or disable
//! built-in providers without modifying code. Credentials are referenced by
//! environment-variable name only (`api_key_env`), never plaintext keys.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, RwLock};

use serde::{Deserialize, Serialize};

use crate::error::{GlideError, GlideResult};
use crate::provider::{
    AnthropicPlanner, CodexPlanner, GeminiPlanner, OpenAiCompatiblePlanner, Planner,
    PlannerRegistry, ThinkingLevel,
};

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

    /// Applies this config onto a [`PlannerRegistry`]: registers custom/overridden
    /// providers and drops any `disabled_providers`.
    pub fn apply_to(&self, registry: &mut PlannerRegistry) -> GlideResult<()> {
        self.validate()?;
        for (id, entry) in &self.providers {
            let planner = build_planner_from_entry(id, entry, self.thinking)?;
            registry.register(planner);
        }
        for disabled in &self.disabled_providers {
            registry.unregister(disabled);
        }
        Ok(())
    }
}

fn validate_env_var_name(provider_id: &str, env_name: &str) -> GlideResult<()> {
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

fn build_planner_from_entry(
    id: &str,
    entry: &CustomProviderEntry,
    default_thinking: Option<ThinkingLevel>,
) -> GlideResult<Arc<dyn Planner>> {
    let thinking = entry.thinking.or(default_thinking);
    match entry.api {
        ProviderApi::OpenaiCompatible => Ok(Arc::new(
            OpenAiCompatiblePlanner::custom(
                id,
                entry.endpoint_url.trim(),
                entry.default_model.trim(),
                entry.api_key_env.clone(),
            )
            .with_thinking(thinking),
        )),
        ProviderApi::Gemini => Ok(Arc::new(
            GeminiPlanner::custom(
                id,
                entry.endpoint_url.trim(),
                entry.default_model.trim(),
                entry.api_key_env.clone(),
            )
            .with_thinking(thinking),
        )),
        ProviderApi::Anthropic => Ok(Arc::new(
            AnthropicPlanner::custom(
                id,
                entry.endpoint_url.trim(),
                entry.default_model.trim(),
                entry.api_key_env.clone(),
            )
            .with_thinking(thinking),
        )),
        ProviderApi::Codex => {
            let binary = entry
                .binary_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("codex");
            let mut planner = CodexPlanner::with_binary(binary)
                .with_codex_home(entry.codex_home.clone())
                .with_thinking(thinking);
            let model = entry.default_model.trim();
            if !model.is_empty() {
                planner = planner.with_default_model(model);
            }
            Ok(Arc::new(planner))
        }
    }
}

/// Resolves the default `providers.toml` path (`GLIDERUN_CONFIG`, else XDG/HOME config dir).
pub fn default_config_path() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("GLIDERUN_CONFIG")
        && !explicit.is_empty()
    {
        return Some(PathBuf::from(explicit));
    }
    if cfg!(windows)
        && let Some(appdata) = std::env::var_os("APPDATA")
    {
        return Some(
            PathBuf::from(appdata)
                .join("gliderun")
                .join("providers.toml"),
        );
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("gliderun").join("providers.toml"));
    }
    std::env::var_os("HOME").map(|h| {
        PathBuf::from(h)
            .join(".config")
            .join("gliderun")
            .join("providers.toml")
    })
}

/// Loads `providers.toml` from `path` (or [`default_config_path`]).
///
/// Returns `Ok(None)` when no config file exists.
pub fn load_providers_config(path: Option<&Path>) -> GlideResult<Option<ProvidersConfig>> {
    let resolved = match path {
        Some(p) => p.to_path_buf(),
        None => match default_config_path() {
            Some(p) => p,
            None => return Ok(None),
        },
    };
    if !resolved.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(&resolved).map_err(|err| {
        GlideError::InvalidInput(format!("failed to read `{}`: {err}", resolved.display()))
    })?;
    let cfg = ProvidersConfig::from_toml(&raw)?;
    Ok(Some(cfg))
}

/// Resolves the default `credentials.env` path (`GLIDERUN_CREDENTIALS`, else OS config dir).
pub fn default_credentials_path() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("GLIDERUN_CREDENTIALS")
        && !explicit.is_empty()
    {
        return Some(PathBuf::from(explicit));
    }
    if cfg!(windows)
        && let Some(appdata) = std::env::var_os("APPDATA")
    {
        return Some(
            PathBuf::from(appdata)
                .join("gliderun")
                .join("credentials.env"),
        );
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("gliderun").join("credentials.env"));
    }
    std::env::var_os("HOME").map(|h| {
        PathBuf::from(h)
            .join(".config")
            .join("gliderun")
            .join("credentials.env")
    })
}

/// Loads `KEY=VALUE` pairs from `credentials.env` (or [`default_credentials_path`]).
///
/// Returns an empty map if the file does not exist or cannot be read.
pub fn load_credentials_map(path: Option<&Path>) -> BTreeMap<String, String> {
    let resolved = match path {
        Some(p) => p.to_path_buf(),
        None => match default_credentials_path() {
            Some(p) => p,
            None => return BTreeMap::new(),
        },
    };
    let Ok(raw) = std::fs::read_to_string(&resolved) else {
        return BTreeMap::new();
    };
    let mut map = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        let val = val
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| val.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(val);
        if !key.is_empty() && !val.is_empty() {
            map.insert(key.to_string(), val.to_string());
        }
    }
    map
}

fn keyring_get(env_name: &str) -> Option<String> {
    let entry = keyring::Entry::new("gliderun", env_name).ok()?;
    let secret = entry.get_password().ok()?;
    if secret.trim().is_empty() {
        None
    } else {
        Some(secret)
    }
}

fn keyring_set(env_name: &str, secret: &str) -> bool {
    let Ok(entry) = keyring::Entry::new("gliderun", env_name) else {
        return false;
    };
    entry.set_password(secret).is_ok()
}

fn keyring_delete(env_name: &str) {
    if let Ok(entry) = keyring::Entry::new("gliderun", env_name) {
        let _ = entry.delete_credential();
    }
}

static SECRET_CACHE: LazyLock<RwLock<HashMap<String, Option<String>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

fn invalidate_secret_cache(key: &str) {
    let mut cache = SECRET_CACHE.write().unwrap_or_else(|e| e.into_inner());
    cache.remove(key);
}

fn remove_from_credentials_file(env_name: &str, path: &Path) {
    invalidate_secret_cache(env_name);
    if !path.exists() {
        return;
    }
    let mut map = load_credentials_map(Some(path));
    if map.remove(env_name).is_none() {
        return;
    }
    let mut body = String::from("# Gliderun local credentials (0600)\n");
    for (k, v) in &map {
        body.push_str(k);
        body.push('=');
        body.push_str(v);
        body.push('\n');
    }
    let _ = std::fs::write(path, body);
}

/// Saves `env_name=secret` into the OS keyring (falling back to `0600` `credentials.env`
/// when `path` is `None` and no OS keyring is available).
pub fn save_credential(env_name: &str, secret: &str, path: Option<&Path>) -> GlideResult<PathBuf> {
    let env_name = env_name.trim();
    validate_env_var_name("credential", env_name)?;
    invalidate_secret_cache(env_name);

    if path.is_none() && secret.trim().is_empty() {
        keyring_delete(env_name);
        if let Some(cred_path) = default_credentials_path() {
            remove_from_credentials_file(env_name, &cred_path);
            return Ok(cred_path);
        }
        return Ok(PathBuf::from("keyring://gliderun"));
    }

    if secret.trim().is_empty() {
        return Err(GlideError::InvalidInput(
            "secret value must not be empty".into(),
        ));
    }
    if secret.contains('\n') || secret.contains('\r') {
        return Err(GlideError::InvalidInput(
            "secret value must not contain newlines".into(),
        ));
    }

    if path.is_none() && keyring_set(env_name, secret) {
        if let Some(cred_path) = default_credentials_path() {
            remove_from_credentials_file(env_name, &cred_path);
            return Ok(cred_path);
        }
        return Ok(PathBuf::from("keyring://gliderun"));
    }

    let resolved = match path {
        Some(p) => p.to_path_buf(),
        None => default_credentials_path().ok_or_else(|| {
            GlideError::InvalidInput("cannot resolve default credentials.env path".into())
        })?,
    };
    if let Some(parent) = resolved.parent() {
        std::fs::create_dir_all(parent).map_err(|err| {
            GlideError::InvalidInput(format!(
                "failed to create directory `{}`: {err}",
                parent.display()
            ))
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }

    let mut map = load_credentials_map(Some(&resolved));
    map.insert(env_name.to_string(), secret.to_string());

    let mut body = String::from("# Gliderun local credentials (0600)\n");
    for (k, v) in &map {
        body.push_str(k);
        body.push('=');
        body.push_str(v);
        body.push('\n');
    }

    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(&resolved)
            .map_err(|err| {
                GlideError::InvalidInput(format!("failed to write `{}`: {err}", resolved.display()))
            })?;
        file.write_all(body.as_bytes()).map_err(|err| {
            GlideError::InvalidInput(format!("failed to write `{}`: {err}", resolved.display()))
        })?;
        std::fs::set_permissions(&resolved, std::fs::Permissions::from_mode(0o600)).map_err(
            |err| {
                GlideError::InvalidInput(format!(
                    "failed to set 0600 permissions on `{}`: {err}",
                    resolved.display()
                ))
            },
        )?;
    }
    #[cfg(not(unix))]
    {
        std::fs::write(&resolved, body).map_err(|err| {
            GlideError::InvalidInput(format!("failed to write `{}`: {err}", resolved.display()))
        })?;
    }

    Ok(resolved)
}

/// Validates and writes `providers.toml` to `path` (or [`default_config_path`]).
pub fn save_providers_config(cfg: &ProvidersConfig, path: Option<&Path>) -> GlideResult<PathBuf> {
    cfg.validate()?;
    let resolved = match path {
        Some(p) => p.to_path_buf(),
        None => default_config_path().ok_or_else(|| {
            GlideError::InvalidInput("cannot resolve default providers.toml path".into())
        })?,
    };
    if let Some(parent) = resolved.parent() {
        std::fs::create_dir_all(parent).map_err(|err| {
            GlideError::InvalidInput(format!(
                "failed to create directory `{}`: {err}",
                parent.display()
            ))
        })?;
    }
    let toml_str = toml::to_string_pretty(cfg).map_err(|err| {
        GlideError::InvalidInput(format!("failed to serialize providers.toml: {err}"))
    })?;
    write_file_atomic(&resolved, toml_str.as_bytes())?;
    Ok(resolved)
}

fn write_file_atomic(dest: &Path, bytes: &[u8]) -> GlideResult<()> {
    let parent = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config.toml");
    let tmp = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|err| {
        GlideError::InvalidInput(format!("failed to write `{}`: {err}", tmp.display()))
    })?;
    #[cfg(windows)]
    if dest.exists() {
        let _ = std::fs::remove_file(dest);
    }
    if let Err(err) = std::fs::rename(&tmp, dest) {
        let _ = std::fs::remove_file(&tmp);
        return Err(GlideError::InvalidInput(format!(
            "failed to replace `{}`: {err}",
            dest.display()
        )));
    }
    Ok(())
}

/// Resolves a secret by checking process environment first, then OS keyring, then `credentials.env`.
pub fn resolve_secret(key: &str) -> Option<String> {
    if let Ok(v) = std::env::var(key)
        && !v.trim().is_empty()
    {
        return Some(v);
    }
    {
        let cache = SECRET_CACHE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = cache.get(key) {
            return cached.clone();
        }
    }
    let resolved = keyring_get(key).or_else(|| {
        load_credentials_map(None)
            .get(key)
            .filter(|v| !v.trim().is_empty())
            .cloned()
    });
    let mut cache = SECRET_CACHE.write().unwrap_or_else(|e| e.into_inner());
    cache.insert(key.to_string(), resolved.clone());
    resolved
}

/// Returns `true` if `key` is set and non-empty in env or `credentials.env`.
pub fn secret_present(key: &str) -> bool {
    resolve_secret(key).is_some()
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
}

impl RuntimeConfig {
    /// Normalizes canonicalized fields (e.g. `voice.preferred_languages`).
    pub fn normalize(&mut self) {
        self.voice.normalize();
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
        Ok(())
    }
}

/// Resolves the default `config.toml` path (`GLIDERUN_RUNTIME_CONFIG`, else XDG/HOME config dir).
pub fn default_runtime_config_path() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("GLIDERUN_RUNTIME_CONFIG")
        && !explicit.is_empty()
    {
        return Some(PathBuf::from(explicit));
    }
    if cfg!(windows)
        && let Some(appdata) = std::env::var_os("APPDATA")
    {
        return Some(PathBuf::from(appdata).join("gliderun").join("config.toml"));
    }
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("gliderun").join("config.toml"));
    }
    std::env::var_os("HOME").map(|h| {
        PathBuf::from(h)
            .join(".config")
            .join("gliderun")
            .join("config.toml")
    })
}

/// Loads `config.toml` from `path` (or [`default_runtime_config_path`]).
///
/// Returns `Ok(None)` when no config file exists.
pub fn load_runtime_config(path: Option<&Path>) -> GlideResult<Option<RuntimeConfig>> {
    let resolved = match path {
        Some(p) => p.to_path_buf(),
        None => match default_runtime_config_path() {
            Some(p) => p,
            None => return Ok(None),
        },
    };
    if !resolved.exists() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(&resolved).map_err(|err| {
        GlideError::InvalidInput(format!("failed to read `{}`: {err}", resolved.display()))
    })?;
    let cfg = RuntimeConfig::from_toml(&raw)?;
    Ok(Some(cfg))
}

/// Validates and writes `config.toml` to `path` (or [`default_runtime_config_path`]).
pub fn save_runtime_config(cfg: &RuntimeConfig, path: Option<&Path>) -> GlideResult<PathBuf> {
    cfg.validate()?;
    let resolved = match path {
        Some(p) => p.to_path_buf(),
        None => default_runtime_config_path().ok_or_else(|| {
            GlideError::InvalidInput("cannot resolve default config.toml path".into())
        })?,
    };
    if let Some(parent) = resolved.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| {
            GlideError::InvalidInput(format!(
                "failed to create directory `{}`: {err}",
                parent.display()
            ))
        })?;
    }
    let toml_str = toml::to_string_pretty(cfg).map_err(|err| {
        GlideError::InvalidInput(format!("failed to serialize config.toml: {err}"))
    })?;
    write_file_atomic(&resolved, toml_str.as_bytes())?;
    Ok(resolved)
}

/// Starter `providers.toml` written by `gliderun providers init`.
pub fn sample_providers_toml() -> &'static str {
    r#"# Gliderun provider configuration (~/.config/gliderun/providers.toml)
# Credentials are referenced by environment-variable name only (never raw keys).

# default_provider = "blazr:default"
# disabled_providers = []

[providers.lmstudio]
api = "openai_compatible"
endpoint_url = "http://127.0.0.1:1234/v1/chat/completions"
default_model = "qwen2.5-vl-7b"

[providers.groq]
api = "openai_compatible"
endpoint_url = "https://api.groq.com/openai/v1/chat/completions"
default_model = "meta-llama/llama-4-scout-17b-16e-instruct"
api_key_env = "GROQ_API_KEY"
"#
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::ProviderSpec;

    #[test]
    fn starter_template_parses_and_applies() {
        let cfg = ProvidersConfig::from_toml(sample_providers_toml()).expect("valid starter");
        let mut reg = PlannerRegistry::with_defaults();
        cfg.apply_to(&mut reg).expect("apply starter");

        assert_eq!(
            reg.resolve(&ProviderSpec::parse("lmstudio").expect("spec"))
                .expect("lmstudio")
                .0
                .id(),
            "lmstudio"
        );
        assert_eq!(
            reg.resolve(&ProviderSpec::parse("groq").expect("spec"))
                .expect("groq")
                .0
                .id(),
            "groq"
        );
    }

    #[test]
    fn disabled_providers_are_removed_from_registry() {
        let raw = r#"
disabled_providers = ["codex", "openrouter"]
"#;
        let cfg = ProvidersConfig::from_toml(raw).expect("parse");
        let mut reg = PlannerRegistry::with_defaults();
        cfg.apply_to(&mut reg).expect("apply");

        assert!(
            reg.resolve(&ProviderSpec::parse("codex").expect("spec"))
                .is_err()
        );
        assert!(
            reg.resolve(&ProviderSpec::parse("openrouter").expect("spec"))
                .is_err()
        );
        assert!(
            reg.resolve(&ProviderSpec::parse("blazr").expect("spec"))
                .is_ok()
        );
    }

    #[test]
    fn rejects_raw_api_key_in_api_key_env() {
        let raw = r#"
[providers.bad]
api = "openai_compatible"
endpoint_url = "https://example.com/v1/chat/completions"
default_model = "test"
api_key_env = "sk-live-secret-12345"
"#;
        let err = ProvidersConfig::from_toml(raw).expect_err("must reject raw key");
        assert!(matches!(err, GlideError::InvalidInput(_)));
    }

    #[test]
    fn credential_store_round_trip_and_unix_mode_0600() {
        let dir = std::env::temp_dir().join(format!("gliderun-cred-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cred_path = dir.join("credentials.env");

        save_credential("GROQ_API_KEY", "gsk_test_12345", Some(&cred_path))
            .expect("save credential");
        let loaded = load_credentials_map(Some(&cred_path));
        assert_eq!(
            loaded.get("GROQ_API_KEY").map(String::as_str),
            Some("gsk_test_12345")
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&cred_path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_and_reload_providers_toml() {
        let dir = std::env::temp_dir().join(format!("gliderun-cfg-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cfg_path = dir.join("providers.toml");

        let mut cfg = ProvidersConfig {
            default_provider: Some("groq:default".into()),
            ..Default::default()
        };
        cfg.providers.insert(
            "groq".into(),
            CustomProviderEntry {
                api: ProviderApi::OpenaiCompatible,
                endpoint_url: "https://api.groq.com/openai/v1/chat/completions".into(),
                default_model: "llama-4-scout".into(),
                api_key_env: Some("GROQ_API_KEY".into()),
                thinking: None,
                binary_path: None,
                codex_home: None,
            },
        );

        save_providers_config(&cfg, Some(&cfg_path)).expect("save providers.toml");
        let reloaded = load_providers_config(Some(&cfg_path))
            .expect("load")
            .expect("some");
        assert_eq!(reloaded.default_provider.as_deref(), Some("groq:default"));
        assert!(reloaded.providers.contains_key("groq"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn custom_voice_config_toml_round_trip() {
        let raw = r#"
[[voice_providers]]
id = "kokoro-local"
endpoint = "http://127.0.0.1:8880/v1"
tts_model = "kokoro"
stt_model = "whisper-1"
default_voice = "af_bella"
enabled = true
"#;
        let cfg = ProvidersConfig::from_toml(raw).expect("parse voice_providers");
        assert_eq!(cfg.voice_providers.len(), 1);
        assert_eq!(cfg.voice_providers[0].id, "kokoro-local");
        assert_eq!(cfg.voice_providers[0].endpoint, "http://127.0.0.1:8880/v1");
        assert_eq!(cfg.voice_providers[0].tts_model, "kokoro");
        assert_eq!(cfg.voice_providers[0].default_voice, "af_bella");
        assert!(cfg.voice_providers[0].enabled);

        let serialized = toml::to_string(&cfg).expect("serialize");
        let reparsed = ProvidersConfig::from_toml(&serialized).expect("reparse");
        assert_eq!(reparsed.voice_providers, cfg.voice_providers);
    }

    #[test]
    fn codex_provider_config_toml_round_trip() {
        let raw = r#"
[providers.codex]
api = "codex"
default_model = "gpt-5-codex"
binary_path = "/usr/local/bin/codex"
codex_home = "/tmp/custom-codex-home"
"#;
        let cfg = ProvidersConfig::from_toml(raw).expect("parse codex config");
        let entry = cfg.providers.get("codex").expect("codex entry");
        assert_eq!(entry.api, ProviderApi::Codex);
        assert!(entry.endpoint_url.is_empty());
        assert_eq!(entry.default_model, "gpt-5-codex");
        assert_eq!(entry.binary_path.as_deref(), Some("/usr/local/bin/codex"));
        assert_eq!(entry.codex_home.as_deref(), Some("/tmp/custom-codex-home"));

        let mut reg = PlannerRegistry::with_defaults();
        cfg.apply_to(&mut reg).expect("apply codex config");

        let (planner, model) = reg
            .resolve(&ProviderSpec::parse("codex").expect("spec"))
            .expect("resolve codex");
        assert_eq!(planner.id(), "codex");
        assert_eq!(model, "gpt-5-codex");
        assert!(planner.models_endpoint().is_none());
        assert_eq!(planner.status().kind, "cli");
    }

    #[test]
    fn secret_cache_invalidation_works() {
        let key = "GLIDERUN_TEST_CACHE_KEY_21B";
        invalidate_secret_cache(key);
        {
            let mut cache = SECRET_CACHE.write().unwrap_or_else(|e| e.into_inner());
            cache.insert(key.to_string(), Some("cached-val".to_string()));
        }
        assert_eq!(resolve_secret(key).as_deref(), Some("cached-val"));

        struct TempFileGuard(PathBuf);
        impl Drop for TempFileGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let path =
            std::env::temp_dir().join(format!("gliderun-config-test-{}.toml", std::process::id()));
        let _tmp = TempFileGuard(path.clone());
        save_credential(key, "new-val", Some(&path)).expect("save credential");
        assert!(
            SECRET_CACHE
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(key)
                .is_none()
        );

        {
            let mut cache = SECRET_CACHE.write().unwrap_or_else(|e| e.into_inner());
            cache.insert(key.to_string(), Some("stale-val".to_string()));
        }
        remove_from_credentials_file(key, &path);
        assert!(
            SECRET_CACHE
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .get(key)
                .is_none()
        );
    }

    #[test]
    fn runtime_config_round_trip_and_partial_defaults() {
        let cfg = RuntimeConfig::default();
        let toml_str = toml::to_string_pretty(&cfg).expect("serialize runtime config");
        let parsed = RuntimeConfig::from_toml(&toml_str).expect("parse runtime config");
        assert_eq!(parsed, cfg);

        let partial = RuntimeConfig::from_toml("[execution]\nspeed = \"fast\"\n").expect("partial");
        assert_eq!(partial.execution.speed, ActionSpeed::Fast);
        assert!(partial.system1.enabled);
        assert_eq!(partial.system1.act_threshold, 0.82);
        assert_eq!(partial.system1.margin_threshold, 0.15);
        assert!(!partial.cdp.enabled);
        assert_eq!(partial.cdp.port, 9222);
        assert_eq!(partial.cdp.rpc_timeout_ms, 150);
        assert_eq!(partial.cdp.max_nodes, 80);
    }

    #[test]
    fn runtime_config_validation_rejects_invalid_values() {
        let mut cfg = RuntimeConfig::default();
        cfg.system1.act_threshold = f32::NAN;
        assert!(cfg.validate().is_err());

        let mut cfg = RuntimeConfig::default();
        cfg.system1.margin_threshold = 1.5;
        assert!(cfg.validate().is_err());

        let mut cfg = RuntimeConfig::default();
        cfg.cdp.port = 0;
        assert!(cfg.validate().is_err());

        let mut cfg = RuntimeConfig::default();
        cfg.cdp.max_nodes = 0;
        assert!(cfg.validate().is_err());

        let mut cfg = RuntimeConfig::default();
        cfg.cdp.rpc_timeout_ms = 0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn runtime_config_missing_file_returns_none_and_save_load_works() {
        let dir = std::env::temp_dir().join(format!(
            "gliderun-runtime-cfg-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        let path = dir.join("config.toml");
        assert_eq!(load_runtime_config(Some(&path)).expect("missing ok"), None);

        let mut cfg = RuntimeConfig::default();
        cfg.execution.speed = ActionSpeed::Deliberate;
        cfg.cdp.enabled = true;
        save_runtime_config(&cfg, Some(&path)).expect("save runtime config");
        let loaded = load_runtime_config(Some(&path))
            .expect("load runtime config")
            .expect("present");
        assert_eq!(loaded, cfg);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn speculation_config_defaults_roundtrip_and_validation() {
        let cfg = RuntimeConfig::from_toml("").expect("empty toml uses defaults");
        assert_eq!(cfg.speculation, SpeculationConfig::default());
        assert!(cfg.speculation.prefetch_on_speech_onset);
        assert!(cfg.speculation.mid_utterance_enabled);
        assert_eq!(cfg.speculation.partial_interval_ms, 320);
        assert_eq!(cfg.speculation.stability_debounce_ms, 180);
        assert!((cfg.speculation.min_margin - 0.22).abs() < f32::EPSILON);

        let raw = r#"
[speculation]
prefetch_on_speech_onset = false
mid_utterance_enabled = true
partial_interval_ms = 250
stability_debounce_ms = 120
min_margin = 0.30
"#;
        let parsed = RuntimeConfig::from_toml(raw).expect("valid speculation toml");
        assert!(!parsed.speculation.prefetch_on_speech_onset);
        assert!(parsed.speculation.mid_utterance_enabled);
        assert_eq!(parsed.speculation.partial_interval_ms, 250);
        assert_eq!(parsed.speculation.stability_debounce_ms, 120);
        assert!((parsed.speculation.min_margin - 0.30).abs() < f32::EPSILON);

        let mut bad = RuntimeConfig::default();
        bad.speculation.partial_interval_ms = 100;
        assert!(bad.validate().is_err());

        let mut bad = RuntimeConfig::default();
        bad.speculation.stability_debounce_ms = 1500;
        assert!(bad.validate().is_err());

        let mut bad = RuntimeConfig::default();
        bad.speculation.min_margin = 0.01;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn all_displays_mode_serde_default_and_variants() {
        let cfg = RuntimeConfig::default();
        assert_eq!(cfg.execution.all_displays_mode, AllDisplaysMode::Foveated);

        let parsed =
            RuntimeConfig::from_toml("[execution]\nall_displays_mode = \"full_per_monitor\"\n")
                .expect("parse full_per_monitor");
        assert_eq!(
            parsed.execution.all_displays_mode,
            AllDisplaysMode::FullPerMonitor
        );

        let stitched =
            RuntimeConfig::from_toml("[execution]\nall_displays_mode = \"stitched_composite\"\n")
                .expect("parse stitched_composite");
        assert_eq!(
            stitched.execution.all_displays_mode,
            AllDisplaysMode::StitchedComposite
        );
    }

    #[test]
    fn execution_max_turns_default_roundtrip_and_bounds() {
        let cfg = RuntimeConfig::default();
        assert_eq!(cfg.execution.max_turns, DEFAULT_MAX_TURNS);
        assert_eq!(cfg.execution.max_turns, 30);

        let parsed = RuntimeConfig::from_toml("[execution]\nmax_turns = 75\n")
            .expect("parse custom max_turns");
        assert_eq!(parsed.execution.max_turns, 75);

        assert!(RuntimeConfig::from_toml("[execution]\nmax_turns = 0\n").is_err());
        assert!(RuntimeConfig::from_toml("[execution]\nmax_turns = 201\n").is_err());
    }

    #[test]
    fn resolve_thinking_precedence_and_routing_profile_defaults() {
        let mut cfg = ProvidersConfig {
            thinking: Some(ThinkingLevel::Low),
            ..ProvidersConfig::default()
        };
        cfg.model_thinking
            .entry("codex".into())
            .or_default()
            .insert("o4-mini".into(), ThinkingLevel::High);

        assert_eq!(
            cfg.resolve_thinking("codex", Some("o4-mini")),
            Some(ThinkingLevel::High)
        );
        assert_eq!(
            cfg.resolve_thinking("codex", Some("other")),
            Some(ThinkingLevel::Low)
        );

        // `Default` entry is skipped in favor of provider/global fallback.
        cfg.model_thinking
            .entry("codex".into())
            .or_default()
            .insert("gpt-5".into(), ThinkingLevel::Default);
        assert_eq!(
            cfg.resolve_thinking("codex", Some("gpt-5")),
            Some(ThinkingLevel::Low)
        );

        let rt = RuntimeConfig::default();
        assert_eq!(rt.execution.routing_profile, RoutingProfile::Hybrid);
        assert!(rt.execution.progressive_perception);
    }

    #[test]
    fn voice_config_defaults_and_validates_bounds() {
        let parsed = RuntimeConfig::from_toml("").expect("empty config should parse");
        assert_eq!(parsed.voice.engagement_timeout_secs, 15);

        let too_low = "[voice]\nengagement_timeout_secs = 4\n";
        assert!(RuntimeConfig::from_toml(too_low).is_err());

        let too_high = "[voice]\nengagement_timeout_secs = 61\n";
        assert!(RuntimeConfig::from_toml(too_high).is_err());

        let valid_min = "[voice]\nengagement_timeout_secs = 5\n";
        assert_eq!(
            RuntimeConfig::from_toml(valid_min)
                .expect("5s should be valid")
                .voice
                .engagement_timeout_secs,
            5
        );
        let valid_max = "[voice]\nengagement_timeout_secs = 60\n";
        assert_eq!(
            RuntimeConfig::from_toml(valid_max)
                .expect("60s should be valid")
                .voice
                .engagement_timeout_secs,
            60
        );
    }

    #[test]
    fn normalize_language_code_accepts_valid_and_rejects_invalid() {
        assert_eq!(normalize_language_code("en").as_deref(), Some("en"));
        assert_eq!(normalize_language_code("MS").as_deref(), Some("ms"));
        assert_eq!(normalize_language_code("zh_CN").as_deref(), Some("zh-cn"));
        assert_eq!(
            normalize_language_code("  en-US  ").as_deref(),
            Some("en-us")
        );
        assert_eq!(normalize_language_code("auto"), None);
        assert_eq!(normalize_language_code(""), None);
        assert_eq!(normalize_language_code("en--"), None);
        assert_eq!(normalize_language_code("a-"), None);
        assert_eq!(normalize_language_code("en; ignore"), None);
        assert_eq!(normalize_language_code("en&x=1"), None);
    }

    #[test]
    fn voice_preferred_languages_normalizes_dedups_and_validates() {
        let cfg = RuntimeConfig::from_toml(
            "[voice]\npreferred_languages = [\"EN\", \"zh_CN\", \"en\", \"ms\"]\n",
        )
        .expect("valid ranked languages");
        assert_eq!(cfg.voice.preferred_languages, vec!["en", "zh-cn", "ms"]);
        assert_eq!(cfg.voice.primary_language(), Some("en"));

        let empty = RuntimeConfig::from_toml("[voice]\nengagement_timeout_secs = 15\n")
            .expect("backward compat without preferred_languages");
        assert!(empty.voice.preferred_languages.is_empty());
        assert_eq!(
            empty.voice.response_language_policy,
            ResponseLanguagePolicy::MatchUser
        );

        let too_many = "[voice]\npreferred_languages = [\"en\",\"ms\",\"id\",\"zh\",\"ja\",\"ko\",\"ar\",\"hi\",\"ta\",\"th\",\"vi\"]\n";
        assert!(matches!(
            RuntimeConfig::from_toml(too_many),
            Err(GlideError::InvalidInput(_))
        ));

        let invalid = "[voice]\npreferred_languages = [\"en&foo=1\"]\n";
        assert!(matches!(
            RuntimeConfig::from_toml(invalid),
            Err(GlideError::InvalidInput(_))
        ));
    }

    #[test]
    fn format_llm_language_directive_covers_empty_match_and_primary_only() {
        let mut vc = VoiceConfig::default();
        assert_eq!(vc.format_llm_language_directive(), None);

        vc.preferred_languages = vec!["en".into(), "ms".into()];
        let match_dir = vc.format_llm_language_directive().expect("match directive");
        assert!(match_dir.contains("1. English (en) [primary], 2. Malay (ms)"));
        assert!(match_dir.contains("default to English (en)"));

        vc.response_language_policy = ResponseLanguagePolicy::PrimaryOnly;
        let primary_dir = vc
            .format_llm_language_directive()
            .expect("primary directive");
        assert!(primary_dir.contains("Always respond in English (en)"));
    }
}
