//! Shared provider/voice configuration CRUD and model-fetching operations.
//!
//! Used by both the Tauri desktop app and the AXP `dev-server` so configuration
//! management and model discovery share a single implementation.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::config::{
    CustomProviderEntry, CustomVoiceConfig, ProviderApi, default_config_path,
    load_providers_config, resolve_secret, save_credential, save_providers_config, secret_present,
};
use crate::provider::{
    PlannerRegistry, ProviderSpec, ThinkingLevel, fetch_openai_models, normalize_models_base_url,
};
use gliderun_types::{GlideError, GlideResult};

/// Returns the default environment variable name for a built-in provider ID.
#[must_use]
pub fn builtin_default_api_key_env(id: &str) -> Option<&'static str> {
    match id.to_ascii_lowercase().as_str() {
        "openai" | "codex" => Some("OPENAI_API_KEY"),
        "openrouter" => Some("OPENROUTER_API_KEY"),
        "gemini" => Some("GEMINI_API_KEY"),
        "anthropic" => Some("ANTHROPIC_API_KEY"),
        _ => None,
    }
}

/// Parses a provider API identifier string into [`ProviderApi`].
pub fn parse_provider_api(api: &str) -> GlideResult<ProviderApi> {
    match api.trim().to_ascii_lowercase().as_str() {
        "codex" => Ok(ProviderApi::Codex),
        "openai_compatible" => Ok(ProviderApi::OpenaiCompatible),
        "gemini" => Ok(ProviderApi::Gemini),
        "anthropic" => Ok(ProviderApi::Anthropic),
        _ => Err(GlideError::InvalidInput(format!(
            "unsupported provider api: {api}"
        ))),
    }
}

/// Parses a thinking level string into [`ThinkingLevel`].
pub fn parse_thinking_level(level: &str) -> GlideResult<ThinkingLevel> {
    match level.trim().to_ascii_lowercase().as_str() {
        "off" => Ok(ThinkingLevel::Off),
        "minimal" => Ok(ThinkingLevel::Minimal),
        "low" => Ok(ThinkingLevel::Low),
        "medium" => Ok(ThinkingLevel::Medium),
        "high" => Ok(ThinkingLevel::High),
        "default" => Ok(ThinkingLevel::Default),
        _ => Err(GlideError::InvalidInput(format!(
            "invalid thinking level: {level}"
        ))),
    }
}

fn parse_optional_thinking_level(
    raw: Option<String>,
    existing: Option<ThinkingLevel>,
) -> GlideResult<Option<ThinkingLevel>> {
    match raw {
        None => Ok(existing),
        Some(value) => {
            let trimmed = value.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                parse_thinking_level(trimmed).map(Some)
            }
        }
    }
}

/// Detailed view of a configured or built-in provider.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfigDetail {
    pub entry: Option<CustomProviderEntry>,
    pub disabled: bool,
    pub has_saved_key: bool,
}

/// Reads the configured thinking-level override for a `(provider_id, model)` pair.
pub fn get_model_thinking(provider_id: &str, model: &str) -> GlideResult<Option<ThinkingLevel>> {
    get_model_thinking_at(None, provider_id, model)
}

/// Reads the configured thinking-level override for a `(provider_id, model)` pair
/// from an explicit `providers.toml` path (or the default path when `None`).
pub fn get_model_thinking_at(
    path: Option<&Path>,
    provider_id: &str,
    model: &str,
) -> GlideResult<Option<ThinkingLevel>> {
    let provider = provider_id.trim();
    let model = model.trim();
    if provider.is_empty() || model.is_empty() {
        return Ok(None);
    }
    let cfg = load_providers_config(path)?.unwrap_or_default();
    Ok(cfg
        .model_thinking
        .get(provider)
        .and_then(|models| models.get(model))
        .copied()
        .filter(|level| *level != ThinkingLevel::Default))
}

/// Persists (or removes, when `None` or `Default`) a thinking-level override
/// for `(provider_id, model)` in `providers.toml`.
pub fn set_model_thinking(
    provider_id: &str,
    model: &str,
    thinking: Option<ThinkingLevel>,
) -> GlideResult<()> {
    set_model_thinking_at(None, provider_id, model, thinking)
}

/// Persists (or removes, when `None` or `Default`) a thinking-level override
/// for `(provider_id, model)` at an explicit `providers.toml` path (or the
/// default path when `None`).
pub fn set_model_thinking_at(
    path: Option<&Path>,
    provider_id: &str,
    model: &str,
    thinking: Option<ThinkingLevel>,
) -> GlideResult<()> {
    let provider = provider_id.trim();
    let model = model.trim();
    if provider.is_empty() || model.is_empty() {
        return Err(GlideError::InvalidInput(
            "provider_id and model must not be empty".into(),
        ));
    }
    let mut cfg = load_providers_config(path)?.unwrap_or_default();
    match thinking {
        Some(level) if level != ThinkingLevel::Default => {
            cfg.model_thinking
                .entry(provider.to_string())
                .or_default()
                .insert(model.to_string(), level);
        }
        _ => {
            if let Some(models) = cfg.model_thinking.get_mut(provider) {
                models.remove(model);
                if models.is_empty() {
                    cfg.model_thinking.remove(provider);
                }
            }
        }
    }
    save_providers_config(&cfg, path)?;
    Ok(())
}

/// Loads the configuration detail for a provider ID.
pub fn get_provider_config_detail(id: &str) -> GlideResult<ProviderConfigDetail> {
    let trimmed_id = id.trim();
    if trimmed_id.is_empty() {
        return Err(GlideError::InvalidInput(
            "provider id must not be empty".into(),
        ));
    }
    let cfg = load_providers_config(None)?.unwrap_or_default();
    let entry = cfg.providers.get(trimmed_id).cloned();
    let disabled = cfg
        .disabled_providers
        .iter()
        .any(|d| d.eq_ignore_ascii_case(trimmed_id));
    let key_env = entry
        .as_ref()
        .and_then(|e| e.api_key_env.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| builtin_default_api_key_env(trimmed_id));
    let has_saved_key = key_env.is_some_and(secret_present)
        || (entry.is_none()
            && trimmed_id.eq_ignore_ascii_case("gemini")
            && secret_present("GOOGLE_API_KEY"));

    Ok(ProviderConfigDetail {
        entry,
        disabled,
        has_saved_key,
    })
}

/// Request payload for creating or updating a provider configuration.
#[derive(Debug, Clone, Deserialize)]
pub struct SaveProviderRequest {
    pub id: String,
    pub api: String,
    pub endpoint_url: Option<String>,
    pub default_model: Option<String>,
    pub api_key_env: Option<String>,
    pub api_key: Option<String>,
    pub clear_key: Option<bool>,
    pub binary_path: Option<String>,
    pub codex_home: Option<String>,
    pub thinking: Option<String>,
}

/// Inserts or updates a provider configuration and optionally updates its credential.
pub fn upsert_provider_config(req: SaveProviderRequest) -> GlideResult<String> {
    let trimmed_id = req.id.trim().to_string();
    if trimmed_id.is_empty() {
        return Err(GlideError::InvalidInput(
            "provider id must not be empty".into(),
        ));
    }
    let parsed_api = parse_provider_api(&req.api)?;
    let mut cfg = load_providers_config(None)?.unwrap_or_default();
    let existing = cfg.providers.get(&trimmed_id).cloned();

    let clean_opt = |opt: Option<String>| {
        opt.and_then(|s| {
            let t = s.trim().to_string();
            if t.is_empty() { None } else { Some(t) }
        })
    };

    let api_key_env = clean_opt(req.api_key_env);
    let binary_path = clean_opt(req.binary_path);
    let codex_home = clean_opt(req.codex_home);
    let parsed_thinking =
        parse_optional_thinking_level(req.thinking, existing.as_ref().and_then(|e| e.thinking))?;

    let resolved_endpoint = req.endpoint_url.unwrap_or_default().trim().to_string();
    let mut resolved_model = req.default_model.unwrap_or_default().trim().to_string();
    if resolved_model.is_empty() && parsed_api == ProviderApi::Codex {
        resolved_model = existing
            .as_ref()
            .map(|e| e.default_model.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "default".to_string());
    }

    let entry = CustomProviderEntry {
        api: parsed_api,
        endpoint_url: resolved_endpoint,
        default_model: resolved_model,
        api_key_env: api_key_env.clone(),
        thinking: parsed_thinking,
        binary_path,
        codex_home,
    };

    cfg.disabled_providers
        .retain(|d| !d.eq_ignore_ascii_case(&trimmed_id));
    cfg.providers.insert(trimmed_id.clone(), entry);
    cfg.validate()?;

    if req.clear_key == Some(true) {
        for env_name in clear_key_env_names(&trimmed_id, api_key_env.as_deref()) {
            save_credential(env_name, "", None)?;
        }
    } else if let Some(secret) = req
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let env_name = api_key_env.as_deref().ok_or_else(|| {
            GlideError::InvalidInput("API Key Env Var is required to store a secret.".into())
        })?;
        save_credential(env_name, secret, None)?;
    }

    save_providers_config(&cfg, None)?;
    Ok(trimmed_id)
}

/// Returns the environment variable names whose stored credentials should be cleared
/// when `clear_key` is requested for `provider_id`.
pub fn clear_key_env_names<'a>(provider_id: &str, api_key_env: Option<&'a str>) -> Vec<&'a str> {
    let mut names = Vec::new();
    if let Some(env_name) = api_key_env {
        names.push(env_name);
    } else if let Some(default_env) = builtin_default_api_key_env(provider_id) {
        names.push(default_env);
    }
    if provider_id.eq_ignore_ascii_case("gemini") && !names.contains(&"GOOGLE_API_KEY") {
        names.push("GOOGLE_API_KEY");
    }
    names
}

/// Deletes a custom provider configuration by ID.
pub fn delete_provider_config(id: &str) -> GlideResult<String> {
    let trimmed_id = id.trim().to_string();
    if trimmed_id.is_empty() {
        return Err(GlideError::InvalidInput(
            "provider id must not be empty".into(),
        ));
    }
    let mut cfg = load_providers_config(None)?.unwrap_or_default();
    cfg.providers.remove(&trimmed_id);
    cfg.disabled_providers
        .retain(|d| !d.eq_ignore_ascii_case(&trimmed_id));
    save_providers_config(&cfg, None)?;
    Ok(trimmed_id)
}

/// Enables or disables a provider by ID.
pub fn set_provider_disabled(id: &str, disabled: bool) -> GlideResult<()> {
    let trimmed_id = id.trim().to_string();
    if trimmed_id.is_empty() {
        return Err(GlideError::InvalidInput(
            "provider id must not be empty".into(),
        ));
    }
    let mut cfg = load_providers_config(None)?.unwrap_or_default();
    cfg.disabled_providers
        .retain(|d| !d.eq_ignore_ascii_case(&trimmed_id));
    if disabled {
        cfg.disabled_providers.push(trimmed_id);
    }
    save_providers_config(&cfg, None)?;
    Ok(())
}

/// Inserts or updates a voice provider configuration and optionally stores its credential.
pub fn upsert_voice_provider(
    id: String,
    endpoint: String,
    tts_model: String,
    stt_model: String,
    default_voice: String,
    api_key_env: Option<String>,
    api_key: Option<String>,
) -> GlideResult<String> {
    let trimmed_id = id.trim().to_string();
    if trimmed_id.is_empty() {
        return Err(GlideError::InvalidInput(
            "provider id must not be empty".into(),
        ));
    }
    let trimmed_endpoint = endpoint.trim().to_string();
    if trimmed_endpoint.is_empty() {
        return Err(GlideError::InvalidInput(
            "endpoint must not be empty".into(),
        ));
    }
    let api_key_env = api_key_env.and_then(|s| {
        let t = s.trim().to_string();
        if t.is_empty() { None } else { Some(t) }
    });
    if api_key.as_deref().is_some_and(|s| !s.trim().is_empty()) && api_key_env.is_none() {
        return Err(GlideError::InvalidInput(
            "API Key Env Var is required to store a secret.".into(),
        ));
    }

    let cfg_path = default_config_path();
    let mut cfg = load_providers_config(cfg_path.as_deref())?.unwrap_or_default();
    let entry = CustomVoiceConfig {
        id: trimmed_id.clone(),
        endpoint: trimmed_endpoint,
        tts_model: tts_model.trim().to_string(),
        stt_model: stt_model.trim().to_string(),
        default_voice: default_voice.trim().to_string(),
        api_key_env: api_key_env.clone(),
        enabled: true,
    };
    if let Some(existing) = cfg.voice_providers.iter_mut().find(|v| v.id == trimmed_id) {
        *existing = entry;
    } else {
        cfg.voice_providers.push(entry);
    }
    save_providers_config(&cfg, cfg_path.as_deref())?;
    if let (Some(env_name), Some(secret)) = (api_key_env, api_key)
        && !secret.trim().is_empty()
    {
        save_credential(&env_name, secret.trim(), None)?;
    }
    Ok(trimmed_id)
}

/// Stores or clears a credential in the local credentials store.
pub fn set_or_clear_credential(env_name: &str, secret: &str) -> GlideResult<()> {
    save_credential(env_name.trim(), secret, None).map(|_| ())
}

/// Aggregated local voice model and engine availability snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VoiceSetupStatus {
    pub vad_installed: bool,
    pub vad_path: Option<String>,
    pub whisper_installed: bool,
    pub whisper_dir: Option<String>,
    pub smart_turn: crate::smart_turn_install::SmartTurnStatus,
    pub tts_installed: bool,
    pub tts_compiled: bool,
    pub tts_model_path: Option<String>,
    pub engines: Vec<crate::voice::VoiceStatus>,
}

/// Returns local VAD, Whisper, Smart Turn v3, TTS, and voice engine status.
pub fn get_voice_setup_status() -> VoiceSetupStatus {
    let cfg = load_providers_config(None).ok().flatten();
    let reg = crate::voice::VoiceRegistry::with_defaults_and_config(cfg.as_ref());
    let vad_path = crate::vad_install::default_vad_model_path().map(|p| p.display().to_string());
    let whisper_dir =
        crate::whisper_install::default_whisper_models_dir().map(|p| p.display().to_string());
    let tts = crate::tts_install::tts_status();
    VoiceSetupStatus {
        vad_installed: vad_path.is_some(),
        vad_path,
        whisper_installed: whisper_dir.is_some(),
        whisper_dir,
        smart_turn: crate::smart_turn_install::smart_turn_status(),
        tts_installed: tts.installed,
        tts_compiled: tts.compiled,
        tts_model_path: tts.model_path,
        engines: reg.statuses(),
    }
}

/// Downloads and installs a local model bundle by canonical kind
/// (`"ocr"`, `"vad"`, `"whisper"`, `"smart_turn"`, or `"tts"`).
pub async fn install_model_by_kind(
    kind: &str,
    model: Option<&str>,
    dir: Option<&std::path::Path>,
) -> GlideResult<PathBuf> {
    match kind.trim() {
        "ocr" => crate::ocr_install::install_tiny_ocr_models(dir).await,
        "vad" => crate::vad_install::install_vad_model(dir).await,
        "whisper" => {
            let variant = crate::whisper_install::WhisperModelKind::from_str_loose(
                model.unwrap_or("base.en-q6"),
            );
            crate::whisper_install::install_whisper_model(variant, dir).await
        }
        "smart_turn" => crate::smart_turn_install::install_smart_turn(dir).await,
        "tts" => {
            let variant = model
                .and_then(crate::tts_install::TtsModelKind::from_str_loose)
                .unwrap_or(crate::tts_install::TtsModelKind::Kokoro82m);
            crate::tts_install::install_tts_models(variant, dir, |_, _, _| {}).await
        }
        other => Err(GlideError::InvalidInput(format!(
            "invalid model kind `{other}` (expected ocr, vad, whisper, smart_turn, or tts)"
        ))),
    }
}

fn codex_models_from_cache(codex_home: Option<&str>) -> Option<Vec<String>> {
    let home = codex_home
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("CODEX_HOME")
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        })
        .or_else(|| {
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(std::path::PathBuf::from)
                .map(|h| h.join(".codex"))
        })?;
    let cache_path = home.join("models_cache.json");
    let raw = std::fs::read_to_string(cache_path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let models = json.get("models")?.as_array()?;
    let mut out = Vec::new();
    for item in models {
        if let Some(slug) = item
            .get("slug")
            .or_else(|| item.get("id"))
            .and_then(|v| v.as_str())
        {
            let trimmed = slug.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        } else if let Some(s) = item.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_string());
            }
        }
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Fetches available model IDs for a provider, handling both HTTP endpoints and CLI providers.
pub async fn fetch_provider_models(
    provider_id: &str,
    endpoint: Option<&str>,
    api_key_env: Option<&str>,
) -> GlideResult<Vec<String>> {
    fetch_provider_models_with_api(provider_id, endpoint, api_key_env, None).await
}

/// Fetches available model IDs for a provider with an optional API dialect override.
pub async fn fetch_provider_models_with_api(
    provider_id: &str,
    endpoint: Option<&str>,
    api_key_env: Option<&str>,
    api_override: Option<&str>,
) -> GlideResult<Vec<String>> {
    let trimmed_id = provider_id.trim();
    if trimmed_id.is_empty() {
        return Err(GlideError::InvalidInput(
            "provider id must not be empty".into(),
        ));
    }

    let cfg = load_providers_config(None)?.unwrap_or_default();
    let entry = cfg.providers.get(trimmed_id);

    let is_codex = match api_override.map(str::trim).filter(|a| !a.is_empty()) {
        Some(a) => a.eq_ignore_ascii_case("codex"),
        None => {
            trimmed_id.eq_ignore_ascii_case("codex")
                || entry.is_some_and(|e| e.api == ProviderApi::Codex)
        }
    };
    if is_codex && endpoint.is_none_or(|s| s.trim().is_empty()) {
        let codex_home = entry.and_then(|e| e.codex_home.as_deref());
        return Ok(codex_models_from_cache(codex_home).unwrap_or_else(|| {
            vec![
                "gpt-5.4".to_string(),
                "gpt-5.3-codex".to_string(),
                "o4-mini".to_string(),
            ]
        }));
    }

    let planner_models = PlannerRegistry::load_default().ok().and_then(|reg| {
        ProviderSpec::parse(trimmed_id)
            .ok()
            .and_then(|spec| reg.resolve(&spec).ok())
            .and_then(|(planner, _)| planner.models_endpoint())
    });

    let resolved_endpoint = endpoint
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            entry
                .map(|e| e.endpoint_url.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| {
            planner_models
                .as_ref()
                .map(|(ep, _)| ep.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| match trimmed_id {
            "openai" => Some("https://api.openai.com/v1".to_string()),
            "openrouter" => Some("https://openrouter.ai/api/v1".to_string()),
            "gemini" => Some("https://generativelanguage.googleapis.com".to_string()),
            "anthropic" => Some("https://api.anthropic.com".to_string()),
            "ollama" => Some("http://127.0.0.1:11434/v1".to_string()),
            "blazr" => Some("http://127.0.0.1:8080/v1".to_string()),
            _ => None,
        })
        .ok_or_else(|| {
            GlideError::Provider(format!(
                "no models endpoint known for provider '{trimmed_id}'"
            ))
        })?;

    let resolved_env = api_key_env
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or_else(|| {
            entry
                .and_then(|e| e.api_key_env.as_deref())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
        })
        .or_else(|| {
            planner_models
                .and_then(|(_, env)| env)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| match trimmed_id {
            "openai" => Some("OPENAI_API_KEY".to_string()),
            "openrouter" => Some("OPENROUTER_API_KEY".to_string()),
            "gemini" => Some("GEMINI_API_KEY".to_string()),
            "anthropic" => Some("ANTHROPIC_API_KEY".to_string()),
            _ => None,
        });

    let (is_gemini, is_anthropic) =
        resolve_provider_api_flags(trimmed_id, entry.map(|e| e.api), api_override);

    let mut api_key = resolved_env.as_deref().and_then(resolve_secret);
    if is_gemini && api_key.is_none() {
        api_key = resolve_secret("GOOGLE_API_KEY");
    }

    if is_gemini {
        let url = build_gemini_models_url(&resolved_endpoint);
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .map_err(|e| GlideError::Provider(format!("http client init failed: {e}")))?;
        let mut req = client.get(&url);
        if let Some(key) = api_key.as_deref() {
            req = req.header("x-goog-api-key", key);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| GlideError::Provider(format!("gemini models request failed: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(GlideError::Provider(format!(
                "gemini models returned {status}: {body}"
            )));
        }
        let json: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| GlideError::Provider(format!("invalid gemini models json: {e}")))?;
        let mut ids: Vec<String> = json
            .get("models")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|m| m.get("name").and_then(|n| n.as_str()))
            .map(|n| n.strip_prefix("models/").unwrap_or(n).trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        ids.sort();
        ids.dedup();
        return Ok(ids);
    }

    if is_anthropic {
        let base = normalize_models_base_url(&resolved_endpoint);
        let base = base.trim_end_matches('/');
        let url = if base.ends_with("/v1") {
            format!("{base}/models")
        } else {
            format!("{base}/v1/models")
        };
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .map_err(|e| GlideError::Provider(format!("http client init failed: {e}")))?;
        let mut req = client.get(&url).header("anthropic-version", "2023-06-01");
        if let Some(key) = api_key.as_deref() {
            req = req.header("x-api-key", key);
        }
        let resp = req
            .send()
            .await
            .map_err(|e| GlideError::Provider(format!("anthropic models request failed: {e}")))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(GlideError::Provider(format!(
                "anthropic models returned {status}: {body}"
            )));
        }
        let json: serde_json::Value = resp
            .json()
            .await
            .map_err(|e| GlideError::Provider(format!("invalid anthropic models json: {e}")))?;
        let mut ids: Vec<String> = json
            .get("data")
            .and_then(|v| v.as_array())
            .into_iter()
            .flatten()
            .filter_map(|m| m.get("id").and_then(|n| n.as_str()))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        ids.sort();
        ids.dedup();
        return Ok(ids);
    }

    fetch_openai_models(&resolved_endpoint, api_key.as_deref()).await
}

fn resolve_provider_api_flags(
    trimmed_id: &str,
    entry_api: Option<ProviderApi>,
    api_override: Option<&str>,
) -> (bool, bool) {
    match api_override.map(str::trim).filter(|a| !a.is_empty()) {
        Some(a) if a.eq_ignore_ascii_case("gemini") => (true, false),
        Some(a) if a.eq_ignore_ascii_case("anthropic") => (false, true),
        Some(a)
            if a.eq_ignore_ascii_case("openai_compatible")
                || a.eq_ignore_ascii_case("openai")
                || a.eq_ignore_ascii_case("codex") =>
        {
            (false, false)
        }
        _ => (
            trimmed_id.eq_ignore_ascii_case("gemini") || entry_api == Some(ProviderApi::Gemini),
            trimmed_id.eq_ignore_ascii_case("anthropic")
                || entry_api == Some(ProviderApi::Anthropic),
        ),
    }
}

fn build_gemini_models_url(endpoint: &str) -> String {
    let base = endpoint.trim_end_matches('/');
    if base.ends_with("/v1beta/models") || base.ends_with("/v1/models") {
        base.to_string()
    } else if base.ends_with("/v1beta") || base.ends_with("/v1") {
        format!("{base}/models")
    } else {
        format!("{base}/v1beta/models")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clear_key_env_names_clears_builtin_and_gemini_google_key() {
        assert_eq!(
            clear_key_env_names("gemini", None),
            vec!["GEMINI_API_KEY", "GOOGLE_API_KEY"]
        );
        assert_eq!(clear_key_env_names("openai", None), vec!["OPENAI_API_KEY"]);
        assert_eq!(
            clear_key_env_names("custom", Some("CUSTOM_KEY")),
            vec!["CUSTOM_KEY"]
        );
    }

    #[test]
    fn builtin_default_api_key_env_maps_known_providers() {
        assert_eq!(
            builtin_default_api_key_env("openai"),
            Some("OPENAI_API_KEY")
        );
        assert_eq!(builtin_default_api_key_env("Codex"), Some("OPENAI_API_KEY"));
        assert_eq!(
            builtin_default_api_key_env("openrouter"),
            Some("OPENROUTER_API_KEY")
        );
        assert_eq!(
            builtin_default_api_key_env("gemini"),
            Some("GEMINI_API_KEY")
        );
        assert_eq!(
            builtin_default_api_key_env("anthropic"),
            Some("ANTHROPIC_API_KEY")
        );
        assert_eq!(builtin_default_api_key_env("ollama"), None);
    }

    #[test]
    fn parse_provider_api_accepts_known_and_rejects_unknown() {
        assert_eq!(parse_provider_api("codex").ok(), Some(ProviderApi::Codex));
        assert_eq!(
            parse_provider_api(" OpenAI_Compatible ").ok(),
            Some(ProviderApi::OpenaiCompatible)
        );
        assert_eq!(parse_provider_api("gemini").ok(), Some(ProviderApi::Gemini));
        assert_eq!(
            parse_provider_api("anthropic").ok(),
            Some(ProviderApi::Anthropic)
        );
        assert!(parse_provider_api("unknown").is_err());
    }

    #[test]
    fn parse_thinking_level_accepts_known_and_rejects_unknown() {
        assert_eq!(parse_thinking_level("off").ok(), Some(ThinkingLevel::Off));
        assert_eq!(
            parse_thinking_level("MINIMAL").ok(),
            Some(ThinkingLevel::Minimal)
        );
        assert_eq!(parse_thinking_level("low").ok(), Some(ThinkingLevel::Low));
        assert_eq!(
            parse_thinking_level("medium").ok(),
            Some(ThinkingLevel::Medium)
        );
        assert_eq!(parse_thinking_level("high").ok(), Some(ThinkingLevel::High));
        assert_eq!(
            parse_thinking_level("default").ok(),
            Some(ThinkingLevel::Default)
        );
        assert!(parse_thinking_level("extreme").is_err());
    }

    #[test]
    fn gemini_models_url_avoids_duplicate_v1beta_models() {
        assert_eq!(
            build_gemini_models_url("https://generativelanguage.googleapis.com/v1beta/models"),
            "https://generativelanguage.googleapis.com/v1beta/models"
        );
        assert_eq!(
            build_gemini_models_url("https://generativelanguage.googleapis.com/v1beta/models/"),
            "https://generativelanguage.googleapis.com/v1beta/models"
        );
        assert_eq!(
            build_gemini_models_url("https://generativelanguage.googleapis.com/v1beta"),
            "https://generativelanguage.googleapis.com/v1beta/models"
        );
        assert_eq!(
            build_gemini_models_url("https://generativelanguage.googleapis.com"),
            "https://generativelanguage.googleapis.com/v1beta/models"
        );
    }

    #[test]
    fn api_override_routes_gemini_anthropic_and_openai_compatible() {
        assert_eq!(
            resolve_provider_api_flags("custom", None, Some("gemini")),
            (true, false)
        );
        assert_eq!(
            resolve_provider_api_flags("custom", None, Some("anthropic")),
            (false, true)
        );
        assert_eq!(
            resolve_provider_api_flags(
                "gemini",
                Some(ProviderApi::Gemini),
                Some("openai_compatible")
            ),
            (false, false)
        );
        assert_eq!(
            resolve_provider_api_flags("anthropic", Some(ProviderApi::Anthropic), Some("openai")),
            (false, false)
        );
        assert_eq!(
            resolve_provider_api_flags("gemini", None, None),
            (true, false)
        );
    }

    #[tokio::test]
    async fn voice_setup_status_and_invalid_model_kind_work() {
        let status = get_voice_setup_status();
        assert!(!status.smart_turn.default_path.is_empty());
        let err = install_model_by_kind("unknown_kind", None, None)
            .await
            .expect_err("unknown kind must error");
        assert!(matches!(err, GlideError::InvalidInput(_)));
    }

    #[test]
    fn model_thinking_roundtrip_and_prune() {
        let dir = std::env::temp_dir().join(format!(
            "gliderun-model-thinking-test-{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let cfg_path = dir.join("providers.toml");
        let _ = std::fs::remove_file(&cfg_path);

        assert_eq!(
            get_model_thinking_at(Some(&cfg_path), "codex", "o4-mini").unwrap(),
            None
        );
        set_model_thinking_at(
            Some(&cfg_path),
            "codex",
            "o4-mini",
            Some(ThinkingLevel::High),
        )
        .unwrap();
        assert_eq!(
            get_model_thinking_at(Some(&cfg_path), "codex", "o4-mini").unwrap(),
            Some(ThinkingLevel::High)
        );

        set_model_thinking_at(
            Some(&cfg_path),
            "codex",
            "o4-mini",
            Some(ThinkingLevel::Default),
        )
        .unwrap();
        assert_eq!(
            get_model_thinking_at(Some(&cfg_path), "codex", "o4-mini").unwrap(),
            None
        );
        let cfg = load_providers_config(Some(&cfg_path))
            .unwrap()
            .unwrap_or_default();
        assert!(cfg.model_thinking.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
