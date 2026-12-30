//! Pluggable voice input harness (`VoiceProvider` trait + `VoiceRegistry`).
//!
//! Ships with a loopback `whisper-http` adapter by default and optionally
//! embeds `axp-cu-plugin-voice` (`voxr`) when the `plugin-voice` Cargo feature
//! is enabled. Callers can register additional STT/voice providers at runtime.

use std::sync::{Arc, LazyLock};
use std::time::Duration;

use axp_cu::BoxFuture;
use base64::Engine;
use serde::{Deserialize, Serialize};

use gliderun_types::{GlideError, GlideResult};

/// Input parameters for transcribing an audio file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeRequest {
    pub audio_path: String,
    pub model_dir: Option<String>,
    pub language: Option<String>,
    #[serde(default)]
    pub preferred_languages: Vec<String>,
}

/// Resolves the effective single STT language hint from an explicit per-request override
/// and the user's ranked `preferred_languages`.
///
/// Treats `None`, empty/whitespace, and `"auto"` (case-insensitive) as no explicit override.
/// When no explicit override is set, returns the single preferred language if `preferred.len() == 1`,
/// or `None` when empty or 2+ languages are configured.
#[must_use]
pub fn effective_stt_language(language: Option<&str>, preferred: &[String]) -> Option<String> {
    if let Some(raw) = language.map(str::trim).filter(|s| !s.is_empty())
        && !raw.eq_ignore_ascii_case("auto")
    {
        return crate::config::normalize_language_code(raw);
    }
    if preferred.len() == 1 {
        return crate::config::normalize_language_code(&preferred[0]);
    }
    None
}

/// Default logit bias applied to the #1 primary language when Whisper runs
/// constrained detection over 2+ ranked candidate languages.
pub const DEFAULT_PRIMARY_LANGUAGE_BIAS: f32 = 1.0;

/// Detailed output returned by local in-process Whisper transcription.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalTranscribeOutput {
    pub text: String,
    pub detected_language: Option<String>,
}

/// Normalizes a language tag to a lowercase Whisper primary ISO subtag
/// (e.g. `"en-US"` -> `"en"`, `"zh_CN"` -> `"zh"`, `"ms"` -> `"ms"`, `"auto"` -> `None`).
#[must_use]
pub fn to_whisper_language_code(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    let normalized = crate::config::normalize_language_code(trimmed)?;
    let primary = normalized.split('-').next().unwrap_or(&normalized);
    if primary.is_empty() {
        None
    } else {
        Some(primary.to_string())
    }
}

/// Maps ranked `preferred_languages` to lowercase Whisper primary ISO codes,
/// deduplicating while preserving rank order.
#[must_use]
pub fn resolve_whisper_allowed_languages(preferred_languages: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(preferred_languages.len());
    for raw in preferred_languages {
        if let Some(code) = to_whisper_language_code(raw)
            && !out.contains(&code)
        {
            out.push(code);
        }
    }
    out
}

#[cfg(any(feature = "plugin-voice", test))]
fn apply_axp_voice_language_params(
    args: &mut serde_json::Value,
    language: Option<&str>,
    preferred_languages: &[String],
) {
    let explicit = language.and_then(to_whisper_language_code);
    if let Some(code) = explicit {
        args["language"] = serde_json::Value::String(code);
        return;
    }
    let allowed = resolve_whisper_allowed_languages(preferred_languages);
    if allowed.len() == 1 {
        args["language"] = serde_json::Value::String(allowed[0].clone());
    } else if allowed.len() >= 2 {
        args["allowed_languages"] = serde_json::json!(allowed);
        args["primary_language_bias"] = serde_json::json!(DEFAULT_PRIMARY_LANGUAGE_BIAS);
    }
}

fn build_gemini_transcribe_prompt(
    language: Option<&str>,
    preferred_languages: &[String],
) -> String {
    let explicit = language
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .and_then(crate::config::normalize_language_code);
    if let Some(lang) = explicit {
        return format!(
            "Transcribe this spoken command for Gliderun verbatim in language `{lang}`. Return ONLY the transcript text, no quotes or commentary."
        );
    }
    if preferred_languages.len() >= 2 {
        let list: Vec<String> = preferred_languages
            .iter()
            .filter_map(|c| crate::config::normalize_language_code(c))
            .enumerate()
            .map(|(i, code)| {
                let label = format!("{} ({code})", crate::config::language_display_name(&code));
                if i == 0 {
                    format!("{}. {label} [primary]", i + 1)
                } else {
                    format!("{}. {label}", i + 1)
                }
            })
            .collect();
        if !list.is_empty() {
            return format!(
                "Transcribe this spoken command for Gliderun verbatim. The speaker only uses these languages (in priority order): {}. Prefer the primary language when ambiguous. Return ONLY the transcript text, no quotes or commentary.",
                list.join(", ")
            );
        }
    }
    if let Some(lang) = effective_stt_language(language, preferred_languages) {
        return format!(
            "Transcribe this spoken command for Gliderun verbatim in language `{lang}`. Return ONLY the transcript text, no quotes or commentary."
        );
    }
    "Transcribe this spoken command for Gliderun verbatim. Return ONLY the transcript text, no quotes or commentary.".to_string()
}

/// Output produced by a [`VoiceProvider`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscribeResult {
    pub engine: String,
    pub text: String,
    pub raw: serde_json::Value,
}

fn default_true() -> bool {
    true
}

/// Metadata describing an available TTS voice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceInfo {
    pub id: String,
    pub language: String,
    pub display_name: String,
}

/// Detailed output returned by [`VoiceProvider::speak_detailed`].
#[derive(Debug, Clone)]
pub struct SpeakAudioOutput {
    pub wav_bytes: Vec<u8>,
    pub speed_applied: bool,
    pub engine: String,
}

/// Availability status for a registered voice engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceStatus {
    pub id: String,
    pub available: bool,
    pub detail: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail_hint: Option<String>,
    #[serde(default)]
    pub supports_tts: bool,
    #[serde(default = "default_true")]
    pub supports_stt: bool,
}

/// Optional parameters for text-to-speech synthesis.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeakOptions {
    pub voice: Option<String>,
    pub style: Option<String>,
    pub speed: Option<f32>,
    #[serde(default)]
    pub engine: Option<String>,
}

/// Extensible voice/STT provider trait.
pub trait VoiceProvider: Send + Sync {
    /// Canonical engine identifier (e.g. `"axp-voice"`, `"whisper-http"`).
    fn id(&self) -> &str;

    /// Reports availability and configuration details.
    fn status(&self) -> VoiceStatus;

    /// Whether this provider supports speech-to-text (`transcribe`).
    fn supports_stt(&self) -> bool {
        true
    }

    /// Whether this provider supports text-to-speech (`speak` / `speak_with_options`).
    fn supports_tts(&self) -> bool {
        false
    }

    /// Lists voices supported by this provider.
    fn list_voices<'a>(&'a self) -> BoxFuture<'a, GlideResult<Vec<VoiceInfo>>> {
        Box::pin(async move { Ok(Vec::new()) })
    }

    /// Transcribes an audio file into text.
    fn transcribe<'a>(
        &'a self,
        req: &'a TranscribeRequest,
    ) -> BoxFuture<'a, GlideResult<TranscribeResult>>;

    /// Optional audio file inspection (duration, sample rate, quality metrics).
    fn inspect_audio<'a>(
        &'a self,
        _path: &'a str,
    ) -> BoxFuture<'a, GlideResult<serde_json::Value>> {
        let id = self.id().to_string();
        Box::pin(async move {
            Err(GlideError::InvalidInput(format!(
                "voice engine `{id}` does not support audio inspection"
            )))
        })
    }

    /// Optional text-to-speech synthesis writing a WAV file to `output_path`.
    fn speak<'a>(
        &'a self,
        _text: &'a str,
        _voice_name: Option<&'a str>,
        _output_path: &'a str,
    ) -> BoxFuture<'a, GlideResult<String>> {
        let id = self.id().to_string();
        Box::pin(async move {
            Err(GlideError::InvalidInput(format!(
                "voice engine `{id}` does not support text-to-speech"
            )))
        })
    }

    /// Optional text-to-speech synthesis returning WAV audio bytes.
    fn speak_with_options<'a>(
        &'a self,
        text: &'a str,
        opts: &'a SpeakOptions,
    ) -> BoxFuture<'a, GlideResult<Vec<u8>>> {
        let voice = opts.voice.as_deref();
        Box::pin(async move {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let tmp_path = std::env::temp_dir()
                .join(format!("gliderun-tts-{}-{nanos}.wav", std::process::id()));
            let tmp_str = tmp_path.to_string_lossy().into_owned();
            let out_path = self.speak(text, voice, &tmp_str).await?;
            let read_res = tokio::fs::read(&out_path).await;
            let _ = tokio::fs::remove_file(&out_path).await;
            let bytes = read_res.map_err(|err| {
                GlideError::InvalidInput(format!(
                    "failed to read synthesized WAV `{out_path}`: {err}"
                ))
            })?;
            Ok(bytes)
        })
    }

    /// Optional text-to-speech synthesis returning WAV audio plus engine/speed metadata.
    fn speak_detailed<'a>(
        &'a self,
        text: &'a str,
        opts: &'a SpeakOptions,
    ) -> BoxFuture<'a, GlideResult<SpeakAudioOutput>> {
        let engine = self.id().to_string();
        Box::pin(async move {
            let wav_bytes = self.speak_with_options(text, opts).await?;
            Ok(SpeakAudioOutput {
                wav_bytes,
                speed_applied: false,
                engine,
            })
        })
    }
}

/// Dynamic registry of [`VoiceProvider`] implementations.
#[derive(Default)]
pub struct VoiceRegistry {
    providers: Vec<Arc<dyn VoiceProvider>>,
}

impl VoiceRegistry {
    /// Creates an empty voice registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a registry populated with built-in voice adapters and any custom
    /// OpenAI-compatible voice providers configured in `providers.toml`.
    pub fn with_defaults() -> Self {
        let cfg = crate::config::load_providers_config(None).ok().flatten();
        Self::with_defaults_and_config(cfg.as_ref())
    }

    /// Creates a registry populated with built-in voice adapters plus `cfg.voice_providers`.
    pub fn with_defaults_and_config(cfg: Option<&crate::config::ProvidersConfig>) -> Self {
        let mut reg = Self::new();
        #[cfg(feature = "plugin-voice")]
        reg.register(Arc::new(AxpVoicePluginProvider::new()));
        #[cfg(any(
            feature = "plugin-voice-tts",
            feature = "plugin-voice-kokoro",
            feature = "plugin-voice-voxcpm"
        ))]
        reg.register(Arc::new(AxpTtsProvider::new()));
        reg.register(Arc::new(WhisperHttpVoiceProvider::loopback()));
        reg.register(Arc::new(GeminiVoiceProvider::new()));
        if let Some(cfg) = cfg {
            for vp in &cfg.voice_providers {
                if vp.enabled && !vp.id.trim().is_empty() && !vp.endpoint.trim().is_empty() {
                    reg.register(Arc::new(OpenAiCompatibleVoiceProvider::new(
                        vp.id.clone(),
                        vp.endpoint.clone(),
                        if vp.tts_model.is_empty() {
                            "tts-1".to_string()
                        } else {
                            vp.tts_model.clone()
                        },
                        if vp.stt_model.is_empty() {
                            "whisper-1".to_string()
                        } else {
                            vp.stt_model.clone()
                        },
                        if vp.default_voice.is_empty() {
                            "alloy".to_string()
                        } else {
                            vp.default_voice.clone()
                        },
                        vp.api_key_env.clone(),
                    )));
                }
            }
        }
        reg
    }

    /// Registers a voice provider (replaces any existing provider with the same `id`).
    pub fn register(&mut self, provider: Arc<dyn VoiceProvider>) {
        self.providers.retain(|p| p.id() != provider.id());
        self.providers.push(provider);
    }

    /// Looks up a registered voice provider by `id`.
    pub fn get(&self, id: &str) -> GlideResult<Arc<dyn VoiceProvider>> {
        self.providers
            .iter()
            .find(|p| p.id().eq_ignore_ascii_case(id))
            .cloned()
            .ok_or_else(|| {
                let known: Vec<&str> = self.providers.iter().map(|p| p.id()).collect();
                GlideError::InvalidInput(format!(
                    "unknown voice engine `{id}`; registered engines: {}",
                    known.join(", ")
                ))
            })
    }

    /// Returns the first available voice engine in local-first priority order
    /// (`axp-voice` -> `whisper-http` -> `gemini-voice`).
    pub fn default_engine(&self) -> GlideResult<Arc<dyn VoiceProvider>> {
        self.providers
            .iter()
            .find(|p| p.status().available)
            .or_else(|| self.providers.first())
            .cloned()
            .ok_or_else(|| GlideError::InvalidInput("no voice engines registered".into()))
    }

    /// Returns the first available STT-capable voice engine.
    pub fn default_stt_engine(&self) -> Option<Arc<dyn VoiceProvider>> {
        self.providers
            .iter()
            .find(|p| p.supports_stt() && p.status().available)
            .cloned()
    }

    /// Returns the first available TTS-capable voice engine.
    pub fn default_tts_engine(&self) -> Option<Arc<dyn VoiceProvider>> {
        self.providers
            .iter()
            .find(|p| p.supports_tts() && p.status().available)
            .cloned()
    }

    /// Lists status for all registered voice engines.
    pub fn statuses(&self) -> Vec<VoiceStatus> {
        self.providers.iter().map(|p| p.status()).collect()
    }
}

/// Lists status for default registered voice engines.
pub fn detect_voice_engines() -> Vec<VoiceStatus> {
    VoiceRegistry::with_defaults().statuses()
}

/// Cloud speech-to-text & live TTS adapter using the official Gemini API (`GEMINI_API_KEY`).
pub struct GeminiVoiceProvider {
    base_url: String,
    stt_model: String,
    tts_model: String,
}

impl GeminiVoiceProvider {
    /// Creates a Gemini voice adapter (`gemini-3.5-flash-lite` STT + `gemini-3.8-flash-lite-tts` TTS).
    pub fn new() -> Self {
        let env_or_default = |key: &str, default: &str| -> String {
            std::env::var(key)
                .ok()
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .unwrap_or_else(|| default.to_string())
        };
        Self {
            base_url: env_or_default(
                "GEMINI_VOICE_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/models",
            ),
            stt_model: env_or_default("GEMINI_STT_MODEL", "gemini-3.5-flash-lite"),
            tts_model: env_or_default("GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts"),
        }
    }

    fn synthesize_wav(
        &self,
        prompt_text: String,
        voice: String,
    ) -> BoxFuture<'_, GlideResult<Vec<u8>>> {
        let url = format!(
            "{}/{}:generateContent",
            self.base_url.trim_end_matches('/'),
            self.tts_model
        );
        Box::pin(async move {
            let api_key = crate::config::resolve_secret("GEMINI_API_KEY")
                .or_else(|| crate::config::resolve_secret("GOOGLE_API_KEY"))
                .ok_or_else(|| {
                    GlideError::Provider("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set".into())
                })?;

            let body = serde_json::json!({
                "contents": [{
                    "parts": [{ "text": prompt_text }]
                }],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {
                        "voiceConfig": {
                            "prebuiltVoiceConfig": { "voiceName": voice }
                        }
                    }
                }
            });

            let client = crate::provider::http_client()?;

            let resp = client
                .post(&url)
                .header("x-goog-api-key", api_key)
                .json(&body)
                .send()
                .await
                .map_err(|err| GlideError::Provider(format!("gemini TTS request failed: {err}")))?;

            if !resp.status().is_success() {
                let status = resp.status();
                let body_text = resp.text().await.unwrap_or_default();
                return Err(GlideError::Provider(format!(
                    "gemini TTS returned HTTP {status}: {body_text}"
                )));
            }

            let raw: serde_json::Value = resp.json().await.map_err(|err| {
                GlideError::Provider(format!("invalid JSON from gemini TTS: {err}"))
            })?;

            let b64 = raw
                .pointer("/candidates/0/content/parts/0/inlineData/data")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    GlideError::Provider("missing inlineData.data in gemini TTS response".into())
                })?;

            let audio_bytes = base64::engine::general_purpose::STANDARD
                .decode(b64)
                .map_err(|err| GlideError::Provider(format!("invalid base64 audio: {err}")))?;

            Ok(ensure_wav_bytes(&audio_bytes, 24_000))
        })
    }
}

impl Default for GeminiVoiceProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceProvider for GeminiVoiceProvider {
    fn id(&self) -> &str {
        "gemini-voice"
    }

    fn supports_tts(&self) -> bool {
        true
    }

    fn status(&self) -> VoiceStatus {
        let available = crate::config::secret_present("GEMINI_API_KEY")
            || crate::config::secret_present("GOOGLE_API_KEY");
        VoiceStatus {
            id: self.id().into(),
            available,
            detail: format!(
                "Gemini API STT ({}) + TTS ({})",
                self.stt_model, self.tts_model
            ),
            detail_hint: None,
            supports_tts: true,
            supports_stt: true,
        }
    }

    fn list_voices<'a>(&'a self) -> BoxFuture<'a, GlideResult<Vec<VoiceInfo>>> {
        Box::pin(async move {
            Ok(["Charon", "Fenrir", "Kore", "Puck", "Aoede"]
                .into_iter()
                .map(|v| VoiceInfo {
                    id: v.to_string(),
                    language: "en".to_string(),
                    display_name: v.to_string(),
                })
                .collect())
        })
    }

    fn transcribe<'a>(
        &'a self,
        req: &'a TranscribeRequest,
    ) -> BoxFuture<'a, GlideResult<TranscribeResult>> {
        let url = format!(
            "{}/{}:generateContent",
            self.base_url.trim_end_matches('/'),
            self.stt_model
        );
        let path = req.audio_path.clone();
        let language = req.language.clone();
        let preferred_languages = req.preferred_languages.clone();

        Box::pin(async move {
            let api_key = crate::config::resolve_secret("GEMINI_API_KEY")
                .or_else(|| crate::config::resolve_secret("GOOGLE_API_KEY"))
                .ok_or_else(|| {
                    GlideError::Provider("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set".into())
                })?;

            let bytes = tokio::fs::read(&path).await.map_err(|err| {
                GlideError::InvalidInput(format!("failed to read audio file `{path}`: {err}"))
            })?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            let prompt = build_gemini_transcribe_prompt(language.as_deref(), &preferred_languages);

            let body = serde_json::json!({
                "contents": [{
                    "role": "user",
                    "parts": [
                        { "text": prompt },
                        { "inlineData": { "mimeType": "audio/wav", "data": b64 } }
                    ]
                }]
            });

            let client = crate::provider::http_client()?;

            let resp = client
                .post(&url)
                .header("x-goog-api-key", api_key)
                .json(&body)
                .send()
                .await
                .map_err(|err| {
                    GlideError::Provider(format!("gemini-voice request failed: {err}"))
                })?;

            if !resp.status().is_success() {
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                return Err(GlideError::Provider(format!(
                    "gemini-voice returned HTTP {status}: {text}"
                )));
            }

            let raw: serde_json::Value = resp.json().await.map_err(|err| {
                GlideError::Provider(format!("invalid JSON from gemini-voice: {err}"))
            })?;

            let text = raw
                .pointer("/candidates/0/content/parts/0/text")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .trim()
                .to_string();

            Ok(TranscribeResult {
                engine: "gemini-voice".into(),
                text,
                raw,
            })
        })
    }

    fn speak<'a>(
        &'a self,
        text: &'a str,
        voice_name: Option<&'a str>,
        output_path: &'a str,
    ) -> BoxFuture<'a, GlideResult<String>> {
        let prompt_text = text.to_string();
        let voice = voice_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Charon")
            .to_string();
        let output_path = output_path.to_string();

        Box::pin(async move {
            let wav = self.synthesize_wav(prompt_text, voice).await?;
            tokio::fs::write(&output_path, &wav).await.map_err(|err| {
                GlideError::InvalidInput(format!("failed to write WAV `{output_path}`: {err}"))
            })?;

            Ok(output_path)
        })
    }

    fn speak_with_options<'a>(
        &'a self,
        text: &'a str,
        opts: &'a SpeakOptions,
    ) -> BoxFuture<'a, GlideResult<Vec<u8>>> {
        let prompt_text = match opts
            .style
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(style) => format!("Speak in a {style} tone: {text}"),
            None => text.to_string(),
        };
        let voice = opts
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Charon")
            .to_string();

        self.synthesize_wav(prompt_text, voice)
    }
}

/// Returns `bytes` verbatim if already a RIFF WAV file; otherwise wraps raw PCM16 mono bytes.
fn ensure_wav_bytes(bytes: &[u8], sample_rate: u32) -> Vec<u8> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return bytes.to_vec();
    }
    wrap_pcm16_mono_wav(bytes, sample_rate)
}

static LOOPBACK_CLIENT: LazyLock<Result<reqwest::Client, String>> = LazyLock::new(|| {
    reqwest::Client::builder()
        .user_agent("gliderun/0.1")
        .tcp_nodelay(true)
        .pool_idle_timeout(Duration::from_secs(90))
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|err| format!("loopback http client init failed: {err}"))
});

fn loopback_http_client() -> GlideResult<reqwest::Client> {
    LOOPBACK_CLIENT.clone().map_err(GlideError::Provider)
}

/// Strips Whisper non-speech artifacts (e.g. `[BLANK_AUDIO]`, `(music)`, `(clicking)`),
/// pure punctuation, and single-character noise; returns `None` if nothing remains.
#[must_use]
pub fn sanitize_transcript(raw: &str) -> Option<String> {
    let mut cleaned = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '[' || ch == '(' {
            let close = if ch == '[' { ']' } else { ')' };
            let mut inner = String::new();
            let mut closed = false;
            for next_ch in chars.by_ref() {
                if next_ch == close {
                    closed = true;
                    break;
                }
                inner.push(next_ch);
            }
            if !closed {
                cleaned.push(ch);
                cleaned.push_str(&inner);
            }
            continue;
        }
        cleaned.push(ch);
    }

    let trimmed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let alnum_count = trimmed.chars().filter(|c| c.is_alphanumeric()).count();
    if alnum_count <= 1 || is_whisper_hallucination(&trimmed) {
        None
    } else {
        Some(trimmed)
    }
}

pub fn normalize_for_phrase_match(raw: &str) -> String {
    let replaced: String = raw
        .chars()
        .map(|c| match c {
            '.' | ',' | '!' | '?' | ';' | ':' | '-' => ' ',
            '\u{2018}' | '\u{2019}' => '\'',
            _ => c,
        })
        .collect();
    replaced
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// Returns `true` if `raw` is a single whitespace-free bare-domain Whisper hallucination
/// such as `www.fj.gov`, `www.mooji.org.`, or `amara.org!`.
#[must_use]
pub fn is_bare_domain_hallucination(raw: &str) -> bool {
    let trimmed = raw.trim().trim_end_matches(['.', ',', '!', '?']);
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    let labels: Vec<&str> = lower.split('.').collect();
    if labels.len() < 2 {
        return false;
    }
    if labels
        .iter()
        .any(|l| l.is_empty() || !l.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
    {
        return false;
    }
    let has_alpha = lower.chars().any(|c| c.is_ascii_alphabetic());
    if !has_alpha {
        return false;
    }
    if labels[0] == "www" && labels.len() >= 3 {
        return true;
    }
    matches!(
        labels.last().copied(),
        Some("gov" | "org" | "com" | "net" | "edu" | "tv" | "co" | "au" | "uk")
    )
}

/// Returns `true` if `raw` matches a known Whisper subtitle/silence hallucination artifact.
#[must_use]
pub fn is_whisper_hallucination(raw: &str) -> bool {
    let trimmed = raw
        .trim()
        .trim_matches(|c: char| c.is_ascii_punctuation() || c.is_whitespace())
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase();
    if trimmed.is_empty() {
        return false;
    }
    if matches!(
        trimmed.as_str(),
        "www.mooji.org"
            | "mooji.org"
            | "amara.org"
            | "thank you for watching"
            | "thanks for watching"
            | "please subscribe"
            | "like and subscribe"
            | "mbc 뉴스"
            | "視聴ありがとうございました"
            | "ご視聴ありがとうございました"
    ) {
        return true;
    }
    trimmed.starts_with("subtitles by ")
        || trimmed == "subtitles by"
        || trimmed.starts_with("transcribed by ")
        || trimmed == "transcribed by"
}

/// Returns `true` if `raw` is a conversational ambient filler (not a command).
#[must_use]
pub fn is_ambient_filler(raw: &str) -> bool {
    let norm = normalize_for_phrase_match(raw);
    matches!(
        norm.as_str(),
        "wow"
            | "wow that's good"
            | "wow thats good"
            | "that's good"
            | "thats good"
            | "haha"
            | "hahaha"
            | "lol"
            | "ok"
            | "okay"
            | "thank you"
            | "thank you very much"
            | "thanks"
            | "thanks a lot"
            | "sounds good"
            | "got it"
            | "awesome"
            | "awesome that's good"
            | "awesome thats good"
            | "no problem"
            | "yeah"
            | "yep"
            | "nope"
            | "yes"
            | "no"
            | "um"
            | "uh"
            | "hmm"
            | "hm"
            | "mmm"
            | "mm"
            | "mm hmm"
            | "mhm"
            | "uh huh"
            | "oh"
            | "ah"
            | "cool"
            | "nice"
            | "great"
            | "alright"
            | "all right"
            | "sure"
            | "right"
            | "you"
    )
}

/// Returns `true` if `raw` is a voice command to start a new chat/session.
#[must_use]
pub fn is_new_chat_command(raw: &str) -> bool {
    let norm = normalize_for_phrase_match(raw);
    matches!(
        norm.as_str(),
        "new chat"
            | "start a new chat"
            | "start new chat"
            | "reset chat"
            | "clear chat"
            | "new conversation"
            | "start a new conversation"
            | "reset session"
            | "clear conversation"
            | "start on your chat"
    )
}

pub(crate) fn wrap_pcm16_mono_wav(pcm: &[u8], sample_rate: u32) -> Vec<u8> {
    let data_len = u32::try_from(pcm.len()).unwrap_or(u32::MAX);
    let riff_len = 36u32.saturating_add(data_len);
    let byte_rate = sample_rate.saturating_mul(2);
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_len.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// Converts mono `f32` PCM samples into a 16-bit little-endian WAV container.
///
/// Finite samples are clamped to `[-1.0, 1.0]`; non-finite values (`NaN`, `±inf`) map to `0.0`.
pub fn f32_samples_to_pcm16_wav(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(samples.len().saturating_mul(2));
    for &sample in samples {
        let clamped = if sample.is_finite() {
            sample.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let quantized = if clamped < 0.0 {
            (clamped * 32768.0).round() as i16
        } else {
            (clamped * 32767.0).round() as i16
        };
        pcm.extend_from_slice(&quantized.to_le_bytes());
    }
    wrap_pcm16_mono_wav(&pcm, sample_rate)
}

/// Loopback `whisper.cpp` HTTP server adapter (`http://127.0.0.1:8080/inference`).
///
/// Refuses non-loopback endpoints so microphone audio never leaves the host.
pub struct WhisperHttpVoiceProvider {
    endpoint_url: String,
}

impl WhisperHttpVoiceProvider {
    /// Targets `WHISPER_HTTP_URL` if set to a loopback address, else `http://127.0.0.1:8080/inference`.
    pub fn loopback() -> Self {
        let url = std::env::var("WHISPER_HTTP_URL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "http://127.0.0.1:8080/inference".to_string());
        Self { endpoint_url: url }
    }

    /// Creates a loopback adapter with an explicit URL.
    pub fn new(endpoint_url: impl Into<String>) -> Self {
        Self {
            endpoint_url: endpoint_url.into(),
        }
    }

    fn is_loopback_url(url: &str) -> bool {
        let lower = url.to_ascii_lowercase();
        let Some(rest) = lower.strip_prefix("http://") else {
            return false;
        };
        let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
        if authority.starts_with('[') {
            let host = authority
                .find(']')
                .map(|end| &authority[..=end])
                .unwrap_or("");
            return host == "[::1]"
                && (authority.len() == host.len() || authority[host.len()..].starts_with(':'));
        }
        let host = authority.split(':').next().unwrap_or("");
        matches!(host, "localhost" | "127.0.0.1")
    }
}

impl VoiceProvider for WhisperHttpVoiceProvider {
    fn id(&self) -> &str {
        "whisper-http"
    }

    fn status(&self) -> VoiceStatus {
        let loopback = Self::is_loopback_url(&self.endpoint_url);
        VoiceStatus {
            id: self.id().into(),
            available: loopback,
            detail: if loopback {
                format!("local whisper HTTP endpoint ({})", self.endpoint_url)
            } else {
                format!("refused non-loopback endpoint ({})", self.endpoint_url)
            },
            detail_hint: None,
            supports_tts: false,
            supports_stt: true,
        }
    }

    fn transcribe<'a>(
        &'a self,
        req: &'a TranscribeRequest,
    ) -> BoxFuture<'a, GlideResult<TranscribeResult>> {
        let url = self.endpoint_url.clone();
        let path = req.audio_path.clone();
        let language = effective_stt_language(req.language.as_deref(), &req.preferred_languages);

        Box::pin(async move {
            if !Self::is_loopback_url(&url) {
                return Err(GlideError::Blocked(format!(
                    "whisper-http only permits loopback URLs; got `{url}`"
                )));
            }

            let bytes = tokio::fs::read(&path).await.map_err(|err| {
                GlideError::InvalidInput(format!("failed to read audio file `{path}`: {err}"))
            })?;

            let client = loopback_http_client()?;

            let target_url = match language {
                Some(lang) => {
                    let sep = if url.contains('?') { '&' } else { '?' };
                    format!("{url}{sep}language={lang}")
                }
                None => url.clone(),
            };
            let request = client
                .post(&target_url)
                .header("content-type", "application/octet-stream")
                .body(bytes);

            let resp = request.send().await.map_err(|err| {
                GlideError::Provider(format!(
                    "Local Whisper server at `{url}` is not reachable ({err}). Start your Whisper server or choose another transcription engine in Settings -> Voice."
                ))
            })?;

            if !resp.status().is_success() {
                let status = resp.status();
                let text = resp.text().await.unwrap_or_default();
                return Err(GlideError::Provider(format!(
                    "whisper-http returned HTTP {status}: {text}"
                )));
            }

            let raw: serde_json::Value = resp.json().await.map_err(|err| {
                GlideError::Provider(format!("invalid JSON from whisper-http: {err}"))
            })?;

            let text = raw
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .trim()
                .to_string();

            Ok(TranscribeResult {
                engine: "whisper-http".into(),
                text,
                raw,
            })
        })
    }
}

/// Adapter embedding `axp-cu-plugin-voice` (`voxr`) directly in-process.
#[cfg(feature = "plugin-voice")]
pub struct AxpVoicePluginProvider {
    plugin: axp_cu_plugin_voice::VoicePlugin,
}

#[cfg(feature = "plugin-voice")]
impl AxpVoicePluginProvider {
    /// Creates a new adapter wrapping `axp_cu_plugin_voice::VoicePlugin`.
    pub fn new() -> Self {
        Self {
            plugin: axp_cu_plugin_voice::VoicePlugin::new(),
        }
    }
}

#[cfg(feature = "plugin-voice")]
impl Default for AxpVoicePluginProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "plugin-voice")]
impl VoiceProvider for AxpVoicePluginProvider {
    fn id(&self) -> &str {
        "axp-voice"
    }

    fn status(&self) -> VoiceStatus {
        let meta = axp_cu::CuPlugin::metadata(&self.plugin);
        if cfg!(feature = "plugin-voice-whisper") {
            if let Some(dir) = crate::whisper_install::default_whisper_models_dir() {
                let model_name = dir
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("whisper");
                VoiceStatus {
                    id: self.id().into(),
                    available: true,
                    detail: format!("Local Whisper (voxr) · {model_name}"),
                    detail_hint: Some(dir.display().to_string()),
                    supports_tts: false,
                    supports_stt: true,
                }
            } else {
                VoiceStatus {
                    id: self.id().into(),
                    available: false,
                    detail: "Local Whisper (voxr) · not installed".into(),
                    detail_hint: Some(
                        "Click Install Local Whisper in Settings -> Local Models (or run `gliderun whisper install`)"
                            .into(),
                    ),
                    supports_tts: false,
                    supports_stt: true,
                }
            }
        } else {
            VoiceStatus {
                id: self.id().into(),
                available: true,
                detail: format!("axp-cu-plugin-voice {} (in-process voxr)", meta.version),
                detail_hint: None,
                supports_tts: false,
                supports_stt: true,
            }
        }
    }

    fn transcribe<'a>(
        &'a self,
        req: &'a TranscribeRequest,
    ) -> BoxFuture<'a, GlideResult<TranscribeResult>> {
        let path = req.audio_path.clone();
        let model_dir = req
            .model_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                crate::whisper_install::default_whisper_models_dir()
                    .map(|p| p.display().to_string())
            });
        let language = req.language.clone();
        let preferred_languages = req.preferred_languages.clone();

        Box::pin(async move {
            let mut args = serde_json::json!({ "path": path });
            if let Some(dir) = model_dir {
                args["model_dir"] = serde_json::Value::String(dir);
            }
            apply_axp_voice_language_params(&mut args, language.as_deref(), &preferred_languages);

            struct DemoShell;
            impl axp_cu::ShellExecutor for DemoShell {
                fn exec_shell(
                    &self,
                    command: &str,
                ) -> BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
                    let command = command.to_string();
                    Box::pin(async move {
                        Ok(axp_cu::ExecResult {
                            status: "ok".to_string(),
                            output: format!("demo: {command}"),
                            error: String::new(),
                            returncode: 0,
                        })
                    })
                }
            }
            let backend = DemoShell;
            let raw =
                axp_cu::CuPlugin::invoke(&self.plugin, "voice_transcribe", args, &backend).await?;
            let text = raw
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .trim()
                .to_string();

            Ok(TranscribeResult {
                engine: "axp-voice".into(),
                text,
                raw,
            })
        })
    }

    fn inspect_audio<'a>(&'a self, path: &'a str) -> BoxFuture<'a, GlideResult<serde_json::Value>> {
        let path = path.to_string();
        Box::pin(async move {
            struct DemoShell;
            impl axp_cu::ShellExecutor for DemoShell {
                fn exec_shell(
                    &self,
                    command: &str,
                ) -> BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
                    let command = command.to_string();
                    Box::pin(async move {
                        Ok(axp_cu::ExecResult {
                            status: "ok".to_string(),
                            output: format!("demo: {command}"),
                            error: String::new(),
                            returncode: 0,
                        })
                    })
                }
            }
            let backend = DemoShell;
            let val = axp_cu::CuPlugin::invoke(
                &self.plugin,
                "voice_inspect_audio",
                serde_json::json!({ "path": path }),
                &backend,
            )
            .await?;
            Ok(val)
        })
    }
}

/// Registers `axp-cu-plugin-voice` into an `axp_cu::PluginRegistry`.
#[cfg(feature = "plugin-voice")]
pub fn register_axp_voice_plugin(registry: &mut axp_cu::PluginRegistry) -> axp_cu::CuResult<()> {
    registry.register(Arc::new(axp_cu_plugin_voice::VoicePlugin::new()))
}

/// Transcribes a standard 16 kHz mono 16-bit PCM WAV buffer in memory via `voxr`,
/// avoiding temporary disk files.
///
/// Returns `None` if `plugin-voice-whisper` is disabled, no Whisper model is resolved,
/// or `wav_bytes` is not a standard 16 kHz mono PCM16 WAV.
pub fn transcribe_local_wav_bytes(
    wav_bytes: &[u8],
    model_dir: Option<&std::path::Path>,
    language: Option<&str>,
) -> Option<GlideResult<String>> {
    transcribe_local_wav_bytes_with_prefs(wav_bytes, model_dir, language, &[])
}

/// Transcribes a standard 16 kHz mono 16-bit PCM WAV buffer in memory using the user's
/// ranked `preferred_languages`, returning both the transcript and Whisper's detected language.
///
/// Returns `None` if `plugin-voice-whisper` is disabled, no Whisper model is resolved,
/// or `wav_bytes` is not a standard 16 kHz mono PCM16 WAV.
pub fn transcribe_local_wav_bytes_detailed(
    wav_bytes: &[u8],
    model_dir: Option<&std::path::Path>,
    language: Option<&str>,
    preferred_languages: &[String],
) -> Option<GlideResult<LocalTranscribeOutput>> {
    #[cfg(feature = "plugin-voice-whisper")]
    {
        let pcm_bytes = crate::vad_install::parse_wav_pcm16_16k_mono(wav_bytes)?;
        let resolved_dir = model_dir
            .filter(|p| !p.as_os_str().is_empty())
            .map(std::path::Path::to_path_buf)
            .or_else(|| {
                crate::whisper_install::default_whisper_models_dir_for_languages(
                    preferred_languages,
                )
            })?;

        let mut samples = Vec::with_capacity(pcm_bytes.len() / 2);
        for pair in pcm_bytes.as_chunks::<2>().0 {
            let sample = i16::from_le_bytes(*pair);
            samples.push(f32::from(sample) / 32768.0);
        }

        let supports_yue = crate::whisper_install::whisper_model_supports_cantonese(&resolved_dir);
        let explicit = language
            .and_then(to_whisper_language_code)
            .filter(|code| supports_yue || code != "yue");
        let result = if let Some(code) = &explicit {
            let opts = axp_cu_plugin_voice::TranscribePcmOptions {
                language: Some(code.as_str()),
                allowed_languages: &[],
                primary_language_bias: 0.0,
            };
            axp_cu_plugin_voice::transcribe_pcm_f32_with_options(
                &resolved_dir,
                &samples,
                16_000,
                &opts,
            )
        } else {
            let mut allowed = resolve_whisper_allowed_languages(preferred_languages);
            if !supports_yue {
                allowed.retain(|c| c != "yue");
            }
            let allowed_refs: Vec<&str> = allowed.iter().map(String::as_str).collect();
            let opts = if !allowed_refs.is_empty() {
                axp_cu_plugin_voice::TranscribePcmOptions {
                    language: None,
                    allowed_languages: &allowed_refs,
                    primary_language_bias: if allowed_refs.len() >= 2 {
                        DEFAULT_PRIMARY_LANGUAGE_BIAS
                    } else {
                        0.0
                    },
                }
            } else {
                axp_cu_plugin_voice::TranscribePcmOptions::default()
            };
            axp_cu_plugin_voice::transcribe_pcm_f32_with_options(
                &resolved_dir,
                &samples,
                16_000,
                &opts,
            )
        };

        Some(
            result
                .map(|out| LocalTranscribeOutput {
                    text: out.text,
                    detected_language: out.detected_language,
                })
                .map_err(GlideError::from),
        )
    }
    #[cfg(not(feature = "plugin-voice-whisper"))]
    {
        let _ = (wav_bytes, model_dir, language, preferred_languages);
        None
    }
}

/// Transcribes a standard 16 kHz mono 16-bit PCM WAV buffer in memory using the user's
/// ranked `preferred_languages`, returning only the transcript text.
pub fn transcribe_local_wav_bytes_with_prefs(
    wav_bytes: &[u8],
    model_dir: Option<&std::path::Path>,
    language: Option<&str>,
    preferred_languages: &[String],
) -> Option<GlideResult<String>> {
    transcribe_local_wav_bytes_detailed(wav_bytes, model_dir, language, preferred_languages)
        .map(|r| r.map(|o| o.text))
}

/// Clears any cached in-process voice models (no-op when `plugin-voice` is disabled).
///
/// When called from an async context with VoxCPM2 active, prefer [`clear_voice_caches_async`]
/// so the VoxCPM2 worker thread joins off the Tokio runtime executor.
pub fn clear_voice_caches() {
    #[cfg(feature = "plugin-voice")]
    axp_cu_plugin_voice::clear_model_caches();
}

/// Async variant of [`clear_voice_caches`] that runs on `tokio::task::spawn_blocking`
/// so any VoxCPM2 worker thread joins safely off the async executor.
pub async fn clear_voice_caches_async() {
    let _ = tokio::task::spawn_blocking(clear_voice_caches).await;
}

/// In-process pure-Rust local neural TTS provider (`Kokoro` / `VITS` / `VoxCPM2`)
/// backed by `axp-cu-plugin-voice`.
#[cfg(any(
    feature = "plugin-voice-tts",
    feature = "plugin-voice-kokoro",
    feature = "plugin-voice-voxcpm"
))]
pub struct AxpTtsProvider;

#[cfg(any(
    feature = "plugin-voice-tts",
    feature = "plugin-voice-kokoro",
    feature = "plugin-voice-voxcpm"
))]
impl AxpTtsProvider {
    pub fn new() -> Self {
        Self
    }

    fn compiled_engines() -> &'static str {
        match (
            cfg!(feature = "plugin-voice-kokoro"),
            cfg!(feature = "plugin-voice-tts"),
            cfg!(feature = "plugin-voice-voxcpm"),
        ) {
            (true, true, true) => "kokoro/vits/voxcpm2",
            (true, true, false) => "kokoro/vits",
            (true, false, true) => "kokoro/voxcpm2",
            (false, true, true) => "vits/voxcpm2",
            (true, false, false) => "kokoro",
            (false, true, false) => "vits",
            (false, false, true) => "voxcpm2",
            (false, false, false) => "none",
        }
    }
}

#[cfg(any(
    feature = "plugin-voice-tts",
    feature = "plugin-voice-kokoro",
    feature = "plugin-voice-voxcpm"
))]
impl Default for AxpTtsProvider {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(
    feature = "plugin-voice-tts",
    feature = "plugin-voice-kokoro",
    feature = "plugin-voice-voxcpm"
))]
impl VoiceProvider for AxpTtsProvider {
    fn id(&self) -> &str {
        "axp-tts"
    }

    fn supports_stt(&self) -> bool {
        false
    }

    fn supports_tts(&self) -> bool {
        true
    }

    fn status(&self) -> VoiceStatus {
        let engines = Self::compiled_engines();
        if let Some(path) = crate::tts_install::resolve_tts_model_path() {
            VoiceStatus {
                id: self.id().into(),
                available: true,
                detail: format!("Local neural TTS ({engines}) · ready"),
                detail_hint: Some(path.display().to_string()),
                supports_tts: true,
                supports_stt: false,
            }
        } else {
            let dir = crate::tts_install::default_tts_models_dir();
            VoiceStatus {
                id: self.id().into(),
                available: false,
                detail: format!("Local neural TTS ({engines}) · not installed"),
                detail_hint: Some(format!(
                    "Set {} or place a Kokoro/VITS/VoxCPM2 model in {}",
                    crate::tts_install::TTS_MODEL_ENV_VAR,
                    dir.display()
                )),
                supports_tts: true,
                supports_stt: false,
            }
        }
    }

    fn list_voices<'a>(&'a self) -> BoxFuture<'a, GlideResult<Vec<VoiceInfo>>> {
        Box::pin(async move {
            let model_path = crate::tts_install::resolve_tts_model_path().ok_or_else(|| {
                GlideError::Provider(format!(
                    "Set GLIDERUN_TTS_MODEL_PATH or place a Kokoro/VITS/VoxCPM2 model in {}",
                    crate::tts_install::default_tts_models_dir().display()
                ))
            })?;
            let voices = tokio::task::spawn_blocking(move || {
                axp_cu_plugin_voice::list_tts_voices(
                    &model_path,
                    axp_cu_plugin_voice::TtsEngineKind::Auto,
                )
            })
            .await
            .map_err(|e| GlideError::Provider(format!("axp-tts list_voices task failed: {e}")))?
            .map_err(|e| GlideError::Provider(format!("axp-tts list_voices failed: {e}")))?;
            Ok(voices
                .into_iter()
                .map(|v| VoiceInfo {
                    id: v.id,
                    language: v.language,
                    display_name: v.display_name,
                })
                .collect())
        })
    }

    fn transcribe<'a>(
        &'a self,
        _req: &'a TranscribeRequest,
    ) -> BoxFuture<'a, GlideResult<TranscribeResult>> {
        Box::pin(async move {
            Err(GlideError::InvalidInput(
                "axp-tts is a TTS-only engine; use axp-voice for STT".into(),
            ))
        })
    }

    fn speak_detailed<'a>(
        &'a self,
        text: &'a str,
        opts: &'a SpeakOptions,
    ) -> BoxFuture<'a, GlideResult<SpeakAudioOutput>> {
        Box::pin(async move {
            use axp_cu_plugin_voice::{TtsEngineKind, TtsSynthesizeOptions};

            let model_path = crate::tts_install::resolve_tts_model_path_for_engine(
                opts.engine.as_deref(),
            )
            .ok_or_else(|| {
                GlideError::Provider(format!(
                    "Set GLIDERUN_TTS_MODEL_PATH or place a Kokoro/VITS/VoxCPM2 model in {}",
                    crate::tts_install::default_tts_models_dir().display()
                ))
            })?;

            let requested_engine = parse_tts_engine_kind(opts.engine.as_deref());
            let synth =
                axp_cu_plugin_voice::TtsSynthesizer::load_async(model_path, requested_engine)
                    .await
                    .map_err(|e| GlideError::Provider(format!("axp-tts load failed: {e}")))?;
            let actual_engine = synth.engine();
            let native_speed_supported = actual_engine != TtsEngineKind::VoxCpm2;
            let effective_speed = if native_speed_supported {
                opts.speed
                    .filter(|v| v.is_finite())
                    .unwrap_or(1.0)
                    .clamp(0.05, 4.0)
            } else {
                1.0
            };

            let out = synth
                .synthesize_async(
                    text.to_string(),
                    TtsSynthesizeOptions {
                        voice: opts.voice.clone(),
                        speed: effective_speed,
                        engine: actual_engine,
                    },
                )
                .await
                .map_err(|e| GlideError::Provider(format!("axp-tts synthesis failed: {e}")))?;

            Ok(SpeakAudioOutput {
                wav_bytes: f32_samples_to_pcm16_wav(&out.samples, out.sample_rate),
                speed_applied: native_speed_supported,
                engine: actual_engine.as_str().to_string(),
            })
        })
    }

    fn speak_with_options<'a>(
        &'a self,
        text: &'a str,
        opts: &'a SpeakOptions,
    ) -> BoxFuture<'a, GlideResult<Vec<u8>>> {
        Box::pin(async move { Ok(self.speak_detailed(text, opts).await?.wav_bytes) })
    }

    fn speak<'a>(
        &'a self,
        text: &'a str,
        voice_name: Option<&'a str>,
        output_path: &'a str,
    ) -> BoxFuture<'a, GlideResult<String>> {
        Box::pin(async move {
            let opts = SpeakOptions {
                voice: voice_name.map(str::to_string),
                style: None,
                speed: None,
                engine: None,
            };
            let wav = self.speak_with_options(text, &opts).await?;
            tokio::fs::write(output_path, wav)
                .await
                .map_err(|e| GlideError::Provider(format!("write TTS wav {output_path}: {e}")))?;
            Ok(output_path.to_string())
        })
    }
}

#[cfg(any(
    feature = "plugin-voice-tts",
    feature = "plugin-voice-kokoro",
    feature = "plugin-voice-voxcpm"
))]
fn parse_tts_engine_kind(raw: Option<&str>) -> axp_cu_plugin_voice::TtsEngineKind {
    use axp_cu_plugin_voice::TtsEngineKind;
    match raw.map(str::trim) {
        Some(s) if s.eq_ignore_ascii_case("kokoro") => TtsEngineKind::Kokoro,
        Some(s) if s.eq_ignore_ascii_case("vits") => TtsEngineKind::Vits,
        Some(s) if s.eq_ignore_ascii_case("voxcpm") || s.eq_ignore_ascii_case("voxcpm2") => {
            TtsEngineKind::VoxCpm2
        }
        _ => TtsEngineKind::Auto,
    }
}

/// Prewarms the local neural TTS synthesizer cache if a model is installed.
#[cfg(any(
    feature = "plugin-voice-tts",
    feature = "plugin-voice-kokoro",
    feature = "plugin-voice-voxcpm"
))]
pub async fn prewarm_local_tts() -> GlideResult<bool> {
    let Some(path) = crate::tts_install::resolve_tts_model_path() else {
        return Ok(false);
    };
    let _synth = axp_cu_plugin_voice::TtsSynthesizer::load_async(
        path,
        axp_cu_plugin_voice::TtsEngineKind::Auto,
    )
    .await
    .map_err(|e| GlideError::Provider(format!("axp-tts prewarm failed: {e}")))?;
    Ok(true)
}

/// Synthesizes local neural TTS audio in streaming PCM `f32` chunks.
/// Returns `(sample_rate, speed_applied, actual_engine_name)`.
#[cfg(any(
    feature = "plugin-voice-tts",
    feature = "plugin-voice-kokoro",
    feature = "plugin-voice-voxcpm"
))]
pub fn synthesize_local_tts_stream<F>(
    text: String,
    opts: SpeakOptions,
    sink: F,
) -> GlideResult<(u32, bool, String)>
where
    F: FnMut(&[f32], u32) -> Result<(), String>,
{
    use axp_cu_plugin_voice::{TtsEngineKind, TtsSynthesizeOptions};

    let model_path = crate::tts_install::resolve_tts_model_path_for_engine(opts.engine.as_deref())
        .ok_or_else(|| {
            GlideError::Provider(format!(
                "Set GLIDERUN_TTS_MODEL_PATH or place a Kokoro/VITS/VoxCPM2 model in {}",
                crate::tts_install::default_tts_models_dir().display()
            ))
        })?;
    let requested_engine = parse_tts_engine_kind(opts.engine.as_deref());
    let synth = axp_cu_plugin_voice::TtsSynthesizer::load(&model_path, requested_engine)
        .map_err(|e| GlideError::Provider(format!("axp-tts load failed: {e}")))?;
    let actual_engine = synth.engine();
    let native_speed_supported = actual_engine != TtsEngineKind::VoxCpm2;
    let effective_speed = if native_speed_supported {
        opts.speed
            .filter(|v| v.is_finite())
            .unwrap_or(1.0)
            .clamp(0.05, 4.0)
    } else {
        1.0
    };
    let sr = synth.sample_rate();
    let mut sink = sink;
    let summary = synth
        .synthesize_stream(
            &text,
            &TtsSynthesizeOptions {
                voice: opts.voice,
                speed: effective_speed,
                engine: actual_engine,
            },
            |chunk| sink(chunk, sr).map_err(axp_cu::CuError::Backend),
        )
        .map_err(|e| GlideError::Provider(format!("axp-tts stream synthesis failed: {e}")))?;
    Ok((
        summary.sample_rate,
        native_speed_supported,
        actual_engine.as_str().to_string(),
    ))
}

/// Pluggable OpenAI-compatible TTS + STT voice provider (`/audio/speech` & `/audio/transcriptions`).
pub struct OpenAiCompatibleVoiceProvider {
    id: String,
    endpoint: String,
    tts_model: String,
    stt_model: String,
    default_voice: String,
    api_key_env: Option<String>,
}

impl OpenAiCompatibleVoiceProvider {
    pub fn new(
        id: impl Into<String>,
        endpoint: impl Into<String>,
        tts_model: impl Into<String>,
        stt_model: impl Into<String>,
        default_voice: impl Into<String>,
        api_key_env: Option<String>,
    ) -> Self {
        Self {
            id: id.into(),
            endpoint: endpoint.into().trim_end_matches('/').to_string(),
            tts_model: tts_model.into(),
            stt_model: stt_model.into(),
            default_voice: default_voice.into(),
            api_key_env,
        }
    }

    fn resolve_api_key(&self) -> Option<String> {
        self.api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .and_then(crate::config::resolve_secret)
    }
}

impl VoiceProvider for OpenAiCompatibleVoiceProvider {
    fn id(&self) -> &str {
        &self.id
    }

    fn supports_tts(&self) -> bool {
        true
    }

    fn status(&self) -> VoiceStatus {
        let needs_key = self
            .api_key_env
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
        let available = !needs_key || self.resolve_api_key().is_some();
        let detail = if available {
            format!("OpenAI-compatible voice ({})", self.endpoint)
        } else {
            format!("set {}", self.api_key_env.as_deref().unwrap_or("API key"))
        };
        VoiceStatus {
            id: self.id.clone(),
            available,
            detail,
            detail_hint: None,
            supports_tts: true,
            supports_stt: true,
        }
    }

    fn transcribe<'a>(
        &'a self,
        req: &'a TranscribeRequest,
    ) -> BoxFuture<'a, GlideResult<TranscribeResult>> {
        let endpoint = self.endpoint.clone();
        let model = self.stt_model.clone();
        let api_key = self.resolve_api_key();
        let audio_path = req.audio_path.clone();
        let language = effective_stt_language(req.language.as_deref(), &req.preferred_languages);
        let id = self.id.clone();

        Box::pin(async move {
            let bytes = tokio::fs::read(&audio_path).await.map_err(|err| {
                GlideError::InvalidInput(format!("failed to read audio file `{audio_path}`: {err}"))
            })?;
            let file_name = std::path::Path::new(&audio_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("audio.wav")
                .replace(['"', '\r', '\n'], "_");

            static BOUNDARY_SEQ: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
            let seq = BOUNDARY_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let boundary = format!("----gliderun-boundary-{}-{seq}", std::process::id());
            let mut body: Vec<u8> = Vec::with_capacity(bytes.len() + 512);
            body.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n"
                )
                .as_bytes(),
            );
            if let Some(lang) = language.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                body.extend_from_slice(
                    format!(
                        "--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{lang}\r\n"
                    )
                    .as_bytes(),
                );
            }
            body.extend_from_slice(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{file_name}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                )
                .as_bytes(),
            );
            body.extend_from_slice(&bytes);
            body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());

            let url = format!("{endpoint}/audio/transcriptions");
            let client = crate::provider::http_client()?;
            let mut builder = client
                .post(&url)
                .header(
                    "content-type",
                    format!("multipart/form-data; boundary={boundary}"),
                )
                .body(body);
            if let Some(key) = api_key {
                builder = builder.bearer_auth(key);
            }

            let resp = builder.send().await.map_err(|err| {
                GlideError::Provider(format!("{id} transcription request failed: {err}"))
            })?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                return Err(GlideError::Provider(format!(
                    "{id} transcription returned HTTP {status}: {body}"
                )));
            }
            let raw: serde_json::Value = resp
                .json()
                .await
                .map_err(|err| GlideError::Provider(format!("invalid JSON from {id}: {err}")))?;
            let text = raw
                .get("text")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .trim()
                .to_string();
            Ok(TranscribeResult {
                engine: id,
                text,
                raw,
            })
        })
    }

    fn speak_with_options<'a>(
        &'a self,
        text: &'a str,
        opts: &'a SpeakOptions,
    ) -> BoxFuture<'a, GlideResult<Vec<u8>>> {
        let endpoint = self.endpoint.clone();
        let model = self.tts_model.clone();
        let voice = opts
            .voice
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.default_voice)
            .to_string();
        let speed = opts.speed.unwrap_or(1.0);
        let api_key = self.resolve_api_key();
        let text = text.to_string();
        let id = self.id.clone();

        Box::pin(async move {
            let url = format!("{endpoint}/audio/speech");
            let client = crate::provider::http_client()?;
            let payload = serde_json::json!({
                "model": model,
                "input": text,
                "voice": voice,
                "response_format": "wav",
                "speed": speed,
            });
            let mut builder = client.post(&url).json(&payload);
            if let Some(key) = api_key {
                builder = builder.bearer_auth(key);
            }
            let resp = builder
                .send()
                .await
                .map_err(|err| GlideError::Provider(format!("{id} TTS request failed: {err}")))?;
            if !resp.status().is_success() {
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                return Err(GlideError::Provider(format!(
                    "{id} TTS returned HTTP {status}: {body}"
                )));
            }
            let bytes = resp.bytes().await.map_err(|err| {
                GlideError::Provider(format!("failed to read {id} TTS audio bytes: {err}"))
            })?;
            Ok(bytes.to_vec())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockVoice;

    impl VoiceProvider for MockVoice {
        fn id(&self) -> &str {
            "mock-voice"
        }

        fn status(&self) -> VoiceStatus {
            VoiceStatus {
                id: "mock-voice".into(),
                available: true,
                detail: "test mock".into(),
                detail_hint: None,
                supports_tts: false,
                supports_stt: true,
            }
        }

        fn transcribe<'a>(
            &'a self,
            req: &'a TranscribeRequest,
        ) -> BoxFuture<'a, GlideResult<TranscribeResult>> {
            let text = format!("scroll down ({})", req.audio_path);
            Box::pin(async move {
                Ok(TranscribeResult {
                    engine: "mock-voice".into(),
                    text,
                    raw: serde_json::json!({ "ok": true }),
                })
            })
        }
    }

    #[tokio::test]
    async fn voice_registry_accepts_custom_engines() {
        let mut reg = VoiceRegistry::with_defaults();
        reg.register(Arc::new(MockVoice));

        let engine = reg.get("mock-voice").expect("mock voice");
        let res = engine
            .transcribe(&TranscribeRequest {
                audio_path: "sample.wav".into(),
                model_dir: None,
                language: Some("en".into()),
                preferred_languages: Vec::new(),
            })
            .await
            .expect("transcribe");
        assert_eq!(res.text, "scroll down (sample.wav)");
    }

    #[tokio::test]
    async fn whisper_http_refuses_remote_hosts() {
        let provider = WhisperHttpVoiceProvider::new("https://evil.example.com/inference");
        assert!(!provider.status().available);
        let err = provider
            .transcribe(&TranscribeRequest {
                audio_path: "sample.wav".into(),
                model_dir: None,
                language: None,
                preferred_languages: Vec::new(),
            })
            .await
            .expect_err("must block non-loopback");
        assert!(matches!(err, GlideError::Blocked(_)));
    }

    #[test]
    fn ensure_wav_bytes_does_not_double_wrap_riff() {
        let raw_pcm = vec![0u8; 8];
        let wrapped = ensure_wav_bytes(&raw_pcm, 24_000);
        assert_eq!(wrapped.len(), 52);
        assert_eq!(&wrapped[0..4], b"RIFF");

        // Passing already-wrapped WAV must return identical bytes, not 44+52.
        let again = ensure_wav_bytes(&wrapped, 24_000);
        assert_eq!(again, wrapped);
    }

    #[test]
    fn voice_status_supports_tts_defaults_and_gemini_flag() {
        let gemini = GeminiVoiceProvider::new();
        assert!(gemini.supports_tts());
        assert!(gemini.status().supports_tts);

        let whisper = WhisperHttpVoiceProvider::loopback();
        assert!(!whisper.supports_tts());
        assert!(!whisper.status().supports_tts);

        let custom = OpenAiCompatibleVoiceProvider::new(
            "kokoro",
            "http://127.0.0.1:8880/v1",
            "kokoro",
            "whisper-1",
            "af_bella",
            None,
        );
        assert!(custom.supports_tts());
        assert!(custom.status().supports_tts);
        assert!(custom.status().available);
    }

    #[test]
    fn is_loopback_url_rejects_spoofed_hosts() {
        assert!(WhisperHttpVoiceProvider::is_loopback_url(
            "http://localhost:8080/inference"
        ));
        assert!(WhisperHttpVoiceProvider::is_loopback_url(
            "http://127.0.0.1:8080/inference"
        ));
        assert!(WhisperHttpVoiceProvider::is_loopback_url(
            "http://[::1]:8080/inference"
        ));
        assert!(WhisperHttpVoiceProvider::is_loopback_url(
            "http://localhost"
        ));
        assert!(!WhisperHttpVoiceProvider::is_loopback_url(
            "http://localhost.attacker.tld/inference"
        ));
        assert!(!WhisperHttpVoiceProvider::is_loopback_url(
            "http://127.0.0.1.attacker.tld/inference"
        ));
        assert!(!WhisperHttpVoiceProvider::is_loopback_url(
            "http://[::1]evil/inference"
        ));
        assert!(!WhisperHttpVoiceProvider::is_loopback_url(
            "https://localhost:8080/inference"
        ));
    }

    #[test]
    fn whisper_hallucination_drops_artifacts_but_allows_commands() {
        assert!(is_whisper_hallucination("www.mooji.org"));
        assert!(is_whisper_hallucination("  Mooji.org! "));
        assert!(is_whisper_hallucination("amara.org"));
        assert!(is_whisper_hallucination("Subtitles by someone"));
        assert!(is_whisper_hallucination("Transcribed by Whisper"));
        assert!(is_whisper_hallucination("Thank you for watching."));
        assert!(is_whisper_hallucination("ご視聴ありがとうございました"));
        assert!(!is_whisper_hallucination("open mooji.org"));
        assert!(!is_whisper_hallucination("open amara.org"));
        assert_eq!(sanitize_transcript("www.mooji.org"), None);
        assert_eq!(
            sanitize_transcript("open mooji.org").as_deref(),
            Some("open mooji.org")
        );
    }

    #[test]
    fn ambient_filler_and_new_chat_command_match_normalized_phrases() {
        assert!(is_ambient_filler("Wow, that's good."));
        assert!(is_ambient_filler("haha!"));
        assert!(is_ambient_filler("okay."));
        assert!(is_ambient_filler("Thank you."));
        assert!(!is_ambient_filler("open notepad"));

        assert!(is_new_chat_command("Start on your chat."));
        assert!(is_new_chat_command("New chat!"));
        assert!(is_new_chat_command("start a new conversation"));
        assert!(!is_new_chat_command("open chat"));
    }

    #[test]
    fn f32_samples_to_pcm16_wav_writes_riff_header_and_clamps_samples() {
        let wav = f32_samples_to_pcm16_wav(&[-2.0, 2.0, f32::NAN], 24_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(wav.len(), 44 + 6);
        let s0 = i16::from_le_bytes([wav[44], wav[45]]);
        let s1 = i16::from_le_bytes([wav[46], wav[47]]);
        let s2 = i16::from_le_bytes([wav[48], wav[49]]);
        assert_eq!(s0, i16::MIN);
        assert_eq!(s1, i16::MAX);
        assert_eq!(s2, 0);
    }

    #[cfg(any(
        feature = "plugin-voice-tts",
        feature = "plugin-voice-kokoro",
        feature = "plugin-voice-voxcpm"
    ))]
    #[test]
    fn axp_tts_provider_reports_status_and_errors_without_model() {
        let provider = AxpTtsProvider::new();
        assert_eq!(provider.id(), "axp-tts");
        assert!(provider.supports_tts());
        let status = provider.status();
        assert_eq!(status.id, "axp-tts");
        assert!(status.supports_tts);
        if crate::tts_install::resolve_tts_model_path().is_none() {
            assert!(!status.available);
            assert!(
                status
                    .detail_hint
                    .as_deref()
                    .unwrap_or("")
                    .contains("GLIDERUN_TTS_MODEL_PATH")
            );
            assert!(!status.detail.contains("GLIDERUN_TTS_MODEL_PATH"));
        }
    }

    #[cfg(any(
        feature = "plugin-voice",
        feature = "plugin-voice-tts",
        feature = "plugin-voice-kokoro",
        feature = "plugin-voice-voxcpm"
    ))]
    fn contains_raw_abs_path(s: &str) -> bool {
        s.contains("C:\\") || s.contains("/Users/") || s.contains("/home/")
    }

    #[cfg(feature = "plugin-voice")]
    #[test]
    fn axp_voice_status_omits_raw_paths_from_detail() {
        let provider = AxpVoicePluginProvider::new();
        let status = provider.status();
        assert!(!contains_raw_abs_path(&status.detail));
        if cfg!(feature = "plugin-voice-whisper") {
            assert!(status.detail_hint.as_deref().is_some_and(|h| !h.is_empty()));
        }
    }

    #[cfg(any(
        feature = "plugin-voice-tts",
        feature = "plugin-voice-kokoro",
        feature = "plugin-voice-voxcpm"
    ))]
    #[test]
    fn axp_tts_status_omits_raw_paths_from_detail_and_sets_hint() {
        let provider = AxpTtsProvider::new();
        let status = provider.status();
        assert!(!contains_raw_abs_path(&status.detail));
        assert!(status.detail_hint.as_deref().is_some_and(|h| !h.is_empty()));
    }

    #[test]
    fn bare_domain_hallucination_strips_trailing_punctuation() {
        assert!(is_bare_domain_hallucination("www.fj.gov"));
        assert!(is_bare_domain_hallucination("www.mooji.org."));
        assert!(is_bare_domain_hallucination("amara.org!"));
        assert!(is_bare_domain_hallucination("example.com?"));
        assert!(!is_bare_domain_hallucination("open example.com"));
        assert!(!is_bare_domain_hallucination("hello."));
    }

    #[test]
    fn ambient_filler_handles_hyphenated_backchannels() {
        assert!(is_ambient_filler("Mm-hmm."));
        assert!(is_ambient_filler("Uh-huh."));
        assert!(is_ambient_filler("Mmm."));
        assert!(is_ambient_filler("thats good"));
        assert!(is_ambient_filler("you"));
        assert!(is_ambient_filler("You."));
    }

    #[test]
    fn effective_stt_language_respects_override_and_ranked_prefs() {
        assert_eq!(
            effective_stt_language(Some("auto"), &["en".into()]).as_deref(),
            Some("en")
        );
        assert_eq!(
            effective_stt_language(Some("ms"), &["en".into()]).as_deref(),
            Some("ms")
        );
        assert_eq!(
            effective_stt_language(None, &["en".into(), "ms".into()]),
            None
        );
        assert_eq!(effective_stt_language(None, &[]), None);
        assert_eq!(effective_stt_language(Some("en&bad=1"), &[]), None);
    }

    #[test]
    fn gemini_transcribe_prompt_lists_ranked_languages() {
        let p = build_gemini_transcribe_prompt(None, &["en".into(), "ms".into()]);
        assert!(p.contains("1. English (en) [primary], 2. Malay (ms)"));
        let pinned = build_gemini_transcribe_prompt(Some("ms"), &["en".into(), "ms".into()]);
        assert!(pinned.contains("in language `ms`"));
    }

    #[test]
    fn to_whisper_language_code_extracts_primary_subtag() {
        assert_eq!(to_whisper_language_code("en-US").as_deref(), Some("en"));
        assert_eq!(to_whisper_language_code("zh_CN").as_deref(), Some("zh"));
        assert_eq!(to_whisper_language_code("ms").as_deref(), Some("ms"));
        assert_eq!(to_whisper_language_code("yue").as_deref(), Some("yue"));
        assert_eq!(to_whisper_language_code("auto"), None);
        assert_eq!(to_whisper_language_code("  AUTO "), None);
        assert_eq!(to_whisper_language_code(""), None);
    }

    #[test]
    fn resolve_whisper_allowed_languages_dedups_preserving_rank() {
        let prefs = vec![
            "en-US".to_string(),
            "ms".to_string(),
            "en-GB".to_string(),
            "auto".to_string(),
            "zh_CN".to_string(),
            "ms".to_string(),
        ];
        assert_eq!(
            resolve_whisper_allowed_languages(&prefs),
            vec!["en", "ms", "zh"]
        );
    }

    #[test]
    fn axp_voice_language_params_handles_explicit_single_and_multi() {
        let mut explicit = serde_json::json!({});
        apply_axp_voice_language_params(&mut explicit, Some("ms-MY"), &["en".into(), "zh".into()]);
        assert_eq!(explicit["language"], "ms");
        assert!(explicit.get("allowed_languages").is_none());

        let mut single = serde_json::json!({});
        apply_axp_voice_language_params(&mut single, None, &["en-US".into()]);
        assert_eq!(single["language"], "en");
        assert!(single.get("allowed_languages").is_none());

        let mut multi = serde_json::json!({});
        apply_axp_voice_language_params(&mut multi, None, &["en-US".into(), "ms".into()]);
        assert!(multi.get("language").is_none());
        assert_eq!(multi["allowed_languages"], serde_json::json!(["en", "ms"]));
        assert_eq!(
            multi["primary_language_bias"],
            serde_json::json!(DEFAULT_PRIMARY_LANGUAGE_BIAS)
        );
    }

    #[test]
    fn cantonese_support_detects_v3_turbo_and_filters_v2_models() {
        let v2_path = std::path::Path::new("/models/whisper-small-q6");
        let v3_path = std::path::Path::new("/models/whisper-large-v3-turbo-q6");
        assert!(!crate::whisper_install::whisper_model_supports_cantonese(
            v2_path
        ));
        assert!(crate::whisper_install::whisper_model_supports_cantonese(
            v3_path
        ));
        assert!(crate::whisper_install::whisper_model_is_english_only(
            std::path::Path::new("/models/whisper-small.en-q6")
        ));
        assert!(!crate::whisper_install::whisper_model_is_english_only(
            v3_path
        ));

        let prefs = vec!["yue".to_string(), "en".to_string()];
        let mut allowed_v2 = resolve_whisper_allowed_languages(&prefs);
        if !crate::whisper_install::whisper_model_supports_cantonese(v2_path) {
            allowed_v2.retain(|c| c != "yue");
        }
        assert_eq!(allowed_v2, vec!["en"]);

        let mut allowed_v3 = resolve_whisper_allowed_languages(&prefs);
        if !crate::whisper_install::whisper_model_supports_cantonese(v3_path) {
            allowed_v3.retain(|c| c != "yue");
        }
        assert_eq!(allowed_v3, vec!["yue", "en"]);
    }
}
