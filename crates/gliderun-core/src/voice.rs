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

use crate::error::{GlideError, GlideResult};

/// Input parameters for transcribing an audio file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeRequest {
    pub audio_path: String,
    pub model_dir: Option<String>,
    pub language: Option<String>,
}

/// Output produced by a [`VoiceProvider`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscribeResult {
    pub engine: String,
    pub text: String,
    pub raw: serde_json::Value,
}

/// Availability status for a registered voice engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceStatus {
    pub id: String,
    pub available: bool,
    pub detail: String,
}

/// Optional parameters for text-to-speech synthesis.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpeakOptions {
    pub voice: Option<String>,
    pub style: Option<String>,
    pub speed: Option<f32>,
}

/// Extensible voice/STT provider trait.
pub trait VoiceProvider: Send + Sync {
    /// Canonical engine identifier (e.g. `"axp-voice"`, `"whisper-http"`).
    fn id(&self) -> &str;

    /// Reports availability and configuration details.
    fn status(&self) -> VoiceStatus;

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

    /// Creates a registry populated with built-in voice adapters.
    pub fn with_defaults() -> Self {
        let mut reg = Self::new();
        #[cfg(feature = "plugin-voice")]
        reg.register(Arc::new(AxpVoicePluginProvider::new()));
        reg.register(Arc::new(WhisperHttpVoiceProvider::loopback()));
        reg.register(Arc::new(GeminiVoiceProvider::new()));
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
        Self {
            base_url: "https://generativelanguage.googleapis.com/v1beta/models".to_string(),
            stt_model: "gemini-3.5-flash-lite".to_string(),
            tts_model: "gemini-3.8-flash-lite-tts".to_string(),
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
        }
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
            let prompt = match language {
                Some(lang) if !lang.trim().is_empty() => format!(
                    "Transcribe this spoken command verbatim in language `{}`. Return ONLY the transcript text, no quotes or commentary.",
                    lang.trim()
                ),
                _ => "Transcribe this spoken command verbatim. Return ONLY the transcript text, no quotes or commentary.".to_string(),
            };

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

fn wrap_pcm16_mono_wav(pcm: &[u8], sample_rate: u32) -> Vec<u8> {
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
        lower.starts_with("http://127.0.0.1")
            || lower.starts_with("http://[::1]")
            || lower.starts_with("http://localhost")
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
        }
    }

    fn transcribe<'a>(
        &'a self,
        req: &'a TranscribeRequest,
    ) -> BoxFuture<'a, GlideResult<TranscribeResult>> {
        let url = self.endpoint_url.clone();
        let path = req.audio_path.clone();
        let language = req.language.clone();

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
                Some(lang) if !lang.trim().is_empty() => {
                    let sep = if url.contains('?') { '&' } else { '?' };
                    format!("{url}{sep}language={}", lang.trim())
                }
                _ => url.clone(),
            };
            let request = client
                .post(&target_url)
                .header("content-type", "application/octet-stream")
                .body(bytes);

            let resp = request.send().await.map_err(|err| {
                GlideError::Provider(format!("whisper-http request failed: {err}"))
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
        VoiceStatus {
            id: self.id().into(),
            available: true,
            detail: format!("axp-cu-plugin-voice {} (in-process voxr)", meta.version),
        }
    }

    fn transcribe<'a>(
        &'a self,
        req: &'a TranscribeRequest,
    ) -> BoxFuture<'a, GlideResult<TranscribeResult>> {
        let path = req.audio_path.clone();
        let model_dir = req.model_dir.clone();
        let language = req.language.clone();

        Box::pin(async move {
            let mut args = serde_json::json!({ "path": path });
            if let Some(dir) = model_dir {
                args["model_dir"] = serde_json::Value::String(dir);
            }
            if let Some(lang) = language {
                args["language"] = serde_json::Value::String(lang);
            }

            let backend = crate::backend::DesktopBackend::Demo;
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
            let backend = crate::backend::DesktopBackend::Demo;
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
}
