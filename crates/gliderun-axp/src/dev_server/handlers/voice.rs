//! Voice synthesis, audio-run, and bidirectional realtime live-session tool handlers.

use std::sync::Arc;

use axp_core::{CapToken, InProcessFuture, InProcessProviderBuilder, InvocationContext};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde::Deserialize;
use serde_json::{Value, json};

use gliderun_core::runner::RunConfig;
use gliderun_core::trace::TraceBus;
use gliderun_providers::config::load_providers_config;
use gliderun_providers::config_ops;
use gliderun_providers::live::{LiveRegistry, LiveSessionConfig};
use gliderun_providers::provider::ProviderSpec;
use gliderun_providers::voice::{SpeakOptions, TranscribeRequest, VoiceRegistry};
use gliderun_types::ExecutionMode;

use super::super::mode_allowed;
use super::super::state::{
    DevServerState, RunActiveGuard, axp_exec_err, axp_invalid_params, json_out, json_out_with_ctx,
};
use super::super::tools::{parse_backend, parse_mode, tool_annotations};

pub(super) fn register(
    builder: InProcessProviderBuilder,
    state: Arc<DevServerState>,
    effective_max: ExecutionMode,
) -> InProcessProviderBuilder {
    builder
        .capability_with_meta(
            "gliderun.voice_engines",
            "List all speech-to-text and text-to-speech engines",
            "voice_engines() -> [VoiceStatus]",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.voice_engines")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let cfg = load_providers_config(None).ok().flatten();
                    let reg = VoiceRegistry::with_defaults_and_config(cfg.as_ref());
                    json_out(&reg.statuses())
                })
            },
        )
        .capability_with_meta(
            "gliderun.voice_status",
            "Report installed voice model status (VAD, Whisper, Smart Turn v3) and engines",
            "voice_status() -> VoiceSetupStatus",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.voice_status")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move { json_out(&config_ops::get_voice_setup_status()) })
            },
        )
        .capability_with_meta(
            "gliderun.live_providers",
            "List all realtime audio and vision backends",
            "live_providers() -> [ProviderStatus]",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.live_providers")),
            move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    let reg = LiveRegistry::with_defaults();
                    json_out(&reg.statuses())
                })
            },
        )
        .capability_with_meta(
            "gliderun.run_audio",
            "Transcribe an audio file or WAV payload and execute the prompt",
            "run_audio(audio_path?, wav_base64?, voice_engine?, model_dir?, language?, mode?, provider?, backend?, monitor_id?) -> RunOutcome",
            json!({
                "type": "object",
                "properties": {
                    "audio_path": { "type": "string" },
                    "wav_base64": { "type": "string" },
                    "voice_engine": { "type": "string" },
                    "model_dir": { "type": "string" },
                    "language": { "type": "string" },
                    "mode": { "type": "string", "enum": ["dry_run", "confirm", "guide", "live"] },
                    "provider": { "type": "string" },
                    "backend": { "type": "string", "enum": ["demo", "auto", "linux", "macos", "windows"] },
                    "monitor_id": { "type": "string" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.run_audio")),
            {
                let state = Arc::clone(&state);
                move |args, ctx| {
                    let state = Arc::clone(&state);
                    let axp_session_id = ctx.session_id.0.clone();
                    let axp_job_id = ctx.job_id.0.clone();
                    Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        audio_path: Option<String>,
                        wav_base64: Option<String>,
                        voice_engine: Option<String>,
                        model_dir: Option<String>,
                        language: Option<String>,
                        mode: Option<String>,
                        provider: Option<String>,
                        backend: Option<String>,
                        monitor_id: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let mode = parse_mode(parsed.mode.as_deref())?;
                    if !mode_allowed(effective_max, mode) {
                        return Err(axp_exec_err(format!(
                            "mode {mode:?} exceeds server max_mode {effective_max:?}"
                        )));
                    }
                    let backend_kind = parse_backend(parsed.backend.as_deref())?;
                    let provider_spec = match parsed.provider.as_deref() {
                        Some(name) => ProviderSpec::parse(name)
                            .map_err(|e| axp_invalid_params(e.to_string()))?,
                        None => ProviderSpec::demo(),
                    };

                    let mut temp_path: Option<std::path::PathBuf> = None;
                    let resolved_audio_path = if let Some(b64) = parsed.wav_base64.as_deref() {
                        let bytes = BASE64
                            .decode(b64.trim())
                            .map_err(|e| axp_invalid_params(format!("invalid wav_base64: {e}")))?;
                        let nanos = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_nanos())
                            .unwrap_or(0);
                        let path = std::env::temp_dir()
                            .join(format!("gliderun-audio-{}-{nanos}.wav", std::process::id()));
                        tokio::fs::write(&path, &bytes)
                            .await
                            .map_err(|e| axp_exec_err(format!("failed to write temp WAV: {e}")))?;
                        let s = path.to_string_lossy().into_owned();
                        temp_path = Some(path);
                        s
                    } else if let Some(p) = parsed.audio_path {
                        p
                    } else {
                        return Err(axp_invalid_params(
                            "either audio_path or wav_base64 must be provided",
                        ));
                    };

                    struct TempFileGuard(std::path::PathBuf);
                    impl Drop for TempFileGuard {
                        fn drop(&mut self) {
                            let _ = std::fs::remove_file(&self.0);
                        }
                    }
                    let _temp_guard = temp_path.map(TempFileGuard);
                    let runtime_voice = gliderun_providers::config::load_runtime_config(None)
                        .ok()
                        .flatten()
                        .map(|cfg| cfg.voice)
                        .unwrap_or_default();
                    let req = TranscribeRequest {
                        audio_path: resolved_audio_path,
                        model_dir: parsed.model_dir,
                        language: parsed.language,
                        preferred_languages: runtime_voice.preferred_languages.clone(),
                    };
                    let voice_reg = VoiceRegistry::with_defaults();
                    let engine = match parsed.voice_engine.as_deref() {
                        Some(id) => voice_reg.get(id).map_err(|e| axp_exec_err(e.to_string()))?,
                        None => voice_reg
                            .default_stt_engine()
                            .ok_or_else(|| axp_exec_err("no available STT voice engine"))?,
                    };
                    let transcript = engine
                        .transcribe(&req)
                        .await
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    if transcript.text.trim().is_empty() {
                        return Err(axp_exec_err(format!(
                            "voice engine `{}` returned an empty transcript",
                            transcript.engine
                        )));
                    }

                    let run_id = format!(
                        "audio-{}",
                        CapToken::generate()
                            .map(|t| t.expose().to_owned())
                            .unwrap_or_else(|_| "0".into())
                    );
                    {
                        let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                        if inner.status != "idle" {
                            return Err(axp_exec_err(format!(
                                "another run is already active (state={})",
                                inner.status
                            )));
                        }
                        inner.status = "running";
                        inner.run_id = Some(run_id.clone());
                        inner.last_error = None;
                        inner.last_outcome = None;
                        inner.trace_events.clear();
                        inner.trace_rev += 1;
                        inner.status_rev += 1;
                    }
                    let active_guard = RunActiveGuard {
                        state: Arc::clone(&state),
                        run_id,
                        armed: true,
                    };
                    let trace_bus = TraceBus::new(256);
                    let mut rx = trace_bus.subscribe();
                    let state_for_trace = Arc::clone(&state);
                    let trace_task = tokio::spawn(async move {
                        loop {
                            match rx.recv().await {
                                Ok(ev) => state_for_trace.push_trace(ev),
                                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {
                                    continue;
                                }
                                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                            }
                        }
                    });
                    let config = RunConfig {
                        monitor_id: parsed.monitor_id,
                        preferred_languages: runtime_voice.preferred_languages,
                        response_language_policy: runtime_voice.response_language_policy,
                        ..Default::default()
                    };
                    let screen_hub = state.screen_hub_for_backend(backend_kind);
                    let spec = gliderun_core::task_runtime::RunSpec {
                        prompt: transcript.text,
                        source: gliderun_types::domain::InputSource::Voice,
                        kind: gliderun_core::task_runtime::TaskKind::ComputerUse,
                        mode,
                        submission_policy: gliderun_types::SubmissionPolicy::ReplaceForeground,
                        provider: provider_spec,
                        backend_kind,
                        scope: config.scope.clone(),
                        scope_override: None,
                        config,
                        trust_policy: Some(gliderun_policy::safety::TrustPolicy::load_default()),
                        target_window: None,
                        use_session: true,
                        initial_run_state: None,
                        semantic_judge: None,
                        custom_planners: None,
                        voice: None,
                        cached_ocr: None,
                        trace_bus: Some(trace_bus),
                        screen_hub,
                        capture_guard: None,
                    };
                    let handle = state
                        .supervisor
                        .submit_computer_use(spec)
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    let res = handle.wait().await;
                    let _ = trace_task.await;
                    drop(active_guard);
                    let outcome = match res {
                        Ok(o) => {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.last_outcome = Some(o.clone());
                            o
                        }
                        Err(err) => {
                            let msg = err.to_string();
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.last_error = Some(msg.clone());
                            return Err(axp_exec_err(msg));
                        }
                    };
                    json_out_with_ctx(&outcome, &axp_session_id, &axp_job_id)
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.tts_voices",
            "List available voices for a TTS engine",
            "tts_voices(engine_id?: string) -> { engine: string, voices: VoiceInfo[] }",
            json!({
                "type": "object",
                "properties": {
                    "engine_id": { "type": "string" }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.tts_voices")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        engine_id: Option<String>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let cfg = load_providers_config(None).ok().flatten();
                    let reg = VoiceRegistry::with_defaults_and_config(cfg.as_ref());
                    let engine = match parsed.engine_id.as_deref() {
                        Some(id) => reg.get(id).map_err(|e| axp_exec_err(e.to_string()))?,
                        None => reg
                            .default_tts_engine()
                            .ok_or_else(|| axp_exec_err("no available TTS voice engine"))?,
                    };
                    let voices = engine
                        .list_voices()
                        .await
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&json!({
                        "engine": engine.id(),
                        "voices": voices,
                    }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.speak",
            "Synthesize text into base64-encoded WAV audio",
            "speak(text: string, engine_id?: string, engine?: string, voice?: string, style?: string, speed?: f32) -> { wav_base64: string, engine: string, speed_applied: bool }",
            json!({
                "type": "object",
                "properties": {
                    "text": { "type": "string" },
                    "engine_id": { "type": "string" },
                    "engine": { "type": "string" },
                    "voice": { "type": "string" },
                    "style": { "type": "string" },
                    "speed": { "type": "number" }
                },
                "required": ["text"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.speak")),
            move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                Box::pin(async move {
                    #[derive(Deserialize)]
                    struct Args {
                        text: String,
                        engine_id: Option<String>,
                        engine: Option<String>,
                        voice: Option<String>,
                        style: Option<String>,
                        speed: Option<f32>,
                    }
                    let parsed: Args = serde_json::from_value(args.clone())
                        .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                    let cfg = load_providers_config(None).ok().flatten();
                    let reg = VoiceRegistry::with_defaults_and_config(cfg.as_ref());
                    let engine = match parsed.engine_id.as_deref() {
                        Some(id) => reg.get(id).map_err(|e| axp_exec_err(e.to_string()))?,
                        None => reg
                            .default_tts_engine()
                            .ok_or_else(|| axp_exec_err("no available TTS voice engine"))?,
                    };
                    let opts = SpeakOptions {
                        voice: parsed.voice,
                        style: parsed.style,
                        speed: parsed.speed,
                        engine: parsed.engine,
                    };
                    let out = engine
                        .speak_detailed(&parsed.text, &opts)
                        .await
                        .map_err(|e| axp_exec_err(e.to_string()))?;
                    json_out(&json!({
                        "wav_base64": BASE64.encode(&out.wav_bytes),
                        "engine": out.engine,
                        "speed_applied": out.speed_applied,
                    }))
                })
            },
        )
        .capability_with_meta(
            "gliderun.live_start",
            "Connect and store a bidirectional realtime audio session",
            "live_start(provider?: string, model?: string, system_prompt?: string, sample_rate_hz?: u32) -> { started: bool }",
            json!({
                "type": "object",
                "properties": {
                    "provider": { "type": "string" },
                    "model": { "type": "string" },
                    "system_prompt": { "type": "string" },
                    "sample_rate_hz": { "type": "integer", "minimum": 8000 }
                },
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.live_start")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    let axp_session_id = ctx.session_id.0.clone();
                    let axp_job_id = ctx.job_id.0.clone();
                    Box::pin(async move {
                        if !mode_allowed(effective_max, ExecutionMode::Live) {
                            return Err(axp_invalid_params(
                                "live sessions are disabled; start dev-server with --allow-live and --max-mode live",
                            ));
                        }
                        #[derive(Deserialize)]
                        struct Args {
                            provider: Option<String>,
                            model: Option<String>,
                            system_prompt: Option<String>,
                            sample_rate_hz: Option<u32>,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let reg = LiveRegistry::with_defaults();
                        let provider_id = parsed.provider.as_deref().unwrap_or("gemini-live");
                        let provider = reg
                            .resolve(provider_id)
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        let runtime_voice = gliderun_providers::config::load_runtime_config(None)
                            .ok()
                            .flatten()
                            .map(|cfg| cfg.voice)
                            .unwrap_or_default();
                        let cfg = LiveSessionConfig {
                            model: parsed
                                .model
                                .unwrap_or_else(|| provider.default_model().to_string()),
                            system_prompt: gliderun_providers::live::append_language_directive(
                                parsed.system_prompt,
                                &runtime_voice,
                            ),
                            speak_replies: false,
                            sample_rate_hz: parsed.sample_rate_hz.unwrap_or(16000),
                        };
                        let sess = provider
                            .connect(&cfg)
                            .await
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        {
                            let mut guard = state.live_session.lock().await;
                            *guard = Some(Arc::new(tokio::sync::Mutex::new(sess)));
                        }
                        {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.live_active = true;
                            inner.status_rev += 1;
                        }
                        json_out_with_ctx(
                            &json!({ "started": true, "provider": provider_id }),
                            &axp_session_id,
                            &axp_job_id,
                        )
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.live_audio",
            "Stream a base64-encoded PCM16 audio chunk into the active session",
            "live_audio(pcm16_b64: string) -> { sent_bytes: usize }",
            json!({
                "type": "object",
                "properties": { "pcm16_b64": { "type": "string" } },
                "required": ["pcm16_b64"],
                "additionalProperties": false
            }),
            None,
            Some(tool_annotations("gliderun.live_audio")),
            {
                let state = Arc::clone(&state);
                move |args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        #[derive(Deserialize)]
                        struct Args {
                            pcm16_b64: String,
                        }
                        let parsed: Args = serde_json::from_value(args.clone())
                            .map_err(|e| axp_invalid_params(format!("invalid args: {e}")))?;
                        let bytes = BASE64
                            .decode(parsed.pcm16_b64.trim())
                            .map_err(|e| axp_invalid_params(format!("invalid pcm16_b64: {e}")))?;
                        let handle = {
                            let guard = state.live_session.lock().await;
                            guard.clone()
                        };
                        let Some(handle) = handle else {
                            return Err(axp_exec_err("no active live session"));
                        };
                        let sess = handle.lock().await;
                        sess.send_audio(&bytes)
                            .await
                            .map_err(|e| axp_exec_err(e.to_string()))?;
                        json_out(&json!({ "sent_bytes": bytes.len() }))
                    })
                }
            },
        )
        .capability_with_meta(
            "gliderun.live_stop",
            "Close the active realtime audio and vision session",
            "live_stop() -> { closed: bool }",
            json!({ "type": "object", "properties": {}, "additionalProperties": false }),
            None,
            Some(tool_annotations("gliderun.live_stop")),
            {
                let state = Arc::clone(&state);
                move |_args: &Value, _ctx: InvocationContext| -> InProcessFuture<'_> {
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        let handle = {
                            let mut guard = state.live_session.lock().await;
                            guard.take()
                        };
                        let closed = if let Some(handle) = handle {
                            let sess = handle.lock().await;
                            let _ = sess.close().await;
                            true
                        } else {
                            false
                        };
                        {
                            let mut inner = state.inner.lock().unwrap_or_else(|e| e.into_inner());
                            inner.live_active = false;
                            inner.status_rev += 1;
                        }
                        json_out(&json!({ "closed": closed }))
                    })
                }
            },
        )
}
