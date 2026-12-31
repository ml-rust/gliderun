use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use gliderun_core::{
    ExecutionMode, RunOutcome, SpeakOptions, TranscribeRequest, VoiceRegistry, WhisperModelKind,
};
use serde::Serialize;
use tauri::{Emitter, Manager, State};

use crate::commands::{
    SessionTraceState, record_live_trace_event, run_prompt_inner, voice_turn_action_to_json,
};
use crate::state::*;

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_audio(
    app: tauri::AppHandle,
    supervisor: State<'_, SharedTaskSupervisor>,
    warm: State<'_, WarmRegistries>,
    last_target: State<'_, LastTargetWindow>,
    session_trace: State<'_, SessionTraceState>,
    runtime_cfg: State<'_, SharedRuntimeConfig>,
    audio_path: String,
    voice_engine: Option<String>,
    model_dir: Option<String>,
    language: Option<String>,
    mode: ExecutionMode,
    provider: String,
    use_demo_backend: bool,
    monitor_id: Option<String>,
    monitor_ids: Option<Vec<String>>,
    action_speed: Option<gliderun_core::ActionSpeed>,
    window_id: Option<String>,
    window_ids: Option<Vec<String>>,
    allow_focus_fallback: Option<bool>,
) -> Result<RunOutcome, String> {
    let model_dir = model_dir.and_then(|s| {
        let t = s.trim().to_string();
        if t.is_empty() { None } else { Some(t) }
    });
    emit_hud_overlay(&app, "Listening…", "");
    let voice_reg = warm.voice_snapshot();
    let engine = match voice_engine
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(id) => voice_reg.get(id).map_err(|e| e.to_string())?,
        None => voice_reg
            .default_stt_engine()
            .ok_or_else(|| "no available voice engine".to_string())?,
    };
    let preferred_languages = runtime_cfg
        .0
        .read()
        .map(|g| g.voice.preferred_languages.clone())
        .unwrap_or_default();
    let raw = match engine
        .transcribe(&TranscribeRequest {
            audio_path,
            model_dir,
            language,
            preferred_languages,
        })
        .await
    {
        Ok(text) => text,
        Err(err) => {
            clear_hud_overlay(&app);
            return Err(err.to_string());
        }
    };
    let Some(clean) = gliderun_core::voice::sanitize_transcript(&raw.text) else {
        clear_hud_overlay(&app);
        return Err("empty transcript".to_string());
    };
    run_prompt_inner(
        &app,
        &supervisor,
        &warm,
        &last_target,
        &session_trace,
        clean,
        gliderun_core::InputSource::Voice,
        mode,
        provider,
        use_demo_backend,
        monitor_id,
        monitor_ids,
        window_id,
        window_ids,
        allow_focus_fallback,
        action_speed,
    )
    .await
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct SpeakReplyPayload {
    wav_base64: String,
    speed_applied: bool,
    engine: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub(crate) struct SpeakStreamPayload {
    sample_rate: u32,
    speed_applied: bool,
    engine: String,
}

#[tauri::command]
pub(crate) async fn speak_reply(
    warm: State<'_, WarmRegistries>,
    engine_id: Option<String>,
    text: String,
    voice: Option<String>,
    style: Option<String>,
    speed: Option<f32>,
    tts_engine: Option<String>,
) -> Result<SpeakReplyPayload, String> {
    let voice_reg = warm.voice_snapshot();
    let engine = match engine_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(id) => voice_reg.get(id).map_err(|e| e.to_string())?,
        None => voice_reg
            .default_tts_engine()
            .ok_or_else(|| "no available voice engine".to_string())?,
    };
    let opts = SpeakOptions {
        voice,
        style,
        speed,
        engine: tts_engine,
    };
    let detailed = engine
        .speak_detailed(&text, &opts)
        .await
        .map_err(|e| e.to_string())?;
    Ok(SpeakReplyPayload {
        wav_base64: base64::engine::general_purpose::STANDARD.encode(&detailed.wav_bytes),
        speed_applied: detailed.speed_applied,
        engine: detailed.engine,
    })
}

#[tauri::command]
pub(crate) async fn speak_reply_stream(
    app: tauri::AppHandle,
    text: String,
    voice: Option<String>,
    speed: Option<f32>,
    tts_engine: Option<String>,
) -> Result<SpeakStreamPayload, String> {
    let cancel = reset_tts_cancel(&app);
    let cancel_cb = Arc::clone(&cancel);
    let app_cb = app.clone();
    let result = tokio::task::spawn_blocking(move || {
        gliderun_core::synthesize_local_tts_stream(
            text,
            gliderun_core::SpeakOptions {
                voice,
                style: None,
                speed,
                engine: tts_engine,
            },
            |samples: &[f32], sample_rate: u32| {
                if cancel_cb.load(Ordering::Relaxed) {
                    return Err("cancelled".to_string());
                }
                let wav = gliderun_core::f32_samples_to_pcm16_wav(samples, sample_rate);
                let pcm_bytes = if wav.len() > 44 { &wav[44..] } else { &[] };
                let pcm_base64 = base64::engine::general_purpose::STANDARD.encode(pcm_bytes);
                let _ = app_cb.emit(
                    "gliderun://tts-chunk",
                    serde_json::json!({
                        "pcm_base64": pcm_base64,
                        "sample_rate": sample_rate,
                    }),
                );
                Ok(())
            },
        )
    })
    .await
    .map_err(|e| format!("tts stream task join failed: {e}"))?;
    let (sample_rate, speed_applied, engine) = match result {
        Ok(v) => v,
        Err(_) if cancel.load(Ordering::Relaxed) => return Err("cancelled".to_string()),
        Err(e) => return Err(e.to_string()),
    };
    Ok(SpeakStreamPayload {
        sample_rate,
        speed_applied,
        engine,
    })
}

#[tauri::command]
pub(crate) fn cancel_tts_stream(app: tauri::AppHandle) {
    cancel_active_tts(&app);
}

#[tauri::command]
pub(crate) async fn tts_voices(
    warm: State<'_, WarmRegistries>,
    engine_id: Option<String>,
) -> Result<Vec<gliderun_core::VoiceInfo>, String> {
    let voice_reg = warm.voice_snapshot();
    let engine = match engine_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(id) => voice_reg.get(id).map_err(|e| e.to_string())?,
        None => voice_reg
            .default_tts_engine()
            .ok_or_else(|| "no available voice engine".to_string())?,
    };
    engine.list_voices().await.map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn tts_status() -> Result<gliderun_core::TtsStatus, String> {
    Ok(gliderun_core::tts_status())
}

#[tauri::command]
pub(crate) async fn install_tts_models(
    app: tauri::AppHandle,
    warm: State<'_, WarmRegistries>,
    model: Option<String>,
) -> Result<gliderun_core::TtsStatus, String> {
    let kind = match model.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => gliderun_core::TtsModelKind::from_id(raw).ok_or_else(|| {
            format!("unknown TTS model '{raw}' (expected kokoro-82m, vits-en, or voxcpm2)")
        })?,
        None => gliderun_core::TtsModelKind::Kokoro82m,
    };
    gliderun_core::install_tts_models(kind, None, |file, downloaded, total| {
        let pct = if let Some(t) = total.filter(|&t| t > 0) {
            ((downloaded as f64 / t as f64) * 100.0).min(100.0)
        } else {
            0.0
        };
        let _ = app.emit(
            "gliderun://model-progress",
            serde_json::json!({ "kind": "tts", "percent": pct, "message": file }),
        );
    })
    .await
    .map_err(|e| e.to_string())?;
    gliderun_core::clear_voice_caches_async().await;
    warm.reload_voice();
    Ok(gliderun_core::tts_status())
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn transcribe_wav_bytes_inner(
    app: Option<&tauri::AppHandle>,
    vad_gate: &SharedVadGate,
    whisper_gate: Option<&SharedWhisperGate>,
    voice_reg: Arc<VoiceRegistry>,
    voice_engine: Option<&str>,
    model_dir: Option<&str>,
    language: Option<&str>,
    preferred_languages: &[String],
    wav_bytes: Vec<u8>,
    skip_vad: bool,
) -> Result<Option<String>, String> {
    let speech_wav = if skip_vad {
        wav_bytes
    } else {
        let vad_arc = Arc::clone(&vad_gate.0);
        let trimmed_wav = tokio::task::spawn_blocking(move || {
            let mut gate = vad_arc.blocking_lock();
            gate.extract_speech_wav(&wav_bytes)
        })
        .await
        .map_err(|err| format!("VAD task failed: {err}"))?;

        let Some(speech_wav) = trimmed_wav else {
            return Ok(None);
        };
        speech_wav
    };

    let use_local_axp_voice = match voice_engine.map(str::trim).filter(|s| !s.is_empty()) {
        Some(id) => id == "axp-voice",
        None => voice_reg
            .default_stt_engine()
            .is_some_and(|engine| engine.id() == "axp-voice"),
    };

    let (raw, detected_language) = if use_local_axp_voice {
        let _whisper_permit = match whisper_gate {
            Some(gate) => Some(
                Arc::clone(&gate.0.sem)
                    .acquire_owned()
                    .await
                    .map_err(|_| "whisper semaphore closed".to_string())?,
            ),
            None => None,
        };
        let bytes_for_stt = speech_wav.clone();
        let model_dir_path = model_dir
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let lang_opt = language
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let prefs_for_stt = preferred_languages.to_vec();
        let in_memory = tokio::task::spawn_blocking(move || {
            gliderun_core::transcribe_local_wav_bytes_detailed(
                &bytes_for_stt,
                model_dir_path.as_deref(),
                lang_opt.as_deref(),
                &prefs_for_stt,
            )
        })
        .await
        .map_err(|err| format!("local transcription task failed: {err}"))?;

        if let Some(res) = in_memory {
            let out = res.map_err(|err| err.to_string())?;
            (out.text, out.detected_language)
        } else {
            return Err("local Whisper model is not installed or failed to transcribe".to_string());
        }
    } else {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let tmp_path = std::env::temp_dir().join(format!("gliderun-voice-{nanos}.wav"));
        {
            use std::io::Write as _;
            let mut opts = std::fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut file = opts
                .open(&tmp_path)
                .map_err(|err| format!("failed to buffer audio: {err}"))?;
            file.write_all(&speech_wav)
                .map_err(|err| format!("failed to buffer audio: {err}"))?;
        }
        let engine = match voice_engine.map(str::trim).filter(|s| !s.is_empty()) {
            Some(id) => voice_reg.get(id).map_err(|e| e.to_string())?,
            None => voice_reg
                .default_stt_engine()
                .ok_or_else(|| "no available voice engine".to_string())?,
        };
        let res = engine
            .transcribe(&TranscribeRequest {
                audio_path: tmp_path.to_string_lossy().into_owned(),
                model_dir: model_dir
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
                language: language
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string),
                preferred_languages: preferred_languages.to_vec(),
            })
            .await
            .map_err(|e| e.to_string());
        let _ = std::fs::remove_file(&tmp_path);
        (res?.text, None)
    };

    let clean = gliderun_core::voice::sanitize_transcript(&raw);
    let is_hallucination = gliderun_core::voice::is_whisper_hallucination(&raw)
        || clean
            .as_deref()
            .is_some_and(gliderun_core::voice::is_whisper_hallucination);
    if is_hallucination {
        if let Some(app_handle) = app {
            let timestamp_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64;
            let detail = match detected_language.as_deref() {
                Some(dlang) => format!("[{dlang}] {}", raw.trim()),
                None => raw.trim().to_string(),
            };
            record_live_trace_event(
                app_handle,
                gliderun_core::TraceEvent::VoiceEvent {
                    stage: "stt".to_string(),
                    outcome: "dropped_hallucination".to_string(),
                    detail: Some(detail),
                    latency_ms: None,
                    timestamp_ms,
                },
            );
        }
        return Ok(None);
    }

    if clean.is_some()
        && let Some(app_handle) = app
        && let Some(dlang) = &detected_language
    {
        let timestamp_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        record_live_trace_event(
            app_handle,
            gliderun_core::TraceEvent::VoiceEvent {
                stage: "stt".to_string(),
                outcome: "detected_language".to_string(),
                detail: Some(dlang.clone()),
                latency_ms: None,
                timestamp_ms,
            },
        );
    }

    Ok(clean)
}

pub(crate) const VOICE_WAKE_WORDS: &[&str] = &[
    "hey gliderun",
    "hi gliderun",
    "gliderun",
    "hey glide",
    "hey computer",
    "computer",
];

#[derive(Serialize)]
pub(crate) struct TranscribedVoice {
    text: String,
    wake_word_addressed: bool,
}

pub(crate) fn evaluate_and_emit_engagement(
    app: &tauri::AppHandle,
    engagement: &SharedEngagement,
    clean: &str,
    addressing_mode: Option<&str>,
    listen_mode: Option<&str>,
    language: Option<&str>,
) -> Option<TranscribedVoice> {
    let parsed_mode = parse_addressing_mode(addressing_mode);
    let parsed_listen_mode = parse_listen_mode(listen_mode);
    let screen_terms = if parsed_mode == gliderun_core::AddressingMode::Smart {
        app.try_state::<SharedScreenHub>()
            .and_then(|hub_state| hub_state.0.as_ref().map(|hub| hub.latest_screen_terms()))
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let now = std::time::Instant::now();
    let (decision, snap) = {
        let mut guard = engagement.0.lock().unwrap_or_else(|p| p.into_inner());
        let decision = guard.evaluate_transcript_with_context_at(
            now,
            clean,
            parsed_mode,
            VOICE_WAKE_WORDS,
            parsed_listen_mode,
            language,
            &screen_terms,
        );
        let snap = engagement_snapshot_at(&guard, now);
        (decision, snap)
    };
    match decision {
        gliderun_core::EngagementDecision::Accept {
            text,
            wake_word_addressed,
            woke_from_standby,
        } => {
            if woke_from_standby {
                record_voice_engagement_trace(app, "intent", "engaged_wake", Some(text.clone()));
            }
            emit_engagement_state(app, snap.0, snap.1);
            Some(TranscribedVoice {
                text,
                wake_word_addressed,
            })
        }
        gliderun_core::EngagementDecision::WakeOnly => {
            record_voice_engagement_trace(app, "intent", "engaged_wake", Some(clean.to_string()));
            emit_engagement_state(app, snap.0, snap.1);
            None
        }
        gliderun_core::EngagementDecision::Dismiss { detail } => {
            record_voice_engagement_trace(app, "intent", "engaged_dismissed", Some(detail));
            emit_engagement_state(app, snap.0, snap.1);
            None
        }
        gliderun_core::EngagementDecision::Drop {
            stage,
            outcome,
            detail,
        } => {
            record_voice_engagement_trace(app, stage, outcome, Some(detail));
            None
        }
    }
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn transcribe_audio_bytes(
    app: tauri::AppHandle,
    warm: State<'_, WarmRegistries>,
    vad_gate: State<'_, SharedVadGate>,
    whisper_gate: State<'_, SharedWhisperGate>,
    engagement: State<'_, SharedEngagement>,
    runtime_cfg: State<'_, SharedRuntimeConfig>,
    wav_base64: String,
    voice_engine: Option<String>,
    model_dir: Option<String>,
    language: Option<String>,
    addressing_mode: Option<String>,
    listen_mode: Option<String>,
    skip_vad: Option<bool>,
) -> Result<Option<TranscribedVoice>, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(wav_base64.trim())
        .map_err(|err| format!("invalid base64 WAV: {err}"))?;
    let preferred_languages = runtime_cfg
        .0
        .read()
        .map(|g| g.voice.preferred_languages.clone())
        .unwrap_or_default();
    let Some(clean) = transcribe_wav_bytes_inner(
        Some(&app),
        &vad_gate,
        Some(&whisper_gate),
        warm.voice_snapshot(),
        voice_engine.as_deref(),
        model_dir.as_deref(),
        language.as_deref(),
        &preferred_languages,
        bytes,
        skip_vad.unwrap_or(false),
    )
    .await?
    else {
        return Ok(None);
    };
    Ok(evaluate_and_emit_engagement(
        &app,
        &engagement,
        &clean,
        addressing_mode.as_deref(),
        listen_mode.as_deref(),
        language.as_deref(),
    ))
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_audio_bytes(
    app: tauri::AppHandle,
    supervisor: State<'_, SharedTaskSupervisor>,
    warm: State<'_, WarmRegistries>,
    last_target: State<'_, LastTargetWindow>,
    session_trace: State<'_, SessionTraceState>,
    vad_gate: State<'_, SharedVadGate>,
    whisper_gate: State<'_, SharedWhisperGate>,
    engagement: State<'_, SharedEngagement>,
    runtime_cfg: State<'_, SharedRuntimeConfig>,
    wav_base64: String,
    voice_engine: Option<String>,
    model_dir: Option<String>,
    language: Option<String>,
    addressing_mode: Option<String>,
    mode: ExecutionMode,
    provider: String,
    use_demo_backend: bool,
    request_id: Option<u64>,
    action_speed: Option<gliderun_core::ActionSpeed>,
) -> Result<Option<RunOutcome>, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(wav_base64.trim())
        .map_err(|err| format!("invalid base64 WAV: {err}"))?;

    let preferred_languages = runtime_cfg
        .0
        .read()
        .map(|g| g.voice.preferred_languages.clone())
        .unwrap_or_default();
    let Some(clean) = transcribe_wav_bytes_inner(
        Some(&app),
        &vad_gate,
        Some(&whisper_gate),
        warm.voice_snapshot(),
        voice_engine.as_deref(),
        model_dir.as_deref(),
        language.as_deref(),
        &preferred_languages,
        bytes,
        false,
    )
    .await?
    else {
        return Ok(None);
    };
    let Some(accepted) = evaluate_and_emit_engagement(
        &app,
        &engagement,
        &clean,
        addressing_mode.as_deref(),
        Some("full"),
        language.as_deref(),
    ) else {
        return Ok(None);
    };
    let clean = accepted.text;

    let _ = app.emit(
        "gliderun://voice-accepted",
        serde_json::json!({
            "request_id": request_id,
            "text": clean,
        }),
    );

    let outcome = run_prompt_inner(
        &app,
        &supervisor,
        &warm,
        &last_target,
        &session_trace,
        clean,
        gliderun_core::InputSource::Voice,
        mode,
        provider,
        use_demo_backend,
        None,
        None,
        None,
        None,
        None,
        action_speed,
    )
    .await?;
    Ok(Some(outcome))
}

pub(crate) struct CachedTrustPolicy(pub(crate) std::sync::RwLock<gliderun_core::TrustPolicy>);

#[tauri::command]
pub(crate) async fn get_runtime_config() -> Result<gliderun_core::RuntimeConfig, String> {
    gliderun_core::load_runtime_config(None)
        .map(|o| o.unwrap_or_default())
        .map_err(|e| e.to_string())
}

pub(crate) static RUNTIME_CONFIG_SAVE_LOCK: tokio::sync::Mutex<()> =
    tokio::sync::Mutex::const_new(());

pub(crate) async fn persist_whisper_model_pref(
    runtime_cfg: &SharedRuntimeConfig,
    model: Option<String>,
) -> Result<(), String> {
    let _save_guard = RUNTIME_CONFIG_SAVE_LOCK.lock().await;
    let mut cfg = runtime_cfg.0.read().map(|g| g.clone()).unwrap_or_default();
    cfg.voice.whisper_model = model;
    cfg.normalize();
    let cfg_to_save = cfg.clone();
    tokio::task::spawn_blocking(move || gliderun_core::save_runtime_config(&cfg_to_save, None))
        .await
        .map_err(|e| format!("save runtime config task failed: {e}"))?
        .map_err(|e| e.to_string())?;
    if let Ok(mut guard) = runtime_cfg.0.write() {
        *guard = cfg;
    }
    Ok(())
}

#[tauri::command]
pub(crate) async fn save_runtime_config(
    app: tauri::AppHandle,
    mut config: gliderun_core::RuntimeConfig,
    runtime_cfg: State<'_, SharedRuntimeConfig>,
) -> Result<gliderun_core::RuntimeConfig, String> {
    config.normalize();
    let prev_whisper_model = {
        let _save_guard = RUNTIME_CONFIG_SAVE_LOCK.lock().await;
        let prev = runtime_cfg
            .0
            .read()
            .ok()
            .and_then(|g| g.voice.whisper_model.clone());
        let cfg_to_save = config.clone();
        tokio::task::spawn_blocking(move || gliderun_core::save_runtime_config(&cfg_to_save, None))
            .await
            .map_err(|e| format!("save runtime config task failed: {e}"))?
            .map_err(|e| e.to_string())?;
        if let Ok(mut guard) = runtime_cfg.0.write() {
            *guard = config.clone();
        }
        prev
    };
    let next_whisper_model = config.voice.whisper_model.clone();
    let next_kind = next_whisper_model
        .as_deref()
        .map(WhisperModelKind::from_str_loose);
    gliderun_core::set_preferred_whisper_model(next_kind);
    if prev_whisper_model != next_whisper_model {
        gliderun_core::clear_voice_caches_async().await;
        if let Some(warm) = app.try_state::<WarmRegistries>() {
            warm.reload_voice();
        }
    }
    if let Some(pipeline) = app.try_state::<SharedVoicePipeline>() {
        let mut guard = pipeline.0.lock().await;
        guard.set_speculation_onset_enabled(config.speculation.prefetch_on_speech_onset);
        guard.set_speculation_partial_enabled(config.speculation.mid_utterance_enabled);
        guard.set_partial_interval_ms(config.speculation.partial_interval_ms);
    }
    if let Some(spec_ctrl) = app.try_state::<SharedSpeculationController>() {
        spec_ctrl.set_config(config.speculation.clone());
    }
    if let Some(eng_state) = app.try_state::<SharedEngagement>() {
        let mut guard = eng_state.0.lock().unwrap_or_else(|p| p.into_inner());
        guard.set_timeout(std::time::Duration::from_secs(
            config.voice.engagement_timeout_secs,
        ));
    }
    Ok(config)
}

#[tauri::command]
pub(crate) fn get_trust_policy(
    cached: State<'_, CachedTrustPolicy>,
) -> Result<gliderun_core::TrustPolicy, String> {
    Ok(cached
        .0
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| gliderun_core::TrustPolicy::load_default()))
}

#[tauri::command]
pub(crate) fn save_trust_policy(
    preset: String,
    trusted_hosts: Vec<String>,
    cached: State<'_, CachedTrustPolicy>,
) -> Result<gliderun_core::TrustPolicy, String> {
    let preset_val = match preset.trim().to_ascii_lowercase().as_str() {
        "smooth" => gliderun_core::SafetyPreset::Smooth,
        "strict" => gliderun_core::SafetyPreset::Strict,
        "balanced" => gliderun_core::SafetyPreset::Balanced,
        other => return Err(format!("unknown safety preset: {other}")),
    };
    let policy = gliderun_core::TrustPolicy {
        preset: preset_val,
        trusted_hosts: trusted_hosts
            .into_iter()
            .map(|h| h.trim().to_string())
            .filter(|h| !h.is_empty())
            .collect(),
    };
    gliderun_core::save_trust_policy(&gliderun_core::default_safety_config_path(), &policy)
        .map_err(|e| e.to_string())?;
    let reloaded = gliderun_core::TrustPolicy::load_default();
    if let Ok(mut guard) = cached.0.write() {
        *guard = reloaded.clone();
    }
    Ok(reloaded)
}

#[tauri::command]
pub(crate) fn smart_turn_status() -> gliderun_core::SmartTurnStatus {
    gliderun_core::smart_turn_status()
}

#[tauri::command]
pub(crate) async fn install_smart_turn(
    smart_turn: State<'_, SharedSmartTurnState>,
) -> Result<gliderun_core::SmartTurnStatus, String> {
    gliderun_core::install_smart_turn(None)
        .await
        .map_err(|e| e.to_string())?;
    smart_turn.0.invalidate();
    gliderun_core::clear_voice_caches_async().await;
    Ok(gliderun_core::smart_turn_status())
}

#[tauri::command]
pub(crate) async fn prewarm_voice(
    warm: State<'_, WarmRegistries>,
    smart_turn: State<'_, SharedSmartTurnState>,
) -> Result<(), String> {
    let voice = warm.voice_snapshot();
    let st = smart_turn.0.clone();
    drop(tauri::async_runtime::spawn_blocking(move || {
        let _ = voice;
        let _ = st.get_or_load();
    }));
    let _ = gliderun_core::prewarm_local_tts().await;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub(crate) async fn push_voice_pcm(
    app: tauri::AppHandle,
    pcm16_base64: String,
    smart_turn_enabled: Option<bool>,
    mode: Option<String>,
    voice_engine: Option<String>,
    model_dir: Option<String>,
    language: Option<String>,
    addressing_mode: Option<String>,
    window_id: Option<String>,
    window_ids: Option<Vec<String>>,
    monitor_id: Option<String>,
    monitor_ids: Option<Vec<String>>,
    capture_kind: Option<String>,
    pipeline: State<'_, SharedVoicePipeline>,
    runtime_config: State<'_, SharedRuntimeConfig>,
) -> Result<Vec<serde_json::Value>, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(pcm16_base64.trim())
        .map_err(|e| format!("invalid voice pcm base64: {e}"))?;
    let runtime_cfg = runtime_config
        .0
        .read()
        .map(|g| g.clone())
        .unwrap_or_default();
    let spec_cfg = runtime_cfg.speculation.clone();
    let pipe = Arc::clone(&pipeline.0);
    let actions = tokio::task::spawn_blocking(move || {
        let mut guard = pipe.blocking_lock();
        if let Some(enabled) = smart_turn_enabled {
            guard.set_smart_turn_enabled(enabled);
        }
        guard.set_speculation_onset_enabled(spec_cfg.prefetch_on_speech_onset);
        guard.set_speculation_partial_enabled(spec_cfg.mid_utterance_enabled);
        guard.set_partial_interval_ms(spec_cfg.partial_interval_ms);
        guard.push_pcm_i16_le(&bytes)
    })
    .await
    .map_err(|e| format!("voice pipeline task failed: {e}"))?;

    let parsed_mode = match mode
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("dry_run") | Some("preview") => ExecutionMode::DryRun,
        Some("guide") => ExecutionMode::Guide,
        Some("live") => ExecutionMode::Live,
        _ => ExecutionMode::Confirm,
    };
    let is_local_whisper = voice_engine
        .as_deref()
        .is_none_or(|e| e.trim().is_empty() || e.trim().eq_ignore_ascii_case("axp-voice"));
    let is_wake_word_only = addressing_mode
        .as_deref()
        .is_some_and(|m| m.trim().eq_ignore_ascii_case("wake_word"));
    let is_smart_mode = addressing_mode
        .as_deref()
        .is_some_and(|m| m.trim().eq_ignore_ascii_case("smart"));
    let scope_suppresses_speculation = window_id.is_some()
        || window_ids.as_ref().is_some_and(|v| !v.is_empty())
        || monitor_id.is_some()
        || monitor_ids.as_ref().is_some_and(|v| !v.is_empty())
        || matches!(
            capture_kind.as_deref(),
            Some("all" | "monitor" | "monitors" | "window" | "windows")
        );
    let lang = language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let preferred_languages = runtime_cfg.voice.preferred_languages.clone();

    for action in &actions {
        match action {
            gliderun_core::VoiceTurnAction::SpeechOnset => {
                pipeline
                    .0
                    .lock()
                    .await
                    .notify_acoustic_barge_in(std::time::Instant::now());
                cancel_active_tts(&app);
                if let Some(warm_state) = app.try_state::<WarmRegistries>()
                    && let Some(provider_spec) = warm_state.active_or_default_provider()
                {
                    prewarm_provider_if_codex(&warm_state, &provider_spec);
                }
                if let Some(spec_ctrl) = app.try_state::<SharedSpeculationController>() {
                    spec_ctrl.reset_and_clear_ledger();
                }
                if !scope_suppresses_speculation
                    && let Some(hub_state) = app.try_state::<SharedScreenHub>()
                    && let Some(hub) = hub_state.0.as_ref()
                {
                    hub.trigger_a11y_prefetch();
                }
            }
            gliderun_core::VoiceTurnAction::Transcribe { .. } => {
                if let Some(spec_ctrl) = app.try_state::<SharedSpeculationController>() {
                    spec_ctrl.bump_utterance_gen();
                }
            }
            gliderun_core::VoiceTurnAction::PartialAudio {
                pcm_16k,
                elapsed_ms,
                ..
            } => {
                if !runtime_cfg.speculation.mid_utterance_enabled
                    || parsed_mode == ExecutionMode::DryRun
                    || !is_local_whisper
                    || is_wake_word_only
                    || scope_suppresses_speculation
                {
                    continue;
                }
                if is_smart_mode {
                    let engaged = app
                        .try_state::<SharedEngagement>()
                        .and_then(|e| {
                            e.0.lock().ok().map(|g| {
                                matches!(g.phase(), gliderun_core::EngagementPhase::Engaged { .. })
                            })
                        })
                        .unwrap_or(false);
                    if !engaged {
                        continue;
                    }
                }
                let tts_locked = pipeline
                    .0
                    .lock()
                    .await
                    .is_tts_locked_at(std::time::Instant::now());
                if tts_locked {
                    continue;
                }
                let Some(gate) = app.try_state::<SharedWhisperGate>() else {
                    continue;
                };
                if gate.is_disabled() {
                    continue;
                }
                let Some(utt_gen) = app
                    .try_state::<SharedSpeculationController>()
                    .map(|s| s.utterance_gen())
                else {
                    continue;
                };
                let Ok(permit) = Arc::clone(&gate.0.sem).try_acquire_owned() else {
                    continue;
                };
                let app_handle = app.clone();
                let gate_clone = gate.inner().clone();
                let pcm = Arc::clone(pcm_16k);
                let elapsed_ms = *elapsed_ms;
                let model_dir = model_dir.clone();
                let lang = lang.clone();
                let preferred_languages = preferred_languages.clone();
                let spec_window_id = window_id.clone();
                tauri::async_runtime::spawn(async move {
                    let _permit = permit;
                    let start = std::time::Instant::now();
                    let wav = gliderun_core::f32_samples_to_pcm16_wav(&pcm, 16_000);
                    let voice_reg = app_handle
                        .try_state::<WarmRegistries>()
                        .map(|w| w.voice_snapshot());
                    let Some(voice_reg) = voice_reg else {
                        return;
                    };
                    let Some(vad_gate) = app_handle.try_state::<SharedVadGate>() else {
                        return;
                    };
                    let Ok(Some(text)) = transcribe_wav_bytes_inner(
                        None,
                        &vad_gate,
                        None,
                        Arc::clone(&voice_reg),
                        Some("axp-voice"),
                        model_dir.as_deref(),
                        lang.as_deref(),
                        &preferred_languages,
                        wav,
                        true,
                    )
                    .await
                    else {
                        return;
                    };
                    let decode_ms = start.elapsed().as_millis() as u64;
                    gate_clone.record_partial_latency_ms(decode_ms);
                    if text.trim().is_empty() {
                        return;
                    }
                    if let Some(pipe_state) = app_handle.try_state::<SharedVoicePipeline>()
                        && pipe_state.0.lock().await.is_tts_echo(&text)
                    {
                        return;
                    }
                    let Some(spec_ctrl) = app_handle.try_state::<SharedSpeculationController>()
                    else {
                        return;
                    };
                    let decision = {
                        let Ok(mut g) = spec_ctrl.inner.lock() else {
                            return;
                        };
                        if spec_ctrl.utterance_gen.load(Ordering::SeqCst) != utt_gen {
                            return;
                        }
                        if let Some(hub_state) = app_handle.try_state::<SharedScreenHub>()
                            && let Some(hub) = hub_state.0.as_ref()
                        {
                            let warm = hub.latest();
                            if let Some(a11y) = hub.latest_a11y_fresh(
                                2500,
                                warm.frame_seq,
                                warm.active_window_id.as_deref(),
                            ) {
                                let display = warm.frame.as_ref().and_then(|f| f.frame.display);
                                let modal_bounds = gliderun_core::detect_foreground_modal_bounds(
                                    warm.frame.as_ref().map(|f| f.frame.as_ref()),
                                    &a11y.candidates,
                                );
                                g.speculator.prepare_candidates(
                                    a11y.candidates,
                                    a11y.active_window_title,
                                    modal_bounds,
                                    display,
                                );
                            }
                        }
                        g.speculator.evaluate_partial_with_context(
                            &text,
                            elapsed_ms,
                            &gliderun_core::SpeculationContext {
                                mode: parsed_mode,
                                listen_mode: gliderun_core::VoiceListenMode::Full,
                                language: lang.clone(),
                                preferred_languages: preferred_languages.clone(),
                                window_id: spec_window_id.clone(),
                            },
                        )
                    };
                    if let gliderun_core::SpeculationDecision::ActNow {
                        action,
                        consumed_prefix,
                        source,
                        ..
                    } = decision
                    {
                        if spec_ctrl.utterance_gen.load(Ordering::SeqCst) != utt_gen {
                            return;
                        }
                        if parsed_mode == ExecutionMode::Guide {
                            let backend = app_handle
                                .try_state::<SharedBackend>()
                                .and_then(|b| b.0.clone());
                            emit_annotation_for_action(&app_handle, backend.as_deref(), &action)
                                .await;
                            let action_desc = action.describe();
                            let recorded = if let Ok(mut g) = spec_ctrl.inner.lock() {
                                if spec_ctrl.utterance_gen.load(Ordering::SeqCst) != utt_gen {
                                    false
                                } else {
                                    g.ledger.record(
                                        consumed_prefix.clone(),
                                        action.clone(),
                                        source,
                                        std::time::Instant::now(),
                                    );
                                    true
                                }
                            } else {
                                false
                            };
                            if recorded {
                                let _ = app_handle.emit(
                                    "gliderun://speculation-fired",
                                    serde_json::json!({
                                        "label": action_desc,
                                        "action": action_desc,
                                        "consumed_prefix": consumed_prefix,
                                        "source": source.label(),
                                        "decode_ms": decode_ms,
                                    }),
                                );
                            }
                        } else if let Some(sup) = app_handle.try_state::<SharedTaskSupervisor>() {
                            let active_scope = app_handle
                                .try_state::<ActiveExecutionScope>()
                                .and_then(|s| s.0.read().ok().map(|g| g.clone()))
                                .unwrap_or(gliderun_core::ExecutionScope::FullDesktop);
                            let spec_proposal = gliderun_core::ActionProposal {
                                id: format!("spec-{utt_gen}"),
                                task_id: utt_gen,
                                action: action.clone(),
                                target: None,
                                preconditions: gliderun_core::Preconditions {
                                    expected_frame_seq: None,
                                    expected_window_id: spec_window_id.clone(),
                                    pinned_window_id: None,
                                    execution_scope: active_scope,
                                    require_no_modal: true,
                                    observation: None,
                                },
                                expected_effect: None,
                                origin: gliderun_core::ProposalOrigin::Speculative,
                            };
                            if matches!(
                                sup.0.try_execute_speculative_proposal(spec_proposal).await,
                                Ok(outcome) if outcome.is_succeeded()
                            ) {
                                let action_desc = action.describe();
                                let recorded = if let Ok(mut g) = spec_ctrl.inner.lock() {
                                    if spec_ctrl.utterance_gen.load(Ordering::SeqCst) != utt_gen {
                                        false
                                    } else {
                                        g.ledger.record(
                                            consumed_prefix.clone(),
                                            action.clone(),
                                            source,
                                            std::time::Instant::now(),
                                        );
                                        true
                                    }
                                } else {
                                    false
                                };
                                if recorded {
                                    let _ = app_handle.emit(
                                        "gliderun://speculation-fired",
                                        serde_json::json!({
                                            "label": action_desc,
                                            "action": action_desc,
                                            "consumed_prefix": consumed_prefix,
                                            "source": source.label(),
                                            "decode_ms": decode_ms,
                                        }),
                                    );
                                }
                            }
                        }
                    }
                });
            }
            _ => {}
        }
    }

    Ok(actions
        .into_iter()
        .map(|a| voice_turn_action_to_json(Some(a)))
        .collect())
}

#[tauri::command]
pub(crate) async fn poll_voice_turn_timeout(
    app: tauri::AppHandle,
    pipeline: State<'_, SharedVoicePipeline>,
) -> Result<Option<serde_json::Value>, String> {
    let pipe = Arc::clone(&pipeline.0);
    let action = tokio::task::spawn_blocking(move || {
        let mut guard = pipe.blocking_lock();
        guard.poll_timeout_at(std::time::Instant::now())
    })
    .await
    .map_err(|e| format!("voice timeout task failed: {e}"))?;
    if matches!(
        action,
        Some(gliderun_core::VoiceTurnAction::Transcribe { .. })
    ) && let Some(spec_ctrl) = app.try_state::<SharedSpeculationController>()
    {
        spec_ctrl.bump_utterance_gen();
    }
    if let Some(eng_state) = app.try_state::<SharedEngagement>() {
        let now = std::time::Instant::now();
        let expired = {
            let mut guard = eng_state.0.lock().unwrap_or_else(|p| p.into_inner());
            if guard.poll_expiry_at(now) {
                Some(engagement_snapshot_at(&guard, now))
            } else {
                None
            }
        };
        if let Some((ui_state, remaining_ms)) = expired {
            record_voice_engagement_trace(&app, "intent", "engaged_timeout", None);
            emit_engagement_state(&app, ui_state, remaining_ms);
        }
    }
    Ok(action.map(|a| voice_turn_action_to_json(Some(a))))
}

#[tauri::command]
pub(crate) fn reset_voice_engagement(
    app: tauri::AppHandle,
    engagement: State<'_, SharedEngagement>,
) {
    let now = std::time::Instant::now();
    let snap = {
        let mut guard = engagement.0.lock().unwrap_or_else(|p| p.into_inner());
        guard.reset_to_standby();
        engagement_snapshot_at(&guard, now)
    };
    emit_engagement_state(&app, snap.0, snap.1);
}

#[tauri::command]
pub(crate) async fn set_smart_turn_enabled(
    enabled: bool,
    pipeline: State<'_, SharedVoicePipeline>,
) -> Result<(), String> {
    let mut guard = pipeline.0.lock().await;
    guard.set_smart_turn_enabled(enabled);
    Ok(())
}

pub(crate) static VOICE_OUTPUT_STATE_SEQ: AtomicU64 = AtomicU64::new(0);

#[tauri::command]
pub(crate) async fn set_voice_output_state(
    app: tauri::AppHandle,
    state: String,
    text: Option<String>,
    seq: Option<u64>,
    pipeline: State<'_, SharedVoicePipeline>,
    engagement: State<'_, SharedEngagement>,
) -> Result<(), String> {
    if let Some(s) = seq {
        let mut current = VOICE_OUTPUT_STATE_SEQ.load(Ordering::SeqCst);
        loop {
            if s <= current {
                return Ok(());
            }
            match VOICE_OUTPUT_STATE_SEQ.compare_exchange_weak(
                current,
                s,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
    }
    let normalized = state.trim().to_ascii_lowercase();
    {
        let mut guard = pipeline.0.lock().await;
        match normalized.as_str() {
            "speaking" => guard.set_output_speaking(text),
            "cooldown" => {
                cancel_active_tts(&app);
                guard.set_output_finished();
            }
            "silent" => {
                cancel_active_tts(&app);
                guard.set_output_silent();
            }
            other => return Err(format!("unknown voice output state: {other}")),
        }
    }
    let now = std::time::Instant::now();
    let update = {
        let mut guard = engagement.0.lock().unwrap_or_else(|p| p.into_inner());
        match normalized.as_str() {
            "speaking" => {
                guard.on_tts_started();
                Some(engagement_snapshot_at(&guard, now))
            }
            "cooldown" | "silent" => {
                guard.on_tts_finished_at(now);
                Some(engagement_snapshot_at(&guard, now))
            }
            _ => None,
        }
    };
    if let Some((ui_state, remaining_ms)) = update {
        emit_engagement_state(&app, ui_state, remaining_ms);
    }
    Ok(())
}

#[tauri::command]
pub(crate) async fn set_voice_listen_mode(
    mode: String,
    pipeline: State<'_, SharedVoicePipeline>,
) -> Result<(), String> {
    let parsed = match mode.trim().to_ascii_lowercase().as_str() {
        "full" => gliderun_core::VoiceListenMode::Full,
        "stop_command_only" => gliderun_core::VoiceListenMode::StopCommandOnly,
        "confirm_only" => gliderun_core::VoiceListenMode::ConfirmOnly,
        "ask_user_reply" => gliderun_core::VoiceListenMode::AskUserReply,
        other => return Err(format!("unknown voice listen mode: {other}")),
    };
    let mut guard = pipeline.0.lock().await;
    guard.set_listen_mode(parsed);
    Ok(())
}

#[tauri::command]
pub(crate) fn record_voice_trace(
    app: tauri::AppHandle,
    stage: String,
    outcome: String,
    detail: Option<String>,
    latency_ms: Option<u64>,
) {
    let timestamp_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0);
    record_live_trace_event(
        &app,
        gliderun_core::TraceEvent::VoiceEvent {
            stage,
            outcome,
            detail,
            latency_ms,
            timestamp_ms,
        },
    );
}
