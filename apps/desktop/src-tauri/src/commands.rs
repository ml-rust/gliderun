use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use base64::Engine as _;
use gliderun_core::{
    A11yReader, BackendKind, DesktopBackend, ExecutionMode, ProviderSpec, ProvidersConfig,
    RunOutcome, ScreenCapture, SharedSession, WhisperModelKind, WindowManager,
    install_whisper_model, load_providers_config,
};
use serde::Serialize;
use tauri::menu::{MenuBuilder, PredefinedMenuItem};
use tauri::{Emitter, LogicalSize, Manager, Size, State, WebviewWindow};

use crate::state::*;
use crate::voice::{CachedTrustPolicy, persist_whisper_model_pref};

#[tauri::command]
pub(crate) fn get_autostart(app: tauri::AppHandle) -> Result<bool, String> {
    use tauri_plugin_autostart::ManagerExt;
    app.autolaunch().is_enabled().map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) fn set_autostart(app: tauri::AppHandle, enabled: bool) -> Result<bool, String> {
    use tauri_plugin_autostart::ManagerExt;
    let autolaunch = app.autolaunch();
    if enabled {
        autolaunch.enable().map_err(|e| e.to_string())?;
    } else {
        autolaunch.disable().map_err(|e| e.to_string())?;
    }
    autolaunch.is_enabled().map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn clear_overlay(app: tauri::AppHandle) {
    hide_overlay(&app);
}

#[tauri::command]
pub(crate) async fn clear_annotations(app: tauri::AppHandle) {
    clear_annotations_inner(&app);
}

#[tauri::command]
pub(crate) async fn open_settings(app: tauri::AppHandle) {
    open_settings_inner(&app);
}

pub(crate) fn can_self_update() -> bool {
    #[cfg(target_os = "linux")]
    {
        std::env::var_os("APPIMAGE").is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        true
    }
}

#[derive(Serialize)]
pub(crate) struct UpdateCheckInfo {
    current_version: String,
    available: bool,
    version: Option<String>,
    notes: Option<String>,
    can_self_update: bool,
    release_url: String,
}

#[derive(Clone, Serialize)]
pub(crate) struct UpdateProgressPayload {
    downloaded: u64,
    total: Option<u64>,
}

#[tauri::command]
pub(crate) fn app_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[tauri::command]
pub(crate) async fn check_update(app: tauri::AppHandle) -> Result<UpdateCheckInfo, String> {
    let current_version = env!("CARGO_PKG_VERSION").to_string();
    let release_url = "https://github.com/ml-rust/gliderun/releases/latest".to_string();
    let self_update = can_self_update();

    #[cfg(feature = "updater")]
    {
        use tauri_plugin_updater::UpdaterExt;
        let updater = app.updater().map_err(|e| e.to_string())?;
        match updater.check().await.map_err(|e| e.to_string())? {
            Some(update) => Ok(UpdateCheckInfo {
                current_version,
                available: true,
                version: Some(update.version),
                notes: update.body,
                can_self_update: self_update,
                release_url,
            }),
            None => Ok(UpdateCheckInfo {
                current_version,
                available: false,
                version: None,
                notes: None,
                can_self_update: self_update,
                release_url,
            }),
        }
    }

    #[cfg(not(feature = "updater"))]
    {
        let _ = app;
        Ok(UpdateCheckInfo {
            current_version,
            available: false,
            version: None,
            notes: None,
            can_self_update: false,
            release_url,
        })
    }
}

#[tauri::command]
pub(crate) async fn install_update(
    app: tauri::AppHandle,
    supervisor: State<'_, SharedTaskSupervisor>,
    live_state: State<'_, LiveSessionState>,
) -> Result<(), String> {
    if !can_self_update() {
        return Err(
            "In-place updates on Linux require the AppImage build. Download the latest .deb/.rpm from GitHub Releases."
                .into(),
        );
    }

    supervisor.0.cancel(None);
    clear_hud_overlay(&app);
    let handle = live_state.0.lock().await.take();
    if let Some(handle) = handle {
        handle.reader.abort();
        if let Some(ft) = handle.frame_task {
            ft.abort();
        }
        let _ = handle.session.close().await;
    }

    #[cfg(feature = "updater")]
    {
        use std::sync::atomic::AtomicU64;
        use tauri_plugin_updater::UpdaterExt;

        let updater = app.updater().map_err(|e| e.to_string())?;
        let Some(update) = updater.check().await.map_err(|e| e.to_string())? else {
            return Ok(());
        };

        let downloaded = Arc::new(AtomicU64::new(0));
        let app_progress = app.clone();
        let downloaded_progress = Arc::clone(&downloaded);
        update
            .download_and_install(
                move |chunk_len, content_len| {
                    let total_downloaded = downloaded_progress
                        .fetch_add(chunk_len as u64, Ordering::Relaxed)
                        + chunk_len as u64;
                    let _ = app_progress.emit(
                        "gliderun://update-progress",
                        UpdateProgressPayload {
                            downloaded: total_downloaded,
                            total: content_len,
                        },
                    );
                },
                || {},
            )
            .await
            .map_err(|e| e.to_string())?;

        app.restart();
    }

    #[cfg(not(feature = "updater"))]
    {
        Err("Updater feature is not enabled in this build.".into())
    }
}

#[tauri::command]
pub(crate) fn get_providers_config() -> Result<ProvidersConfig, String> {
    load_providers_config(None)
        .map(|opt| opt.unwrap_or_default())
        .map_err(|err| err.to_string())
}

#[tauri::command]
pub(crate) fn get_provider_config(id: String) -> Result<serde_json::Value, String> {
    let detail = gliderun_core::config_ops::get_provider_config_detail(&id)
        .map_err(|err| err.to_string())?;
    serde_json::to_value(detail).map_err(|err| err.to_string())
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub(crate) fn save_provider_config(
    warm: State<'_, WarmRegistries>,
    id: String,
    api: String,
    endpoint_url: Option<String>,
    default_model: Option<String>,
    api_key_env: Option<String>,
    api_key: Option<String>,
    clear_key: Option<bool>,
    binary_path: Option<String>,
    codex_home: Option<String>,
    thinking: Option<String>,
) -> Result<String, String> {
    let saved_id = gliderun_core::config_ops::upsert_provider_config(
        gliderun_core::config_ops::SaveProviderRequest {
            id,
            api,
            endpoint_url,
            default_model,
            api_key_env,
            api_key,
            clear_key,
            binary_path,
            codex_home,
            thinking,
        },
    )
    .map_err(|err| err.to_string())?;
    warm.reload_planners()?;
    Ok(saved_id)
}

#[tauri::command]
pub(crate) fn delete_provider_config(
    warm: State<'_, WarmRegistries>,
    id: String,
) -> Result<String, String> {
    let deleted_id =
        gliderun_core::config_ops::delete_provider_config(&id).map_err(|err| err.to_string())?;
    warm.reload_planners()?;
    Ok(deleted_id)
}

#[tauri::command]
pub(crate) fn set_provider_disabled(
    warm: State<'_, WarmRegistries>,
    id: String,
    disabled: bool,
) -> Result<String, String> {
    let trimmed_id = id.trim().to_string();
    gliderun_core::config_ops::set_provider_disabled(&trimmed_id, disabled)
        .map_err(|err| err.to_string())?;
    warm.reload_planners()?;
    Ok(trimmed_id)
}

pub(crate) fn parse_thinking_level(
    raw: &str,
) -> Result<Option<gliderun_core::ThinkingLevel>, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "default" | "provider_default" => Ok(None),
        "off" | "none" => Ok(Some(gliderun_core::ThinkingLevel::Off)),
        "minimal" => Ok(Some(gliderun_core::ThinkingLevel::Minimal)),
        "low" => Ok(Some(gliderun_core::ThinkingLevel::Low)),
        "medium" => Ok(Some(gliderun_core::ThinkingLevel::Medium)),
        "high" => Ok(Some(gliderun_core::ThinkingLevel::High)),
        other => Err(format!("invalid thinking level: {other}")),
    }
}

#[tauri::command]
pub(crate) fn get_model_thinking(
    provider: String,
    model: String,
) -> Result<Option<String>, String> {
    let level = gliderun_core::config_ops::get_model_thinking(&provider, &model)
        .map_err(|err| err.to_string())?;
    Ok(level.map(|l| match l {
        gliderun_core::ThinkingLevel::Off => "off".to_string(),
        gliderun_core::ThinkingLevel::Minimal => "minimal".to_string(),
        gliderun_core::ThinkingLevel::Low => "low".to_string(),
        gliderun_core::ThinkingLevel::Medium => "medium".to_string(),
        gliderun_core::ThinkingLevel::High => "high".to_string(),
        gliderun_core::ThinkingLevel::Default => "default".to_string(),
    }))
}

#[tauri::command]
pub(crate) fn set_model_thinking(
    warm: State<'_, WarmRegistries>,
    provider: String,
    model: String,
    thinking: Option<String>,
) -> Result<(), String> {
    let level = match thinking.as_deref() {
        Some(raw) => parse_thinking_level(raw)?,
        None => None,
    };
    gliderun_core::config_ops::set_model_thinking(&provider, &model, level)
        .map_err(|err| err.to_string())?;
    warm.reload_planners()?;
    Ok(())
}

#[tauri::command]
pub(crate) fn save_credential_cmd(env_name: String, secret: String) -> Result<(), String> {
    gliderun_core::config_ops::set_or_clear_credential(&env_name, &secret)
        .map_err(|err| err.to_string())
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub(crate) fn save_voice_provider(
    warm: State<'_, WarmRegistries>,
    id: String,
    endpoint: String,
    tts_model: String,
    stt_model: String,
    default_voice: String,
    api_key_env: Option<String>,
    api_key: Option<String>,
) -> Result<String, String> {
    let saved_id = gliderun_core::config_ops::upsert_voice_provider(
        id,
        endpoint,
        tts_model,
        stt_model,
        default_voice,
        api_key_env,
        api_key,
    )
    .map_err(|err| err.to_string())?;
    warm.reload_voice();
    Ok(saved_id)
}

#[tauri::command]
pub(crate) async fn list_provider_models(
    _warm: State<'_, WarmRegistries>,
    provider_id: String,
    endpoint: Option<String>,
    api_key_env: Option<String>,
    api: Option<String>,
) -> Result<Vec<String>, String> {
    gliderun_core::config_ops::fetch_provider_models_with_api(
        &provider_id,
        endpoint.as_deref(),
        api_key_env.as_deref(),
        api.as_deref(),
    )
    .await
    .map_err(|err| err.to_string())
}

#[tauri::command]
pub(crate) async fn test_provider(
    warm: State<'_, WarmRegistries>,
    provider: String,
) -> Result<u64, String> {
    let spec = ProviderSpec::parse(&provider).map_err(|err| err.to_string())?;
    let planners = warm.planners_snapshot();
    let ms = planners
        .test_provider(&spec)
        .await
        .map_err(|err| err.to_string())?;
    Ok(u64::try_from(ms).unwrap_or(u64::MAX))
}

#[tauri::command]
pub(crate) async fn install_ocr_models(warm: State<'_, WarmRegistries>) -> Result<String, String> {
    let path = gliderun_core::install_tiny_ocr_models(None)
        .await
        .map_err(|err| err.to_string())?;
    warm.reload_ocr().await;
    Ok(path.display().to_string())
}

#[tauri::command]
pub(crate) async fn install_vad_model(
    vad_gate: State<'_, SharedVadGate>,
    smart_turn: State<'_, SharedSmartTurnState>,
    trace_state: State<'_, SessionTraceState>,
    pipeline: State<'_, SharedVoicePipeline>,
    dir: Option<String>,
) -> Result<String, String> {
    let dir_opt = dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(std::path::Path::new);
    let path = gliderun_core::install_vad_model(dir_opt)
        .await
        .map_err(|err| err.to_string())?;
    let reload_path = path.clone();
    let reload_path_pipe = path.clone();
    let new_gate = tokio::task::spawn_blocking(move || {
        gliderun_core::VoicePreGate::try_new(Some(&reload_path))
    })
    .await
    .map_err(|err| format!("failed to join VAD reload task: {err}"))?;
    *vad_gate.0.lock().await = new_gate;
    let smart_turn_enabled = pipeline.0.lock().await.smart_turn_enabled();
    let st_clone = smart_turn.0.clone();
    let bus_clone = trace_state.trace_bus.clone();
    let mut new_pipe = tokio::task::spawn_blocking(move || {
        gliderun_core::VoiceCapturePipeline::new(
            Some(reload_path_pipe.as_path()),
            st_clone,
            Some(bus_clone),
        )
    })
    .await
    .map_err(|err| format!("failed to join voice pipeline reload task: {err}"))?;
    new_pipe.set_smart_turn_enabled(smart_turn_enabled);
    let runtime_cfg = gliderun_core::load_runtime_config(None)
        .ok()
        .flatten()
        .unwrap_or_default();
    new_pipe.set_speculation_onset_enabled(runtime_cfg.speculation.prefetch_on_speech_onset);
    new_pipe.set_speculation_partial_enabled(runtime_cfg.speculation.mid_utterance_enabled);
    new_pipe.set_partial_interval_ms(runtime_cfg.speculation.partial_interval_ms);
    *pipeline.0.lock().await = new_pipe;
    Ok(path.display().to_string())
}

#[tauri::command]
pub(crate) async fn install_whisper_models(
    warm: State<'_, WarmRegistries>,
    runtime_cfg: State<'_, SharedRuntimeConfig>,
    model: Option<String>,
    target_dir: Option<String>,
) -> Result<String, String> {
    let kind = WhisperModelKind::from_str_loose(model.as_deref().unwrap_or("base.en-q6"));
    let dir_opt = target_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(std::path::Path::new);
    let dir = install_whisper_model(kind, dir_opt)
        .await
        .map_err(|err| err.to_string())?;
    let next_id = Some(kind.id().to_string());
    gliderun_core::set_preferred_whisper_model(Some(kind));
    persist_whisper_model_pref(&runtime_cfg, next_id).await?;
    gliderun_core::clear_voice_caches_async().await;
    warm.reload_voice();
    Ok(dir.display().to_string())
}

#[tauri::command]
pub(crate) async fn select_whisper_model(
    model: String,
    persist: Option<bool>,
    warm: State<'_, WarmRegistries>,
    runtime_cfg: State<'_, SharedRuntimeConfig>,
) -> Result<serde_json::Value, String> {
    let kind = WhisperModelKind::from_id(&model);
    let next_id = kind.map(|k| k.id().to_string());
    if persist != Some(false) {
        let prev_id = runtime_cfg
            .0
            .read()
            .ok()
            .and_then(|g| g.voice.whisper_model.clone());
        let changed = prev_id != next_id;
        gliderun_core::set_preferred_whisper_model(kind);
        if changed {
            persist_whisper_model_pref(&runtime_cfg, next_id.clone()).await?;
            gliderun_core::clear_voice_caches_async().await;
            warm.reload_voice();
        }
    }
    let installed = kind.is_some_and(gliderun_core::is_whisper_model_installed);
    Ok(serde_json::json!({
        "installed": installed,
        "model": next_id,
    }))
}

#[tauri::command]
pub(crate) async fn list_monitors(
    shared_backend: State<'_, SharedBackend>,
) -> Result<Vec<gliderun_core::MonitorInfo>, String> {
    let Some(backend) = &shared_backend.0 else {
        return Err("desktop backend unavailable".into());
    };
    gliderun_core::ScreenCapture::list_monitors(backend.as_ref())
        .await
        .map_err(|err| err.to_string())
}

#[tauri::command]
pub(crate) async fn list_windows(
    backend: State<'_, SharedBackend>,
) -> Result<Vec<gliderun_core::WindowInfo>, String> {
    use gliderun_core::WindowManager;
    let Some(backend) = &backend.0 else {
        return Err("desktop backend unavailable".into());
    };
    backend.list_windows().await.map_err(|err| err.to_string())
}

#[derive(Debug, Serialize)]
pub(crate) struct CaptureMonitorTarget {
    id: String,
    name: String,
    is_primary: bool,
    width: u32,
    height: u32,
    scale_factor: f32,
}

#[derive(Debug, Serialize)]
pub(crate) struct CaptureWindowTarget {
    window_id: String,
    app_name: String,
    title: String,
    subtitle: String,
    pid: Option<u32>,
    width: u32,
    height: u32,
    has_bounds: bool,
}

#[derive(Debug, Serialize)]
pub(crate) struct CaptureTargetsResponse {
    monitors: Vec<CaptureMonitorTarget>,
    windows: Vec<CaptureWindowTarget>,
}

#[derive(Debug, Serialize)]
pub(crate) struct CapturePreviewResponse {
    data_url: Option<String>,
    hidden_reason: Option<String>,
    width: u32,
    height: u32,
    masked: bool,
}

pub(crate) fn unavailable_preview(reason: &str) -> CapturePreviewResponse {
    CapturePreviewResponse {
        data_url: None,
        hidden_reason: Some(reason.to_string()),
        width: 0,
        height: 0,
        masked: false,
    }
}

pub(crate) fn hidden_preview() -> CapturePreviewResponse {
    CapturePreviewResponse {
        data_url: None,
        hidden_reason: Some("Preview hidden (protected/sensitive window)".to_string()),
        width: 0,
        height: 0,
        masked: true,
    }
}

#[tauri::command]
pub(crate) async fn list_capture_targets(
    backend: State<'_, SharedBackend>,
) -> Result<CaptureTargetsResponse, String> {
    let Some(backend) = &backend.0 else {
        return Err("desktop backend unavailable".into());
    };
    let raw_monitors = gliderun_core::ScreenCapture::list_monitors(backend.as_ref())
        .await
        .map_err(|err| err.to_string())?;
    let monitors = raw_monitors
        .into_iter()
        .map(|m| {
            let g = m.geometry;
            CaptureMonitorTarget {
                id: m.id,
                name: m.name,
                is_primary: m.is_primary,
                width: if g.physical_width > 0 {
                    g.physical_width
                } else {
                    g.width_pt
                },
                height: if g.physical_height > 0 {
                    g.physical_height
                } else {
                    g.height_pt
                },
                scale_factor: g.scale_factor,
            }
        })
        .collect();

    let raw_windows = backend
        .list_windows()
        .await
        .map_err(|err| err.to_string())?;
    let windows = raw_windows
        .into_iter()
        .filter_map(|w| {
            if gliderun_core::is_shell_noise_window(&w) {
                return None;
            }
            let window_id = w
                .window_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())?
                .to_string();
            let raw_app = w.app_name.as_deref().unwrap_or("");
            let (app_name, subtitle) =
                gliderun_core::format_window_display_title(raw_app, &w.title);
            if app_name.is_empty() && subtitle.is_empty() {
                return None;
            }
            let (width, height) = w.bounds.map_or((0, 0), |b| (b.width, b.height));
            Some(CaptureWindowTarget {
                window_id,
                app_name,
                title: w.title.trim().to_string(),
                subtitle,
                pid: w.pid,
                width,
                height,
                has_bounds: w.bounds.is_some(),
            })
        })
        .collect();

    Ok(CaptureTargetsResponse { monitors, windows })
}

pub(crate) async fn probe_foreground_a11y_for_preview(
    backend: &DesktopBackend,
    need_active_window: bool,
) -> (
    Option<gliderun_core::A11ySnapshot>,
    Option<gliderun_core::A11yNode>,
    bool,
    Option<gliderun_core::WindowInfo>,
) {
    let raw_a11y = tokio::time::timeout(std::time::Duration::from_millis(250), backend.read_a11y())
        .await
        .ok()
        .and_then(Result::ok);
    let (focused, focused_probe_ok) =
        match raw_a11y.as_ref().and_then(|s| s.focused_node().cloned()) {
            Some(node) => (Some(node), true),
            None if cfg!(target_os = "linux") && raw_a11y.is_some() => (None, true),
            None => match tokio::time::timeout(
                std::time::Duration::from_millis(150),
                backend.focused_node(),
            )
            .await
            {
                Ok(Ok(node)) => (node, true),
                _ => (None, false),
            },
        };
    let active_win = if need_active_window
        && (raw_a11y.is_none() || raw_a11y.as_ref().is_some_and(|a| a.truncated))
    {
        tokio::time::timeout(
            std::time::Duration::from_millis(150),
            backend.active_window(),
        )
        .await
        .ok()
        .and_then(Result::ok)
        .flatten()
    } else {
        None
    };
    (raw_a11y, focused, focused_probe_ok, active_win)
}

#[tauri::command]
pub(crate) async fn capture_target_preview(
    app: tauri::AppHandle,
    kind: String,
    id: Option<String>,
    backend: State<'_, SharedBackend>,
    runtime_cfg: State<'_, SharedRuntimeConfig>,
    limiter: State<'_, PreviewCaptureLimiter>,
) -> Result<CapturePreviewResponse, String> {
    let _permit = limiter
        .0
        .acquire()
        .await
        .map_err(|_| "preview limiter closed".to_string())?;
    let Some(backend) = backend.0.clone() else {
        return Ok(unavailable_preview("Preview unavailable"));
    };
    let privacy = match runtime_cfg.0.read() {
        Ok(guard) => guard.privacy.clone(),
        Err(poisoned) => poisoned.into_inner().privacy.clone(),
    };
    let is_native_os = backend.is_native_os();
    let enforce_fail_closed =
        is_native_os && privacy.mask_secure_fields && privacy.fail_closed_remote_frames;

    let kind_norm = kind.trim().to_ascii_lowercase();
    let target_id = id.as_deref().map(str::trim).filter(|s| !s.is_empty());

    let (frame, masked) = match kind_norm.as_str() {
        "all" => {
            let guard = TauriCaptureVisibilityGuard::new(app.clone());
            gliderun_core::CaptureVisibilityGuard::before_observation_capture(&guard).await;
            let capture_res =
                gliderun_core::capture_all_monitors_composite(backend.as_ref(), 640).await;
            gliderun_core::CaptureVisibilityGuard::after_observation_capture(&guard).await;
            let Ok((mut frame, layout)) = capture_res else {
                return Ok(unavailable_preview("Preview unavailable"));
            };
            let (raw_a11y, focused, focused_probe_ok, active_win) =
                probe_foreground_a11y_for_preview(backend.as_ref(), enforce_fail_closed).await;
            if enforce_fail_closed {
                let decision = gliderun_core::evaluate_truncation_fail_closed(
                    &gliderun_core::TruncationContext {
                        raw_a11y_present: raw_a11y.is_some(),
                        raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|a| a.truncated),
                        cdp_inspected: false,
                        focused_probe_ok,
                        focused_node: focused.as_ref(),
                        active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                        active_window_app: active_win.as_ref().and_then(|w| w.app_name.as_deref()),
                        active_window_safe_for_degraded_a11y:
                            gliderun_core::is_active_window_safe_for_degraded_a11y(
                                active_win.as_ref(),
                            ),
                    },
                );
                if matches!(decision, gliderun_core::TruncationDecision::FailClosed(_)) {
                    return Ok(hidden_preview());
                }
            }
            let masked = if privacy.mask_secure_fields {
                let rects = gliderun_core::collect_secure_rects_composite(
                    &layout,
                    focused.as_ref(),
                    raw_a11y.as_ref(),
                );
                !rects.is_empty()
                    && gliderun_core::mask_raw_frame_rects(
                        &mut frame,
                        &rects,
                        privacy.mask_padding_px,
                    ) > 0
            } else {
                false
            };
            (frame, masked)
        }
        "monitor" => {
            let Some(mon_id) = target_id else {
                return Ok(unavailable_preview("Preview unavailable"));
            };
            let guard = TauriCaptureVisibilityGuard::new(app.clone());
            gliderun_core::CaptureVisibilityGuard::before_observation_capture(&guard).await;
            let capture_res = async {
                match backend.capture_monitor_raw(mon_id).await {
                    Ok(Some(f)) => Ok(f),
                    Ok(None) => {
                        let shot = backend.capture_monitor(mon_id).await.map_err(|_| ())?;
                        gliderun_core::decode_screenshot_to_raw_frame(&shot).map_err(|_| ())
                    }
                    Err(_) => Err(()),
                }
            }
            .await;
            gliderun_core::CaptureVisibilityGuard::after_observation_capture(&guard).await;
            let Ok(mut frame) = capture_res else {
                return Ok(unavailable_preview("Preview unavailable"));
            };
            let (raw_a11y, focused, focused_probe_ok, active_win) =
                probe_foreground_a11y_for_preview(backend.as_ref(), enforce_fail_closed).await;
            if enforce_fail_closed {
                let decision = gliderun_core::evaluate_truncation_fail_closed(
                    &gliderun_core::TruncationContext {
                        raw_a11y_present: raw_a11y.is_some(),
                        raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|a| a.truncated),
                        cdp_inspected: false,
                        focused_probe_ok,
                        focused_node: focused.as_ref(),
                        active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                        active_window_app: active_win.as_ref().and_then(|w| w.app_name.as_deref()),
                        active_window_safe_for_degraded_a11y:
                            gliderun_core::is_active_window_safe_for_degraded_a11y(
                                active_win.as_ref(),
                            ),
                    },
                );
                if matches!(decision, gliderun_core::TruncationDecision::FailClosed(_)) {
                    return Ok(hidden_preview());
                }
            }
            let masked = if privacy.mask_secure_fields {
                let effective_display =
                    match frame.display {
                        Some(d) => Some(d),
                        None => backend.list_monitors().await.ok().and_then(|ms| {
                            ms.into_iter().find(|m| m.id == mon_id).map(|m| m.geometry)
                        }),
                    };
                let rects = gliderun_core::collect_secure_rects_px(
                    focused.as_ref(),
                    raw_a11y.as_ref(),
                    &[],
                    effective_display.as_ref(),
                    Some((frame.width, frame.height)),
                );
                !rects.is_empty()
                    && gliderun_core::mask_raw_frame_rects(
                        &mut frame,
                        &rects,
                        privacy.mask_padding_px,
                    ) > 0
            } else {
                false
            };
            (frame, masked)
        }
        "auto" => {
            let guard = TauriCaptureVisibilityGuard::new(app.clone());
            gliderun_core::CaptureVisibilityGuard::before_observation_capture(&guard).await;
            let capture_res = async {
                match backend.capture_raw().await {
                    Ok(Some(f)) => Ok(f),
                    Ok(None) => {
                        let shot = backend.capture_screen().await.map_err(|_| ())?;
                        gliderun_core::decode_screenshot_to_raw_frame(&shot).map_err(|_| ())
                    }
                    Err(_) => Err(()),
                }
            }
            .await;
            gliderun_core::CaptureVisibilityGuard::after_observation_capture(&guard).await;
            let Ok(mut frame) = capture_res else {
                return Ok(unavailable_preview("Preview unavailable"));
            };
            let (raw_a11y, focused, focused_probe_ok, active_win) =
                probe_foreground_a11y_for_preview(backend.as_ref(), enforce_fail_closed).await;
            if enforce_fail_closed {
                let decision = gliderun_core::evaluate_truncation_fail_closed(
                    &gliderun_core::TruncationContext {
                        raw_a11y_present: raw_a11y.is_some(),
                        raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|a| a.truncated),
                        cdp_inspected: false,
                        focused_probe_ok,
                        focused_node: focused.as_ref(),
                        active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                        active_window_app: active_win.as_ref().and_then(|w| w.app_name.as_deref()),
                        active_window_safe_for_degraded_a11y:
                            gliderun_core::is_active_window_safe_for_degraded_a11y(
                                active_win.as_ref(),
                            ),
                    },
                );
                if matches!(decision, gliderun_core::TruncationDecision::FailClosed(_)) {
                    return Ok(hidden_preview());
                }
            }
            let masked = if privacy.mask_secure_fields {
                let rects = gliderun_core::collect_secure_rects_px(
                    focused.as_ref(),
                    raw_a11y.as_ref(),
                    &[],
                    frame.display.as_ref(),
                    Some((frame.width, frame.height)),
                );
                !rects.is_empty()
                    && gliderun_core::mask_raw_frame_rects(
                        &mut frame,
                        &rects,
                        privacy.mask_padding_px,
                    ) > 0
            } else {
                false
            };
            (frame, masked)
        }
        "window" => {
            let Some(win_id) = target_id else {
                return Ok(unavailable_preview("Preview unavailable"));
            };
            let guard = TauriCaptureVisibilityGuard::new(app.clone());
            gliderun_core::CaptureVisibilityGuard::before_observation_capture(&guard).await;
            let capture_res = async {
                match backend.capture_window_raw(win_id).await {
                    Ok(Some(f)) => Ok(f),
                    Ok(None) => {
                        let shot = backend.capture_window(win_id).await.map_err(|_| ())?;
                        gliderun_core::decode_screenshot_to_raw_frame(&shot).map_err(|_| ())
                    }
                    Err(_) => Err(()),
                }
            }
            .await;
            gliderun_core::CaptureVisibilityGuard::after_observation_capture(&guard).await;
            let Ok(mut frame) = capture_res else {
                return Ok(unavailable_preview("Preview unavailable"));
            };
            let (raw_a11y_res, wins_res) = tokio::join!(
                tokio::time::timeout(
                    std::time::Duration::from_millis(250),
                    backend.read_a11y_for_window(win_id),
                ),
                tokio::time::timeout(
                    std::time::Duration::from_millis(250),
                    backend.list_windows(),
                ),
            );
            let raw_a11y = raw_a11y_res.ok().and_then(Result::ok);
            let focused = raw_a11y.as_ref().and_then(|s| s.focused_node().cloned());
            let focused_probe_ok = raw_a11y.is_some();
            let target_win = wins_res.ok().and_then(Result::ok).and_then(|wins| {
                wins.into_iter()
                    .find(|w| w.window_id.as_deref().map(str::trim) == Some(win_id))
            });
            if enforce_fail_closed {
                let decision = gliderun_core::evaluate_truncation_fail_closed(
                    &gliderun_core::TruncationContext {
                        raw_a11y_present: raw_a11y.is_some(),
                        raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|a| a.truncated),
                        cdp_inspected: false,
                        focused_probe_ok,
                        focused_node: focused.as_ref(),
                        active_window_title: target_win.as_ref().map(|w| w.title.as_str()),
                        active_window_app: target_win.as_ref().and_then(|w| w.app_name.as_deref()),
                        active_window_safe_for_degraded_a11y:
                            gliderun_core::is_active_window_safe_for_degraded_a11y(
                                target_win.as_ref(),
                            ),
                    },
                );
                if matches!(decision, gliderun_core::TruncationDecision::FailClosed(_)) {
                    return Ok(hidden_preview());
                }
            }
            let masked = if privacy.mask_secure_fields {
                let window_display = target_win.as_ref().map(|w| {
                    gliderun_core::display_geometry_from_window(w, frame.width, frame.height)
                });
                let effective_display = frame.display.as_ref().or(window_display.as_ref());
                let rects = gliderun_core::collect_secure_rects_px(
                    focused.as_ref(),
                    raw_a11y.as_ref(),
                    &[],
                    effective_display,
                    Some((frame.width, frame.height)),
                );
                !rects.is_empty()
                    && gliderun_core::mask_raw_frame_rects(
                        &mut frame,
                        &rects,
                        privacy.mask_padding_px,
                    ) > 0
            } else {
                false
            };
            (frame, masked)
        }
        _ => return Ok(unavailable_preview("Preview unavailable")),
    };

    let encoded =
        tokio::task::spawn_blocking(move || gliderun_core::encode_resized_jpeg(&frame, 320, 72))
            .await
            .map_err(|e| format!("preview encode join error: {e}"))?;
    let Ok(encoded) = encoded else {
        return Ok(unavailable_preview("Preview unavailable"));
    };
    if encoded.bytes.is_empty() {
        return Ok(unavailable_preview("Preview unavailable"));
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&encoded.bytes);
    Ok(CapturePreviewResponse {
        data_url: Some(format!("data:image/jpeg;base64,{b64}")),
        hidden_reason: None,
        width: encoded.width,
        height: encoded.height,
        masked,
    })
}

#[tauri::command]
pub(crate) fn reset_session(
    app: tauri::AppHandle,
    session: State<'_, SharedSession>,
    desktop: State<'_, WarmRegistries>,
    session_trace: State<'_, SessionTraceState>,
) -> String {
    clear_annotations_inner(&app);
    let reply = match session.lock() {
        Ok(mut guard) => guard.reset(),
        Err(poisoned) => poisoned.into_inner().reset(),
    };
    desktop.planners_snapshot().reset_all_sessions();
    if let Some(eng_state) = app.try_state::<SharedEngagement>() {
        let now = std::time::Instant::now();
        let snap = {
            let mut guard = eng_state.0.lock().unwrap_or_else(|p| p.into_inner());
            guard.reset_to_standby();
            engagement_snapshot_at(&guard, now)
        };
        emit_engagement_state(&app, snap.0, snap.1);
    }
    if session_trace.has_non_session_events() {
        let _new_path = session_trace.rotate("user_new_chat");
        let _ = app.emit("gliderun://trace-rotated", ());
        let timestamp_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        record_live_trace_event(
            &app,
            gliderun_core::TraceEvent::SessionEvent {
                kind: "reset".to_string(),
                reason: "user_new_chat".to_string(),
                timestamp_ms,
            },
        );
    }
    reply
}

#[tauri::command]
pub(crate) fn session_turn_count(session: State<'_, SharedSession>) -> usize {
    match session.lock() {
        Ok(guard) => guard.turn_count(),
        Err(poisoned) => poisoned.into_inner().turn_count(),
    }
}

#[tauri::command]
pub(crate) async fn set_pill_collapsed(
    app: tauri::AppHandle,
    state: State<'_, PillCollapsed>,
    collapsed: bool,
) -> Result<(), String> {
    state.0.store(collapsed, Ordering::Relaxed);
    if let Some(tray_item) = app.try_state::<TrayCollapseItem>()
        && let Ok(guard) = tray_item.0.lock()
        && let Some(item) = guard.as_ref()
    {
        let _ = item.set_text(if collapsed {
            "Expand Pill"
        } else {
            "Collapse to Orb"
        });
    }
    if !collapsed {
        clear_hud_overlay(&app);
    }
    Ok(())
}

#[tauri::command]
pub(crate) fn open_permission_settings(uri: String) -> Result<(), String> {
    if !uri.starts_with("x-apple.systempreferences:") && !uri.starts_with("ms-settings:") {
        return Err("unsupported settings URI scheme".into());
    }
    if uri.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("invalid characters in settings URI".into());
    }
    gliderun_core::open_target(&uri).map_err(|err| err.to_string())
}

#[tauri::command]
pub(crate) async fn open_releases_page(url: Option<String>) -> Result<(), String> {
    let target = url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("https://github.com/ml-rust/gliderun/releases");
    if !target.starts_with("https://github.com/ml-rust/gliderun/") {
        return Err("unsupported releases URL".into());
    }
    if target.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("invalid characters in releases URL".into());
    }
    gliderun_core::open_target(target).map_err(|err| err.to_string())
}

#[tauri::command]
pub(crate) fn take_pending_open_updates(state: State<'_, PendingOpenUpdates>) -> bool {
    state.0.swap(false, Ordering::AcqRel)
}

#[tauri::command]
pub(crate) fn resize_pill(app: tauri::AppHandle, width: u32, height: u32) -> Result<(), String> {
    let win = app
        .get_webview_window("main")
        .ok_or("Missing command bar")?;
    let size = Size::Logical(LogicalSize::new(
        width.clamp(76, 600) as f64,
        height.clamp(76, 680) as f64,
    ));
    // GTK ignores resize requests on non-resizable windows. Pin the bounds
    // to the measured content instead, keeping the bar fixed for the user.
    win.set_min_size(None::<Size>).map_err(|e| e.to_string())?;
    win.set_max_size(Some(size)).map_err(|e| e.to_string())?;
    win.set_min_size(Some(size)).map_err(|e| e.to_string())?;
    win.set_size(size).map_err(|err| err.to_string())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_session_trace_capture(
    app: tauri::AppHandle,
    session_trace: SessionTraceState,
) -> (
    gliderun_core::TraceBus,
    tauri::async_runtime::JoinHandle<()>,
) {
    let trace_bus = gliderun_core::TraceBus::default();
    let mut trace_rx = trace_bus.subscribe();
    let handle = tauri::async_runtime::spawn(async move {
        loop {
            match trace_rx.recv().await {
                Ok(ev) => {
                    if let Ok(_write_guard) = session_trace.write_lock.lock() {
                        let path = session_trace.jsonl_path.lock().ok().map(|g| g.clone());
                        if let Ok(mut guard) = session_trace.events.lock() {
                            if guard.len() >= 2000 {
                                guard.pop_front();
                            }
                            guard.push_back(ev.clone());
                        }
                        if let Some(path) = path
                            && let Ok(line) = serde_json::to_string(&ev)
                            && let Ok(mut file) = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(&path)
                        {
                            use std::io::Write as _;
                            let _ = writeln!(file, "{line}");
                        }
                    }
                    let _ = app.emit("gliderun://trace-event", &ev);
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });
    (trace_bus, handle)
}

pub(crate) fn record_live_trace_event(app: &tauri::AppHandle, ev: gliderun_core::TraceEvent) {
    if let Some(session_trace) = app.try_state::<SessionTraceState>()
        && let Ok(_write_guard) = session_trace.write_lock.lock()
    {
        let path = session_trace.jsonl_path.lock().ok().map(|g| g.clone());
        if let Ok(mut guard) = session_trace.events.lock() {
            if guard.len() >= 2000 {
                guard.pop_front();
            }
            guard.push_back(ev.clone());
        }
        if let Some(path) = path
            && let Ok(line) = serde_json::to_string(&ev)
            && let Ok(mut file) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&path)
        {
            use std::io::Write as _;
            let _ = writeln!(file, "{line}");
        }
    }
    let _ = app.emit("gliderun://trace-event", &ev);
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_prompt_inner(
    app: &tauri::AppHandle,
    supervisor: &SharedTaskSupervisor,
    warm: &WarmRegistries,
    last_target: &LastTargetWindow,
    session_trace: &SessionTraceState,
    prompt: String,
    source: gliderun_core::InputSource,
    mode: ExecutionMode,
    provider: String,
    use_demo_backend: bool,
    monitor_id: Option<String>,
    monitor_ids: Option<Vec<String>>,
    window_id: Option<String>,
    window_ids: Option<Vec<String>>,
    allow_focus_fallback: Option<bool>,
    action_speed: Option<gliderun_core::ActionSpeed>,
) -> Result<RunOutcome, String> {
    let _esc_guard = EscKillSwitchGuard::new(app.clone());
    if let Some(spec_ctrl) = app.try_state::<SharedSpeculationController>() {
        spec_ctrl.bump_utterance_gen();
    }
    let spec = ProviderSpec::parse(&provider).map_err(|err| err.to_string())?;
    warm.set_active_provider(&provider);
    let backend_kind = if use_demo_backend {
        BackendKind::Demo
    } else {
        BackendKind::Auto
    };
    let main_unfocused = app
        .get_webview_window("main")
        .is_some_and(|w| matches!(w.is_focused(), Ok(false)));
    if main_unfocused
        && let Some(shared) = app.try_state::<SharedBackend>()
        && let Some(backend) = &shared.0
    {
        capture_last_target_window(app, backend.as_ref()).await;
    }
    let target_window = last_target.0.lock().ok().and_then(|g| g.clone());
    let runtime_cfg = app
        .try_state::<SharedRuntimeConfig>()
        .and_then(|s| s.0.read().ok().map(|g| g.clone()))
        .unwrap_or_default();
    let providers_cfg = gliderun_core::load_providers_config(None).unwrap_or_default();
    let has_window_scope = window_id.as_deref().is_some_and(|s| !s.trim().is_empty())
        || window_ids
            .as_ref()
            .is_some_and(|v| v.iter().any(|s| !s.trim().is_empty()));
    let (scope, monitor_id) = if has_window_scope
        || monitor_ids.as_ref().is_some_and(|v| !v.is_empty())
    {
        if has_window_scope && let Some(spec_ctrl) = app.try_state::<SharedSpeculationController>()
        {
            spec_ctrl.clear_ledger();
        }
        let shared = app
            .try_state::<SharedBackend>()
            .ok_or_else(|| "desktop backend unavailable".to_string())?;
        let backend = shared
            .0
            .as_ref()
            .ok_or_else(|| "desktop backend unavailable".to_string())?;
        let scope_state = app.state::<ActiveExecutionScope>();
        resolve_desktop_execution_scope(
            app,
            &scope_state,
            backend.as_ref(),
            monitor_id,
            monitor_ids,
            window_id,
            window_ids,
            allow_focus_fallback.unwrap_or(false),
        )
        .await?
    } else {
        gliderun_core::normalize_scope_and_monitor(
            gliderun_core::ExecutionScope::FullDesktop,
            monitor_id,
        )
    };
    let scope_override = app.try_state::<ActiveExecutionScope>().map(|s| {
        if let Ok(mut guard) = s.0.write() {
            *guard = scope.clone();
        }
        Arc::clone(&s.0)
    });
    let hub_eligible = gliderun_core::is_single_monitor_hub_eligible(&scope, monitor_id.as_deref());
    let mut prompt = prompt;
    if hub_eligible
        && source == gliderun_core::InputSource::Voice
        && let Some(spec_ctrl) = app.try_state::<SharedSpeculationController>()
        && let Some(reconciliation) = spec_ctrl.reconcile_final(&prompt)
    {
        match reconciliation {
            gliderun_core::TailReconciliation::AlreadyCompleted => {
                return Ok(RunOutcome {
                    prompt,
                    source: format!("{source:?}").to_lowercase(),
                    mode,
                    backend: format!("{backend_kind:?}").to_lowercase(),
                    turns: 0,
                    done_summary: Some("Already handled speculatively.".to_string()),
                    steps: Vec::new(),
                });
            }
            gliderun_core::TailReconciliation::RunTail { tail } => {
                prompt = tail;
            }
            gliderun_core::TailReconciliation::Diverged { fallback_prompt } => {
                let ts_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_millis() as u64;
                session_trace
                    .trace_bus
                    .emit(gliderun_core::TraceEvent::SpeculationFalseFire {
                        timestamp_ms: ts_ms,
                        consumed_prefix: String::new(),
                        final_text: prompt.clone(),
                    });
                match fallback_prompt {
                    Some(corrected) => prompt = corrected,
                    None => {
                        return Ok(RunOutcome {
                            prompt,
                            source: format!("{source:?}").to_lowercase(),
                            mode,
                            backend: format!("{backend_kind:?}").to_lowercase(),
                            turns: 0,
                            done_summary: None,
                            steps: Vec::new(),
                        });
                    }
                }
            }
        }
    }
    let shared_hub = app
        .try_state::<SharedScreenHub>()
        .and_then(|s| s.0.as_ref().map(Arc::clone));
    let (trace_bus, _trace_task) = spawn_session_trace_capture(app.clone(), session_trace.clone());
    let model_thinking_override = providers_cfg
        .as_ref()
        .and_then(|c| c.resolve_thinking(&spec.provider, spec.model.as_deref()));
    let trust_policy = app
        .try_state::<CachedTrustPolicy>()
        .and_then(|s| s.0.read().ok().map(|g| g.clone()))
        .unwrap_or_else(gliderun_core::TrustPolicy::load_default);
    let mut run_config = gliderun_core::RunConfig::from_runtime(
        &runtime_cfg,
        scope.clone(),
        monitor_id,
        trust_policy.clone(),
        source,
    );
    run_config.model_thinking_override = model_thinking_override;
    if let Some(speed_override) = action_speed {
        run_config.action_speed = speed_override;
    }
    let run_spec = gliderun_core::RunSpec {
        prompt,
        source,
        kind: gliderun_core::TaskKind::ComputerUse,
        mode,
        submission_policy: gliderun_core::SubmissionPolicy::ReplaceForeground,
        provider: spec,
        backend_kind,
        scope,
        config: run_config,
        trust_policy: Some(trust_policy),
        target_window,
        use_session: true,
        initial_run_state: None,
        semantic_judge: Some(Arc::new(gliderun_core::HeuristicSemanticSafetyJudge)),
        custom_planners: Some(warm.planners_snapshot()),
        voice: Some(warm.voice_snapshot()),
        cached_ocr: Some(warm.ocr_snapshot().await),
        trace_bus: Some(trace_bus),
        screen_hub: if use_demo_backend || !hub_eligible {
            None
        } else {
            shared_hub
        },
        scope_override,
        capture_guard: Some(Arc::new(TauriCaptureVisibilityGuard::new(app.clone()))),
    };
    let engaged_started = if let Some(eng_state) = app.try_state::<SharedEngagement>() {
        let now = std::time::Instant::now();
        let update = {
            let mut guard = eng_state.0.lock().unwrap_or_else(|p| p.into_inner());
            if run_spec.source == gliderun_core::InputSource::Voice
                || guard.phase() != gliderun_core::EngagementPhase::Standby
            {
                guard.on_run_started();
                Some(engagement_snapshot_at(&guard, now))
            } else {
                None
            }
        };
        if let Some((ui_state, remaining_ms)) = update {
            emit_engagement_state(app, ui_state, remaining_ms);
            true
        } else {
            false
        }
    } else {
        false
    };
    let handle = match supervisor.0.submit_computer_use(run_spec) {
        Ok(h) => h,
        Err(err) => {
            if engaged_started && let Some(eng_state) = app.try_state::<SharedEngagement>() {
                let now = std::time::Instant::now();
                let snap = {
                    let mut guard = eng_state.0.lock().unwrap_or_else(|p| p.into_inner());
                    guard.on_run_finished_at(now, false);
                    engagement_snapshot_at(&guard, now)
                };
                emit_engagement_state(app, snap.0, snap.1);
            }
            return Err(err.to_string());
        }
    };
    let outcome = handle.wait().await.map_err(|err| err.to_string());
    let _ = tokio::time::timeout(std::time::Duration::from_millis(250), _trace_task).await;
    outcome
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn run_prompt(
    app: tauri::AppHandle,
    supervisor: State<'_, SharedTaskSupervisor>,
    warm: State<'_, WarmRegistries>,
    last_target: State<'_, LastTargetWindow>,
    session_trace: State<'_, SessionTraceState>,
    prompt: String,
    mode: ExecutionMode,
    provider: String,
    use_demo_backend: bool,
    monitor_id: Option<String>,
    monitor_ids: Option<Vec<String>>,
    window_id: Option<String>,
    window_ids: Option<Vec<String>>,
    allow_focus_fallback: Option<bool>,
    input_source: Option<gliderun_core::InputSource>,
    action_speed: Option<gliderun_core::ActionSpeed>,
) -> Result<RunOutcome, String> {
    run_prompt_inner(
        &app,
        &supervisor,
        &warm,
        &last_target,
        &session_trace,
        prompt,
        input_source.unwrap_or(gliderun_core::InputSource::Typed),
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

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub(crate) fn get_conversation_history(
    session: State<'_, SharedSession>,
) -> Result<Vec<gliderun_core::ConversationTurn>, String> {
    Ok(session
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .turns_snapshot())
}

#[derive(Clone)]
pub(crate) struct SessionTraceState {
    pub(crate) events: Arc<std::sync::Mutex<std::collections::VecDeque<gliderun_core::TraceEvent>>>,
    pub(crate) jsonl_path: Arc<std::sync::Mutex<std::path::PathBuf>>,
    pub write_lock: Arc<std::sync::Mutex<()>>,
    pub(crate) rotation_seq: Arc<AtomicU64>,
    pub(crate) trace_bus: gliderun_core::TraceBus,
}

impl SessionTraceState {
    fn has_non_session_events(&self) -> bool {
        let events_guard = match self.events.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        events_guard
            .iter()
            .any(|ev| !matches!(ev, gliderun_core::TraceEvent::SessionEvent { .. }))
    }

    pub(crate) fn rotate(&self, reason: &str) -> std::path::PathBuf {
        let _write_guard = match self.write_lock.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let mut path_guard = match self.jsonl_path.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let mut events_guard = match self.events.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let timestamp_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        if !events_guard.is_empty() {
            let closed_ev = gliderun_core::TraceEvent::SessionEvent {
                kind: "closed".to_string(),
                reason: reason.to_string(),
                timestamp_ms,
            };
            if let Ok(line) = serde_json::to_string(&closed_ev)
                && let Ok(mut file) = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&*path_guard)
            {
                use std::io::Write as _;
                let _ = writeln!(file, "{line}");
            }
        }
        let seq = self.rotation_seq.fetch_add(1, Ordering::Relaxed);
        let dir = path_guard
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(std::path::Path::to_path_buf)
            .unwrap_or_else(gliderun_core::default_traces_dir);
        let new_path = dir.join(format!(
            "trace-{timestamp_ms}-{}-{seq}.jsonl",
            std::process::id()
        ));
        *path_guard = new_path.clone();
        events_guard.clear();
        new_path
    }
}

pub(crate) fn voice_turn_action_to_json(
    action: Option<gliderun_core::VoiceTurnAction>,
) -> serde_json::Value {
    match action {
        None => serde_json::json!({ "kind": "none" }),
        Some(gliderun_core::VoiceTurnAction::CheckStopCommand { pcm_16k }) => serde_json::json!({
            "kind": "check_stop",
            "wav_base64": base64::engine::general_purpose::STANDARD
                .encode(gliderun_core::f32_samples_to_pcm16_wav(&pcm_16k, 16_000)),
        }),
        Some(gliderun_core::VoiceTurnAction::Transcribe { pcm_16k, mode }) => {
            let mode_str = match mode {
                gliderun_core::VoiceListenMode::Full => "full",
                gliderun_core::VoiceListenMode::StopCommandOnly => "stop_command_only",
                gliderun_core::VoiceListenMode::ConfirmOnly => "confirm_only",
                gliderun_core::VoiceListenMode::AskUserReply => "ask_user_reply",
            };
            serde_json::json!({
                "kind": "transcribe",
                "wav_base64": base64::engine::general_purpose::STANDARD
                    .encode(gliderun_core::f32_samples_to_pcm16_wav(&pcm_16k, 16_000)),
                "mode": mode_str,
            })
        }
        Some(gliderun_core::VoiceTurnAction::SpeechOnset) => {
            serde_json::json!({ "kind": "speech_onset" })
        }
        Some(gliderun_core::VoiceTurnAction::PartialAudio {
            elapsed_ms, seq, ..
        }) => serde_json::json!({
            "kind": "partial_audio",
            "elapsed_ms": elapsed_ms,
            "seq": seq,
        }),
    }
}

#[tauri::command]
pub(crate) fn export_session_log(
    format: Option<String>,
    trace_state: tauri::State<'_, SessionTraceState>,
) -> Result<serde_json::Value, String> {
    let fmt = format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("jsonl")
        .to_ascii_lowercase();
    let events: Vec<gliderun_core::TraceEvent> = {
        let _write_guard = trace_state
            .write_lock
            .lock()
            .map_err(|_| "session trace state lock poisoned".to_string())?;
        trace_state
            .events
            .lock()
            .map_err(|_| "session trace state lock poisoned".to_string())?
            .iter()
            .cloned()
            .collect()
    };
    let event_count = events.len();
    let path = gliderun_core::export_session_log_to_file(&events, &fmt, None)
        .map_err(|e| e.to_string())?;
    Ok(serde_json::json!({
        "path": path.display().to_string(),
        "format": fmt,
        "event_count": event_count,
    }))
}

#[tauri::command]
pub(crate) async fn show_pill_context_menu(
    app: tauri::AppHandle,
    window: WebviewWindow,
    collapsed: bool,
    running: Option<bool>,
    has_messages: Option<bool>,
    annotations_active: Option<bool>,
) -> Result<(), String> {
    let toggle_label = if collapsed {
        "Expand Bar"
    } else {
        "Collapse to Orb"
    };
    let new_chat = tauri::menu::MenuItem::with_id(
        &app,
        "pill-new-chat",
        "New Chat",
        !running.unwrap_or(false) && has_messages.unwrap_or(true),
        None::<&str>,
    )
    .map_err(|e| e.to_string())?;
    let clear_drawings = tauri::menu::MenuItem::with_id(
        &app,
        "pill-clear-annotations",
        "Clear Drawings",
        annotations_active.unwrap_or(false),
        None::<&str>,
    )
    .map_err(|e| e.to_string())?;
    let menu = MenuBuilder::new(&app)
        .item(&new_chat)
        .item(&clear_drawings)
        .separator()
        .text("pill-hide", "Hide to Tray")
        .text("pill-toggle-collapse", toggle_label)
        .text("pill-settings", "Settings")
        .separator()
        .text("pill-quit", "Quit")
        .build()
        .map_err(|e| e.to_string())?;
    window.popup_menu(&menu).map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn show_mode_menu(
    app: tauri::AppHandle,
    window: WebviewWindow,
    current_mode: String,
) -> Result<(), String> {
    let cur = current_mode.as_str();
    let dry_run = tauri::menu::CheckMenuItemBuilder::with_id("mode_menu_dry_run", "Preview")
        .checked(cur == "dry_run")
        .build(&app)
        .map_err(|e| e.to_string())?;
    let guide = tauri::menu::CheckMenuItemBuilder::with_id("mode_menu_guide", "Guide")
        .checked(cur == "guide")
        .build(&app)
        .map_err(|e| e.to_string())?;
    let confirm = tauri::menu::CheckMenuItemBuilder::with_id("mode_menu_confirm", "Confirm")
        .checked(cur == "confirm")
        .build(&app)
        .map_err(|e| e.to_string())?;
    let live = tauri::menu::CheckMenuItemBuilder::with_id("mode_menu_live", "Live")
        .checked(cur == "live")
        .build(&app)
        .map_err(|e| e.to_string())?;
    let menu = MenuBuilder::new(&app)
        .item(&dry_run)
        .item(&guide)
        .item(&confirm)
        .item(&live)
        .separator()
        .text("mode_menu_settings", "Execution Settings...")
        .build()
        .map_err(|e| e.to_string())?;
    window.popup_menu(&menu).map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn show_edit_context_menu(
    app: tauri::AppHandle,
    window: WebviewWindow,
) -> Result<(), String> {
    let cut = PredefinedMenuItem::cut(&app, None).map_err(|e| e.to_string())?;
    let copy = PredefinedMenuItem::copy(&app, None).map_err(|e| e.to_string())?;
    let paste = PredefinedMenuItem::paste(&app, None).map_err(|e| e.to_string())?;
    let select_all = PredefinedMenuItem::select_all(&app, None).map_err(|e| e.to_string())?;
    let menu = MenuBuilder::new(&app)
        .item(&cut)
        .item(&copy)
        .item(&paste)
        .separator()
        .item(&select_all)
        .build()
        .map_err(|e| e.to_string())?;
    window.popup_menu(&menu).map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn show_copy_context_menu(window: tauri::WebviewWindow) -> Result<(), String> {
    let copy = PredefinedMenuItem::copy(&window, None).map_err(|e| e.to_string())?;
    let menu = MenuBuilder::new(&window)
        .item(&copy)
        .build()
        .map_err(|e| e.to_string())?;
    window.popup_menu(&menu).map_err(|e| e.to_string())
}

#[derive(Serialize)]
pub(crate) struct SessionLogSummary {
    id: String,
    filename: String,
    path: String,
    started_at_ms: u64,
    event_count: usize,
    first_prompt: String,
    outcome: String,
    is_live: bool,
}

pub(crate) fn summarize_trace_events(
    events: &[gliderun_core::TraceEvent],
) -> (u64, String, String) {
    let mut started_at_ms = 0u64;
    let mut first_prompt = String::new();
    let mut outcome = String::new();
    for ev in events {
        match ev {
            gliderun_core::TraceEvent::RunStarted {
                prompt,
                timestamp_ms,
                ..
            } => {
                if started_at_ms == 0 {
                    started_at_ms = *timestamp_ms;
                }
                if first_prompt.is_empty() {
                    first_prompt = prompt.clone();
                }
            }
            gliderun_core::TraceEvent::RunFinished {
                outcome: out,
                timestamp_ms,
                ..
            } => {
                if started_at_ms == 0 {
                    started_at_ms = *timestamp_ms;
                }
                outcome = format!("{out:?}").to_lowercase();
            }
            gliderun_core::TraceEvent::SessionEvent { timestamp_ms, .. } if started_at_ms == 0 => {
                started_at_ms = *timestamp_ms;
            }
            _ => {}
        }
    }
    (started_at_ms, first_prompt, outcome)
}

pub(crate) fn read_trace_file_events(path: &std::path::Path) -> Vec<gliderun_core::TraceEvent> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<gliderun_core::TraceEvent>(l).ok())
        .collect()
}

pub(crate) fn resolve_session_events(
    trace_state: &SessionTraceState,
    id: &str,
) -> Result<Vec<gliderun_core::TraceEvent>, String> {
    if id == "__live__" {
        let _write_guard = trace_state
            .write_lock
            .lock()
            .map_err(|_| "session trace state lock poisoned".to_string())?;
        return trace_state
            .events
            .lock()
            .map_err(|_| "session trace state lock poisoned".to_string())
            .map(|g| g.iter().cloned().collect());
    }
    validate_trace_log_id(id)?;
    let path = gliderun_core::default_traces_dir().join(id);
    if !path.is_file() {
        return Err(format!("session log not found: {id}"));
    }
    Ok(read_trace_file_events(&path))
}

pub(crate) fn validate_trace_log_id(id: &str) -> Result<(), String> {
    if !id.starts_with("trace-")
        || !id.ends_with(".jsonl")
        || id.contains("..")
        || id.contains('/')
        || id.contains('\\')
        || id.contains(':')
        || id.contains('\0')
    {
        return Err("invalid session log id".to_string());
    }
    let stem = &id["trace-".len()..id.len() - ".jsonl".len()];
    let valid_stem = !stem.is_empty() && {
        let mut parts = stem.split('-');
        let count = parts.clone().count();
        (1..=3).contains(&count)
            && parts.all(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
    };
    if !valid_stem {
        return Err("invalid session log id".to_string());
    }
    let mut components = std::path::Path::new(id).components();
    match (components.next(), components.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(()),
        _ => Err("invalid session log id".to_string()),
    }
}

pub(crate) fn format_events_by_format(
    events: &[gliderun_core::TraceEvent],
    format: &str,
) -> String {
    if format.eq_ignore_ascii_case("readable") || format.eq_ignore_ascii_case("txt") {
        gliderun_core::format_trace_events_txt(events)
    } else {
        events
            .iter()
            .filter_map(|ev| serde_json::to_string(ev).ok())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

pub(crate) fn validate_dest_path(dest_path: &str) -> Result<std::path::PathBuf, String> {
    let trimmed = dest_path.trim();
    if trimmed.is_empty() {
        return Err("destination path is empty".to_string());
    }
    let path = std::path::PathBuf::from(trimmed);
    if path
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err("destination path must not contain '..' traversal".to_string());
    }
    Ok(path)
}

#[tauri::command]
pub(crate) async fn list_session_logs(
    session_trace: tauri::State<'_, SessionTraceState>,
) -> Result<Vec<SessionLogSummary>, String> {
    let session_trace = session_trace.inner().clone();
    tokio::task::spawn_blocking(move || {
        let mut logs = Vec::new();
        let (live_path, live_events) = {
            let _write_guard = session_trace
                .write_lock
                .lock()
                .map_err(|_| "session trace state lock poisoned".to_string())?;
            let path = session_trace
                .jsonl_path
                .lock()
                .map_err(|_| "session trace state lock poisoned".to_string())?
                .clone();
            let evs: Vec<gliderun_core::TraceEvent> = session_trace
                .events
                .lock()
                .map_err(|_| "session trace state lock poisoned".to_string())?
                .iter()
                .cloned()
                .collect();
            (path, evs)
        };
        let (live_ts, live_prompt, live_outcome) = summarize_trace_events(&live_events);
        logs.push(SessionLogSummary {
            id: "__live__".to_string(),
            filename: "Current Live Session".to_string(),
            path: live_path.display().to_string(),
            started_at_ms: live_ts,
            event_count: live_events.len(),
            first_prompt: live_prompt,
            outcome: live_outcome,
            is_live: true,
        });

        let dir = gliderun_core::default_traces_dir();
        if let Ok(entries) = std::fs::read_dir(&dir) {
            let mut persisted = Vec::new();
            for entry in entries.flatten() {
                let path = entry.path();
                if !path.is_file() || path == live_path {
                    continue;
                }
                let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                if !name.starts_with("trace-") || !name.ends_with(".jsonl") {
                    continue;
                }
                let events = read_trace_file_events(&path);
                let (mut ts, prompt, outcome) = summarize_trace_events(&events);
                if ts == 0
                    && let Ok(meta) = entry.metadata()
                    && let Ok(modified) = meta.modified()
                    && let Ok(dur) = modified.duration_since(std::time::UNIX_EPOCH)
                {
                    ts = dur.as_millis() as u64;
                }
                persisted.push(SessionLogSummary {
                    id: name.to_string(),
                    filename: name.to_string(),
                    path: path.display().to_string(),
                    started_at_ms: ts,
                    event_count: events.len(),
                    first_prompt: prompt,
                    outcome,
                    is_live: false,
                });
            }
            persisted.sort_by(|a, b| {
                b.started_at_ms
                    .cmp(&a.started_at_ms)
                    .then_with(|| b.filename.cmp(&a.filename))
            });
            logs.extend(persisted);
        }
        Ok(logs)
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub(crate) async fn read_session_log(
    session_trace: tauri::State<'_, SessionTraceState>,
    id: String,
    format: Option<String>,
) -> Result<String, String> {
    let session_trace = session_trace.inner().clone();
    tokio::task::spawn_blocking(move || {
        let fmt = format.as_deref().unwrap_or("readable");
        let events = resolve_session_events(&session_trace, &id)?;
        Ok(format_events_by_format(&events, fmt))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub(crate) async fn save_session_log_to_path(
    session_trace: tauri::State<'_, SessionTraceState>,
    id: String,
    format: Option<String>,
    dest_path: String,
) -> Result<serde_json::Value, String> {
    let session_trace = session_trace.inner().clone();
    tokio::task::spawn_blocking(move || {
        let path = validate_dest_path(&dest_path)?;
        let fmt = format
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("jsonl")
            .to_ascii_lowercase();
        let events = resolve_session_events(&session_trace, &id)?;
        let event_count = events.len();
        let content = format_events_by_format(&events, &fmt);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, content).map_err(|e| e.to_string())?;
        Ok(serde_json::json!({
            "path": path.display().to_string(),
            "format": fmt,
            "event_count": event_count,
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub(crate) async fn export_all_session_logs_to_path(
    session_trace: tauri::State<'_, SessionTraceState>,
    format: Option<String>,
    dest_path: String,
) -> Result<serde_json::Value, String> {
    let session_trace = session_trace.inner().clone();
    tokio::task::spawn_blocking(move || {
        let path = validate_dest_path(&dest_path)?;
        let fmt = format
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("jsonl")
            .to_ascii_lowercase();
        let _write_guard = session_trace
            .write_lock
            .lock()
            .map_err(|_| "session trace state lock poisoned".to_string())?;
        let live_path = session_trace
            .jsonl_path
            .lock()
            .map_err(|_| "session trace state lock poisoned".to_string())?
            .clone();
        let live_events: Vec<gliderun_core::TraceEvent> = session_trace
            .events
            .lock()
            .map_err(|_| "session trace state lock poisoned".to_string())?
            .iter()
            .cloned()
            .collect();
        let mut all_events = Vec::new();
        let dir = gliderun_core::default_traces_dir();
        if let Ok(entries) = std::fs::read_dir(&dir) {
            let mut files: Vec<std::path::PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file()
                        && p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("trace-") && n.ends_with(".jsonl"))
                })
                .collect();
            files.sort();
            for f in files {
                if f != live_path {
                    all_events.extend(read_trace_file_events(&f));
                }
            }
        }
        all_events.extend(live_events);
        let event_count = all_events.len();
        let content = format_events_by_format(&all_events, &fmt);
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        std::fs::write(&path, content).map_err(|e| e.to_string())?;
        Ok(serde_json::json!({
            "path": path.display().to_string(),
            "format": fmt,
            "event_count": event_count,
        }))
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub(crate) async fn delete_session_log(
    session_trace: tauri::State<'_, SessionTraceState>,
    id: String,
) -> Result<(), String> {
    let session_trace = session_trace.inner().clone();
    tokio::task::spawn_blocking(move || {
        if id == "__live__" {
            let _write_guard = session_trace
                .write_lock
                .lock()
                .map_err(|_| "session trace state lock poisoned".to_string())?;
            let path_guard = session_trace
                .jsonl_path
                .lock()
                .map_err(|_| "session trace state lock poisoned".to_string())?;
            session_trace
                .events
                .lock()
                .map_err(|_| "session trace state lock poisoned".to_string())?
                .clear();
            if let Err(e) = std::fs::remove_file(&*path_guard)
                && e.kind() != std::io::ErrorKind::NotFound
            {
                return Err(e.to_string());
            }
            return Ok(());
        }
        validate_trace_log_id(&id)?;
        let path = gliderun_core::default_traces_dir().join(&id);
        if path.is_file() {
            std::fs::remove_file(&path).map_err(|e| e.to_string())?;
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub(crate) async fn clear_all_session_logs(
    session_trace: tauri::State<'_, SessionTraceState>,
) -> Result<(), String> {
    let session_trace = session_trace.inner().clone();
    tokio::task::spawn_blocking(move || {
        let _write_guard = session_trace
            .write_lock
            .lock()
            .map_err(|_| "session trace state lock poisoned".to_string())?;
        let _path_guard = session_trace
            .jsonl_path
            .lock()
            .map_err(|_| "session trace state lock poisoned".to_string())?;
        session_trace
            .events
            .lock()
            .map_err(|_| "session trace state lock poisoned".to_string())?
            .clear();
        let dir = gliderun_core::default_traces_dir();
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file()
                    && path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.starts_with("trace-") && n.ends_with(".jsonl"))
                {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
}

#[tauri::command]
pub(crate) fn get_hide_from_capture(state: State<'_, HideFromCapture>) -> bool {
    state.0.load(Ordering::Relaxed)
}

#[tauri::command]
pub(crate) fn set_hide_from_capture(
    app: tauri::AppHandle,
    state: State<'_, HideFromCapture>,
    hidden: bool,
) -> Result<bool, String> {
    state.0.store(hidden, Ordering::Relaxed);
    if let Some(main) = app.get_webview_window("main") {
        let _ = main.set_content_protected(hidden);
    }
    if let Some(overlay) = app.get_webview_window("overlay") {
        let _ = overlay.set_content_protected(hidden);
    }
    if let Some(hud) = app.get_webview_window("hud") {
        let _ = hud.set_content_protected(hidden);
    }
    let labels: Vec<String> = app
        .try_state::<SharedAnnotationWindows>()
        .and_then(|s| s.0.lock().ok().map(|g| g.clone()))
        .unwrap_or_default();
    let mut all_ok = true;
    for label in &labels {
        if let Some(annotations) = app.get_webview_window(label)
            && annotations.set_content_protected(hidden).is_err()
        {
            all_ok = false;
        }
    }
    if let Some(protected_state) = app.try_state::<AnnotationsContentProtected>() {
        protected_state
            .0
            .store(hidden && !labels.is_empty() && all_ok, Ordering::Release);
    }
    Ok(hidden)
}
