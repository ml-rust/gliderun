use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use base64::Engine as _;
use gliderun_core::live_orchestrator::{
    LiveFrameGeometry, LiveToolOutcome, LiveUiEffect, ShellTypingBuffer,
    translate_composite_action, translate_scaled_action_to_desktop,
};
use gliderun_core::{A11yReader, BackendKind, DesktopBackend, ExecutionMode, ScreenCapture};
use tauri::{Emitter, Manager, State};

use crate::commands::{SessionTraceState, record_live_trace_event};
use crate::state::*;
use crate::voice::CachedTrustPolicy;

#[allow(clippy::too_many_arguments)]
#[tauri::command]
pub(crate) async fn start_live_session(
    app: tauri::AppHandle,
    supervisor: State<'_, SharedTaskSupervisor>,
    warm: State<'_, WarmRegistries>,
    shared_backend: State<'_, SharedBackend>,
    shared_screen_hub: State<'_, SharedScreenHub>,
    scope_state: State<'_, ActiveExecutionScope>,
    live_state: State<'_, LiveSessionState>,
    vad_gate: State<'_, SharedVadGate>,
    runtime_cfg: State<'_, SharedRuntimeConfig>,
    provider: Option<String>,
    model: Option<String>,
    model_override: Option<String>,
    system_prompt: Option<String>,
    speak_replies: Option<bool>,
    sample_rate_hz: Option<u32>,
    mode: ExecutionMode,
    use_demo_backend: bool,
    monitor_id: Option<String>,
    monitor_ids: Option<Vec<String>>,
    window_id: Option<String>,
    window_ids: Option<Vec<String>>,
    allow_focus_fallback: Option<bool>,
) -> Result<(), String> {
    supervisor.0.cancel(None);
    let worker_supervisor = Arc::clone(&supervisor.0);
    let worker_backend_kind = if use_demo_backend {
        BackendKind::Demo
    } else {
        BackendKind::Auto
    };
    let prev = live_state.0.lock().await.take();
    if let Some(prev) = prev {
        let _ = prev.session.close().await;
        prev.reader.abort();
        prev.action_worker.abort();
        if let Some(ft) = prev.frame_task {
            ft.abort();
        }
    }

    let provider_id = provider
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("gemini-live");
    let live_provider = warm.live.resolve(provider_id).map_err(|e| e.to_string())?;
    let backend = if !use_demo_backend && let Some(cached) = &shared_backend.0 {
        Arc::clone(cached)
    } else {
        let backend_kind = if use_demo_backend {
            BackendKind::Demo
        } else {
            BackendKind::Auto
        };
        Arc::new(DesktopBackend::resolve(backend_kind).map_err(|e| e.to_string())?)
    };
    let resolved_model = model_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or(model)
        .unwrap_or_default();
    let voice_cfg = runtime_cfg
        .0
        .read()
        .map(|g| g.voice.clone())
        .unwrap_or_default();
    let config = gliderun_core::LiveSessionConfig {
        model: resolved_model,
        system_prompt: gliderun_core::live::append_language_directive(system_prompt, &voice_cfg),
        speak_replies: speak_replies.unwrap_or(false),
        sample_rate_hz: sample_rate_hz.unwrap_or(16000),
    };

    let session: Arc<dyn gliderun_core::LiveSession> = Arc::from(
        live_provider
            .connect(&config)
            .await
            .map_err(|e| e.to_string())?,
    );
    let session_clone = Arc::clone(&session);
    let session_frames = Arc::clone(&session);
    let backend_reader = Arc::clone(&backend);
    let backend_frames = Arc::clone(&backend);
    let app_frames = app.clone();
    let live_state_clone = Arc::clone(&live_state.0);
    let live_run_id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    record_live_trace_event(
        &app,
        gliderun_core::TraceEvent::RunStarted {
            run_id: live_run_id,
            prompt: format!("Live voice session ({provider_id})"),
            input_source: gliderun_core::InputSource::Voice,
            mode,
            provider: "live".to_string(),
            timestamp_ms: live_run_id,
        },
    );

    let (scope, norm_monitor_id) = resolve_desktop_execution_scope(
        &app,
        &scope_state,
        backend.as_ref(),
        monitor_id,
        monitor_ids,
        window_id,
        window_ids,
        allow_focus_fallback.unwrap_or(false),
    )
    .await?;
    let latest_composite: Arc<std::sync::Mutex<Option<gliderun_core::CompositeMonitorLayout>>> =
        Arc::new(std::sync::Mutex::new(None));
    let latest_bg_window: Arc<std::sync::Mutex<Option<gliderun_core::WindowInfo>>> =
        Arc::new(std::sync::Mutex::new(None));
    let latest_bg_geom: Arc<std::sync::Mutex<Option<LiveFrameGeometry>>> =
        Arc::new(std::sync::Mutex::new(None));
    let latest_monitor_geom: Arc<std::sync::Mutex<Option<LiveFrameGeometry>>> =
        Arc::new(std::sync::Mutex::new(None));
    let latest_full_desktop_mon_id: Arc<std::sync::Mutex<Option<String>>> =
        Arc::new(std::sync::Mutex::new(None));
    let frames_scope = scope.clone();
    let reader_scope = scope.clone();
    let frames_composite = Arc::clone(&latest_composite);
    let reader_composite = Arc::clone(&latest_composite);
    let frames_bg_window = Arc::clone(&latest_bg_window);
    let reader_bg_window = Arc::clone(&latest_bg_window);
    let frames_bg_geom = Arc::clone(&latest_bg_geom);
    let reader_bg_geom = Arc::clone(&latest_bg_geom);
    let frames_monitor_geom = Arc::clone(&latest_monitor_geom);
    let reader_monitor_geom = Arc::clone(&latest_monitor_geom);
    let frames_full_desktop_mon_id = Arc::clone(&latest_full_desktop_mon_id);
    let reader_full_desktop_mon_id = Arc::clone(&latest_full_desktop_mon_id);

    let live_hub = if use_demo_backend
        || !gliderun_core::is_single_monitor_hub_eligible(&scope, norm_monitor_id.as_deref())
    {
        None
    } else {
        shared_screen_hub.0.as_ref().map(Arc::clone)
    };
    struct HubCadenceGuard(Arc<gliderun_core::WarmScreenHub>);
    impl Drop for HubCadenceGuard {
        fn drop(&mut self) {
            self.0.set_cadence(gliderun_core::HubCadence::Idle);
        }
    }
    if let Some(hub) = &live_hub {
        hub.set_cadence(gliderun_core::HubCadence::Active);
    }
    let generation_id = Arc::new(AtomicU64::new(0));
    let active_cancel: Arc<std::sync::Mutex<Option<(u64, gliderun_core::CancelSignal)>>> =
        Arc::new(std::sync::Mutex::new(None));
    let action_active = Arc::new(AtomicBool::new(false));
    let reader_generation_id = Arc::clone(&generation_id);
    let reader_active_cancel = Arc::clone(&active_cancel);
    let worker_generation_id = Arc::clone(&generation_id);
    let worker_active_cancel = Arc::clone(&active_cancel);
    let worker_action_active = Arc::clone(&action_active);

    let frame_tick_ms = if live_hub.is_some() { 250 } else { 1000 };
    let frame_task = tokio::spawn(async move {
        let _cadence_guard = live_hub.as_ref().map(|h| HubCadenceGuard(Arc::clone(h)));
        let mut ticker = tokio::time::interval(std::time::Duration::from_millis(frame_tick_ms));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut last_hash: Option<u64> = None;
        let mut last_seq: Option<u64> = None;
        let live_privacy = gliderun_core::load_runtime_config(None)
            .ok()
            .flatten()
            .map(|c| c.privacy)
            .unwrap_or_default();
        let is_native_os = backend_frames.is_native_os();
        loop {
            ticker.tick().await;
            match &frames_scope {
                gliderun_core::ExecutionScope::AllMonitors => {
                    let guard = TauriCaptureVisibilityGuard::new(app_frames.clone());
                    gliderun_core::CaptureVisibilityGuard::before_observation_capture(&guard).await;
                    let capture_res = gliderun_core::capture_all_monitors_composite(
                        backend_frames.as_ref(),
                        1280,
                    )
                    .await;
                    gliderun_core::CaptureVisibilityGuard::after_observation_capture(&guard).await;
                    let Ok((mut raw, layout)) = capture_res else {
                        continue;
                    };
                    let hash = gliderun_core::hash_frame(&raw.bytes);
                    if last_hash == Some(hash) {
                        continue;
                    }
                    let raw_a11y = tokio::time::timeout(
                        std::time::Duration::from_millis(250),
                        gliderun_core::A11yReader::read_a11y(backend_frames.as_ref()),
                    )
                    .await
                    .ok()
                    .and_then(Result::ok);
                    let (focused, focused_probe_ok) =
                        match raw_a11y.as_ref().and_then(|s| s.focused_node().cloned()) {
                            Some(node) => (Some(node), true),
                            None if cfg!(target_os = "linux") && raw_a11y.is_some() => (None, true),
                            None => match tokio::time::timeout(
                                std::time::Duration::from_millis(150),
                                gliderun_core::A11yReader::focused_node(backend_frames.as_ref()),
                            )
                            .await
                            {
                                Ok(Ok(node)) => (node, true),
                                _ => (None, false),
                            },
                        };
                    if is_native_os && live_privacy.fail_closed_remote_frames {
                        let active_win = if raw_a11y.is_none()
                            || raw_a11y.as_ref().is_some_and(|a| a.truncated)
                        {
                            tokio::time::timeout(
                                std::time::Duration::from_millis(150),
                                gliderun_core::ScreenCapture::active_window(
                                    backend_frames.as_ref(),
                                ),
                            )
                            .await
                            .ok()
                            .and_then(Result::ok)
                            .flatten()
                        } else {
                            None
                        };
                        let decision = gliderun_core::evaluate_truncation_fail_closed(
                            &gliderun_core::TruncationContext {
                                raw_a11y_present: raw_a11y.is_some(),
                                raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|a| a.truncated),
                                cdp_inspected: false,
                                focused_probe_ok,
                                focused_node: focused.as_ref(),
                                active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                                active_window_app: active_win
                                    .as_ref()
                                    .and_then(|w| w.app_name.as_deref()),
                                active_window_safe_for_degraded_a11y:
                                    gliderun_core::is_active_window_safe_for_degraded_a11y(
                                        active_win.as_ref(),
                                    ),
                            },
                        );
                        if matches!(decision, gliderun_core::TruncationDecision::FailClosed(_)) {
                            continue;
                        }
                    }
                    if live_privacy.mask_secure_fields {
                        let rects = gliderun_core::collect_secure_rects_composite(
                            &layout,
                            focused.as_ref(),
                            raw_a11y.as_ref(),
                        );
                        if !rects.is_empty() {
                            gliderun_core::mask_raw_frame_rects(
                                &mut raw,
                                &rects,
                                live_privacy.mask_padding_px,
                            );
                        }
                    }
                    if let Ok(mut guard) = frames_composite.lock() {
                        *guard = Some(layout);
                    }
                    let Ok(Ok(shot)) = tokio::task::spawn_blocking(move || {
                        gliderun_core::encode_resized_jpeg(&raw, 1280, 75)
                    })
                    .await
                    else {
                        continue;
                    };
                    if shot.bytes.is_empty() {
                        continue;
                    }
                    last_hash = Some(hash);
                    if session_frames
                        .send_frame(&shot.mime_type, &shot.bytes)
                        .await
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
                gliderun_core::ExecutionScope::Monitor { monitor_id } => {
                    let guard = TauriCaptureVisibilityGuard::new(app_frames.clone());
                    gliderun_core::CaptureVisibilityGuard::before_observation_capture(&guard).await;
                    let raw_opt = match gliderun_core::ScreenCapture::capture_monitor_raw(
                        backend_frames.as_ref(),
                        monitor_id,
                    )
                    .await
                    {
                        Ok(Some(r)) => Some(r),
                        _ => match gliderun_core::ScreenCapture::capture_monitor(
                            backend_frames.as_ref(),
                            monitor_id,
                        )
                        .await
                        {
                            Ok(shot) => gliderun_core::decode_screenshot_to_raw_frame(&shot).ok(),
                            Err(_) => None,
                        },
                    };
                    gliderun_core::CaptureVisibilityGuard::after_observation_capture(&guard).await;
                    let Some(mut raw) = raw_opt else {
                        continue;
                    };
                    let hash = gliderun_core::hash_frame(&raw.bytes);
                    if last_hash == Some(hash) {
                        continue;
                    }
                    let effective_display = match raw.display {
                        Some(d) => Some(d),
                        None => {
                            gliderun_core::ScreenCapture::list_monitors(backend_frames.as_ref())
                                .await
                                .ok()
                                .and_then(|ms| {
                                    ms.into_iter()
                                        .find(|m| m.id == *monitor_id)
                                        .map(|m| m.geometry)
                                })
                        }
                    };
                    let raw_a11y = tokio::time::timeout(
                        std::time::Duration::from_millis(250),
                        gliderun_core::A11yReader::read_a11y(backend_frames.as_ref()),
                    )
                    .await
                    .ok()
                    .and_then(Result::ok);
                    let (focused, focused_probe_ok) =
                        match raw_a11y.as_ref().and_then(|s| s.focused_node().cloned()) {
                            Some(node) => (Some(node), true),
                            None if cfg!(target_os = "linux") && raw_a11y.is_some() => (None, true),
                            None => match tokio::time::timeout(
                                std::time::Duration::from_millis(150),
                                gliderun_core::A11yReader::focused_node(backend_frames.as_ref()),
                            )
                            .await
                            {
                                Ok(Ok(node)) => (node, true),
                                _ => (None, false),
                            },
                        };
                    if is_native_os && live_privacy.fail_closed_remote_frames {
                        let active_win = if raw_a11y.is_none()
                            || raw_a11y.as_ref().is_some_and(|a| a.truncated)
                        {
                            tokio::time::timeout(
                                std::time::Duration::from_millis(150),
                                gliderun_core::ScreenCapture::active_window(
                                    backend_frames.as_ref(),
                                ),
                            )
                            .await
                            .ok()
                            .and_then(Result::ok)
                            .flatten()
                        } else {
                            None
                        };
                        let decision = gliderun_core::evaluate_truncation_fail_closed(
                            &gliderun_core::TruncationContext {
                                raw_a11y_present: raw_a11y.is_some(),
                                raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|a| a.truncated),
                                cdp_inspected: false,
                                focused_probe_ok,
                                focused_node: focused.as_ref(),
                                active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                                active_window_app: active_win
                                    .as_ref()
                                    .and_then(|w| w.app_name.as_deref()),
                                active_window_safe_for_degraded_a11y:
                                    gliderun_core::is_active_window_safe_for_degraded_a11y(
                                        active_win.as_ref(),
                                    ),
                            },
                        );
                        if matches!(decision, gliderun_core::TruncationDecision::FailClosed(_)) {
                            continue;
                        }
                    }
                    if live_privacy.mask_secure_fields {
                        let rects = gliderun_core::collect_secure_rects_px(
                            focused.as_ref(),
                            raw_a11y.as_ref(),
                            &[],
                            effective_display.as_ref(),
                            Some((raw.width, raw.height)),
                        );
                        if !rects.is_empty() {
                            gliderun_core::mask_raw_frame_rects(
                                &mut raw,
                                &rects,
                                live_privacy.mask_padding_px,
                            );
                        }
                    }
                    let Ok(Ok(shot)) = tokio::task::spawn_blocking(move || {
                        gliderun_core::encode_resized_jpeg(&raw, 1280, 75)
                    })
                    .await
                    else {
                        continue;
                    };
                    if shot.bytes.is_empty() {
                        continue;
                    }
                    if let Some(display) = effective_display
                        && let Ok(mut guard) = frames_monitor_geom.lock()
                    {
                        *guard = Some(LiveFrameGeometry {
                            jpeg_w: shot.width,
                            jpeg_h: shot.height,
                            raw_w: shot.source_width,
                            raw_h: shot.source_height,
                            display,
                        });
                    }
                    last_hash = Some(hash);
                    if session_frames
                        .send_frame(&shot.mime_type, &shot.bytes)
                        .await
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
                gliderun_core::ExecutionScope::BackgroundWindow { window_id, .. } => {
                    let guard = TauriCaptureVisibilityGuard::new(app_frames.clone());
                    gliderun_core::CaptureVisibilityGuard::before_observation_capture(&guard).await;
                    let raw_opt = match gliderun_core::ScreenCapture::capture_window_raw(
                        backend_frames.as_ref(),
                        window_id,
                    )
                    .await
                    {
                        Ok(Some(r)) => Some(r),
                        _ => match gliderun_core::ScreenCapture::capture_window(
                            backend_frames.as_ref(),
                            window_id,
                        )
                        .await
                        {
                            Ok(shot) => gliderun_core::decode_screenshot_to_raw_frame(&shot).ok(),
                            Err(_) => None,
                        },
                    };
                    gliderun_core::CaptureVisibilityGuard::after_observation_capture(&guard).await;
                    let Some(mut raw) = raw_opt else {
                        continue;
                    };
                    let hash = gliderun_core::hash_frame(&raw.bytes);
                    if last_hash == Some(hash) {
                        continue;
                    }
                    let win_info =
                        gliderun_core::WindowManager::list_windows(backend_frames.as_ref())
                            .await
                            .ok()
                            .and_then(|ws| {
                                ws.into_iter()
                                    .find(|w| w.window_id.as_deref() == Some(window_id.as_str()))
                            });
                    if let Some(wi) = &win_info
                        && let Ok(mut guard) = frames_bg_window.lock()
                    {
                        *guard = Some(wi.clone());
                    }
                    let raw_a11y = tokio::time::timeout(
                        std::time::Duration::from_millis(250),
                        gliderun_core::A11yReader::read_a11y_for_window(
                            backend_frames.as_ref(),
                            window_id,
                        ),
                    )
                    .await
                    .ok()
                    .and_then(Result::ok);
                    let (focused, focused_probe_ok) = (
                        raw_a11y.as_ref().and_then(|s| s.focused_node().cloned()),
                        raw_a11y.is_some(),
                    );
                    if is_native_os && live_privacy.fail_closed_remote_frames {
                        let decision = gliderun_core::evaluate_truncation_fail_closed(
                            &gliderun_core::TruncationContext {
                                raw_a11y_present: raw_a11y.is_some(),
                                raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|a| a.truncated),
                                cdp_inspected: false,
                                focused_probe_ok,
                                focused_node: focused.as_ref(),
                                active_window_title: win_info.as_ref().map(|w| w.title.as_str()),
                                active_window_app: win_info
                                    .as_ref()
                                    .and_then(|w| w.app_name.as_deref()),
                                active_window_safe_for_degraded_a11y:
                                    gliderun_core::is_active_window_safe_for_degraded_a11y(
                                        win_info.as_ref(),
                                    ),
                            },
                        );
                        if matches!(decision, gliderun_core::TruncationDecision::FailClosed(_)) {
                            continue;
                        }
                    }
                    let window_display = win_info.as_ref().map(|w| {
                        gliderun_core::display_geometry_from_window(w, raw.width, raw.height)
                    });
                    let effective_display = raw.display.or(window_display);
                    if live_privacy.mask_secure_fields {
                        let rects = gliderun_core::collect_secure_rects_px(
                            focused.as_ref(),
                            raw_a11y.as_ref(),
                            &[],
                            effective_display.as_ref(),
                            Some((raw.width, raw.height)),
                        );
                        if !rects.is_empty() {
                            gliderun_core::mask_raw_frame_rects(
                                &mut raw,
                                &rects,
                                live_privacy.mask_padding_px,
                            );
                        }
                    }
                    let Ok(Ok(shot)) = tokio::task::spawn_blocking(move || {
                        gliderun_core::encode_resized_jpeg(&raw, 1280, 75)
                    })
                    .await
                    else {
                        continue;
                    };
                    if shot.bytes.is_empty() {
                        continue;
                    }
                    if let Some(display) = effective_display
                        && let Ok(mut guard) = frames_bg_geom.lock()
                    {
                        *guard = Some(LiveFrameGeometry {
                            jpeg_w: shot.width,
                            jpeg_h: shot.height,
                            raw_w: shot.source_width,
                            raw_h: shot.source_height,
                            display,
                        });
                    }
                    last_hash = Some(hash);
                    if session_frames
                        .send_frame(&shot.mime_type, &shot.bytes)
                        .await
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
                gliderun_core::ExecutionScope::Monitors { monitor_ids } => {
                    let Ok(all_monitors) =
                        gliderun_core::ScreenCapture::list_monitors(backend_frames.as_ref()).await
                    else {
                        continue;
                    };
                    let selected: Vec<_> = all_monitors
                        .into_iter()
                        .filter(|m| monitor_ids.iter().any(|id| id == &m.id))
                        .collect();
                    if selected.is_empty() {
                        continue;
                    }
                    let guard = TauriCaptureVisibilityGuard::new(app_frames.clone());
                    gliderun_core::CaptureVisibilityGuard::before_observation_capture(&guard).await;
                    let cap_res = gliderun_core::runner::capture_monitors_subset_composite(
                        backend_frames.as_ref(),
                        &selected,
                        1280,
                    )
                    .await;
                    gliderun_core::CaptureVisibilityGuard::after_observation_capture(&guard).await;
                    let Ok((mut raw, layout)) = cap_res else {
                        continue;
                    };
                    let hash = gliderun_core::hash_frame(&raw.bytes);
                    if last_hash == Some(hash) {
                        continue;
                    }
                    if live_privacy.mask_secure_fields {
                        let raw_a11y = tokio::time::timeout(
                            std::time::Duration::from_millis(250),
                            gliderun_core::A11yReader::read_a11y(backend_frames.as_ref()),
                        )
                        .await
                        .ok()
                        .and_then(Result::ok);
                        let focused = raw_a11y.as_ref().and_then(|s| s.focused_node().cloned());
                        let rects = gliderun_core::collect_secure_rects_composite(
                            &layout,
                            focused.as_ref(),
                            raw_a11y.as_ref(),
                        );
                        if !rects.is_empty() {
                            gliderun_core::mask_raw_frame_rects(
                                &mut raw,
                                &rects,
                                live_privacy.mask_padding_px,
                            );
                        }
                    }
                    if let Ok(mut guard) = frames_composite.lock() {
                        *guard = Some(layout);
                    }
                    let Ok(Ok(shot)) = tokio::task::spawn_blocking(move || {
                        gliderun_core::encode_resized_jpeg(&raw, 1280, 75)
                    })
                    .await
                    else {
                        continue;
                    };
                    if shot.bytes.is_empty() {
                        continue;
                    }
                    last_hash = Some(hash);
                    if session_frames
                        .send_frame(&shot.mime_type, &shot.bytes)
                        .await
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
                gliderun_core::ExecutionScope::Windows { windows, .. } => {
                    let Some(primary) = windows.first().map(|w| w.window_id.clone()) else {
                        continue;
                    };
                    let guard = TauriCaptureVisibilityGuard::new(app_frames.clone());
                    gliderun_core::CaptureVisibilityGuard::before_observation_capture(&guard).await;
                    let raw_opt = match gliderun_core::ScreenCapture::capture_window_raw(
                        backend_frames.as_ref(),
                        &primary,
                    )
                    .await
                    {
                        Ok(Some(r)) => Some(r),
                        _ => match gliderun_core::ScreenCapture::capture_window(
                            backend_frames.as_ref(),
                            &primary,
                        )
                        .await
                        {
                            Ok(shot) => gliderun_core::decode_screenshot_to_raw_frame(&shot).ok(),
                            Err(_) => None,
                        },
                    };
                    gliderun_core::CaptureVisibilityGuard::after_observation_capture(&guard).await;
                    let Some(raw) = raw_opt else {
                        continue;
                    };
                    let hash = gliderun_core::hash_frame(&raw.bytes);
                    if last_hash == Some(hash) {
                        continue;
                    }
                    let win_info =
                        gliderun_core::WindowManager::list_windows(backend_frames.as_ref())
                            .await
                            .ok()
                            .and_then(|ws| {
                                ws.into_iter()
                                    .find(|w| w.window_id.as_deref() == Some(primary.as_str()))
                            });
                    let raw_w = raw.width;
                    let raw_h = raw.height;
                    let display = raw.display.or_else(|| {
                        win_info
                            .as_ref()
                            .map(|w| gliderun_core::display_geometry_from_window(w, raw_w, raw_h))
                    });
                    if let Some(wi) = &win_info
                        && let Ok(mut guard) = frames_bg_window.lock()
                    {
                        *guard = Some(wi.clone());
                    }
                    let Ok(Ok(shot)) = tokio::task::spawn_blocking(move || {
                        gliderun_core::encode_resized_jpeg(&raw, 1280, 75)
                    })
                    .await
                    else {
                        continue;
                    };
                    if shot.bytes.is_empty() {
                        continue;
                    }
                    if let Some(display) = display
                        && let Ok(mut guard) = frames_bg_geom.lock()
                    {
                        *guard = Some(LiveFrameGeometry {
                            jpeg_w: shot.width,
                            jpeg_h: shot.height,
                            raw_w: shot.source_width,
                            raw_h: shot.source_height,
                            display,
                        });
                    }
                    last_hash = Some(hash);
                    if session_frames
                        .send_frame(&shot.mime_type, &shot.bytes)
                        .await
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
                gliderun_core::ExecutionScope::FullDesktop => {}
            }
            let live_guard = TauriCaptureVisibilityGuard::new(app_frames.clone());
            let use_live_hub =
                !gliderun_core::CaptureVisibilityGuard::should_bypass_warm_cache(&live_guard);
            if let Some(hub) = live_hub.as_ref().filter(|_| use_live_hub) {
                let st = hub.latest();
                if let Some(stream_frame) = st.frame {
                    if last_seq == Some(stream_frame.seq)
                        || last_hash == Some(stream_frame.frame_hash)
                    {
                        continue;
                    }
                    let raw_a11y = tokio::time::timeout(
                        std::time::Duration::from_millis(250),
                        gliderun_core::A11yReader::read_a11y(backend_frames.as_ref()),
                    )
                    .await
                    .ok()
                    .and_then(Result::ok);
                    let focused = raw_a11y.as_ref().and_then(|s| s.focused_node().cloned());
                    let (focused, focused_probe_ok) =
                        if focused.is_some() || cfg!(target_os = "linux") && raw_a11y.is_some() {
                            (focused, raw_a11y.is_some())
                        } else {
                            match tokio::time::timeout(
                                std::time::Duration::from_millis(150),
                                gliderun_core::A11yReader::focused_node(backend_frames.as_ref()),
                            )
                            .await
                            {
                                Ok(Ok(node)) => (node, true),
                                _ => (None, false),
                            }
                        };
                    if is_native_os && live_privacy.fail_closed_remote_frames {
                        let active_win = if raw_a11y.is_none()
                            || raw_a11y.as_ref().is_some_and(|a| a.truncated)
                        {
                            tokio::time::timeout(
                                std::time::Duration::from_millis(150),
                                gliderun_core::ScreenCapture::active_window(
                                    backend_frames.as_ref(),
                                ),
                            )
                            .await
                            .ok()
                            .and_then(Result::ok)
                            .flatten()
                        } else {
                            None
                        };
                        let decision = gliderun_core::evaluate_truncation_fail_closed(
                            &gliderun_core::TruncationContext {
                                raw_a11y_present: raw_a11y.is_some(),
                                raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|a| a.truncated),
                                cdp_inspected: false,
                                focused_probe_ok,
                                focused_node: focused.as_ref(),
                                active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                                active_window_app: active_win
                                    .as_ref()
                                    .and_then(|w| w.app_name.as_deref()),
                                active_window_safe_for_degraded_a11y:
                                    gliderun_core::is_active_window_safe_for_degraded_a11y(
                                        active_win.as_ref(),
                                    ),
                            },
                        );
                        if matches!(decision, gliderun_core::TruncationDecision::FailClosed(_)) {
                            continue;
                        }
                    }
                    let mut raw = stream_frame.frame.as_ref().clone();
                    let raw_display = raw.display;
                    if live_privacy.mask_secure_fields {
                        let rects = gliderun_core::collect_secure_rects_px(
                            focused.as_ref(),
                            raw_a11y.as_ref(),
                            &[],
                            raw.display.as_ref(),
                            Some((raw.width, raw.height)),
                        );
                        if !rects.is_empty() {
                            gliderun_core::mask_raw_frame_rects(
                                &mut raw,
                                &rects,
                                live_privacy.mask_padding_px,
                            );
                        }
                    }
                    let Ok(Ok(shot)) = tokio::task::spawn_blocking(move || {
                        gliderun_core::encode_resized_jpeg(&raw, 1280, 75)
                    })
                    .await
                    else {
                        continue;
                    };
                    if shot.bytes.is_empty() {
                        continue;
                    }
                    if let Some(display) = raw_display {
                        if let Ok(mut guard) = frames_monitor_geom.lock() {
                            *guard = Some(LiveFrameGeometry {
                                jpeg_w: shot.width,
                                jpeg_h: shot.height,
                                raw_w: shot.source_width,
                                raw_h: shot.source_height,
                                display,
                            });
                        }
                        if let Ok(mons) =
                            gliderun_core::ScreenCapture::list_monitors(backend_frames.as_ref())
                                .await
                            && let Some(mon) =
                                mons.iter().find(|m| m.is_primary).or_else(|| mons.first())
                            && let Ok(mut guard) = frames_full_desktop_mon_id.lock()
                        {
                            *guard = Some(mon.id.clone());
                        }
                    }
                    last_seq = Some(stream_frame.seq);
                    last_hash = Some(stream_frame.frame_hash);
                    if session_frames
                        .send_frame(&shot.mime_type, &shot.bytes)
                        .await
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
                if st.raw_capture_supported {
                    continue;
                }
            } else if let Ok(Some(mut raw)) = {
                gliderun_core::CaptureVisibilityGuard::before_observation_capture(&live_guard)
                    .await;
                let capture_res =
                    gliderun_core::ScreenCapture::capture_raw(backend_frames.as_ref()).await;
                gliderun_core::CaptureVisibilityGuard::after_observation_capture(&live_guard).await;
                capture_res
            } {
                let hash = gliderun_core::hash_frame(&raw.bytes);
                if last_hash == Some(hash) {
                    continue;
                }
                let raw_a11y = tokio::time::timeout(
                    std::time::Duration::from_millis(250),
                    gliderun_core::A11yReader::read_a11y(backend_frames.as_ref()),
                )
                .await
                .ok()
                .and_then(Result::ok);
                let (focused, focused_probe_ok) =
                    match raw_a11y.as_ref().and_then(|s| s.focused_node().cloned()) {
                        Some(node) => (Some(node), true),
                        None if cfg!(target_os = "linux") && raw_a11y.is_some() => (None, true),
                        None => match tokio::time::timeout(
                            std::time::Duration::from_millis(150),
                            gliderun_core::A11yReader::focused_node(backend_frames.as_ref()),
                        )
                        .await
                        {
                            Ok(Ok(node)) => (node, true),
                            _ => (None, false),
                        },
                    };
                if is_native_os && live_privacy.fail_closed_remote_frames {
                    let active_win = if raw_a11y.is_none()
                        || raw_a11y.as_ref().is_some_and(|a| a.truncated)
                    {
                        tokio::time::timeout(
                            std::time::Duration::from_millis(150),
                            gliderun_core::ScreenCapture::active_window(backend_frames.as_ref()),
                        )
                        .await
                        .ok()
                        .and_then(Result::ok)
                        .flatten()
                    } else {
                        None
                    };
                    let decision = gliderun_core::evaluate_truncation_fail_closed(
                        &gliderun_core::TruncationContext {
                            raw_a11y_present: raw_a11y.is_some(),
                            raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|a| a.truncated),
                            cdp_inspected: false,
                            focused_probe_ok,
                            focused_node: focused.as_ref(),
                            active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                            active_window_app: active_win
                                .as_ref()
                                .and_then(|w| w.app_name.as_deref()),
                            active_window_safe_for_degraded_a11y:
                                gliderun_core::is_active_window_safe_for_degraded_a11y(
                                    active_win.as_ref(),
                                ),
                        },
                    );
                    if matches!(decision, gliderun_core::TruncationDecision::FailClosed(_)) {
                        continue;
                    }
                }
                let raw_display = raw.display;
                if live_privacy.mask_secure_fields {
                    let rects = gliderun_core::collect_secure_rects_px(
                        focused.as_ref(),
                        raw_a11y.as_ref(),
                        &[],
                        raw.display.as_ref(),
                        Some((raw.width, raw.height)),
                    );
                    if !rects.is_empty() {
                        gliderun_core::mask_raw_frame_rects(
                            &mut raw,
                            &rects,
                            live_privacy.mask_padding_px,
                        );
                    }
                }
                let Ok(Ok(shot)) = tokio::task::spawn_blocking(move || {
                    gliderun_core::encode_resized_jpeg(&raw, 1280, 75)
                })
                .await
                else {
                    continue;
                };
                if shot.bytes.is_empty() {
                    continue;
                }
                if let Some(display) = raw_display {
                    if let Ok(mut guard) = frames_monitor_geom.lock() {
                        *guard = Some(LiveFrameGeometry {
                            jpeg_w: shot.width,
                            jpeg_h: shot.height,
                            raw_w: shot.source_width,
                            raw_h: shot.source_height,
                            display,
                        });
                    }
                    if let Ok(mons) =
                        gliderun_core::ScreenCapture::list_monitors(backend_frames.as_ref()).await
                        && let Some(mon) =
                            mons.iter().find(|m| m.is_primary).or_else(|| mons.first())
                        && let Ok(mut guard) = frames_full_desktop_mon_id.lock()
                    {
                        *guard = Some(mon.id.clone());
                    }
                }
                last_hash = Some(hash);
                if session_frames
                    .send_frame(&shot.mime_type, &shot.bytes)
                    .await
                    .is_err()
                {
                    break;
                }
                continue;
            }
            let guard = TauriCaptureVisibilityGuard::new(app_frames.clone());
            gliderun_core::CaptureVisibilityGuard::before_observation_capture(&guard).await;
            let cap_res =
                gliderun_core::ScreenCapture::capture_screen(backend_frames.as_ref()).await;
            gliderun_core::CaptureVisibilityGuard::after_observation_capture(&guard).await;
            let Ok(shot) = cap_res else {
                continue;
            };
            if shot.bytes.is_empty() {
                continue;
            }
            let hash = fnv1a_hash(&shot.bytes);
            if last_hash == Some(hash) {
                continue;
            }
            if is_native_os
                && (live_privacy.mask_secure_fields || live_privacy.fail_closed_remote_frames)
            {
                let raw_a11y = tokio::time::timeout(
                    std::time::Duration::from_millis(250),
                    gliderun_core::A11yReader::read_a11y(backend_frames.as_ref()),
                )
                .await
                .ok()
                .and_then(Result::ok);
                let (focused, focused_probe_ok) =
                    match raw_a11y.as_ref().and_then(|s| s.focused_node().cloned()) {
                        Some(node) => (Some(node), true),
                        None if cfg!(target_os = "linux") && raw_a11y.is_some() => (None, true),
                        None => match tokio::time::timeout(
                            std::time::Duration::from_millis(150),
                            gliderun_core::A11yReader::focused_node(backend_frames.as_ref()),
                        )
                        .await
                        {
                            Ok(Ok(node)) => (node, true),
                            _ => (None, false),
                        },
                    };
                if live_privacy.fail_closed_remote_frames {
                    let active_win = if raw_a11y.is_none()
                        || raw_a11y.as_ref().is_some_and(|a| a.truncated)
                    {
                        tokio::time::timeout(
                            std::time::Duration::from_millis(150),
                            gliderun_core::ScreenCapture::active_window(backend_frames.as_ref()),
                        )
                        .await
                        .ok()
                        .and_then(Result::ok)
                        .flatten()
                    } else {
                        None
                    };
                    let decision = gliderun_core::evaluate_truncation_fail_closed(
                        &gliderun_core::TruncationContext {
                            raw_a11y_present: raw_a11y.is_some(),
                            raw_a11y_truncated: raw_a11y.as_ref().is_some_and(|a| a.truncated),
                            cdp_inspected: false,
                            focused_probe_ok,
                            focused_node: focused.as_ref(),
                            active_window_title: active_win.as_ref().map(|w| w.title.as_str()),
                            active_window_app: active_win
                                .as_ref()
                                .and_then(|w| w.app_name.as_deref()),
                            active_window_safe_for_degraded_a11y:
                                gliderun_core::is_active_window_safe_for_degraded_a11y(
                                    active_win.as_ref(),
                                ),
                        },
                    );
                    if matches!(decision, gliderun_core::TruncationDecision::FailClosed(_)) {
                        continue;
                    }
                }
                if live_privacy.mask_secure_fields
                    && gliderun_core::has_any_secure_field(focused.as_ref(), raw_a11y.as_ref(), &[])
                {
                    continue;
                }
            }
            last_hash = Some(hash);
            if session_frames
                .send_frame(&shot.mime_type, &shot.bytes)
                .await
                .is_err()
            {
                break;
            }
        }
    });

    struct AbortOnDrop(tokio::task::AbortHandle);
    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            self.0.abort();
        }
    }
    struct AtomicBoolGuard(Arc<AtomicBool>);
    impl AtomicBoolGuard {
        fn new(flag: Arc<AtomicBool>) -> Self {
            flag.store(true, Ordering::Release);
            Self(flag)
        }
    }
    impl Drop for AtomicBoolGuard {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }
    struct LiveActionJob {
        batch_gen: u64,
        call_id: Option<String>,
        actions: Vec<gliderun_core::Action>,
        batch_cancel: gliderun_core::CancelSignal,
        prompt_context: String,
    }
    let last_transcript = Arc::new(std::sync::Mutex::new(String::from("live")));
    let live_actions_buf: Arc<std::sync::Mutex<Vec<String>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let recent_typed_in_shell = Arc::new(std::sync::Mutex::new(ShellTypingBuffer::default()));
    let reader_last_transcript = Arc::clone(&last_transcript);
    let reader_live_actions_buf = Arc::clone(&live_actions_buf);
    let worker_live_actions_buf = Arc::clone(&live_actions_buf);
    let worker_recent_typed_in_shell = Arc::clone(&recent_typed_in_shell);
    let worker_app = app.clone();
    let worker_session = Arc::clone(&session_clone);
    let (action_tx, mut action_rx) = tokio::sync::mpsc::channel::<LiveActionJob>(16);

    emit_hud_overlay(&app, "Listening", "");
    let action_worker = tokio::spawn(async move {
        let semantic_judge: Arc<dyn gliderun_core::SemanticSafetyJudge> =
            Arc::new(gliderun_core::HeuristicSemanticSafetyJudge);
        while let Some(job) = action_rx.recv().await {
            if job.batch_cancel.is_cancelled()
                || worker_generation_id.load(Ordering::Acquire) != job.batch_gen
            {
                if let Ok(mut slot) = worker_active_cancel.lock()
                    && slot.as_ref().is_some_and(|(g, _)| *g == job.batch_gen)
                {
                    slot.take();
                }
                continue;
            }
            let _active_guard = AtomicBoolGuard::new(Arc::clone(&worker_action_active));
            let (active_window, raw_a11y, compact_a11y) = if job.actions.is_empty() {
                (None, None, None)
            } else {
                let (active_window, raw_a11y) = match &reader_scope {
                    gliderun_core::ExecutionScope::BackgroundWindow { window_id, .. } => {
                        let win_info = reader_bg_window.lock().ok().and_then(|g| g.clone());
                        let raw_a11y = tokio::time::timeout(
                            gliderun_core::A11Y_READ_TIMEOUT,
                            gliderun_core::A11yReader::read_a11y_for_window(
                                backend_reader.as_ref(),
                                window_id,
                            ),
                        )
                        .await
                        .ok()
                        .and_then(Result::ok);
                        (win_info, raw_a11y)
                    }
                    _ => {
                        let active_window = tokio::time::timeout(
                            gliderun_core::FOCUSED_NODE_TIMEOUT,
                            backend_reader.active_window(),
                        )
                        .await
                        .ok()
                        .and_then(Result::ok)
                        .flatten();
                        let raw_a11y = tokio::time::timeout(
                            gliderun_core::A11Y_READ_TIMEOUT,
                            backend_reader.read_a11y(),
                        )
                        .await
                        .ok()
                        .and_then(Result::ok);
                        (active_window, raw_a11y)
                    }
                };
                let compact_a11y = raw_a11y.as_ref().map(|raw| {
                    gliderun_core::compact_a11y_snapshot(raw, gliderun_core::A11yFilter::default())
                });
                (active_window, raw_a11y, compact_a11y)
            };
            let modal_present = raw_a11y.as_ref().is_some_and(|raw| {
                raw.nodes.iter().any(|n| {
                    let r = n.role.to_ascii_lowercase();
                    r.contains("dialog") || r.contains("sheet") || r.contains("alert")
                })
            });
            let mut approved = Vec::new();
            let mut tool_results = Vec::new();
            for action in job.actions {
                if job.batch_cancel.is_cancelled()
                    || worker_generation_id.load(Ordering::Acquire) != job.batch_gen
                {
                    break;
                }
                let action = match &reader_scope {
                    gliderun_core::ExecutionScope::AllMonitors
                    | gliderun_core::ExecutionScope::Monitors { .. } => {
                        let layout_opt = reader_composite.lock().ok().and_then(|g| g.clone());
                        if let Some(layout) = layout_opt {
                            translate_composite_action(action, &layout)
                        } else {
                            action
                        }
                    }
                    gliderun_core::ExecutionScope::Monitor { monitor_id } => {
                        let geom_opt = reader_monitor_geom.lock().ok().and_then(|g| *g);
                        if let Some(geom) = geom_opt {
                            let surf = format!("monitor:{monitor_id}");
                            translate_scaled_action_to_desktop(action, geom, Some(surf.as_str()))
                        } else {
                            action
                        }
                    }
                    gliderun_core::ExecutionScope::FullDesktop => {
                        let geom_opt = reader_monitor_geom.lock().ok().and_then(|g| *g);
                        let mon_id_opt = reader_full_desktop_mon_id
                            .lock()
                            .ok()
                            .and_then(|m| m.clone());
                        if let Some(geom) = geom_opt {
                            let surf = mon_id_opt.map(|id| format!("monitor:{id}"));
                            translate_scaled_action_to_desktop(action, geom, surf.as_deref())
                        } else {
                            action
                        }
                    }
                    gliderun_core::ExecutionScope::BackgroundWindow { .. }
                    | gliderun_core::ExecutionScope::Windows { .. } => {
                        let geom_opt = reader_bg_geom.lock().ok().and_then(|g| *g);
                        if let Some(geom) = geom_opt {
                            translate_scaled_action_to_desktop(action, geom, None)
                        } else {
                            action
                        }
                    }
                };
                let target = gliderun_core::resolve_target_info(
                    &action,
                    raw_a11y.as_ref(),
                    compact_a11y.as_ref(),
                );
                let recent_typed_snapshot = worker_recent_typed_in_shell
                    .lock()
                    .ok()
                    .and_then(|g| g.snapshot());
                let trust_policy = worker_app
                    .try_state::<CachedTrustPolicy>()
                    .and_then(|c| c.0.read().ok().map(|g| g.clone()))
                    .unwrap_or_else(gliderun_core::TrustPolicy::load_default);
                let action_speed = worker_app
                    .try_state::<SharedRuntimeConfig>()
                    .and_then(|s| s.0.read().ok().map(|g| g.execution.speed))
                    .unwrap_or_default();
                let preferred_target_window = worker_app
                    .try_state::<LastTargetWindow>()
                    .and_then(|s| s.0.lock().ok().and_then(|g| g.clone()));
                let screen_hub = worker_app
                    .try_state::<SharedScreenHub>()
                    .and_then(|s| s.0.as_ref().map(Arc::clone));
                let trace_bus = worker_app
                    .try_state::<SessionTraceState>()
                    .map(|s| s.trace_bus.clone());
                let expected_window_id = active_window.as_ref().and_then(|w| w.window_id.clone());
                let monitor_id = match &reader_scope {
                    gliderun_core::ExecutionScope::Monitor { monitor_id } => {
                        Some(monitor_id.clone())
                    }
                    gliderun_core::ExecutionScope::FullDesktop => reader_full_desktop_mon_id
                        .lock()
                        .ok()
                        .and_then(|m| m.clone()),
                    _ => None,
                };
                let desc = gliderun_core::state::format_action_human(&action, target.as_ref());
                let spec = gliderun_core::LiveActionSpec {
                    action: action.clone(),
                    mode,
                    trust_policy,
                    prompt_context: job.prompt_context.clone(),
                    scope: reader_scope.clone(),
                    expected_frame_seq: None,
                    expected_window_id,
                    require_no_modal: false,
                    modal_detected: modal_present,
                    active_window: active_window.clone(),
                    raw_a11y: raw_a11y.clone(),
                    compact_a11y: compact_a11y.clone(),
                    ocr_candidates: Vec::new(),
                    display: reader_monitor_geom
                        .lock()
                        .ok()
                        .and_then(|g| g.map(|d| d.display)),
                    target: target.clone(),
                    semantic_judge: Some(Arc::clone(&semantic_judge)),
                    screen_hub,
                    trace_bus,
                    action_speed,
                    recent_typed_in_shell: recent_typed_snapshot,
                    user_clarifications: Vec::new(),
                    monitor_id,
                    preferred_target_window,
                    wait_for_confirm: true,
                    skip_settle: false,
                    cancel_signal: Some(job.batch_cancel.clone()),
                    dispatch_timeout: None,
                    lease_timeout: None,
                    backend_kind: worker_backend_kind,
                };
                emit_hud_overlay(&worker_app, "Working…", "");
                let exec_res = worker_supervisor.execute_live_action(spec).await;
                let outcome = LiveToolOutcome::from_action_result(&action, exec_res);
                if let Some((status, notice)) = &outcome.notice {
                    emit_hud_overlay(&worker_app, *status, notice.clone());
                    let _ = worker_app.emit(
                        "gliderun://live-event",
                        serde_json::json!({
                            "type": "notice",
                            "kind": "notice",
                            "text": notice,
                        }),
                    );
                }
                if let Some(effect) = &outcome.ui_effect {
                    match effect {
                        LiveUiEffect::DisplayLabel { text } => {
                            emit_overlay(&worker_app, text.clone(), None);
                        }
                        LiveUiEffect::ShowAnnotation => {
                            emit_annotation_for_action(
                                &worker_app,
                                Some(backend_reader.as_ref()),
                                &action,
                            )
                            .await;
                        }
                        LiveUiEffect::ClearAnnotations => {
                            clear_annotations_inner(&worker_app);
                        }
                    }
                }
                tool_results.push(outcome.to_tool_result_json(&desc));
                if outcome.executed {
                    if let Ok(mut guard) = worker_live_actions_buf.lock() {
                        guard.push(gliderun_core::session::describe_action_redacted(&action));
                    }
                    if let Ok(mut typed) = worker_recent_typed_in_shell.lock() {
                        typed.record_if_terminal(&action, active_window.as_ref());
                    }
                    approved.push(action);
                }
                if outcome.should_break {
                    break;
                }
            }
            if !tool_results.is_empty()
                && let Some(cid) = job.call_id.as_deref()
            {
                let result_json = serde_json::json!({
                    "results": tool_results,
                })
                .to_string();
                let _ = worker_session
                    .send_tool_result(cid, "desktop_action", &result_json)
                    .await;
            }
            if !approved.is_empty()
                && !job.batch_cancel.is_cancelled()
                && worker_generation_id.load(Ordering::Acquire) == job.batch_gen
            {
                let _ = worker_app.emit(
                    "gliderun://live-event",
                    &gliderun_core::LiveEvent::Actions {
                        actions: approved,
                        call_id: job.call_id,
                    },
                );
            }
            if let Ok(mut slot) = worker_active_cancel.lock()
                && slot.as_ref().is_some_and(|(g, _)| *g == job.batch_gen)
            {
                slot.take();
            }
        }
    });

    let frame_abort = frame_task.abort_handle();
    let action_worker_abort = action_worker.abort_handle();
    let reader = tokio::spawn(async move {
        let _frame_abort_guard = AbortOnDrop(frame_abort);
        let _action_worker_abort_guard = AbortOnDrop(action_worker_abort);
        let _esc_guard = EscKillSwitchGuard::new(app.clone());
        struct LiveRunTraceGuard {
            app: tauri::AppHandle,
            run_id: u64,
            finished: bool,
        }
        impl Drop for LiveRunTraceGuard {
            fn drop(&mut self) {
                if !self.finished {
                    let live_end_ms = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis() as u64;
                    record_live_trace_event(
                        &self.app,
                        gliderun_core::TraceEvent::RunFinished {
                            run_id: self.run_id,
                            outcome: gliderun_core::TurnOutcome::Cancelled,
                            turns: 1,
                            reason: Some("live_session_stopped".to_string()),
                            timestamp_ms: live_end_ms,
                        },
                    );
                }
            }
        }
        let mut live_trace_guard = LiveRunTraceGuard {
            app: app.clone(),
            run_id: live_run_id,
            finished: false,
        };
        let mut live_reply_buf = String::new();
        let flush_live_turn = |app: &tauri::AppHandle, reply: &str| {
            let prompt = reader_last_transcript
                .lock()
                .ok()
                .map(|g| g.clone())
                .unwrap_or_else(|| "live".to_string());
            if let Ok(mut actions_guard) = reader_live_actions_buf.lock() {
                record_live_turn(app, &prompt, reply, &mut actions_guard);
            }
        };
        loop {
            match session_clone.next_event().await {
                Ok(Some(gliderun_core::LiveEvent::Actions { actions, call_id })) => {
                    let batch_gen = reader_generation_id.load(Ordering::Acquire);
                    let batch_cancel = gliderun_core::CancelSignal::new();
                    if let Ok(mut slot) = reader_active_cancel.lock() {
                        *slot = Some((batch_gen, batch_cancel.clone()));
                    }
                    let prompt_context = reader_last_transcript
                        .lock()
                        .ok()
                        .map(|g| g.clone())
                        .unwrap_or_else(|| "live".to_string());
                    let job = LiveActionJob {
                        batch_gen,
                        call_id,
                        actions,
                        batch_cancel,
                        prompt_context,
                    };
                    let _ = action_tx.send(job).await;
                }
                Ok(Some(ev)) => {
                    match &ev {
                        gliderun_core::LiveEvent::Transcript { text, is_final } => {
                            if *is_final {
                                flush_live_turn(&app, &live_reply_buf);
                                if let Ok(mut guard) = reader_last_transcript.lock() {
                                    *guard = text.clone();
                                }
                                live_reply_buf.clear();
                            } else if let Some(hub_state) = app.try_state::<SharedScreenHub>()
                                && let Some(hub) = hub_state.0.as_ref()
                            {
                                hub.trigger_a11y_prefetch();
                            }
                            emit_hud_overlay(&app, "Listening", text.clone());
                        }
                        gliderun_core::LiveEvent::ReplyText { text } => {
                            live_reply_buf.push_str(text);
                            emit_hud_overlay(&app, "Replying…", live_reply_buf.clone());
                        }
                        gliderun_core::LiveEvent::Closed { .. } => {
                            flush_live_turn(&app, &live_reply_buf);
                            live_reply_buf.clear();
                            clear_hud_overlay(&app);
                        }
                        _ => {}
                    }
                    let is_closed = matches!(ev, gliderun_core::LiveEvent::Closed { .. });
                    let _ = app.emit("gliderun://live-event", &ev);
                    if is_closed {
                        break;
                    }
                }
                Ok(None) => {
                    flush_live_turn(&app, &live_reply_buf);
                    live_reply_buf.clear();
                    clear_hud_overlay(&app);
                    break;
                }
                Err(e) => {
                    flush_live_turn(&app, &live_reply_buf);
                    live_reply_buf.clear();
                    clear_hud_overlay(&app);
                    let _ = app.emit(
                        "gliderun://live-event",
                        &gliderun_core::LiveEvent::Closed {
                            reason: e.to_string(),
                        },
                    );
                    break;
                }
            }
        }
        live_trace_guard.finished = true;
        let live_end_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        record_live_trace_event(
            &app,
            gliderun_core::TraceEvent::RunFinished {
                run_id: live_run_id,
                outcome: gliderun_core::TurnOutcome::Completed,
                turns: 1,
                reason: None,
                timestamp_ms: live_end_ms,
            },
        );
        let mut guard = live_state_clone.lock().await;
        if guard
            .as_ref()
            .is_some_and(|h| Arc::ptr_eq(&h.session, &session_clone))
        {
            guard.take();
        }
    });

    let handle = ActiveLiveHandle {
        session,
        reader,
        action_worker,
        frame_task: Some(frame_task),
        generation_id,
        active_cancel,
        action_active,
    };
    let replaced = live_state.0.lock().await.replace(handle);
    if let Some(prev) = replaced {
        prev.reader.abort();
        prev.action_worker.abort();
        if let Some(ft) = prev.frame_task {
            ft.abort();
        }
        let _ = prev.session.close().await;
    }
    vad_gate.0.lock().await.reset();

    Ok(())
}

#[tauri::command]
pub(crate) async fn send_live_audio(
    app: tauri::AppHandle,
    live_state: State<'_, LiveSessionState>,
    vad_gate: State<'_, SharedVadGate>,
    voice_pipeline: State<'_, SharedVoicePipeline>,
    pcm16_b64: String,
) -> Result<(), String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(pcm16_b64.trim())
        .map_err(|err| format!("invalid base64 PCM16: {err}"))?;
    let tts_playing = {
        let vp = voice_pipeline.0.lock().await;
        matches!(vp.output_state(), gliderun_core::VoiceOutputState::Speaking)
    };
    let gate_arc = Arc::clone(&vad_gate.0);
    let res = tokio::task::spawn_blocking(move || {
        let mut gate = gate_arc.blocking_lock();
        gate.filter_live_pcm16_with_barge_in(&bytes, tts_playing)
    })
    .await
    .map_err(|err| format!("vad filter task failed: {err}"))?;
    let handle_refs = {
        let guard = live_state.0.lock().await;
        guard.as_ref().map(|h| {
            (
                Arc::clone(&h.session),
                Arc::clone(&h.generation_id),
                Arc::clone(&h.active_cancel),
                Arc::clone(&h.action_active),
            )
        })
    };
    let Some((session, generation_id, active_cancel, action_active)) = handle_refs else {
        return Err("no active live session".to_string());
    };
    let action_running = action_active.load(Ordering::Acquire);
    if res.barge_in && (tts_playing || action_running) {
        if tts_playing {
            let mut vp = voice_pipeline.0.lock().await;
            vp.notify_acoustic_barge_in(std::time::Instant::now());
            drop(vp);
            cancel_active_tts(&app);
        }
        let new_gen = generation_id.fetch_add(1, Ordering::AcqRel) + 1;
        if let Ok(slot) = active_cancel.lock()
            && let Some((_, cancel)) = slot.as_ref()
        {
            cancel.cancel();
        }
        let _ = app.emit(
            "gliderun://barge-in",
            serde_json::json!({ "generation": new_gen }),
        );
        let _ = session.interrupt().await;
    }
    if res.filtered_pcm16.is_empty() {
        return Ok(());
    }
    session
        .send_audio(&res.filtered_pcm16)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub(crate) async fn stop_live_session(
    app: tauri::AppHandle,
    live_state: State<'_, LiveSessionState>,
    vad_gate: State<'_, SharedVadGate>,
) -> Result<(), String> {
    cancel_active_tts(&app);
    clear_hud_overlay(&app);
    vad_gate.0.lock().await.reset();
    let handle = live_state.0.lock().await.take();
    if let Some(handle) = handle {
        handle.reader.abort();
        handle.action_worker.abort();
        if let Some(ft) = handle.frame_task {
            ft.abort();
        }
        handle.session.close().await.map_err(|e| e.to_string())?;
    }
    Ok(())
}
