//! Tauri v2 desktop shell for Gliderun.
//!
//! Business logic and live-session orchestration live in `gliderun-core`;
//! this crate is a thin UI adapter wiring Tauri windows, tray, IPC commands,
//! and the loopback UI bridge.

mod bridge;
mod commands;
mod live;
mod state;
mod voice;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gliderun_core::{
    BackendKind, ConversationSession, DesktopBackend, PlannerRegistry, SharedSession, VoiceRegistry,
};
use tauri::menu::MenuBuilder;
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{Emitter, Manager, WebviewWindowBuilder};
#[cfg(not(target_os = "macos"))]
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

use crate::bridge::spawn_loopback_ui_bridge;
use crate::commands::SessionTraceState;
use crate::state::*;
use crate::voice::CachedTrustPolicy;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let shortcut = Shortcut::new(Some(Modifiers::CONTROL), Code::Space);

    let planners =
        PlannerRegistry::load_default().unwrap_or_else(|_| PlannerRegistry::with_defaults());
    let warm = WarmRegistries {
        planners: Arc::new(std::sync::RwLock::new(Arc::new(planners))),
        voice: Arc::new(std::sync::RwLock::new(Arc::new(
            VoiceRegistry::with_defaults(),
        ))),
        live: Arc::new(gliderun_core::LiveRegistry::with_defaults()),
        ocr: Arc::new(std::sync::RwLock::new(None)),
        active_provider: Arc::new(std::sync::RwLock::new(None)),
    };
    if let Some(default_provider) = gliderun_core::load_providers_config(None)
        .ok()
        .flatten()
        .and_then(|cfg| cfg.default_provider)
        && !default_provider.trim().eq_ignore_ascii_case("demo")
    {
        prewarm_provider_if_codex(&warm, &default_provider);
    }
    let shared_backend = SharedBackend(
        DesktopBackend::resolve(BackendKind::Auto)
            .ok()
            .map(Arc::new),
    );
    let shared_screen_hub = SharedScreenHub(shared_backend.0.as_ref().map(|b| {
        Arc::new(tauri::async_runtime::block_on(async {
            gliderun_core::WarmScreenHub::start(Arc::clone(b))
        }))
    }));
    let shared_session: SharedSession =
        Arc::new(std::sync::Mutex::new(ConversationSession::new_default()));

    let session_ts_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    let session_pid = std::process::id();
    let session_jsonl_path = gliderun_core::default_traces_dir()
        .join(format!("trace-{session_ts_ms}-{session_pid}.jsonl"));
    if let Some(parent) = session_jsonl_path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }

    let app_trace_bus = gliderun_core::TraceBus::default();
    let shared_smart_turn = gliderun_core::SharedSmartTurn::new();
    let startup_runtime_cfg = gliderun_core::load_runtime_config(None)
        .ok()
        .flatten()
        .unwrap_or_default();
    if let Some(model) = &startup_runtime_cfg.voice.whisper_model {
        let trimmed = model.trim();
        if !trimmed.is_empty() {
            let kind = gliderun_core::WhisperModelKind::from_str_loose(trimmed);
            gliderun_core::set_preferred_whisper_model(Some(kind));
        }
    }
    let mut voice_pipeline = gliderun_core::VoiceCapturePipeline::new(
        None,
        shared_smart_turn.clone(),
        Some(app_trace_bus.clone()),
    );
    voice_pipeline
        .set_speculation_onset_enabled(startup_runtime_cfg.speculation.prefetch_on_speech_onset);
    voice_pipeline
        .set_speculation_partial_enabled(startup_runtime_cfg.speculation.mid_utterance_enabled);
    voice_pipeline.set_partial_interval_ms(startup_runtime_cfg.speculation.partial_interval_ms);

    let builder = tauri::Builder::default()
        .manage(SessionTraceState {
            events: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new())),
            jsonl_path: Arc::new(std::sync::Mutex::new(session_jsonl_path)),
            write_lock: Arc::new(std::sync::Mutex::new(())),
            rotation_seq: Arc::new(AtomicU64::new(1)),
            trace_bus: app_trace_bus.clone(),
        })
        .manage(SharedSmartTurnState(shared_smart_turn))
        .manage(SharedVoicePipeline(Arc::new(tokio::sync::Mutex::new(
            voice_pipeline,
        ))))
        .manage(SharedEngagement(Arc::new(std::sync::Mutex::new(
            gliderun_core::ConversationEngagement::new(std::time::Duration::from_secs(
                startup_runtime_cfg.voice.engagement_timeout_secs,
            )),
        ))))
        .manage(SharedRuntimeConfig(Arc::new(std::sync::RwLock::new(
            startup_runtime_cfg.clone(),
        ))))
        .manage(SharedTtsCancel(std::sync::Mutex::new(Arc::new(
            AtomicBool::new(false),
        ))))
        .manage(SharedSpeculationController::new(
            startup_runtime_cfg.speculation.clone(),
        ))
        .manage(SharedWhisperGate::new())
        .manage(CachedTrustPolicy(std::sync::RwLock::new(
            gliderun_core::TrustPolicy::load_default(),
        )))
        .manage(SharedTaskSupervisor(Arc::new(
            gliderun_core::TaskSupervisor::new(
                Arc::clone(&shared_session),
                shared_backend.0.clone(),
            )
            .with_axp_native(gliderun_axp::build_axp_native_registry(
                &startup_runtime_cfg,
            )),
        )))
        .manage(PillCollapsed(AtomicBool::new(false)))
        .manage(TrayCollapseItem(std::sync::Mutex::new(None)))
        .manage(OverlayReady(AtomicBool::new(false)))
        .manage(OverlayEpoch(AtomicU64::new(0)))
        .manage(HudReady(AtomicBool::new(false)))
        .manage(HudEpoch(AtomicU64::new(0)))
        .manage(HudCaptionsEnabled(AtomicBool::new(true)))
        .manage(HideFromCapture(AtomicBool::new(false)))
        .manage(SharedAnnotationsSync(std::sync::Mutex::new(
            AnnotationsSyncState::default(),
        )))
        .manage(AnnotationsContentProtected(AtomicBool::new(false)))
        .manage(AnnotationsVisible(AtomicBool::new(false)))
        .manage(SharedAnnotationWindows(std::sync::Mutex::new(Vec::new())))
        .manage(PendingOverlayPayload(std::sync::Mutex::new(None)))
        .manage(PendingHudPayload(std::sync::Mutex::new(None)))
        .manage(PendingOpenUpdates(AtomicBool::new(false)))
        .manage(PendingSettingsTab(std::sync::Mutex::new(None)))
        .manage(TrayModeItems(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        )))
        .manage(LastTargetWindow(std::sync::Mutex::new(None)))
        .manage(shared_backend)
        .manage(PreviewCaptureLimiter(Arc::new(
            tokio::sync::Semaphore::new(2),
        )))
        .manage(shared_screen_hub)
        .manage(shared_session)
        .manage(LiveSessionState(Arc::new(tokio::sync::Mutex::new(None))))
        .manage(SharedVadGate(Arc::new(tokio::sync::Mutex::new(
            gliderun_core::VoicePreGate::try_new(None),
        ))))
        .manage(AppBootId(format!(
            "{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis())
                .unwrap_or(0)
        )))
        .manage(ActiveExecutionScope(Arc::new(std::sync::RwLock::new(
            gliderun_core::ExecutionScope::FullDesktop,
        ))))
        .manage(warm);
    #[cfg(not(any(target_os = "android", target_os = "ios")))]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
        if let Some(main) = app.get_webview_window("main") {
            let _ = main.unminimize();
            let _ = main.show();
            let _ = main.set_focus();
        }
    }));
    #[cfg(feature = "updater")]
    let builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    let builder = builder
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_autostart::init(
            tauri_plugin_autostart::MacosLauncher::LaunchAgent,
            None,
        ))
        .plugin({
            let esc_shortcut = Shortcut::new(None::<Modifiers>, Code::Escape);
            let last_esc = Arc::new(std::sync::Mutex::new(None::<std::time::Instant>));
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(move |app, pressed, event| {
                    if pressed == &esc_shortcut && event.state() == ShortcutState::Pressed {
                        let triggered = if let Ok(mut guard) = last_esc.lock() {
                            let now = std::time::Instant::now();
                            let is_double = guard.is_some_and(|prev| {
                                now.duration_since(prev) <= std::time::Duration::from_millis(500)
                            });
                            if is_double {
                                *guard = None;
                                true
                            } else {
                                *guard = Some(now);
                                false
                            }
                        } else {
                            false
                        };
                        if triggered {
                            let app_handle = app.clone();
                            tauri::async_runtime::spawn(async move {
                                stop_run_inner(
                                    &app_handle,
                                    &app_handle.state::<SharedTaskSupervisor>(),
                                );
                            });
                        }
                    } else if pressed == &shortcut
                        && event.state() == ShortcutState::Pressed
                        && let Some(win) = app.get_webview_window("main")
                    {
                        if win.is_visible().unwrap_or(false) && win.is_focused().unwrap_or(false) {
                            let _ = win.hide();
                        } else {
                            let app_handle = app.clone();
                            tauri::async_runtime::spawn(async move {
                                if let Some(shared) = app_handle.try_state::<SharedBackend>()
                                    && let Some(backend) = &shared.0
                                {
                                    capture_last_target_window(&app_handle, backend.as_ref()).await;
                                }
                                if let Some(win) = app_handle.get_webview_window("main") {
                                    let _ = win.set_always_on_top(true);
                                    let _ = win.show();
                                    let _ = win.set_focus();
                                }
                            });
                        }
                    }
                })
                .build()
        })
        .setup(move |app| {
            if let Some(cfg) = app.config().app.windows.first() {
                let builder = WebviewWindowBuilder::from_config(app.handle(), cfg)?
                    .browser_accelerator_keys(false)
                    .initialization_script(INIT_DISABLE_CONTEXT_MENU_JS);
                #[cfg(target_os = "windows")]
                let builder = builder.additional_browser_args(WIN_WEBVIEW2_ARGS);
                let main = builder.build()?;
                let _ = main.set_content_protected(false);
            }
            app.on_menu_event(move |app, event| match event.id().as_ref() {
                "pill-new-chat" => {
                    let _ = app.emit("gliderun://menu-new-chat", ());
                }
                "pill-clear-annotations" => {
                    clear_annotations_inner(app);
                }
                "pill-hide" => {
                    if let Some(main) = app.get_webview_window("main") {
                        let _ = main.hide();
                    }
                }
                "pill-toggle-collapse" => {
                    let _ = app.emit_to("main", "gliderun://toggle-collapse", ());
                }
                "pill-settings" => {
                    let app_handle = app.clone();
                    tauri::async_runtime::spawn(async move {
                        open_settings_inner(&app_handle);
                    });
                }
                "pill-quit" => {
                    app.exit(0);
                }
                "mode_menu_dry_run" => {
                    set_tray_mode_checked(app, "dry_run");
                    let _ = app.emit_to("main", "gliderun://set-mode", "dry_run".to_string());
                }
                "mode_menu_guide" => {
                    set_tray_mode_checked(app, "guide");
                    let _ = app.emit_to("main", "gliderun://set-mode", "guide".to_string());
                }
                "mode_menu_confirm" => {
                    set_tray_mode_checked(app, "confirm");
                    let _ = app.emit_to("main", "gliderun://set-mode", "confirm".to_string());
                }
                "mode_menu_live" => {
                    set_tray_mode_checked(app, "live");
                    let _ = app.emit_to("main", "gliderun://set-mode", "live".to_string());
                }
                "mode_menu_settings" => {
                    let app_handle = app.clone();
                    tauri::async_runtime::spawn(async move {
                        let _ = open_settings_at_tab(&app_handle, "execution");
                    });
                }
                _ => {}
            });
            let _ = app.global_shortcut().register(shortcut);
            #[cfg(target_os = "linux")]
            enable_linux_media_permissions(app);
            setup_tray(app);
            let bridge_backend = app
                .handle()
                .try_state::<SharedBackend>()
                .and_then(|b| b.0.clone());
            spawn_loopback_ui_bridge(app.handle().clone(), bridge_backend);
            let app_events = app.handle().clone();
            let mut worker_rx = app_events.state::<SharedTaskSupervisor>().0.subscribe();
            tauri::async_runtime::spawn(async move {
                loop {
                    match worker_rx.recv().await {
                        Ok(ev) => {
                            let _ = app_events.emit("gliderun://worker-event", &ev);
                            match &ev {
                                gliderun_core::WorkerEvent::StatusChanged { label, .. } => {
                                    emit_hud_overlay(&app_events, label, "");
                                }
                                gliderun_core::WorkerEvent::StepSummary {
                                    verb, summary, ..
                                } => {
                                    if verb.eq_ignore_ascii_case("label") {
                                        emit_overlay(&app_events, summary.clone(), None);
                                    }
                                }
                                gliderun_core::WorkerEvent::AnnotationEmitted {
                                    action, ..
                                } => {
                                    let app_h = app_events.clone();
                                    let action_c = action.clone();
                                    tauri::async_runtime::spawn(async move {
                                        let backend = app_h
                                            .try_state::<SharedBackend>()
                                            .and_then(|s| s.0.as_ref().map(Arc::clone));
                                        emit_annotation_for_action(
                                            &app_h,
                                            backend.as_deref(),
                                            &action_c,
                                        )
                                        .await;
                                    });
                                }
                                gliderun_core::WorkerEvent::AnnotationsCleared { .. } => {
                                    clear_annotations_inner(&app_events);
                                }
                                gliderun_core::WorkerEvent::RunFinished { outcome, .. } => {
                                    if let Some(eng_state) =
                                        app_events.try_state::<SharedEngagement>()
                                    {
                                        let now = std::time::Instant::now();
                                        let snap = {
                                            let mut guard = eng_state
                                                .0
                                                .lock()
                                                .unwrap_or_else(|p| p.into_inner());
                                            if matches!(
                                                guard.phase(),
                                                gliderun_core::EngagementPhase::Running
                                                    | gliderun_core::EngagementPhase::AwaitingReply
                                            ) {
                                                guard.on_run_finished_at(now, true);
                                                Some(engagement_snapshot_at(&guard, now))
                                            } else {
                                                None
                                            }
                                        };
                                        if let Some((ui_state, remaining_ms)) = snap {
                                            emit_engagement_state(
                                                &app_events,
                                                ui_state,
                                                remaining_ms,
                                            );
                                        }
                                    }
                                    emit_hud_overlay(
                                        &app_events,
                                        "Done",
                                        outcome.done_summary.clone().unwrap_or_default(),
                                    );
                                    if let Some(epoch_state) = app_events.try_state::<HudEpoch>() {
                                        let epoch =
                                            epoch_state.0.fetch_add(1, Ordering::Relaxed) + 1;
                                        let app_h = app_events.clone();
                                        tauri::async_runtime::spawn(async move {
                                            tokio::time::sleep(std::time::Duration::from_millis(
                                                4500,
                                            ))
                                            .await;
                                            if let Some(state) = app_h.try_state::<HudEpoch>()
                                                && state.0.load(Ordering::Relaxed) == epoch
                                            {
                                                hide_hud_window(&app_h);
                                            }
                                        });
                                    }
                                }
                                gliderun_core::WorkerEvent::ConfirmRequested { req, .. } => {
                                    if let Some(eng_state) =
                                        app_events.try_state::<SharedEngagement>()
                                    {
                                        let now = std::time::Instant::now();
                                        let snap = {
                                            let mut guard = eng_state
                                                .0
                                                .lock()
                                                .unwrap_or_else(|p| p.into_inner());
                                            guard.on_awaiting_reply();
                                            engagement_snapshot_at(&guard, now)
                                        };
                                        emit_engagement_state(&app_events, snap.0, snap.1);
                                    }
                                    if let Some(ann) = confirm_highlight_action(req) {
                                        let app_h = app_events.clone();
                                        tauri::async_runtime::spawn(async move {
                                            let backend = app_h
                                                .try_state::<SharedBackend>()
                                                .and_then(|s| s.0.as_ref().map(Arc::clone));
                                            emit_annotation_for_action(
                                                &app_h,
                                                backend.as_deref(),
                                                &ann,
                                            )
                                            .await;
                                        });
                                    }
                                    if let Some(win) = app_events.get_webview_window("main")
                                        && !win.is_visible().unwrap_or(true)
                                    {
                                        let _ = win.show();
                                        let _ = win.set_focus();
                                    }
                                }
                                gliderun_core::WorkerEvent::AskUserRequested { .. } => {
                                    if let Some(eng_state) =
                                        app_events.try_state::<SharedEngagement>()
                                    {
                                        let now = std::time::Instant::now();
                                        let snap = {
                                            let mut guard = eng_state
                                                .0
                                                .lock()
                                                .unwrap_or_else(|p| p.into_inner());
                                            guard.on_awaiting_reply();
                                            engagement_snapshot_at(&guard, now)
                                        };
                                        emit_engagement_state(&app_events, snap.0, snap.1);
                                    }
                                    if let Some(win) = app_events.get_webview_window("main")
                                        && !win.is_visible().unwrap_or(true)
                                    {
                                        let _ = win.show();
                                        let _ = win.set_focus();
                                    }
                                }
                                gliderun_core::WorkerEvent::RunCancelled { .. }
                                | gliderun_core::WorkerEvent::RunFailed { .. } => {
                                    clear_hud_overlay(&app_events);
                                    if let Some(eng_state) =
                                        app_events.try_state::<SharedEngagement>()
                                    {
                                        let now = std::time::Instant::now();
                                        let snap = {
                                            let mut guard = eng_state
                                                .0
                                                .lock()
                                                .unwrap_or_else(|p| p.into_inner());
                                            guard.on_run_finished_at(now, false);
                                            engagement_snapshot_at(&guard, now)
                                        };
                                        emit_engagement_state(&app_events, snap.0, snap.1);
                                    }
                                    clear_annotations_inner(&app_events);
                                    if let Some(epoch_state) = app_events.try_state::<HudEpoch>() {
                                        epoch_state.0.fetch_add(1, Ordering::Relaxed);
                                    }
                                }
                                _ => {}
                            }
                        }
                        Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                    }
                }
            });
            if let Some(session_trace) = app.try_state::<SessionTraceState>() {
                let st = session_trace.inner().clone();
                let mut rx = st.trace_bus.subscribe();
                let app_h = app.handle().clone();
                tauri::async_runtime::spawn(async move {
                    loop {
                        match rx.recv().await {
                            Ok(ev) => {
                                if let Ok(_write_guard) = st.write_lock.lock() {
                                    let path = st.jsonl_path.lock().ok().map(|g| g.clone());
                                    if let Ok(mut guard) = st.events.lock() {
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
                                let _ = app_h.emit("gliderun://trace-event", &ev);
                            }
                            Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                            Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                        }
                    }
                });
            }
            if gliderun_core::install_ocr_dir()
                .ok()
                .is_some_and(|dir| dir.join("det.onnx").exists())
                && let Some(warm_state) = app.try_state::<WarmRegistries>()
            {
                let ocr_slot = Arc::clone(&warm_state.ocr);
                tauri::async_runtime::spawn(async move {
                    let loaded =
                        tokio::task::spawn_blocking(gliderun_core::load_default_ocr_engine)
                            .await
                            .ok()
                            .flatten();
                    let mut guard = ocr_slot.write().unwrap_or_else(|e| e.into_inner());
                    if guard.is_none() {
                        *guard = Some(loaded);
                    }
                });
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if window.label() == "main"
                && let tauri::WindowEvent::Moved(_) = event
                && let Some(hud) = window.app_handle().get_webview_window("hud")
                && hud.is_visible().unwrap_or(false)
            {
                let anchor = position_hud_window(window.app_handle(), &hud);
                let _ = hud.emit("hud-anchor", anchor);
            }
            if window.label() == "main"
                && let tauri::WindowEvent::Focused(false) = event
            {
                let app_handle = window.app_handle().clone();
                tauri::async_runtime::spawn(async move {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    if let Some(shared) = app_handle.try_state::<SharedBackend>()
                        && let Some(backend) = &shared.0
                    {
                        capture_last_target_window(&app_handle, backend.as_ref()).await;
                    }
                });
            }
            if window.label() == "settings"
                && let tauri::WindowEvent::CloseRequested { .. } = event
                && let Some(main) = window.app_handle().get_webview_window("main")
            {
                let _ = main.set_always_on_top(true);
                let _ = main.show();
                let _ = main.set_focus();
            }
            if window.label().starts_with("annotations-")
                && let tauri::WindowEvent::Destroyed = event
            {
                let label = window.label();
                let app = window.app_handle();
                let all_empty = if let Some(sync) = app.try_state::<SharedAnnotationsSync>()
                    && let Ok(mut guard) = sync.0.lock()
                {
                    guard.ready.remove(label);
                    guard.visible_windows.remove(label);
                    guard
                        .pending
                        .retain(|(target_label, _)| target_label != label);
                    guard.visible_windows.is_empty() && guard.pending.is_empty()
                } else {
                    false
                };
                if all_empty {
                    if let Some(visible) = app.try_state::<AnnotationsVisible>() {
                        visible.0.store(false, Ordering::Release);
                    }
                    let _ = app.emit_to(
                        "main",
                        "gliderun://annotations-clear",
                        serde_json::json!({}),
                    );
                }
                if let Some(tracked) = app.try_state::<SharedAnnotationWindows>()
                    && let Ok(mut guard) = tracked.0.lock()
                {
                    guard.retain(|l| l != label);
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            state::annotations_ready,
            state::annotations_empty,
            state::doctor,
            state::providers,
            state::prewarm_provider,
            state::voice_engines,
            state::live_providers,
            commands::list_monitors,
            commands::list_windows,
            commands::list_capture_targets,
            commands::capture_target_preview,
            commands::run_prompt,
            voice::run_audio,
            voice::run_audio_bytes,
            voice::transcribe_audio_bytes,
            voice::get_runtime_config,
            voice::save_runtime_config,
            voice::get_trust_policy,
            voice::save_trust_policy,
            commands::get_conversation_history,
            voice::speak_reply,
            voice::speak_reply_stream,
            voice::cancel_tts_stream,
            voice::tts_voices,
            voice::tts_status,
            voice::install_tts_models,
            live::start_live_session,
            live::send_live_audio,
            live::stop_live_session,
            state::respond_confirm,
            state::respond_ask_user,
            state::stop_run,
            commands::clear_overlay,
            commands::clear_annotations,
            commands::open_settings,
            state::open_settings_tab,
            state::get_boot_id,
            state::set_active_capture_scope,
            commands::show_mode_menu,
            state::take_pending_settings_tab,
            state::sync_tray_mode,
            state::close_settings,
            commands::resize_pill,
            commands::set_pill_collapsed,
            state::set_hud_captions_enabled,
            commands::reset_session,
            commands::session_turn_count,
            commands::get_providers_config,
            commands::get_provider_config,
            commands::save_provider_config,
            commands::delete_provider_config,
            commands::set_provider_disabled,
            commands::get_model_thinking,
            commands::set_model_thinking,
            commands::save_voice_provider,
            commands::save_credential_cmd,
            commands::test_provider,
            commands::list_provider_models,
            commands::open_permission_settings,
            commands::open_releases_page,
            commands::take_pending_open_updates,
            commands::install_ocr_models,
            commands::install_vad_model,
            commands::install_whisper_models,
            commands::select_whisper_model,
            voice::smart_turn_status,
            voice::install_smart_turn,
            voice::prewarm_voice,
            voice::push_voice_pcm,
            voice::poll_voice_turn_timeout,
            voice::set_smart_turn_enabled,
            voice::set_voice_output_state,
            voice::reset_voice_engagement,
            voice::set_voice_listen_mode,
            voice::record_voice_trace,
            commands::get_autostart,
            commands::set_autostart,
            commands::get_hide_from_capture,
            commands::set_hide_from_capture,
            commands::app_version,
            commands::check_update,
            commands::install_update,
            commands::export_session_log,
            commands::show_pill_context_menu,
            commands::show_edit_context_menu,
            commands::show_copy_context_menu,
            commands::list_session_logs,
            commands::read_session_log,
            commands::save_session_log_to_path,
            commands::export_all_session_logs_to_path,
            commands::delete_session_log,
            commands::clear_all_session_logs
        ]);

    if let Err(err) = builder.run(tauri::generate_context!()) {
        eprintln!("gliderun desktop error: {err}");
    }
}

/// Enables WebKitGTK media stream (`getUserMedia`) and grants `UserMediaPermissionRequest`
/// on Linux so the desktop microphone toggle works out of the box.
#[cfg(target_os = "linux")]
fn enable_linux_media_permissions(app: &tauri::App) {
    use webkit2gtk::glib::object::ObjectExt;
    use webkit2gtk::{PermissionRequestExt, SettingsExt, UserMediaPermissionRequest, WebViewExt};

    if let Some(win) = app.get_webview_window("main") {
        let _ = win.with_webview(|webview| {
            let wv = webview.inner();
            if let Some(settings) = wv.settings() {
                settings.set_enable_media_stream(true);
                settings.set_enable_webrtc(true);
            }
            wv.connect_permission_request(|_, req| {
                if req.is::<UserMediaPermissionRequest>() {
                    req.allow();
                    return true;
                }
                false
            });
        });
    }
}

fn setup_tray(app: &tauri::App) {
    let Some(icon) = app.default_window_icon().cloned() else {
        return;
    };
    let Ok(collapse_item) =
        tauri::menu::MenuItem::with_id(app, "tray-collapse", "Collapse to Orb", true, None::<&str>)
    else {
        return;
    };
    if let Some(tray_item) = app.try_state::<TrayCollapseItem>()
        && let Ok(mut guard) = tray_item.0.lock()
    {
        *guard = Some(collapse_item.clone());
    }
    let Ok(mode_dry_run) =
        tauri::menu::CheckMenuItemBuilder::with_id("tray-mode-dry_run", "Mode: Preview")
            .checked(false)
            .build(app)
    else {
        return;
    };
    let Ok(mode_confirm) =
        tauri::menu::CheckMenuItemBuilder::with_id("tray-mode-confirm", "Mode: Confirm")
            .checked(true)
            .build(app)
    else {
        return;
    };
    let Ok(mode_guide) =
        tauri::menu::CheckMenuItemBuilder::with_id("tray-mode-guide", "Mode: Guide")
            .checked(false)
            .build(app)
    else {
        return;
    };
    let Ok(mode_live) = tauri::menu::CheckMenuItemBuilder::with_id("tray-mode-live", "Mode: Live")
        .checked(false)
        .build(app)
    else {
        return;
    };
    if let Some(items) = app.try_state::<TrayModeItems>()
        && let Ok(mut guard) = items.0.lock()
    {
        guard.insert("dry_run", mode_dry_run.clone());
        guard.insert("confirm", mode_confirm.clone());
        guard.insert("guide", mode_guide.clone());
        guard.insert("live", mode_live.clone());
    }
    let Ok(menu) = MenuBuilder::new(app)
        .text("tray-new-chat", "New Chat")
        .text("tray-clear-annotations", "Clear Drawings")
        .separator()
        .text("tray-toggle", "Show / Hide")
        .item(&collapse_item)
        .text("tray-capture", {
            #[cfg(target_os = "windows")]
            const TRAY_CAPTURE_LABEL: &str = "Screen && Capture...";
            #[cfg(not(target_os = "windows"))]
            const TRAY_CAPTURE_LABEL: &str = "Screen & Capture...";
            TRAY_CAPTURE_LABEL
        })
        .separator()
        .item(&mode_dry_run)
        .item(&mode_confirm)
        .item(&mode_guide)
        .item(&mode_live)
        .separator()
        .text("tray-settings", "Settings")
        .text("check-updates", "Check for Updates…")
        .text("tray-stop", "Stop Run")
        .separator()
        .text("tray-quit", "Quit")
        .build()
    else {
        return;
    };

    let _ = TrayIconBuilder::with_id("gliderun-tray")
        .icon(icon)
        .menu(&menu)
        .show_menu_on_left_click(false)
        .tooltip("GlideRun")
        .on_menu_event(|app, event| match event.id().as_ref() {
            "tray-new-chat" => {
                let _ = app.emit("gliderun://menu-new-chat", ());
            }
            "tray-clear-annotations" => {
                clear_annotations_inner(app);
            }
            "tray-toggle" => {
                if let Some(win) = app.get_webview_window("main") {
                    if win.is_visible().unwrap_or(false) {
                        let _ = win.hide();
                    } else {
                        let app_handle = app.clone();
                        tauri::async_runtime::spawn(async move {
                            if let Some(shared) = app_handle.try_state::<SharedBackend>()
                                && let Some(backend) = &shared.0
                            {
                                capture_last_target_window(&app_handle, backend.as_ref()).await;
                            }
                            let _ = win.show();
                            let _ = win.set_focus();
                        });
                    }
                }
            }
            "tray-collapse" => {
                if let Some(win) = app.get_webview_window("main") {
                    if !win.is_visible().unwrap_or(false) {
                        let _ = win.show();
                    }
                    let next_collapsed = !app.state::<PillCollapsed>().0.load(Ordering::Relaxed);
                    let _ = app.emit_to(
                        "main",
                        "gliderun://ui-state",
                        serde_json::json!({ "collapsed": next_collapsed }),
                    );
                }
            }
            "tray-capture" => {
                let app_handle = app.clone();
                tauri::async_runtime::spawn(async move {
                    let _ = open_settings_at_tab(&app_handle, "capture");
                });
            }
            "tray-mode-dry_run" => {
                set_tray_mode_checked(app, "dry_run");
                let _ = app.emit_to("main", "gliderun://set-mode", "dry_run".to_string());
            }
            "tray-mode-confirm" => {
                set_tray_mode_checked(app, "confirm");
                let _ = app.emit_to("main", "gliderun://set-mode", "confirm".to_string());
            }
            "tray-mode-guide" => {
                set_tray_mode_checked(app, "guide");
                let _ = app.emit_to("main", "gliderun://set-mode", "guide".to_string());
            }
            "tray-mode-live" => {
                set_tray_mode_checked(app, "live");
                let _ = app.emit_to("main", "gliderun://set-mode", "live".to_string());
            }
            "tray-settings" => {
                let app_handle = app.clone();
                tauri::async_runtime::spawn(async move {
                    open_settings_inner(&app_handle);
                });
            }
            "check-updates" => {
                let app_handle = app.clone();
                tauri::async_runtime::spawn(async move {
                    let already_open = app_handle.get_webview_window("settings").is_some();
                    if !already_open
                        && let Some(pending) = app_handle.try_state::<PendingOpenUpdates>()
                    {
                        pending.0.store(true, Ordering::Release);
                    }
                    open_settings_inner(&app_handle);
                    if already_open {
                        let _ = app_handle.emit_to("settings", "gliderun://open-updates", ());
                    }
                });
            }
            "tray-stop" => {
                let app_handle = app.clone();
                tauri::async_runtime::spawn(async move {
                    let supervisor = app_handle.state::<SharedTaskSupervisor>();
                    stop_run_inner(&app_handle, &supervisor);
                });
            }
            "tray-quit" => {
                app.exit(0);
            }
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                let app = tray.app_handle();
                if let Some(win) = app.get_webview_window("main") {
                    if win.is_visible().unwrap_or(false) {
                        let _ = win.hide();
                    } else {
                        let app_handle = app.clone();
                        tauri::async_runtime::spawn(async move {
                            if let Some(shared) = app_handle.try_state::<SharedBackend>()
                                && let Some(backend) = &shared.0
                            {
                                capture_last_target_window(&app_handle, backend.as_ref()).await;
                            }
                            let _ = win.show();
                            let _ = win.set_focus();
                        });
                    }
                }
            }
        })
        .build(app);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::validate_trace_log_id;

    #[test]
    fn session_trace_state_rotate_closes_old_file_and_clears_events() {
        let dir = std::env::temp_dir().join(format!(
            "gliderun-rotate-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("create temp trace dir");
        let initial_path = dir.join(format!("trace-1000-{}.jsonl", std::process::id()));

        let state = SessionTraceState {
            events: Arc::new(std::sync::Mutex::new(std::collections::VecDeque::from([
                gliderun_core::TraceEvent::SessionEvent {
                    kind: "started".to_string(),
                    reason: "test".to_string(),
                    timestamp_ms: 1000,
                },
            ]))),
            jsonl_path: Arc::new(std::sync::Mutex::new(initial_path.clone())),
            write_lock: Arc::new(std::sync::Mutex::new(())),
            rotation_seq: Arc::new(AtomicU64::new(1)),
            trace_bus: gliderun_core::TraceBus::default(),
        };

        let rotated_path = state.rotate("user_new_chat");
        assert_ne!(rotated_path, initial_path);
        assert!(state.events.lock().expect("events lock").is_empty());
        assert_eq!(*state.jsonl_path.lock().expect("path lock"), rotated_path);

        let rotated_name = rotated_path
            .file_name()
            .and_then(|n| n.to_str())
            .expect("rotated filename");
        assert!(
            validate_trace_log_id(rotated_name).is_ok(),
            "rotated filename {rotated_name} must be accepted by validate_trace_log_id"
        );

        let old_contents = std::fs::read_to_string(&initial_path).expect("read old trace file");
        assert!(old_contents.contains("\"kind\":\"closed\""));
        assert!(old_contents.contains("\"reason\":\"user_new_chat\""));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
