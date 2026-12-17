//! Tauri v2 desktop shell embedding `gliderun-core` (`axp-cu` 0.13) in-process.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use base64::Engine;
use gliderun_core::{
    A11yReader, Action, BackendKind, ConfirmDecision, ConfirmHandler, ConfirmRequest,
    ConversationSession, CustomProviderEntry, CustomVoiceConfig, DesktopBackend, DoctorReport,
    ExecutionMode, GlideResult, GlideRunner, PlannerRegistry, ProviderApi, ProviderSpec,
    ProviderStatus, ProvidersConfig, RunEvent, RunOutcome, ScreenCapture, SharedSession,
    SpeakOptions, ThinkingLevel, TranscribeRequest, VoiceRegistry, VoiceStatus, WhisperModelKind,
    WindowManager, default_config_path, fetch_openai_models, install_whisper_model,
    is_gliderun_window, load_providers_config, run_doctor_async_with_registry, save_credential,
    save_providers_config,
};
use serde::Serialize;
use tauri::menu::MenuBuilder;
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{
    Emitter, LogicalSize, Manager, PhysicalPosition, Position, Size, State, WebviewUrl,
    WebviewWindow, WebviewWindowBuilder,
};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

struct CancelState(Arc<AtomicBool>);

struct PillCollapsed(AtomicBool);

struct OverlayReady(AtomicBool);

struct PendingOverlayPayload(std::sync::Mutex<Option<serde_json::Value>>);

struct LastTargetWindow(std::sync::Mutex<Option<String>>);

type PendingConfirmMap =
    std::collections::HashMap<String, tokio::sync::oneshot::Sender<ConfirmDecision>>;

struct ConfirmState(Arc<std::sync::Mutex<PendingConfirmMap>>);

struct TauriConfirmHandler {
    app: tauri::AppHandle,
    pending: Arc<std::sync::Mutex<PendingConfirmMap>>,
}

struct ConfirmDropGuard {
    id: String,
    pending: Arc<std::sync::Mutex<PendingConfirmMap>>,
}

impl Drop for ConfirmDropGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.pending.lock() {
            guard.remove(&self.id);
        }
    }
}

impl ConfirmHandler for TauriConfirmHandler {
    fn confirm<'a>(
        &'a self,
        req: &'a ConfirmRequest,
    ) -> gliderun_core::BoxFuture<'a, GlideResult<ConfirmDecision>> {
        Box::pin(async move {
            let (tx, rx) = tokio::sync::oneshot::channel();
            if let Ok(mut guard) = self.pending.lock() {
                guard.insert(req.id.clone(), tx);
            }
            let _guard = ConfirmDropGuard {
                id: req.id.clone(),
                pending: Arc::clone(&self.pending),
            };
            if let Some(win) = self.app.get_webview_window("main") {
                let _ = win.show();
                let _ = win.set_focus();
            }
            if self.app.emit("gliderun://confirm-request", req).is_err() {
                return Err(gliderun_core::GlideError::Cancelled);
            }
            let decision = rx.await.unwrap_or(ConfirmDecision::Deny);
            if matches!(
                decision,
                ConfirmDecision::Approve | ConfirmDecision::ApproveAll
            ) {
                let target = self
                    .app
                    .try_state::<LastTargetWindow>()
                    .and_then(|s| s.0.lock().ok().and_then(|g| g.clone()));
                if let Some(target) = target
                    && let Some(shared) = self.app.try_state::<SharedBackend>()
                    && let Some(backend) = &shared.0
                {
                    let _ = WindowManager::focus_window(backend.as_ref(), &target).await;
                    for _ in 0..6 {
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        if let Ok(Some(win)) =
                            gliderun_core::ScreenCapture::active_window(backend.as_ref()).await
                            && !is_gliderun_window(&win)
                        {
                            break;
                        }
                    }
                }
            }
            Ok(decision)
        })
    }
}

type PendingAskUserMap =
    std::collections::HashMap<String, tokio::sync::oneshot::Sender<gliderun_core::AskUserReply>>;

struct AskUserState(Arc<std::sync::Mutex<PendingAskUserMap>>);

struct TauriAskUserHandler {
    app: tauri::AppHandle,
    pending: Arc<std::sync::Mutex<PendingAskUserMap>>,
}

struct AskUserDropGuard {
    id: String,
    pending: Arc<std::sync::Mutex<PendingAskUserMap>>,
}

impl Drop for AskUserDropGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.pending.lock() {
            guard.remove(&self.id);
        }
    }
}

impl gliderun_core::AskUserHandler for TauriAskUserHandler {
    fn ask_user<'a>(
        &'a self,
        req: &'a gliderun_core::AskUserRequest,
    ) -> gliderun_core::BoxFuture<'a, GlideResult<gliderun_core::AskUserReply>> {
        Box::pin(async move {
            let (tx, rx) = tokio::sync::oneshot::channel();
            if let Ok(mut guard) = self.pending.lock() {
                guard.insert(req.id.clone(), tx);
            }
            let _guard = AskUserDropGuard {
                id: req.id.clone(),
                pending: Arc::clone(&self.pending),
            };
            if let Some(win) = self.app.get_webview_window("main") {
                let _ = win.show();
                let _ = win.set_focus();
            }
            if self.app.emit("gliderun://ask-user", req).is_err() {
                return Err(gliderun_core::GlideError::Cancelled);
            }
            Ok(rx.await.unwrap_or(gliderun_core::AskUserReply::Cancel))
        })
    }
}

struct ActiveLiveHandle {
    session: Arc<dyn gliderun_core::LiveSession>,
    reader: tokio::task::JoinHandle<()>,
    frame_task: Option<tokio::task::JoinHandle<()>>,
}

struct LiveSessionState(Arc<tokio::sync::Mutex<Option<ActiveLiveHandle>>>);

struct SharedVadGate(Arc<tokio::sync::Mutex<gliderun_core::VoicePreGate>>);

struct SharedBackend(Option<Arc<DesktopBackend>>);

type CachedOcrSlot = Arc<std::sync::RwLock<Option<Option<Arc<dyn gliderun_core::OcrEngine>>>>>;

struct WarmRegistries {
    planners: Arc<std::sync::RwLock<Arc<PlannerRegistry>>>,
    voice: Arc<std::sync::RwLock<Arc<VoiceRegistry>>>,
    live: Arc<gliderun_core::LiveRegistry>,
    ocr: CachedOcrSlot,
}

impl WarmRegistries {
    fn planners_snapshot(&self) -> Arc<PlannerRegistry> {
        self.planners
            .read()
            .map(|g| Arc::clone(&*g))
            .unwrap_or_else(|e| Arc::clone(&*e.into_inner()))
    }

    fn voice_snapshot(&self) -> Arc<VoiceRegistry> {
        self.voice
            .read()
            .map(|g| Arc::clone(&*g))
            .unwrap_or_else(|e| Arc::clone(&*e.into_inner()))
    }

    async fn ocr_snapshot(&self) -> Option<Arc<dyn gliderun_core::OcrEngine>> {
        if let Some(cached) = self
            .ocr
            .read()
            .map(|g| g.clone())
            .unwrap_or_else(|e| e.into_inner().clone())
        {
            return cached;
        }
        let loaded = tokio::task::spawn_blocking(gliderun_core::load_default_ocr_engine)
            .await
            .ok()
            .flatten();
        let mut guard = self.ocr.write().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.as_ref() {
            return existing.clone();
        }
        *guard = Some(loaded.clone());
        loaded
    }

    async fn reload_ocr(&self) {
        let loaded = tokio::task::spawn_blocking(gliderun_core::load_default_ocr_engine)
            .await
            .ok()
            .flatten();
        let mut guard = self.ocr.write().unwrap_or_else(|e| e.into_inner());
        *guard = Some(loaded);
    }

    fn reload_planners(&self) -> Result<(), String> {
        let reloaded = PlannerRegistry::load_default().map_err(|err| err.to_string())?;
        let mut guard = self.planners.write().unwrap_or_else(|e| e.into_inner());
        *guard = Arc::new(reloaded);
        Ok(())
    }

    fn reload_voice(&self) {
        let mut guard = self.voice.write().unwrap_or_else(|e| e.into_inner());
        *guard = Arc::new(VoiceRegistry::with_defaults());
    }
}

#[derive(Debug, Clone, Serialize)]
struct OverlayPayload {
    text: String,
    clear: bool,
    click: bool,
}

#[derive(Debug, Clone, Serialize)]
struct HudOverlayPayload {
    kind: &'static str,
    status: String,
    caption: String,
    clear: bool,
}

fn action_hud_verb(action: &Action) -> &'static str {
    match action {
        Action::Click { .. } | Action::A11yInvoke { .. } => "Clicking…",
        Action::Drag { .. } => "Dragging…",
        Action::TypeText { .. } => "Editing…",
        Action::A11ySetValue { .. } => "Typing…",

        Action::Hotkey { .. } => "Running shortcut…",
        Action::OpenTarget { .. } => "Opening…",
        Action::Scroll { .. } => "Scrolling…",
        Action::Label { .. } => "Labeling…",
        Action::Capture => "Capturing…",
        Action::Done { .. } | Action::AskUser { .. } => "Done",
    }
}

fn ensure_settings_window(app: &tauri::AppHandle) -> Result<WebviewWindow, String> {
    if let Some(win) = app.get_webview_window("settings") {
        return Ok(win);
    }
    WebviewWindowBuilder::new(app, "settings", WebviewUrl::App("settings.html".into()))
        .title("Gliderun Settings")
        .inner_size(720.0, 560.0)
        .min_inner_size(640.0, 480.0)
        .center()
        .resizable(true)
        .decorations(true)
        .visible(false)
        .build()
        .map_err(|err| err.to_string())
}

fn ensure_overlay_window(app: &tauri::AppHandle) -> Result<WebviewWindow, String> {
    if let Some(win) = app.get_webview_window("overlay") {
        return Ok(win);
    }
    if let Some(ready) = app.try_state::<OverlayReady>() {
        ready.0.store(false, Ordering::Relaxed);
    }
    let win = WebviewWindowBuilder::new(app, "overlay", WebviewUrl::App("overlay.html".into()))
        .title("Gliderun Overlay")
        .inner_size(420.0, 140.0)
        .decorations(false)
        .transparent(true)
        .shadow(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focusable(false)
        .resizable(false)
        .visible(false)
        .content_protected(true)
        .on_page_load(|window, payload| {
            if !matches!(payload.event(), tauri::webview::PageLoadEvent::Finished) {
                return;
            }
            if let Some(ready) = window.app_handle().try_state::<OverlayReady>() {
                ready.0.store(true, Ordering::Relaxed);
            }
            let pending = window
                .app_handle()
                .try_state::<PendingOverlayPayload>()
                .and_then(|s| s.0.lock().ok().and_then(|mut g| g.take()));
            if let Some(val) = pending {
                if val.get("clear").and_then(|v| v.as_bool()) != Some(true) {
                    if val.get("kind").and_then(|v| v.as_str()) == Some("hud") {
                        let status = val
                            .get("status")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        let caption = val
                            .get("caption")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        if let (Ok(s_js), Ok(c_js)) = (
                            serde_json::to_string(status),
                            serde_json::to_string(caption),
                        ) {
                            let _ = window.eval(format!(
                                "if (typeof showHud === 'function') showHud({s_js}, {c_js});"
                            ));
                        }
                    } else {
                        let text = val
                            .get("text")
                            .and_then(|v| v.as_str())
                            .unwrap_or_default();
                        let click = val
                            .get("click")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        if let Ok(t_js) = serde_json::to_string(text) {
                            let _ = window.eval(format!(
                                "if (typeof showMessage === 'function') showMessage({t_js}, {click});"
                            ));
                        }
                    }
                }
                let _ = window.emit("gliderun://overlay", val);
            }
        })
        .build()
        .map_err(|err| err.to_string())?;
    let _ = win.set_content_protected(true);
    let _ = win.set_ignore_cursor_events(true);
    Ok(win)
}

fn destroy_overlay_window(app: &tauri::AppHandle) {
    if let Some(ready) = app.try_state::<OverlayReady>() {
        ready.0.store(false, Ordering::Relaxed);
    }
    if let Some(pending) = app.try_state::<PendingOverlayPayload>()
        && let Ok(mut guard) = pending.0.lock()
    {
        *guard = None;
    }
    if let Some(win) = app.get_webview_window("overlay") {
        let _ = win.destroy();
    }
}

fn emit_hud_overlay(app: &tauri::AppHandle, status: impl Into<String>, caption: impl Into<String>) {
    let is_collapsed = app
        .try_state::<PillCollapsed>()
        .is_some_and(|s| s.0.load(Ordering::Relaxed));
    if !is_collapsed {
        return;
    }
    let Ok(overlay) = ensure_overlay_window(app) else {
        return;
    };
    if let Some(main) = app.get_webview_window("main")
        && let (Ok(orb_pos), Ok(orb_size)) = (main.outer_position(), main.outer_size())
    {
        let monitor = main
            .current_monitor()
            .ok()
            .flatten()
            .or_else(|| main.primary_monitor().ok().flatten());
        let scale = monitor
            .as_ref()
            .map(|m| m.scale_factor())
            .or_else(|| main.scale_factor().ok())
            .unwrap_or(1.0);
        let ov_size = overlay.outer_size().ok();
        let ov_w = ov_size
            .filter(|s| s.width > 0)
            .map_or_else(|| (420.0 * scale).round() as i32, |s| s.width as i32);
        let ov_h = ov_size
            .filter(|s| s.height > 0)
            .map_or_else(|| (140.0 * scale).round() as i32, |s| s.height as i32);
        let gap = (8.0 * scale).round() as i32;
        let raw_x = orb_pos.x + (orb_size.width as i32 - ov_w) / 2;
        let above_threshold = (150.0 * scale).round() as i32;
        let (x, y) = if let Some(m) = monitor {
            let mon_x = m.position().x;
            let mon_y = m.position().y;
            let mon_w = m.size().width as i32;
            let mon_h = m.size().height as i32;
            let raw_y = if orb_pos.y - mon_y >= above_threshold {
                orb_pos.y - ov_h - gap
            } else {
                orb_pos.y + orb_size.height as i32 + gap
            };
            let max_x = (mon_x + mon_w - ov_w).max(mon_x);
            let max_y = (mon_y + mon_h - ov_h).max(mon_y);
            (raw_x.clamp(mon_x, max_x), raw_y.clamp(mon_y, max_y))
        } else {
            let raw_y = if orb_pos.y >= above_threshold {
                orb_pos.y - ov_h - gap
            } else {
                orb_pos.y + orb_size.height as i32 + gap
            };
            (raw_x.max(0), raw_y.max(0))
        };
        let _ = overlay.set_position(Position::Physical(PhysicalPosition::new(x, y)));
    }
    if overlay.show().is_ok() {
        let _ = overlay.set_ignore_cursor_events(true);
    }
    let payload = HudOverlayPayload {
        kind: "hud",
        status: status.into(),
        caption: caption.into(),
        clear: false,
    };
    let is_ready = app
        .try_state::<OverlayReady>()
        .is_some_and(|s| s.0.load(Ordering::Relaxed));
    if !is_ready
        && let Some(pending) = app.try_state::<PendingOverlayPayload>()
        && let Ok(mut guard) = pending.0.lock()
    {
        *guard = serde_json::to_value(&payload).ok();
    }
    let _ = app.emit("gliderun://overlay", payload);
}

async fn capture_last_target_window(app: &tauri::AppHandle, backend: &DesktopBackend) {
    if let Ok(Some(w)) = gliderun_core::ScreenCapture::active_window(backend).await {
        let title = w.title.trim();
        if !is_gliderun_window(&w)
            && !title.is_empty()
            && title != "Program Manager"
            && !matches!(title, "Default IME" | "MSCTFIME UI")
        {
            let target = w
                .window_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(title)
                .to_string();
            if let Some(state) = app.try_state::<LastTargetWindow>()
                && let Ok(mut guard) = state.0.lock()
            {
                *guard = Some(target);
            }
        }
    }
}

fn record_live_turn(
    app: &tauri::AppHandle,
    user_prompt: &str,
    reply: &str,
    actions: &mut Vec<String>,
) {
    let trimmed_reply = reply.trim();
    if trimmed_reply.is_empty() && actions.is_empty() {
        return;
    }
    let active_app = app
        .try_state::<LastTargetWindow>()
        .and_then(|s| s.0.lock().ok().and_then(|g| g.clone()));
    let assistant_reply = if trimmed_reply.is_empty() {
        None
    } else {
        Some(trimmed_reply.to_string())
    };
    let recorded_actions = std::mem::take(actions);
    if let Some(session) = app.try_state::<SharedSession>()
        && let Ok(mut guard) = session.lock()
    {
        guard.record_turn(
            user_prompt.to_string(),
            assistant_reply,
            recorded_actions,
            active_app,
        );
    }
}

fn clear_hud_overlay(app: &tauri::AppHandle) {
    destroy_overlay_window(app);
}

fn emit_overlay(app: &tauri::AppHandle, text: String, pos: Option<(i32, i32)>) {
    let Ok(win) = ensure_overlay_window(app) else {
        return;
    };
    if let Some((x, y)) = pos {
        let _ = win.set_position(Position::Physical(PhysicalPosition::new(x, y)));
    }
    // GTK needs a realized native window before changing its input shape.
    if win.show().is_ok() {
        let _ = win.set_ignore_cursor_events(true);
    }
    let payload = OverlayPayload {
        text,
        clear: false,
        click: pos.is_some(),
    };
    let is_ready = app
        .try_state::<OverlayReady>()
        .is_some_and(|s| s.0.load(Ordering::Relaxed));
    if !is_ready
        && let Some(pending) = app.try_state::<PendingOverlayPayload>()
        && let Ok(mut guard) = pending.0.lock()
    {
        *guard = serde_json::to_value(&payload).ok();
    }
    let _ = app.emit("gliderun://overlay", payload);
}

fn hide_overlay(app: &tauri::AppHandle) {
    destroy_overlay_window(app);
}

#[tauri::command]
async fn doctor(warm: State<'_, WarmRegistries>) -> Result<DoctorReport, String> {
    let planners = warm.planners_snapshot();
    let voice = warm.voice_snapshot();
    Ok(run_doctor_async_with_registry(&planners, &voice).await)
}

#[tauri::command]
async fn providers(warm: State<'_, WarmRegistries>) -> Result<Vec<ProviderStatus>, String> {
    let planners = warm.planners_snapshot();
    Ok(planners.probe_statuses().await)
}

#[tauri::command]
fn voice_engines(warm: State<'_, WarmRegistries>) -> Vec<VoiceStatus> {
    warm.voice_snapshot().statuses()
}

#[tauri::command]
fn live_providers(warm: State<'_, WarmRegistries>) -> Vec<ProviderStatus> {
    warm.live.statuses()
}

#[tauri::command]
fn respond_confirm(confirm: State<'_, ConfirmState>, id: String, decision: ConfirmDecision) {
    let tx = confirm
        .0
        .lock()
        .ok()
        .and_then(|mut guard| guard.remove(&id));
    if let Some(tx) = tx {
        let _ = tx.send(decision);
    }
}

#[tauri::command]
fn respond_ask_user(
    id: String,
    kind: String,
    text: Option<String>,
    state: State<'_, AskUserState>,
) -> Result<(), String> {
    let reply = match kind.as_str() {
        "reply" => gliderun_core::AskUserReply::Reply {
            text: text.unwrap_or_default(),
        },
        "resume" => gliderun_core::AskUserReply::ResumedAfterManualAction,
        _ => gliderun_core::AskUserReply::Cancel,
    };
    let tx = state.0.lock().ok().and_then(|mut guard| guard.remove(&id));
    if let Some(tx) = tx {
        let _ = tx.send(reply);
    }
    Ok(())
}

fn stop_run_inner(app: &tauri::AppHandle, cancel: &CancelState, confirm: &ConfirmState) {
    cancel.0.store(true, Ordering::Relaxed);
    if let Ok(mut guard) = confirm.0.lock() {
        for (_, tx) in guard.drain() {
            let _ = tx.send(ConfirmDecision::Deny);
        }
    }
    if let Some(ask_user) = app.try_state::<AskUserState>()
        && let Ok(mut guard) = ask_user.0.lock()
    {
        for (_, tx) in guard.drain() {
            let _ = tx.send(gliderun_core::AskUserReply::Cancel);
        }
    }
    if let Some(live_state) = app.try_state::<LiveSessionState>() {
        let state = Arc::clone(&live_state.0);
        tauri::async_runtime::spawn(async move {
            let handle = state.lock().await.take();
            if let Some(handle) = handle {
                handle.reader.abort();
                if let Some(ft) = handle.frame_task {
                    ft.abort();
                }
                let _ = handle.session.close().await;
            }
        });
    }
    hide_overlay(app);
}

fn open_settings_inner(app: &tauri::AppHandle) {
    if let Ok(win) = ensure_settings_window(app) {
        // The centered command bar would otherwise cover the settings controls.
        if let Some(main) = app.get_webview_window("main") {
            let _ = main.set_always_on_top(false);
        }
        let _ = win.show();
        let _ = win.set_focus();
    }
}

#[tauri::command]
async fn close_settings(app: tauri::AppHandle) {
    if let Some(win) = app.get_webview_window("settings") {
        let _ = win.destroy();
    }
    if let Some(main) = app.get_webview_window("main") {
        let _ = main.set_always_on_top(true);
        let _ = main.show();
        let _ = main.set_focus();
    }
}

#[tauri::command]
async fn stop_run(
    app: tauri::AppHandle,
    cancel: State<'_, CancelState>,
    confirm: State<'_, ConfirmState>,
) -> Result<(), String> {
    stop_run_inner(&app, &cancel, &confirm);
    Ok(())
}

static ESC_GUARD_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct EscKillSwitchGuard(tauri::AppHandle);

impl EscKillSwitchGuard {
    fn new(app: tauri::AppHandle) -> Self {
        if ESC_GUARD_COUNT.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
            let esc = Shortcut::new(None::<Modifiers>, Code::Escape);
            let _ = app.global_shortcut().register(esc);
        }
        Self(app)
    }
}

impl Drop for EscKillSwitchGuard {
    fn drop(&mut self) {
        if ESC_GUARD_COUNT.fetch_sub(1, std::sync::atomic::Ordering::SeqCst) == 1 {
            let esc = Shortcut::new(None::<Modifiers>, Code::Escape);
            let _ = self.0.global_shortcut().unregister(esc);
        }
    }
}

fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

async fn execute_live_action(
    app: &tauri::AppHandle,
    backend: &DesktopBackend,
    action: &Action,
    description: &str,
) -> Result<String, String> {
    if matches!(
        action,
        Action::TypeText { .. } | Action::Hotkey { .. } | Action::OpenTarget { .. }
    ) && let Ok(Some(active)) = gliderun_core::ScreenCapture::active_window(backend).await
        && is_gliderun_window(&active)
        && let Some(target) = app
            .try_state::<LastTargetWindow>()
            .and_then(|s| s.0.lock().ok().and_then(|g| g.clone()))
    {
        let _ = WindowManager::focus_window(backend, &target).await;
        tokio::time::sleep(std::time::Duration::from_millis(80)).await;
    }
    match action {
        Action::Click {
            x,
            y,
            button,
            double,
        } => {
            let res = gliderun_core::InputInjector::click(
                backend,
                *x,
                *y,
                Action::click_button(button),
                *double,
            )
            .await
            .map_err(|e| e.to_string())?;
            emit_overlay(app, description.to_string(), Some((*x, *y)));
            Ok(res.output)
        }
        Action::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
            button,
            duration_ms,
        } => {
            let res = gliderun_core::InputInjector::mouse_drag(
                backend,
                *from_x,
                *from_y,
                *to_x,
                *to_y,
                Action::click_button(button),
                (*duration_ms).clamp(50, 3000),
                12,
            )
            .await
            .map_err(|e| e.to_string())?;
            emit_overlay(app, description.to_string(), Some((*to_x, *to_y)));
            Ok(res.output)
        }
        Action::TypeText { text, press_enter } => {
            let res = gliderun_core::InputInjector::type_text(backend, text, *press_enter)
                .await
                .map_err(|e| e.to_string())?;
            Ok(res.output)
        }
        Action::Hotkey { keys } => {
            let res = gliderun_core::InputInjector::hotkey(backend, keys)
                .await
                .map_err(|e| e.to_string())?;
            Ok(res.output)
        }
        Action::Scroll { x, y, clicks } => {
            let res = gliderun_core::InputInjector::scroll(backend, *x, *y, *clicks)
                .await
                .map_err(|e| e.to_string())?;
            Ok(res.output)
        }
        Action::OpenTarget { target } => {
            let res = backend
                .open_target(target)
                .await
                .map_err(|e| e.to_string())?;
            Ok(res.output)
        }
        Action::Label { text } => {
            emit_overlay(app, text.clone(), None);
            Ok(format!("label displayed: {text}"))
        }
        Action::Capture => {
            let shot = gliderun_core::ScreenCapture::capture_screen(backend)
                .await
                .map_err(|e| e.to_string())?;
            Ok(format!(
                "captured {} ({} bytes)",
                shot.mime_type,
                shot.bytes.len()
            ))
        }
        Action::A11yInvoke { node_id } => {
            gliderun_core::A11yReader::a11y_invoke(backend, node_id)
                .await
                .map_err(|e| e.to_string())?;
            Ok(format!("invoked a11y node {node_id}"))
        }
        Action::A11ySetValue { node_id, text } => {
            gliderun_core::A11yReader::a11y_set_value(backend, node_id, text)
                .await
                .map_err(|e| e.to_string())?;
            Ok(format!("set value on a11y node {node_id}"))
        }
        Action::AskUser { question } => Ok(question.clone()),
        Action::Done { summary } => Ok(summary.clone()),
    }
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
async fn start_live_session(
    app: tauri::AppHandle,
    warm: State<'_, WarmRegistries>,
    live_state: State<'_, LiveSessionState>,
    vad_gate: State<'_, SharedVadGate>,
    provider: Option<String>,
    model: Option<String>,
    model_override: Option<String>,
    system_prompt: Option<String>,
    speak_replies: Option<bool>,
    sample_rate_hz: Option<u32>,
    mode: ExecutionMode,
    use_demo_backend: bool,
) -> Result<(), String> {
    let prev = live_state.0.lock().await.take();
    if let Some(prev) = prev {
        prev.reader.abort();
        if let Some(ft) = prev.frame_task {
            ft.abort();
        }
        let _ = prev.session.close().await;
    }

    let provider_id = provider
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("gemini-live");
    let live_provider = warm.live.resolve(provider_id).map_err(|e| e.to_string())?;
    let backend_kind = if use_demo_backend {
        BackendKind::Demo
    } else {
        BackendKind::Auto
    };
    let backend = Arc::new(DesktopBackend::resolve(backend_kind).map_err(|e| e.to_string())?);
    let resolved_model = model_override
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .or(model)
        .unwrap_or_default();
    let config = gliderun_core::LiveSessionConfig {
        model: resolved_model,
        system_prompt,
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
    let live_state_clone = Arc::clone(&live_state.0);

    let frame_task = tokio::spawn(async move {
        let mut ticker = tokio::time::interval(std::time::Duration::from_millis(1000));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        let mut last_hash: Option<u64> = None;
        loop {
            ticker.tick().await;
            let captured =
                match gliderun_core::capture_jpeg(backend_frames.as_ref(), 1280, 75).await {
                    Ok(shot) => Some((shot.mime_type, shot.bytes)),
                    Err(_) => {
                        match gliderun_core::ScreenCapture::capture_screen(backend_frames.as_ref())
                            .await
                        {
                            Ok(shot) => Some((shot.mime_type, shot.bytes)),
                            Err(_) => None,
                        }
                    }
                };
            let Some((mime, bytes)) = captured else {
                continue;
            };
            if bytes.is_empty() {
                continue;
            }
            let hash = fnv1a_hash(&bytes);
            if last_hash == Some(hash) {
                continue;
            }
            last_hash = Some(hash);
            if session_frames.send_frame(&mime, &bytes).await.is_err() {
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
    emit_hud_overlay(&app, "Listening", "");
    let frame_abort = frame_task.abort_handle();
    let reader = tokio::spawn(async move {
        let _frame_abort_guard = AbortOnDrop(frame_abort);
        let _esc_guard = EscKillSwitchGuard::new(app.clone());
        let mut approve_all = false;
        let mut confirm_seq: u64 = 0;
        let mut last_transcript = String::from("live");
        let mut live_reply_buf = String::new();
        let mut live_actions_buf: Vec<String> = Vec::new();
        let mut recent_copy_window: Option<String> = None;
        loop {
            match session_clone.next_event().await {
                Ok(Some(gliderun_core::LiveEvent::Actions { actions })) => {
                    let confirm_handler = TauriConfirmHandler {
                        app: app.clone(),
                        pending: Arc::clone(&app.state::<ConfirmState>().0),
                    };
                    let (active_window, raw_a11y, compact_a11y) = if actions.is_empty() {
                        (None, None, None)
                    } else {
                        let active_window = backend_reader.active_window().await.ok().flatten();
                        let raw_a11y = backend_reader.read_a11y().await.ok();
                        let compact_a11y = raw_a11y.as_ref().map(|raw| {
                            gliderun_core::compact_a11y_snapshot(
                                raw,
                                gliderun_core::A11yFilter::default(),
                            )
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
                    for action in actions {
                        let target = gliderun_core::resolve_target_info(
                            &action,
                            raw_a11y.as_ref(),
                            compact_a11y.as_ref(),
                        );
                        let safety = gliderun_core::evaluate_action_with_context(
                            &action,
                            &gliderun_core::SafetyContext {
                                prompt_context: &last_transcript,
                                user_clarifications: &[],
                                target: target.as_ref(),
                                active_window_title: active_window
                                    .as_ref()
                                    .map(|w| w.title.as_str()),
                                active_window_app: active_window
                                    .as_ref()
                                    .and_then(|w| w.app_name.as_deref()),
                                modal_detected: modal_present,
                                recent_copy_window: recent_copy_window.as_deref(),
                            },
                        );
                        if let Action::Hotkey { keys } = &action {
                            let has_mod = keys.iter().any(|k| {
                                matches!(
                                    k.to_ascii_lowercase().as_str(),
                                    "ctrl" | "control" | "super" | "cmd" | "meta" | "mod"
                                )
                            });
                            let has_copy = keys
                                .iter()
                                .any(|k| matches!(k.to_ascii_lowercase().as_str(), "c" | "x"));
                            if has_mod && has_copy {
                                recent_copy_window = active_window
                                    .as_ref()
                                    .map(|w| {
                                        match w.app_name.as_deref().filter(|s| !s.is_empty()) {
                                            Some(app) if !w.title.is_empty() => {
                                                format!("{app}:{}", w.title)
                                            }
                                            Some(app) => app.to_owned(),
                                            None => w.title.clone(),
                                        }
                                    })
                                    .or_else(|| Some("unknown".to_string()));
                            }
                        }
                        let desc = action.describe();
                        let allowed = match safety.risk {
                            gliderun_core::RiskLevel::Blocked => false,
                            gliderun_core::RiskLevel::Confirm
                            | gliderun_core::RiskLevel::ConfirmStrict => {
                                let is_strict =
                                    safety.risk == gliderun_core::RiskLevel::ConfirmStrict;
                                if approve_all && !is_strict {
                                    true
                                } else if mode == ExecutionMode::DryRun {
                                    false
                                } else {
                                    confirm_seq += 1;
                                    let req = gliderun_core::ConfirmRequest {
                                        id: format!("live-{confirm_seq}"),
                                        turn: 1,
                                        action: action.clone(),
                                        description: desc.clone(),
                                        safety: safety.clone(),
                                    };
                                    match gliderun_core::ConfirmHandler::confirm(
                                        &confirm_handler,
                                        &req,
                                    )
                                    .await
                                    {
                                        Ok(ConfirmDecision::Approve) => true,
                                        Ok(ConfirmDecision::ApproveAll) => {
                                            if !is_strict {
                                                approve_all = true;
                                            }
                                            true
                                        }
                                        _ => false,
                                    }
                                }
                            }
                            gliderun_core::RiskLevel::Safe => true,
                        };
                        if !allowed {
                            continue;
                        }
                        emit_hud_overlay(&app, action_hud_verb(&action), desc.clone());
                        let (executed, output) = if mode == ExecutionMode::DryRun {
                            (false, "preview only".to_string())
                        } else {
                            match execute_live_action(&app, &backend_reader, &action, &desc).await {
                                Ok(out) => (true, out),
                                Err(err) => (false, format!("error: {err}")),
                            }
                        };
                        if executed {
                            live_actions_buf.push(desc.clone());
                        }
                        let _ = app.emit(
                            "gliderun://run-event",
                            &RunEvent::StepCompleted(gliderun_core::StepReport {
                                turn: 1,
                                action: action.clone(),
                                description: desc,
                                safety,
                                executed,
                                output,
                            }),
                        );
                        approved.push(action);
                    }
                    if !approved.is_empty() {
                        let _ = app.emit(
                            "gliderun://live-event",
                            &gliderun_core::LiveEvent::Actions { actions: approved },
                        );
                    }
                }
                Ok(Some(ev)) => {
                    match &ev {
                        gliderun_core::LiveEvent::Transcript { text, .. } => {
                            record_live_turn(
                                &app,
                                &last_transcript,
                                &live_reply_buf,
                                &mut live_actions_buf,
                            );
                            last_transcript = text.clone();
                            live_reply_buf.clear();
                            emit_hud_overlay(&app, "Listening", text.clone());
                        }
                        gliderun_core::LiveEvent::ReplyText { text } => {
                            live_reply_buf.push_str(text);
                            emit_hud_overlay(&app, "Replying…", live_reply_buf.clone());
                        }
                        gliderun_core::LiveEvent::Closed { .. } => {
                            record_live_turn(
                                &app,
                                &last_transcript,
                                &live_reply_buf,
                                &mut live_actions_buf,
                            );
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
                    record_live_turn(
                        &app,
                        &last_transcript,
                        &live_reply_buf,
                        &mut live_actions_buf,
                    );
                    live_reply_buf.clear();
                    clear_hud_overlay(&app);
                    break;
                }
                Err(e) => {
                    record_live_turn(
                        &app,
                        &last_transcript,
                        &live_reply_buf,
                        &mut live_actions_buf,
                    );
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
        frame_task: Some(frame_task),
    };
    let replaced = live_state.0.lock().await.replace(handle);
    if let Some(prev) = replaced {
        prev.reader.abort();
        if let Some(ft) = prev.frame_task {
            ft.abort();
        }
        let _ = prev.session.close().await;
    }
    vad_gate.0.lock().await.reset();

    Ok(())
}

#[tauri::command]
async fn send_live_audio(
    live_state: State<'_, LiveSessionState>,
    vad_gate: State<'_, SharedVadGate>,
    pcm16_b64: String,
) -> Result<(), String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(pcm16_b64.trim())
        .map_err(|err| format!("invalid base64 PCM16: {err}"))?;
    let gate_arc = Arc::clone(&vad_gate.0);
    let filtered = tokio::task::spawn_blocking(move || {
        let mut gate = gate_arc.blocking_lock();
        gate.filter_live_pcm16(&bytes)
    })
    .await
    .map_err(|err| format!("vad filter task failed: {err}"))?;
    if filtered.is_empty() {
        return Ok(());
    }
    let session = {
        let guard = live_state.0.lock().await;
        guard.as_ref().map(|h| Arc::clone(&h.session))
    };
    let Some(session) = session else {
        return Err("no active live session".to_string());
    };
    session
        .send_audio(&filtered)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn get_autostart(app: tauri::AppHandle) -> Result<bool, String> {
    use tauri_plugin_autostart::ManagerExt;
    app.autolaunch().is_enabled().map_err(|e| e.to_string())
}

#[tauri::command]
fn set_autostart(app: tauri::AppHandle, enabled: bool) -> Result<bool, String> {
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
async fn stop_live_session(
    app: tauri::AppHandle,
    live_state: State<'_, LiveSessionState>,
    vad_gate: State<'_, SharedVadGate>,
) -> Result<(), String> {
    clear_hud_overlay(&app);
    vad_gate.0.lock().await.reset();
    let handle = live_state.0.lock().await.take();
    if let Some(handle) = handle {
        handle.reader.abort();
        if let Some(ft) = handle.frame_task {
            ft.abort();
        }
        handle.session.close().await.map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[tauri::command]
async fn clear_overlay(app: tauri::AppHandle) {
    hide_overlay(&app);
}

#[tauri::command]
async fn open_settings(app: tauri::AppHandle) {
    open_settings_inner(&app);
}

fn can_self_update() -> bool {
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
struct UpdateCheckInfo {
    current_version: String,
    available: bool,
    version: Option<String>,
    notes: Option<String>,
    can_self_update: bool,
    release_url: String,
}

#[derive(Clone, Serialize)]
struct UpdateProgressPayload {
    downloaded: u64,
    total: Option<u64>,
}

#[tauri::command]
fn app_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[tauri::command]
async fn check_update(app: tauri::AppHandle) -> Result<UpdateCheckInfo, String> {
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
async fn install_update(
    app: tauri::AppHandle,
    cancel: State<'_, CancelState>,
    live_state: State<'_, LiveSessionState>,
) -> Result<(), String> {
    if !can_self_update() {
        return Err(
            "In-place updates on Linux require the AppImage build. Download the latest .deb/.rpm from GitHub Releases."
                .into(),
        );
    }

    cancel.0.store(true, Ordering::Relaxed);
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
fn get_providers_config() -> Result<ProvidersConfig, String> {
    load_providers_config(None)
        .map(|opt| opt.unwrap_or_default())
        .map_err(|err| err.to_string())
}

fn builtin_default_api_key_env(id: &str) -> Option<&'static str> {
    match id.to_ascii_lowercase().as_str() {
        "openai" | "codex" => Some("OPENAI_API_KEY"),
        "openrouter" => Some("OPENROUTER_API_KEY"),
        "gemini" => Some("GEMINI_API_KEY"),
        "anthropic" => Some("ANTHROPIC_API_KEY"),
        _ => None,
    }
}

fn parse_provider_api(raw: &str) -> Result<ProviderApi, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "codex" => Ok(ProviderApi::Codex),
        "openai_compatible" => Ok(ProviderApi::OpenaiCompatible),
        "gemini" => Ok(ProviderApi::Gemini),
        "anthropic" => Ok(ProviderApi::Anthropic),
        _ => Err(format!("unsupported provider api: {raw}")),
    }
}

fn parse_thinking_level(
    raw: Option<String>,
    existing: Option<ThinkingLevel>,
) -> Result<Option<ThinkingLevel>, String> {
    match raw {
        None => Ok(existing),
        Some(value) => {
            let trimmed = value.trim().to_ascii_lowercase();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                match trimmed.as_str() {
                    "off" => Ok(Some(ThinkingLevel::Off)),
                    "minimal" => Ok(Some(ThinkingLevel::Minimal)),
                    "low" => Ok(Some(ThinkingLevel::Low)),
                    "medium" => Ok(Some(ThinkingLevel::Medium)),
                    "high" => Ok(Some(ThinkingLevel::High)),
                    "default" => Ok(Some(ThinkingLevel::Default)),
                    _ => Err(format!("invalid thinking level: {value}")),
                }
            }
        }
    }
}

#[tauri::command]
fn get_provider_config(id: String) -> Result<serde_json::Value, String> {
    let trimmed_id = id.trim();
    if trimmed_id.is_empty() {
        return Err("provider id must not be empty".into());
    }
    let cfg = load_providers_config(None)
        .map_err(|err| err.to_string())?
        .unwrap_or_default();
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
    let has_saved_key = key_env.is_some_and(gliderun_core::config::secret_present)
        || (entry.is_none()
            && trimmed_id.eq_ignore_ascii_case("gemini")
            && gliderun_core::config::secret_present("GOOGLE_API_KEY"));
    Ok(serde_json::json!({
        "entry": entry,
        "disabled": disabled,
        "has_saved_key": has_saved_key,
    }))
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
fn save_provider_config(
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
    let trimmed_id = id.trim().to_string();
    if trimmed_id.is_empty() {
        return Err("provider id must not be empty".into());
    }
    let parsed_api = parse_provider_api(&api)?;
    let mut cfg = load_providers_config(None)
        .map_err(|err| err.to_string())?
        .unwrap_or_default();
    let existing = cfg.providers.get(&trimmed_id).cloned();

    let clean_opt = |opt: Option<String>| {
        opt.and_then(|s| {
            let t = s.trim().to_string();
            if t.is_empty() { None } else { Some(t) }
        })
    };

    let api_key_env = clean_opt(api_key_env);
    let binary_path = clean_opt(binary_path);
    let codex_home = clean_opt(codex_home);
    let parsed_thinking =
        parse_thinking_level(thinking, existing.as_ref().and_then(|e| e.thinking))?;

    let resolved_endpoint = endpoint_url.unwrap_or_default().trim().to_string();
    let mut resolved_model = default_model.unwrap_or_default().trim().to_string();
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
    cfg.validate().map_err(|err| err.to_string())?;

    if clear_key == Some(true) {
        if let Some(env_name) = api_key_env.as_deref() {
            save_credential(env_name, "", None).map_err(|err| err.to_string())?;
        }
    } else if let Some(secret) = api_key.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let env_name = api_key_env
            .as_deref()
            .ok_or_else(|| "API Key Env Var is required to store a secret.".to_string())?;
        save_credential(env_name, secret, None).map_err(|err| err.to_string())?;
    }

    save_providers_config(&cfg, None).map_err(|err| err.to_string())?;
    warm.reload_planners()?;
    Ok(trimmed_id)
}

#[tauri::command]
fn delete_provider_config(warm: State<'_, WarmRegistries>, id: String) -> Result<String, String> {
    let trimmed_id = id.trim().to_string();
    if trimmed_id.is_empty() {
        return Err("provider id must not be empty".into());
    }
    let mut cfg = load_providers_config(None)
        .map_err(|err| err.to_string())?
        .unwrap_or_default();
    cfg.providers.remove(&trimmed_id);
    cfg.disabled_providers
        .retain(|d| !d.eq_ignore_ascii_case(&trimmed_id));
    save_providers_config(&cfg, None).map_err(|err| err.to_string())?;
    warm.reload_planners()?;
    Ok(trimmed_id)
}

#[tauri::command]
fn set_provider_disabled(
    warm: State<'_, WarmRegistries>,
    id: String,
    disabled: bool,
) -> Result<String, String> {
    let trimmed_id = id.trim().to_string();
    if trimmed_id.is_empty() {
        return Err("provider id must not be empty".into());
    }
    let mut cfg = load_providers_config(None)
        .map_err(|err| err.to_string())?
        .unwrap_or_default();
    cfg.disabled_providers
        .retain(|d| !d.eq_ignore_ascii_case(&trimmed_id));
    if disabled {
        cfg.disabled_providers.push(trimmed_id.clone());
    }
    save_providers_config(&cfg, None).map_err(|err| err.to_string())?;
    warm.reload_planners()?;
    Ok(trimmed_id)
}

#[tauri::command]
fn save_credential_cmd(env_name: String, secret: String) -> Result<(), String> {
    save_credential(env_name.trim(), &secret, None)
        .map(|_| ())
        .map_err(|err| err.to_string())
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
fn save_voice_provider(
    warm: State<'_, WarmRegistries>,
    id: String,
    endpoint: String,
    tts_model: String,
    stt_model: String,
    default_voice: String,
    api_key_env: Option<String>,
    api_key: Option<String>,
) -> Result<String, String> {
    let trimmed_id = id.trim().to_string();
    if trimmed_id.is_empty() {
        return Err("provider id must not be empty".into());
    }
    let trimmed_endpoint = endpoint.trim().to_string();
    if trimmed_endpoint.is_empty() {
        return Err("endpoint must not be empty".into());
    }
    let api_key_env = api_key_env.and_then(|s| {
        let t = s.trim().to_string();
        if t.is_empty() { None } else { Some(t) }
    });
    if api_key.as_deref().is_some_and(|s| !s.trim().is_empty()) && api_key_env.is_none() {
        return Err("API Key Env Var is required to store a secret.".into());
    }

    let cfg_path = default_config_path();
    let mut cfg = load_providers_config(cfg_path.as_deref())
        .map_err(|err| err.to_string())?
        .unwrap_or_default();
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
    save_providers_config(&cfg, cfg_path.as_deref()).map_err(|err| err.to_string())?;
    if let (Some(env_name), Some(secret)) = (api_key_env, api_key)
        && !secret.trim().is_empty()
    {
        save_credential(&env_name, secret.trim(), None).map_err(|err| err.to_string())?;
    }
    warm.reload_voice();
    Ok(trimmed_id)
}

#[tauri::command]
async fn list_provider_models(
    warm: State<'_, WarmRegistries>,
    provider_id: String,
    endpoint: Option<String>,
    api_key_env: Option<String>,
) -> Result<Vec<String>, String> {
    let trimmed_id = provider_id.trim();
    let cfg = load_providers_config(None)
        .map_err(|err| err.to_string())?
        .unwrap_or_default();
    let entry = cfg.providers.get(trimmed_id);
    let planner_models = ProviderSpec::parse(trimmed_id)
        .ok()
        .and_then(|spec| warm.planners_snapshot().resolve(&spec).ok())
        .and_then(|(planner, _)| planner.models_endpoint());

    let resolved_endpoint = endpoint
        .as_deref()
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
            "ollama" => Some("http://127.0.0.1:11434/v1".to_string()),
            "blazr" => Some("http://127.0.0.1:8080/v1".to_string()),
            _ => None,
        })
        .ok_or_else(|| format!("no models endpoint known for provider '{trimmed_id}'"))?;

    let resolved_env = api_key_env
        .as_deref()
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
            _ => None,
        });

    let api_key = resolved_env
        .as_deref()
        .and_then(gliderun_core::config::resolve_secret);

    fetch_openai_models(&resolved_endpoint, api_key.as_deref())
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
async fn test_provider(warm: State<'_, WarmRegistries>, provider: String) -> Result<u64, String> {
    let spec = ProviderSpec::parse(&provider).map_err(|err| err.to_string())?;
    let planners = warm.planners_snapshot();
    let ms = planners
        .test_provider(&spec)
        .await
        .map_err(|err| err.to_string())?;
    Ok(u64::try_from(ms).unwrap_or(u64::MAX))
}

#[tauri::command]
async fn install_ocr_models(warm: State<'_, WarmRegistries>) -> Result<String, String> {
    let path = gliderun_core::install_tiny_ocr_models(None)
        .await
        .map_err(|err| err.to_string())?;
    warm.reload_ocr().await;
    Ok(path.display().to_string())
}

#[tauri::command]
async fn install_vad_model(
    vad_gate: State<'_, SharedVadGate>,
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
    let new_gate = tokio::task::spawn_blocking(move || {
        gliderun_core::VoicePreGate::try_new(Some(&reload_path))
    })
    .await
    .map_err(|err| format!("failed to join VAD reload task: {err}"))?;
    *vad_gate.0.lock().await = new_gate;
    Ok(path.display().to_string())
}

#[tauri::command]
async fn install_whisper_models(
    warm: State<'_, WarmRegistries>,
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
    gliderun_core::clear_voice_caches();
    warm.reload_voice();
    Ok(dir.display().to_string())
}

#[tauri::command]
async fn list_monitors(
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
fn reset_session(session: State<'_, SharedSession>) -> String {
    match session.lock() {
        Ok(mut guard) => guard.reset(),
        Err(poisoned) => poisoned.into_inner().reset(),
    }
}

#[tauri::command]
fn session_turn_count(session: State<'_, SharedSession>) -> usize {
    match session.lock() {
        Ok(guard) => guard.turn_count(),
        Err(poisoned) => poisoned.into_inner().turn_count(),
    }
}

#[tauri::command]
async fn set_pill_collapsed(
    app: tauri::AppHandle,
    state: State<'_, PillCollapsed>,
    collapsed: bool,
) -> Result<(), String> {
    state.0.store(collapsed, Ordering::Relaxed);
    if !collapsed {
        clear_hud_overlay(&app);
    }
    Ok(())
}

#[tauri::command]
fn open_permission_settings(uri: String) -> Result<(), String> {
    if !uri.starts_with("x-apple.systempreferences:") && !uri.starts_with("ms-settings:") {
        return Err("unsupported settings URI scheme".into());
    }
    if uri.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("invalid characters in settings URI".into());
    }
    gliderun_core::open_target(&uri).map_err(|err| err.to_string())
}

#[tauri::command]
fn resize_pill(app: tauri::AppHandle, width: u32, height: u32) -> Result<(), String> {
    let win = app
        .get_webview_window("main")
        .ok_or("Missing command bar")?;
    let size = Size::Logical(LogicalSize::new(
        width.clamp(76, 560) as f64,
        height.clamp(76, 440) as f64,
    ));
    // GTK ignores resize requests on non-resizable windows. Pin the bounds
    // to the measured content instead, keeping the bar fixed for the user.
    win.set_min_size(None::<Size>).map_err(|e| e.to_string())?;
    win.set_max_size(Some(size)).map_err(|e| e.to_string())?;
    win.set_min_size(Some(size)).map_err(|e| e.to_string())?;
    win.set_size(size).map_err(|err| err.to_string())
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
async fn run_prompt(
    app: tauri::AppHandle,
    cancel: State<'_, CancelState>,
    confirm: State<'_, ConfirmState>,
    ask_user: State<'_, AskUserState>,
    warm: State<'_, WarmRegistries>,
    session: State<'_, SharedSession>,
    last_target: State<'_, LastTargetWindow>,
    prompt: String,
    mode: ExecutionMode,
    provider: String,
    use_demo_backend: bool,
    monitor_id: Option<String>,
) -> Result<RunOutcome, String> {
    let _esc_guard = EscKillSwitchGuard::new(app.clone());
    cancel.0.store(false, Ordering::Relaxed);
    if let Ok(mut guard) = confirm.0.lock() {
        guard.clear();
    }
    if let Ok(mut guard) = ask_user.0.lock() {
        guard.clear();
    }
    let spec = ProviderSpec::parse(&provider).map_err(|err| err.to_string())?;
    let backend_kind = if use_demo_backend {
        BackendKind::Demo
    } else {
        BackendKind::Auto
    };
    let backend = DesktopBackend::resolve(backend_kind).map_err(|err| err.to_string())?;
    let target_window = last_target.0.lock().ok().and_then(|g| g.clone());
    let trace_bus = gliderun_core::TraceBus::default();
    let mut trace_rx = trace_bus.subscribe();
    let trace_app = app.clone();
    let _trace_task = tauri::async_runtime::spawn(async move {
        loop {
            match trace_rx.recv().await {
                Ok(ev) => {
                    let _ = trace_app.emit("gliderun://trace-event", &ev);
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
            }
        }
    });
    let runner = GlideRunner::with_registries(
        backend,
        spec,
        mode,
        warm.planners_snapshot(),
        warm.voice_snapshot(),
    )
    .with_cancel_flag(Arc::clone(&cancel.0))
    .with_confirm_handler(Arc::new(TauriConfirmHandler {
        app: app.clone(),
        pending: Arc::clone(&confirm.0),
    }))
    .with_ask_user_handler(Arc::new(TauriAskUserHandler {
        app: app.clone(),
        pending: Arc::clone(&ask_user.0),
    }))
    .with_trace_bus(trace_bus)
    .with_cached_ocr(warm.ocr_snapshot().await)
    .with_session(Arc::clone(session.inner()))
    .with_target_window(target_window)
    .with_config(gliderun_core::RunConfig {
        monitor_id,
        ..Default::default()
    });
    runner
        .run_with_events(&prompt, |ev| {
            let _ = app.emit("gliderun://run-event", ev);
            match ev {
                RunEvent::TurnStarted { .. } => {
                    emit_hud_overlay(&app, "Thinking…", "");
                }
                RunEvent::StepCompleted(step) => {
                    emit_hud_overlay(
                        &app,
                        action_hud_verb(&step.action),
                        step.description.clone(),
                    );
                    match &step.action {
                        Action::Label { text } => emit_overlay(&app, text.clone(), None),
                        Action::Click { x, y, .. } => {
                            emit_overlay(&app, step.description.clone(), Some((*x, *y)));
                        }
                        _ => {}
                    }
                }
                RunEvent::Finished { summary, .. } => {
                    emit_hud_overlay(&app, "Done", summary.clone().unwrap_or_default());
                }
                RunEvent::Interrupted { .. } => {
                    clear_hud_overlay(&app);
                }
                _ => {}
            }
        })
        .await
        .map_err(|err| err.to_string())
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
async fn run_audio(
    app: tauri::AppHandle,
    cancel: State<'_, CancelState>,
    confirm: State<'_, ConfirmState>,
    warm: State<'_, WarmRegistries>,
    session: State<'_, SharedSession>,
    last_target: State<'_, LastTargetWindow>,
    audio_path: String,
    voice_engine: Option<String>,
    model_dir: Option<String>,
    language: Option<String>,
    mode: ExecutionMode,
    provider: String,
    use_demo_backend: bool,
    monitor_id: Option<String>,
) -> Result<RunOutcome, String> {
    let _esc_guard = EscKillSwitchGuard::new(app.clone());
    cancel.0.store(false, Ordering::Relaxed);
    if let Ok(mut guard) = confirm.0.lock() {
        guard.clear();
    }
    let spec = ProviderSpec::parse(&provider).map_err(|err| err.to_string())?;
    let backend_kind = if use_demo_backend {
        BackendKind::Demo
    } else {
        BackendKind::Auto
    };
    let backend = DesktopBackend::resolve(backend_kind).map_err(|err| err.to_string())?;
    let target_window = last_target.0.lock().ok().and_then(|g| g.clone());
    let runner = GlideRunner::with_registries(
        backend,
        spec,
        mode,
        warm.planners_snapshot(),
        warm.voice_snapshot(),
    )
    .with_cancel_flag(Arc::clone(&cancel.0))
    .with_confirm_handler(Arc::new(TauriConfirmHandler {
        app: app.clone(),
        pending: Arc::clone(&confirm.0),
    }))
    .with_cached_ocr(warm.ocr_snapshot().await)
    .with_session(Arc::clone(session.inner()))
    .with_target_window(target_window)
    .with_config(gliderun_core::RunConfig {
        monitor_id,
        ..Default::default()
    });
    let model_dir = model_dir.and_then(|s| {
        let t = s.trim().to_string();
        if t.is_empty() { None } else { Some(t) }
    });
    emit_hud_overlay(&app, "Listening…", "");
    let outcome_res = runner
        .run_audio(
            voice_engine.as_deref(),
            &TranscribeRequest {
                audio_path,
                model_dir,
                language,
            },
        )
        .await;
    let outcome = match outcome_res {
        Ok(outcome) => outcome,
        Err(err) => {
            clear_hud_overlay(&app);
            return Err(err.to_string());
        }
    };
    if let Some(summary) = &outcome.done_summary {
        emit_hud_overlay(&app, "Done", summary.clone());
    } else if let Some(last) = outcome.steps.last() {
        emit_hud_overlay(
            &app,
            action_hud_verb(&last.action),
            last.description.clone(),
        );
    } else {
        emit_hud_overlay(&app, "Done", outcome.prompt.clone());
    }
    Ok(outcome)
}

#[tauri::command]
async fn speak_reply(
    warm: State<'_, WarmRegistries>,
    engine_id: Option<String>,
    text: String,
    voice: Option<String>,
    style: Option<String>,
    speed: Option<f32>,
) -> Result<String, String> {
    let voice_reg = warm.voice_snapshot();
    let engine = match engine_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(id) => voice_reg.get(id).map_err(|e| e.to_string())?,
        None => voice_reg.default_engine().map_err(|e| e.to_string())?,
    };
    let opts = SpeakOptions {
        voice,
        style,
        speed,
    };
    let wav = engine
        .speak_with_options(&text, &opts)
        .await
        .map_err(|e| e.to_string())?;
    Ok(base64::engine::general_purpose::STANDARD.encode(&wav))
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
async fn run_audio_bytes(
    app: tauri::AppHandle,
    cancel: State<'_, CancelState>,
    confirm: State<'_, ConfirmState>,
    warm: State<'_, WarmRegistries>,
    session: State<'_, SharedSession>,
    last_target: State<'_, LastTargetWindow>,
    vad_gate: State<'_, SharedVadGate>,
    wav_base64: String,
    voice_engine: Option<String>,
    model_dir: Option<String>,
    language: Option<String>,
    mode: ExecutionMode,
    provider: String,
    use_demo_backend: bool,
) -> Result<RunOutcome, String> {
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(wav_base64.trim())
        .map_err(|err| format!("invalid base64 WAV: {err}"))?;

    let vad_arc = Arc::clone(&vad_gate.0);
    let bytes_for_vad = bytes.clone();
    let has_speech = tokio::task::spawn_blocking(move || {
        let mut gate = vad_arc.blocking_lock();
        gate.wav_contains_speech(&bytes_for_vad)
    })
    .await
    .map_err(|err| format!("VAD task failed: {err}"))?;

    if !has_speech {
        return Ok(RunOutcome {
            prompt: String::new(),
            source: "voice".to_string(),
            mode,
            backend: if use_demo_backend { "demo" } else { "auto" }.to_string(),
            turns: 0,
            done_summary: None,
            steps: vec![],
        });
    }

    let use_local_axp_voice = match voice_engine
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(id) => id == "axp-voice",
        None => warm
            .voice_snapshot()
            .default_engine()
            .ok()
            .is_some_and(|engine| engine.id() == "axp-voice"),
    };

    if use_local_axp_voice {
        let bytes_for_stt = bytes.clone();
        let model_dir_path = model_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from);
        let lang_opt = language
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let in_memory = tokio::task::spawn_blocking(move || {
            gliderun_core::transcribe_local_wav_bytes(
                &bytes_for_stt,
                model_dir_path.as_deref(),
                lang_opt.as_deref(),
            )
        })
        .await
        .map_err(|err| format!("local transcription task failed: {err}"))?;

        if let Some(res) = in_memory {
            let text = res.map_err(|err| err.to_string())?;
            if text.trim().is_empty() {
                return Err("voice engine `axp-voice` returned an empty transcript".to_string());
            }
            let ask_user = app.state::<AskUserState>();
            return run_prompt(
                app.clone(),
                cancel,
                confirm,
                ask_user,
                warm,
                session,
                last_target,
                text,
                mode,
                provider,
                use_demo_backend,
                None,
            )
            .await;
        }
    }

    let tmp_path = std::env::temp_dir().join(format!("gliderun-mic-{}.wav", std::process::id()));
    std::fs::write(&tmp_path, &bytes).map_err(|err| format!("failed to buffer audio: {err}"))?;
    let res = run_audio(
        app,
        cancel,
        confirm,
        warm,
        session,
        last_target,
        tmp_path.to_string_lossy().into_owned(),
        voice_engine,
        model_dir,
        language,
        mode,
        provider,
        use_demo_backend,
        None,
    )
    .await;

    let _ = std::fs::remove_file(&tmp_path);
    res
}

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
    };
    let shared_backend = SharedBackend(
        DesktopBackend::resolve(BackendKind::Auto)
            .ok()
            .map(Arc::new),
    );
    let shared_session: SharedSession =
        Arc::new(std::sync::Mutex::new(ConversationSession::new_default()));

    let builder = tauri::Builder::default()
        .manage(CancelState(Arc::new(AtomicBool::new(false))))
        .manage(PillCollapsed(AtomicBool::new(false)))
        .manage(OverlayReady(AtomicBool::new(false)))
        .manage(PendingOverlayPayload(std::sync::Mutex::new(None)))
        .manage(LastTargetWindow(std::sync::Mutex::new(None)))
        .manage(shared_backend)
        .manage(shared_session)
        .manage(ConfirmState(Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        ))))
        .manage(AskUserState(Arc::new(std::sync::Mutex::new(
            std::collections::HashMap::new(),
        ))))
        .manage(LiveSessionState(Arc::new(tokio::sync::Mutex::new(None))))
        .manage(SharedVadGate(Arc::new(tokio::sync::Mutex::new(
            gliderun_core::VoicePreGate::try_new(None),
        ))))
        .manage(warm);
    #[cfg(feature = "updater")]
    let builder = builder.plugin(tauri_plugin_updater::Builder::new().build());
    let builder = builder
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
                                    &app_handle.state::<CancelState>(),
                                    &app_handle.state::<ConfirmState>(),
                                );
                                let _ = app_handle.emit(
                                    "gliderun://run-event",
                                    serde_json::json!({
                                        "type": "interrupted",
                                        "reason": "double-escape kill-switch",
                                    }),
                                );
                            });
                        }
                    } else if pressed == &shortcut
                        && event.state() == ShortcutState::Pressed
                        && let Some(win) = app.get_webview_window("main")
                    {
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
                                if let Some(win) = app_handle.get_webview_window("main") {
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
            if let Some(main) = app.get_webview_window("main") {
                let _ = main.set_content_protected(true);
            }
            let _ = app.global_shortcut().register(shortcut);
            #[cfg(target_os = "linux")]
            enable_linux_media_permissions(app);
            setup_tray(app);
            spawn_loopback_ui_bridge(app.handle().clone());
            let app_focus = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                let Some(backend) = app_focus
                    .try_state::<SharedBackend>()
                    .and_then(|s| s.0.clone())
                else {
                    return;
                };
                let (tx, mut rx) = tokio::sync::mpsc::channel(32);
                match gliderun_core::A11yReader::subscribe_a11y_events(backend.as_ref(), tx) {
                    Ok(Some(_subscription)) => {
                        while let Some(ev) = rx.recv().await {
                            if matches!(
                                ev.kind,
                                gliderun_core::A11yEventKind::WindowActivated
                                    | gliderun_core::A11yEventKind::FocusChanged
                            ) {
                                let unfocused = app_focus
                                    .get_webview_window("main")
                                    .is_some_and(|w| matches!(w.is_focused(), Ok(false)));
                                if unfocused {
                                    capture_last_target_window(&app_focus, backend.as_ref()).await;
                                }
                            }
                        }
                    }
                    Ok(None) | Err(_) => {
                        let mut ticker =
                            tokio::time::interval(std::time::Duration::from_millis(600));
                        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                        loop {
                            ticker.tick().await;
                            let unfocused = app_focus
                                .get_webview_window("main")
                                .is_some_and(|w| matches!(w.is_focused(), Ok(false)));
                            if !unfocused {
                                continue;
                            }
                            capture_last_target_window(&app_focus, backend.as_ref()).await;
                        }
                    }
                }
            });
            Ok(())
        })
        .on_window_event(|window, event| {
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
            }
        })
        .invoke_handler(tauri::generate_handler![
            doctor,
            providers,
            voice_engines,
            live_providers,
            list_monitors,
            run_prompt,
            run_audio,
            run_audio_bytes,
            speak_reply,
            start_live_session,
            send_live_audio,
            stop_live_session,
            respond_confirm,
            respond_ask_user,
            stop_run,
            clear_overlay,
            open_settings,
            close_settings,
            resize_pill,
            set_pill_collapsed,
            reset_session,
            session_turn_count,
            get_providers_config,
            get_provider_config,
            save_provider_config,
            delete_provider_config,
            set_provider_disabled,
            save_voice_provider,
            save_credential_cmd,
            test_provider,
            list_provider_models,
            open_permission_settings,
            install_ocr_models,
            install_vad_model,
            install_whisper_models,
            get_autostart,
            set_autostart,
            app_version,
            check_update,
            install_update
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

/// Loopback-only (`127.0.0.1`) newline-delimited JSON bridge so CLI/external runners
/// can mirror live `listening` / `running` / `idle` states onto the floating pill.
fn spawn_loopback_ui_bridge(app: tauri::AppHandle) {
    let port: u16 = std::env::var("GLIDERUN_UI_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(47891);
    std::thread::spawn(move || {
        use std::io::{BufRead, BufReader};
        let Ok(listener) = std::net::TcpListener::bind(("127.0.0.1", port)) else {
            return;
        };
        for stream in listener.incoming().flatten() {
            let reader = BufReader::new(stream);
            for line in reader.lines().map_while(Result::ok) {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(payload) = serde_json::from_str::<serde_json::Value>(trimmed) {
                    let _ = app.emit_to("main", "gliderun://ui-state", payload);
                }
            }
        }
    });
}

fn setup_tray(app: &tauri::App) {
    let Some(icon) = app.default_window_icon().cloned() else {
        return;
    };
    let Ok(menu) = MenuBuilder::new(app)
        .text("tray-toggle", "Show / Hide")
        .text("tray-collapse", "Collapse to Orb")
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
        .tooltip("Gliderun")
        .on_menu_event(|app, event| match event.id().as_ref() {
            "tray-toggle" => {
                if let Some(win) = app.get_webview_window("main") {
                    if win.is_visible().unwrap_or(false) {
                        let _ = win.hide();
                    } else {
                        let _ = win.show();
                        let _ = win.set_focus();
                    }
                }
            }
            "tray-collapse" => {
                if let Some(win) = app.get_webview_window("main") {
                    if !win.is_visible().unwrap_or(false) {
                        let _ = win.show();
                    }
                    let _ = app.emit_to(
                        "main",
                        "gliderun://ui-state",
                        serde_json::json!({ "collapsed": true }),
                    );
                }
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
                    open_settings_inner(&app_handle);
                    let _ = app_handle.emit_to("settings", "gliderun://open-updates", ());
                });
            }
            "tray-stop" => {
                let app_handle = app.clone();
                tauri::async_runtime::spawn(async move {
                    let cancel = app_handle.state::<CancelState>();
                    let confirm = app_handle.state::<ConfirmState>();
                    stop_run_inner(&app_handle, &cancel, &confirm);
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
                        let _ = win.show();
                        let _ = win.set_focus();
                    }
                }
            }
        })
        .build(app);
}
