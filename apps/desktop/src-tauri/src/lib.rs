//! Tauri v2 desktop shell embedding `gliderun-core` (`axp-cu` 0.17) in-process.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use base64::Engine;
use gliderun_core::{
    A11yReader, Action, BackendKind, ConfirmDecision, ConversationSession, DesktopBackend,
    DoctorReport, ExecutionMode, PlannerRegistry, ProviderSpec, ProviderStatus, ProvidersConfig,
    RunOutcome, ScreenCapture, SharedSession, SpeakOptions, TranscribeRequest, VoiceRegistry,
    VoiceStatus, WhisperModelKind, WindowManager, install_whisper_model, is_gliderun_window,
    load_providers_config, run_doctor_async_with_registry,
};
use serde::Serialize;
use tauri::menu::{MenuBuilder, PredefinedMenuItem};

#[cfg(target_os = "windows")]
const WIN_WEBVIEW2_ARGS: &str = "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection --autoplay-policy=no-user-gesture-required --disable-gpu-compositing";

const INIT_DISABLE_CONTEXT_MENU_JS: &str = "window.addEventListener('contextmenu', function(e){ e.preventDefault(); }, { capture: true });";
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{
    Emitter, LogicalSize, Manager, PhysicalPosition, Position, Size, State, WebviewUrl,
    WebviewWindow, WebviewWindowBuilder,
};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

struct SharedTaskSupervisor(Arc<gliderun_core::TaskSupervisor>);
struct PreviewCaptureLimiter(Arc<tokio::sync::Semaphore>);

struct PillCollapsed(AtomicBool);
struct TrayCollapseItem(std::sync::Mutex<Option<tauri::menu::MenuItem<tauri::Wry>>>);

struct OverlayReady(AtomicBool);

struct OverlayEpoch(AtomicU64);

struct HudReady(AtomicBool);

struct HudEpoch(AtomicU64);

struct HudCaptionsEnabled(AtomicBool);

struct HideFromCapture(AtomicBool);

#[derive(Default)]
struct AnnotationsSyncState {
    ready: std::collections::HashSet<String>,
    visible_windows: std::collections::HashSet<String>,
    pending: Vec<(String, AnnotationPayload)>,
}

struct SharedAnnotationsSync(std::sync::Mutex<AnnotationsSyncState>);

struct AnnotationsContentProtected(AtomicBool);

struct AnnotationsVisible(AtomicBool);

struct SharedAnnotationWindows(std::sync::Mutex<Vec<String>>);

static WARNED_ANNOTATION_POSITION: AtomicBool = AtomicBool::new(false);

struct SharedRuntimeConfig(Arc<std::sync::RwLock<gliderun_core::RuntimeConfig>>);

struct SharedTtsCancel(std::sync::Mutex<Arc<AtomicBool>>);

fn cancel_active_tts(app: &tauri::AppHandle) {
    if let Some(state) = app.try_state::<SharedTtsCancel>()
        && let Ok(guard) = state.0.lock()
    {
        guard.store(true, Ordering::Relaxed);
    }
}

fn reset_tts_cancel(app: &tauri::AppHandle) -> Arc<AtomicBool> {
    let next = Arc::new(AtomicBool::new(false));
    if let Some(state) = app.try_state::<SharedTtsCancel>()
        && let Ok(mut guard) = state.0.lock()
    {
        guard.store(true, Ordering::Relaxed);
        *guard = Arc::clone(&next);
    }
    next
}

struct PendingOverlayPayload(std::sync::Mutex<Option<serde_json::Value>>);

struct PendingHudPayload(std::sync::Mutex<Option<serde_json::Value>>);

#[derive(Debug, Clone, Serialize)]
struct AnnotationPayload {
    id: Option<String>,
    shape: gliderun_core::AnnotationShape,
    x: f64,
    y: f64,
    width: Option<f64>,
    height: Option<f64>,
    to_x: Option<f64>,
    to_y: Option<f64>,
    label: Option<String>,
    step_number: Option<u32>,
    ttl_ms: Option<u64>,
}

struct TauriCaptureVisibilityGuard {
    app: tauri::AppHandle,
    hidden_labels: std::sync::Mutex<Vec<String>>,
}

impl TauriCaptureVisibilityGuard {
    fn new(app: tauri::AppHandle) -> Self {
        Self {
            app,
            hidden_labels: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl gliderun_core::CaptureVisibilityGuard for TauriCaptureVisibilityGuard {
    fn should_bypass_warm_cache(&self) -> bool {
        let annotations_visible = self
            .app
            .try_state::<AnnotationsVisible>()
            .is_some_and(|s| s.0.load(Ordering::Acquire));
        let protected_ok = self
            .app
            .try_state::<AnnotationsContentProtected>()
            .is_some_and(|s| s.0.load(Ordering::Acquire));
        annotations_visible && !protected_ok
    }

    fn before_observation_capture(&self) -> gliderun_core::BoxFuture<'_, ()> {
        let app = self.app.clone();
        let hidden_labels = &self.hidden_labels;
        Box::pin(async move {
            let annotations_visible = app
                .try_state::<AnnotationsVisible>()
                .is_some_and(|s| s.0.load(Ordering::Acquire));
            if !annotations_visible {
                if let Ok(mut guard) = hidden_labels.lock() {
                    guard.clear();
                }
                return;
            }
            let protected_ok = app
                .try_state::<AnnotationsContentProtected>()
                .is_some_and(|s| s.0.load(Ordering::Acquire));
            let must_hide = cfg!(target_os = "linux") || !protected_ok;
            let mut hidden = Vec::new();
            if must_hide {
                let labels: Vec<String> = app
                    .try_state::<SharedAnnotationWindows>()
                    .and_then(|s| s.0.lock().ok().map(|g| g.clone()))
                    .unwrap_or_default();
                for label in labels {
                    if let Some(win) = app.get_webview_window(&label)
                        && win.is_visible().unwrap_or(false)
                    {
                        let _ = win.hide();
                        hidden.push(label);
                    }
                }
            }
            let did_hide = !hidden.is_empty();
            if let Ok(mut guard) = hidden_labels.lock() {
                *guard = hidden;
            }
            if did_hide {
                tokio::time::sleep(std::time::Duration::from_millis(24)).await;
            }
        })
    }

    fn after_observation_capture(&self) -> gliderun_core::BoxFuture<'_, ()> {
        let app = self.app.clone();
        let to_restore = self
            .hidden_labels
            .lock()
            .ok()
            .map(|mut g| std::mem::take(&mut *g))
            .unwrap_or_default();
        Box::pin(async move {
            let still_visible = app
                .try_state::<AnnotationsVisible>()
                .is_some_and(|s| s.0.load(Ordering::Acquire));
            if !still_visible {
                return;
            }
            for label in to_restore {
                if let Some(win) = app.get_webview_window(&label)
                    && win.show().is_ok()
                {
                    let _ = win.set_ignore_cursor_events(true);
                }
            }
        })
    }
}

struct PendingOpenUpdates(AtomicBool);

struct PendingSettingsTab(std::sync::Mutex<Option<String>>);

#[derive(Clone, Copy)]
struct LiveFrameGeometry {
    jpeg_w: u32,
    jpeg_h: u32,
    raw_w: u32,
    raw_h: u32,
    display: gliderun_core::DisplayGeometry,
}

fn translate_scaled_action_to_desktop(
    action: Action,
    geom: LiveFrameGeometry,
    target_surface: Option<&str>,
) -> Action {
    if geom.jpeg_w == 0 || geom.jpeg_h == 0 || geom.raw_w == 0 || geom.raw_h == 0 {
        return action;
    }
    let tx = gliderun_core::CoordTransform::new(Some(geom.display), (geom.raw_w, geom.raw_h));
    let scale_x = f64::from(geom.raw_w) / f64::from(geom.jpeg_w);
    let scale_y = f64::from(geom.raw_h) / f64::from(geom.jpeg_h);
    let map_pt = |x: i32, y: i32| -> (i32, i32) {
        let px_x = (f64::from(x) * scale_x).round() as i32;
        let px_y = (f64::from(y) * scale_y).round() as i32;
        tx.window_frame_to_desktop_input(px_x, px_y)
    };
    match action {
        Action::Click {
            x,
            y,
            button,
            double,
            surface,
        } => {
            let (dx, dy) = map_pt(x, y);
            Action::Click {
                x: dx,
                y: dy,
                button,
                double,
                surface,
            }
        }
        Action::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
            button,
            duration_ms,
            from_surface,
            to_surface,
        } => {
            let (fx, fy) = map_pt(from_x, from_y);
            let (tx, ty) = map_pt(to_x, to_y);
            Action::Drag {
                from_x: fx,
                from_y: fy,
                to_x: tx,
                to_y: ty,
                button,
                duration_ms,
                from_surface,
                to_surface,
            }
        }
        Action::Scroll {
            x,
            y,
            clicks,
            surface,
        } => {
            let (dx, dy) = map_pt(x, y);
            Action::Scroll {
                x: dx,
                y: dy,
                clicks,
                surface,
            }
        }
        Action::Annotate {
            id,
            shape,
            x,
            y,
            width,
            height,
            to_x,
            to_y,
            label,
            step_number,
            ttl_ms,
            surface,
            to_surface,
        } => {
            let (dx, dy) = map_pt(x, y);
            let input_scale = match geom.display.input_space {
                gliderun_core::InputCoordSpace::LogicalPoints => {
                    let s = f64::from(geom.display.scale_factor);
                    if s.is_finite() && s > 0.0 { s } else { 1.0 }
                }
                gliderun_core::InputCoordSpace::PhysicalPixels => 1.0,
            };
            let dw = width.map(|w| (f64::from(w) * scale_x / input_scale).round() as i32);
            let dh = height.map(|h| (f64::from(h) * scale_y / input_scale).round() as i32);
            let (d_to_x, d_to_y) = match (to_x, to_y) {
                (Some(tx), Some(ty)) => {
                    let (nx, ny) = map_pt(tx, ty);
                    (Some(nx), Some(ny))
                }
                _ => (to_x, to_y),
            };
            let resolved_surface = surface.or_else(|| target_surface.map(str::to_string));
            let resolved_to_surface = to_surface.or_else(|| {
                if d_to_x.is_some() && d_to_y.is_some() {
                    target_surface.map(str::to_string)
                } else {
                    None
                }
            });
            Action::Annotate {
                id,
                shape,
                x: dx,
                y: dy,
                width: dw,
                height: dh,
                to_x: d_to_x,
                to_y: d_to_y,
                label,
                step_number,
                ttl_ms,
                surface: resolved_surface,
                to_surface: resolved_to_surface,
            }
        }
        other => other,
    }
}

struct TrayModeItems(
    std::sync::Mutex<
        std::collections::HashMap<&'static str, tauri::menu::CheckMenuItem<tauri::Wry>>,
    >,
);

struct LastTargetWindow(std::sync::Mutex<Option<String>>);

struct ActiveLiveHandle {
    session: Arc<dyn gliderun_core::LiveSession>,
    reader: tokio::task::JoinHandle<()>,
    action_worker: tokio::task::JoinHandle<()>,
    frame_task: Option<tokio::task::JoinHandle<()>>,
    generation_id: Arc<AtomicU64>,
    active_cancel: Arc<std::sync::Mutex<Option<(u64, gliderun_core::CancelSignal)>>>,
    action_active: Arc<AtomicBool>,
}

struct LiveSessionState(Arc<tokio::sync::Mutex<Option<ActiveLiveHandle>>>);

struct SharedVadGate(Arc<tokio::sync::Mutex<gliderun_core::VoicePreGate>>);

struct SharedSmartTurnState(gliderun_core::SharedSmartTurn);

struct SharedVoicePipeline(Arc<tokio::sync::Mutex<gliderun_core::VoiceCapturePipeline>>);

struct SharedEngagement(Arc<std::sync::Mutex<gliderun_core::ConversationEngagement>>);

fn emit_engagement_state(
    app: &tauri::AppHandle,
    ui_state: gliderun_core::EngagementUiState,
    remaining_ms: Option<u64>,
) {
    let _ = app.emit(
        "gliderun://engagement-changed",
        serde_json::json!({
            "state": ui_state,
            "remaining_ms": remaining_ms,
        }),
    );
}

fn engagement_snapshot_at(
    eng: &gliderun_core::ConversationEngagement,
    now: std::time::Instant,
) -> (gliderun_core::EngagementUiState, Option<u64>) {
    let ui_state = eng.ui_state_at(now);
    let remaining_ms = eng.remaining_ms_at(now);
    (ui_state, remaining_ms)
}

fn parse_addressing_mode(raw: Option<&str>) -> gliderun_core::router::AddressingMode {
    match raw
        .map(str::trim)
        .unwrap_or("smart")
        .to_ascii_lowercase()
        .as_str()
    {
        "wake_word" | "wakeword" => gliderun_core::router::AddressingMode::WakeWord,
        "always" => gliderun_core::router::AddressingMode::Always,
        _ => gliderun_core::router::AddressingMode::Smart,
    }
}

fn parse_listen_mode(raw: Option<&str>) -> gliderun_core::VoiceListenMode {
    match raw
        .map(str::trim)
        .unwrap_or("full")
        .to_ascii_lowercase()
        .as_str()
    {
        "stop_command_only" => gliderun_core::VoiceListenMode::StopCommandOnly,
        "confirm_only" => gliderun_core::VoiceListenMode::ConfirmOnly,
        "ask_user_reply" => gliderun_core::VoiceListenMode::AskUserReply,
        _ => gliderun_core::VoiceListenMode::Full,
    }
}

fn record_voice_engagement_trace(
    app: &tauri::AppHandle,
    stage: &str,
    outcome: &str,
    detail: Option<String>,
) {
    let timestamp_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    record_live_trace_event(
        app,
        gliderun_core::TraceEvent::VoiceEvent {
            stage: stage.to_string(),
            outcome: outcome.to_string(),
            detail,
            latency_ms: None,
            timestamp_ms,
        },
    );
}

struct SpeculationControllerState {
    speculator: gliderun_core::IncrementalSpeculator,
    ledger: gliderun_core::ConsumedPrefixLedger,
    allowed_gui_apps: Vec<String>,
}

#[derive(Clone)]
struct SharedSpeculationController {
    inner: Arc<std::sync::Mutex<SpeculationControllerState>>,
    utterance_gen: Arc<AtomicU64>,
}

impl SharedSpeculationController {
    fn new(config: gliderun_core::SpeculationConfig) -> Self {
        let allowed_gui_apps: Vec<String> = gliderun_core::DEFAULT_SAFE_GUI_APPS
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        Self {
            inner: Arc::new(std::sync::Mutex::new(SpeculationControllerState {
                speculator: gliderun_core::IncrementalSpeculator::new(
                    config,
                    allowed_gui_apps.clone(),
                ),
                ledger: gliderun_core::ConsumedPrefixLedger::default(),
                allowed_gui_apps,
            })),
            utterance_gen: Arc::new(AtomicU64::new(0)),
        }
    }

    fn bump_utterance_gen(&self) -> u64 {
        self.utterance_gen.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn utterance_gen(&self) -> u64 {
        self.utterance_gen.load(Ordering::SeqCst)
    }

    fn set_config(&self, config: gliderun_core::SpeculationConfig) {
        if let Ok(mut g) = self.inner.lock() {
            let allowed = g.allowed_gui_apps.clone();
            g.speculator = gliderun_core::IncrementalSpeculator::new(config, allowed);
        }
    }

    fn reset_and_clear_ledger(&self) {
        self.bump_utterance_gen();
        if let Ok(mut g) = self.inner.lock() {
            g.speculator.reset();
            g.ledger.clear();
        }
    }

    fn clear_ledger(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.ledger.clear();
        }
    }

    fn reconcile_final(&self, final_text: &str) -> Option<gliderun_core::TailReconciliation> {
        let mut g = self.inner.lock().ok()?;
        g.ledger.reconcile(final_text, std::time::Instant::now())
    }
}

struct WhisperBreakerState {
    consecutive_slow: u8,
    disabled_for_session: bool,
}

struct WhisperGateState {
    sem: Arc<tokio::sync::Semaphore>,
    breaker: std::sync::Mutex<WhisperBreakerState>,
}

#[derive(Clone)]
struct SharedWhisperGate(Arc<WhisperGateState>);

impl SharedWhisperGate {
    fn new() -> Self {
        Self(Arc::new(WhisperGateState {
            sem: Arc::new(tokio::sync::Semaphore::new(1)),
            breaker: std::sync::Mutex::new(WhisperBreakerState {
                consecutive_slow: 0,
                disabled_for_session: false,
            }),
        }))
    }

    fn is_disabled(&self) -> bool {
        self.0.breaker.lock().is_ok_and(|g| g.disabled_for_session)
    }

    fn record_partial_latency_ms(&self, elapsed_ms: u64) {
        const SLOW_THRESHOLD_MS: u64 = 350;
        const MAX_CONSECUTIVE_SLOW: u8 = 2;
        if let Ok(mut g) = self.0.breaker.lock() {
            if elapsed_ms > SLOW_THRESHOLD_MS {
                g.consecutive_slow = g.consecutive_slow.saturating_add(1);
                if g.consecutive_slow >= MAX_CONSECUTIVE_SLOW {
                    g.disabled_for_session = true;
                }
            } else {
                g.consecutive_slow = 0;
            }
        }
    }
}

struct SharedBackend(Option<Arc<DesktopBackend>>);

struct AppBootId(String);

struct ActiveExecutionScope(Arc<std::sync::RwLock<gliderun_core::ExecutionScope>>);

struct SharedScreenHub(Option<Arc<gliderun_core::WarmScreenHub>>);

type CachedOcrSlot = Arc<std::sync::RwLock<Option<Option<Arc<dyn gliderun_core::OcrEngine>>>>>;

struct WarmRegistries {
    planners: Arc<std::sync::RwLock<Arc<PlannerRegistry>>>,
    voice: Arc<std::sync::RwLock<Arc<VoiceRegistry>>>,
    live: Arc<gliderun_core::LiveRegistry>,
    ocr: CachedOcrSlot,
    active_provider: Arc<std::sync::RwLock<Option<String>>>,
}

impl WarmRegistries {
    fn planners_snapshot(&self) -> Arc<PlannerRegistry> {
        self.planners
            .read()
            .map(|g| Arc::clone(&*g))
            .unwrap_or_else(|e| Arc::clone(&*e.into_inner()))
    }

    fn set_active_provider(&self, provider_spec: &str) {
        let trimmed = provider_spec.trim();
        if trimmed.is_empty() {
            return;
        }
        let mut guard = self
            .active_provider
            .write()
            .unwrap_or_else(|e| e.into_inner());
        *guard = Some(trimmed.to_string());
    }

    fn active_or_default_provider(&self) -> Option<String> {
        let cached = self
            .active_provider
            .read()
            .ok()
            .and_then(|g| g.clone())
            .filter(|s| !s.trim().is_empty());
        cached.or_else(|| {
            gliderun_core::load_providers_config(None)
                .ok()
                .flatten()
                .and_then(|cfg| cfg.default_provider)
                .filter(|s| !s.trim().is_empty())
        })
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
        {
            let mut guard = self.planners.write().unwrap_or_else(|e| e.into_inner());
            *guard = Arc::new(reloaded);
        }
        if let Some(provider_spec) = self.active_or_default_provider() {
            prewarm_provider_if_codex(self, &provider_spec);
        }
        Ok(())
    }

    fn reload_voice(&self) {
        let mut guard = self.voice.write().unwrap_or_else(|e| e.into_inner());
        *guard = Arc::new(VoiceRegistry::with_defaults());
    }
}

fn prewarm_provider_if_codex(warm: &WarmRegistries, provider_spec: &str) {
    let Ok(spec) = ProviderSpec::parse(provider_spec) else {
        return;
    };
    if !spec.provider.eq_ignore_ascii_case("codex") {
        return;
    }
    let planners = warm.planners_snapshot();
    let provider = spec.provider;
    tauri::async_runtime::spawn(async move {
        planners.prewarm_provider(&provider);
    });
}

#[tauri::command]
fn prewarm_provider(provider: String, warm: State<'_, WarmRegistries>) {
    let trimmed = provider.trim();
    if trimmed.is_empty() {
        return;
    }
    warm.set_active_provider(trimmed);
    prewarm_provider_if_codex(&warm, trimmed);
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
    anchor: String,
}

fn ensure_settings_window(app: &tauri::AppHandle) -> Result<WebviewWindow, String> {
    if let Some(win) = app.get_webview_window("settings") {
        return Ok(win);
    }
    let builder =
        WebviewWindowBuilder::new(app, "settings", WebviewUrl::App("settings.html".into()))
            .title("GlideRun Settings")
            .inner_size(840.0, 680.0)
            .min_inner_size(720.0, 560.0)
            .center()
            .resizable(true)
            .decorations(true)
            .visible(false)
            .browser_accelerator_keys(false)
            .initialization_script(INIT_DISABLE_CONTEXT_MENU_JS);
    #[cfg(target_os = "windows")]
    let builder = builder.additional_browser_args(WIN_WEBVIEW2_ARGS);
    builder.build().map_err(|err| err.to_string())
}

fn ensure_overlay_window(app: &tauri::AppHandle) -> Result<WebviewWindow, String> {
    if let Some(win) = app.get_webview_window("overlay") {
        return Ok(win);
    }
    if let Some(ready) = app.try_state::<OverlayReady>() {
        ready.0.store(false, Ordering::Relaxed);
    }
    let hide = app
        .try_state::<HideFromCapture>()
        .is_some_and(|s| s.0.load(Ordering::Relaxed));
    let builder = WebviewWindowBuilder::new(app, "overlay", WebviewUrl::App("overlay.html".into()))
        .title("GlideRun Overlay")
        .inner_size(420.0, 140.0)
        .decorations(false)
        .transparent(true)
        .shadow(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focusable(false)
        .resizable(false)
        .visible(false)
        .content_protected(hide)
        .browser_accelerator_keys(false)
        .initialization_script(INIT_DISABLE_CONTEXT_MENU_JS);
    #[cfg(target_os = "windows")]
    let builder = builder.additional_browser_args(WIN_WEBVIEW2_ARGS);
    let win = builder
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
                    let text = val.get("text").and_then(|v| v.as_str()).unwrap_or_default();
                    let click = val.get("click").and_then(|v| v.as_bool()).unwrap_or(false);
                    if let Ok(t_js) = serde_json::to_string(text) {
                        let _ = window.eval(format!(
                            "if (typeof showMessage === 'function') showMessage({t_js}, {click});"
                        ));
                    }
                }
                let _ = window
                    .app_handle()
                    .emit_to("overlay", "gliderun://overlay", val);
            }
        })
        .build()
        .map_err(|err| err.to_string())?;
    let _ = win.set_content_protected(hide);
    let _ = win.set_ignore_cursor_events(true);
    Ok(win)
}

fn ensure_annotations_window(app: &tauri::AppHandle, label: &str) -> Result<WebviewWindow, String> {
    if let Some(win) = app.get_webview_window(label) {
        return Ok(win);
    }
    if let Some(sync) = app.try_state::<SharedAnnotationsSync>()
        && let Ok(mut guard) = sync.0.lock()
    {
        guard.ready.remove(label);
    }
    let hide = app
        .try_state::<HideFromCapture>()
        .is_some_and(|s| s.0.load(Ordering::Acquire));
    let builder = WebviewWindowBuilder::new(app, label, WebviewUrl::App("annotations.html".into()))
        .title("GlideRun Annotations")
        .decorations(false)
        .transparent(true)
        .shadow(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focusable(false)
        .resizable(false)
        .visible(false)
        .content_protected(hide)
        .browser_accelerator_keys(false)
        .initialization_script(INIT_DISABLE_CONTEXT_MENU_JS);
    #[cfg(target_os = "windows")]
    let builder = builder.additional_browser_args(WIN_WEBVIEW2_ARGS);
    let win = builder.build().map_err(|err| err.to_string())?;
    if let Some(tracked) = app.try_state::<SharedAnnotationWindows>()
        && let Ok(mut guard) = tracked.0.lock()
        && !guard.iter().any(|l| l == label)
    {
        guard.push(label.to_string());
    }
    let protected_ok = if hide {
        win.set_content_protected(true).is_ok()
    } else {
        let _ = win.set_content_protected(false);
        false
    };
    if let Some(protected_state) = app.try_state::<AnnotationsContentProtected>() {
        protected_state
            .0
            .store(hide && protected_ok, Ordering::Release);
    }
    let _ = win.set_ignore_cursor_events(true);
    Ok(win)
}

fn position_annotations_window(win: &WebviewWindow, target_monitor: Option<&tauri::Monitor>) {
    let fallback = if target_monitor.is_none() {
        win.primary_monitor()
            .ok()
            .flatten()
            .or_else(|| win.current_monitor().ok().flatten())
    } else {
        None
    };
    if let Some(mon) = target_monitor.or(fallback.as_ref()) {
        let mpos = mon.position();
        let msize = mon.size();
        if let Err(err) =
            win.set_position(Position::Physical(PhysicalPosition::new(mpos.x, mpos.y)))
            && !WARNED_ANNOTATION_POSITION.swap(true, Ordering::Relaxed)
        {
            eprintln!(
                "gliderun: failed to position annotations window (may be unsupported on Wayland): {err}"
            );
        }
        let target_size = tauri::PhysicalSize::new(msize.width, msize.height);
        let _ = win.set_size(Size::Physical(target_size));
        if let Ok(actual) = win.inner_size()
            && (actual.width != msize.width || actual.height != msize.height)
        {
            let _ = win.set_size(Size::Physical(target_size));
        }
    }
}

fn find_matching_tauri_monitor(
    app: &tauri::AppHandle,
    mon_info: Option<&gliderun_core::MonitorInfo>,
) -> Option<(usize, tauri::Monitor)> {
    let monitors = app.available_monitors().ok()?;
    if let Some(info) = mon_info {
        let gx = info.geometry.physical_origin_x;
        let gy = info.geometry.physical_origin_y;
        if let Some((idx, found)) = monitors
            .iter()
            .enumerate()
            .find(|(_, m)| m.position().x == gx && m.position().y == gy)
        {
            return Some((idx, found.clone()));
        }
    }
    if let Some(primary) = app.primary_monitor().ok().flatten() {
        let ppos = primary.position();
        let idx = monitors
            .iter()
            .position(|m| m.position().x == ppos.x && m.position().y == ppos.y)
            .unwrap_or(0);
        return Some((idx, primary));
    }
    monitors.into_iter().next().map(|m| (0, m))
}

fn emit_annotation(
    app: &tauri::AppHandle,
    payload: AnnotationPayload,
    mon_info: Option<&gliderun_core::MonitorInfo>,
) {
    let matched = find_matching_tauri_monitor(app, mon_info);
    let (mon_idx, target_mon) = match matched {
        Some((idx, m)) => (idx, Some(m)),
        None => (0, None),
    };
    let label = format!("annotations-{mon_idx}");
    let Ok(win) = ensure_annotations_window(app, &label) else {
        return;
    };
    position_annotations_window(&win, target_mon.as_ref());
    if let Some(visible) = app.try_state::<AnnotationsVisible>() {
        visible.0.store(true, Ordering::Release);
    }
    let _ = app.emit_to("main", "gliderun://annotation", payload.clone());
    let is_ready = app
        .try_state::<SharedAnnotationsSync>()
        .and_then(|s| {
            s.0.lock().ok().map(|mut guard| {
                guard.visible_windows.insert(label.clone());
                if guard.ready.contains(&label) {
                    true
                } else {
                    if guard.pending.len() >= 64 {
                        guard.pending.remove(0);
                        eprintln!(
                            "gliderun: PendingAnnotations cap (64) reached; dropping oldest annotation"
                        );
                    }
                    guard.pending.push((label.clone(), payload.clone()));
                    false
                }
            })
        })
        .unwrap_or(false);
    if is_ready {
        if win.show().is_ok() {
            let _ = win.set_ignore_cursor_events(true);
        }
        let _ = app.emit_to(&label, "gliderun://annotation", payload);
    }
}

#[tauri::command]
fn annotations_ready(app: tauri::AppHandle, window: tauri::WebviewWindow) {
    let label = window.label().to_string();
    let drained: Vec<AnnotationPayload> = app
        .try_state::<SharedAnnotationsSync>()
        .and_then(|s| {
            s.0.lock().ok().map(|mut guard| {
                guard.ready.insert(label.clone());
                let mut ready_items = Vec::new();
                let mut remaining = Vec::with_capacity(guard.pending.len());
                for (target_label, item) in guard.pending.drain(..) {
                    if target_label == label {
                        ready_items.push(item);
                    } else {
                        remaining.push((target_label, item));
                    }
                }
                guard.pending = remaining;
                ready_items
            })
        })
        .unwrap_or_default();
    if !drained.is_empty() {
        let _ = window.show();
        let _ = window.set_ignore_cursor_events(true);
        for item in drained {
            let _ = app.emit_to(&label, "gliderun://annotation", item);
        }
    }
}

#[tauri::command]
fn annotations_empty(app: tauri::AppHandle, window: tauri::WebviewWindow) {
    let label = window.label().to_string();
    let all_empty = app
        .try_state::<SharedAnnotationsSync>()
        .and_then(|s| {
            s.0.lock().ok().map(|mut guard| {
                guard.visible_windows.remove(&label);
                guard.visible_windows.is_empty() && guard.pending.is_empty()
            })
        })
        .unwrap_or(true);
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
}

fn clear_annotations_inner(app: &tauri::AppHandle) {
    if let Some(visible) = app.try_state::<AnnotationsVisible>() {
        visible.0.store(false, Ordering::Release);
    }
    if let Some(sync) = app.try_state::<SharedAnnotationsSync>()
        && let Ok(mut guard) = sync.0.lock()
    {
        guard.visible_windows.clear();
        guard.pending.clear();
    }
    let _ = app.emit_to(
        "main",
        "gliderun://annotations-clear",
        serde_json::json!({}),
    );
    let labels: Vec<String> = app
        .try_state::<SharedAnnotationWindows>()
        .and_then(|s| s.0.lock().ok().map(|g| g.clone()))
        .unwrap_or_default();
    for label in labels {
        if let Some(win) = app.get_webview_window(&label) {
            let _ = app.emit_to(
                &label,
                "gliderun://annotations-clear",
                serde_json::json!({}),
            );
            let _ = win.hide();
        }
    }
}

fn input_to_monitor_clamped_logical(
    x: i32,
    y: i32,
    mon: &gliderun_core::MonitorInfo,
) -> (f64, f64) {
    let scale = f64::from(mon.geometry.scale_factor);
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    let (ox, oy) = match mon.geometry.input_space {
        gliderun_core::InputCoordSpace::PhysicalPixels => (
            f64::from(x - mon.geometry.physical_origin_x) / scale,
            f64::from(y - mon.geometry.physical_origin_y) / scale,
        ),
        gliderun_core::InputCoordSpace::LogicalPoints => (
            f64::from(x - mon.geometry.origin_x),
            f64::from(y - mon.geometry.origin_y),
        ),
    };
    let max_w = f64::from(mon.geometry.width_pt);
    let max_h = f64::from(mon.geometry.height_pt);
    (ox.clamp(0.0, max_w), oy.clamp(0.0, max_h))
}

async fn emit_annotation_for_action(
    app: &tauri::AppHandle,
    backend: Option<&DesktopBackend>,
    action: &Action,
) {
    let Action::Annotate {
        id,
        shape,
        x,
        y,
        width,
        height,
        to_x,
        to_y,
        label,
        step_number,
        ttl_ms,
        surface,
        ..
    } = action
    else {
        return;
    };

    let monitors = match backend {
        Some(b) => ScreenCapture::list_monitors(b).await.unwrap_or_default(),
        None => Vec::new(),
    };
    let mut matched_monitor: Option<gliderun_core::MonitorInfo> = None;
    let mut mapped_xy: Option<(f64, f64)> = None;
    if let Some(mid) = surface.as_deref().and_then(|s| s.strip_prefix("monitor:"))
        && let Some(mon) = monitors.iter().find(|m| m.id == mid)
    {
        let scale = f64::from(mon.geometry.scale_factor);
        let safe_scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            1.0
        };
        let (raw_lx, raw_ly) = match mon.geometry.input_space {
            gliderun_core::InputCoordSpace::PhysicalPixels => (
                f64::from(*x - mon.geometry.physical_origin_x) / safe_scale,
                f64::from(*y - mon.geometry.physical_origin_y) / safe_scale,
            ),
            gliderun_core::InputCoordSpace::LogicalPoints => (
                f64::from(*x - mon.geometry.origin_x),
                f64::from(*y - mon.geometry.origin_y),
            ),
        };
        let max_w = f64::from(mon.geometry.width_pt).max(0.0);
        let max_h = f64::from(mon.geometry.height_pt).max(0.0);
        matched_monitor = Some(mon.clone());
        mapped_xy = Some((raw_lx.clamp(0.0, max_w), raw_ly.clamp(0.0, max_h)));
    }
    if matched_monitor.is_none() {
        for mon in &monitors {
            let tf = gliderun_core::CoordTransform::new(
                Some(mon.geometry),
                (mon.geometry.physical_width, mon.geometry.physical_height),
            );
            if let Some(pt) = tf.input_to_overlay_logical(*x, *y, mon) {
                matched_monitor = Some(mon.clone());
                mapped_xy = Some(pt);
                break;
            }
        }
    }
    if matched_monitor.is_none() {
        matched_monitor = monitors
            .iter()
            .find(|m| m.is_primary)
            .cloned()
            .or_else(|| monitors.into_iter().next());
    }
    let (lx, ly) = mapped_xy.unwrap_or_else(|| {
        if let Some(mon) = matched_monitor.as_ref() {
            input_to_monitor_clamped_logical(*x, *y, mon)
        } else {
            (f64::from(*x), f64::from(*y))
        }
    });
    let scale = matched_monitor
        .as_ref()
        .map(|m| f64::from(m.geometry.scale_factor))
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(1.0);
    let is_physical = matched_monitor
        .as_ref()
        .is_some_and(|m| m.geometry.input_space == gliderun_core::InputCoordSpace::PhysicalPixels);
    let scale_dim = |v: i32| {
        if is_physical {
            f64::from(v) / scale
        } else {
            f64::from(v)
        }
    };
    let (l_to_x, l_to_y) = match (to_x, to_y, matched_monitor.as_ref()) {
        (Some(tx), Some(ty), Some(mon)) => {
            let tf = gliderun_core::CoordTransform::new(
                Some(mon.geometry),
                (mon.geometry.physical_width, mon.geometry.physical_height),
            );
            if let Some((ox, oy)) = tf.input_to_overlay_logical(*tx, *ty, mon) {
                (Some(ox), Some(oy))
            } else {
                let (cx, cy) = input_to_monitor_clamped_logical(*tx, *ty, mon);
                (Some(cx), Some(cy))
            }
        }
        (Some(tx), None, Some(mon)) => {
            let (cx, _) = input_to_monitor_clamped_logical(*tx, *y, mon);
            (Some(cx), None)
        }
        (None, Some(ty), Some(mon)) => {
            let (_, cy) = input_to_monitor_clamped_logical(*x, *ty, mon);
            (None, Some(cy))
        }
        (Some(tx), Some(ty), None) => (Some(f64::from(*tx)), Some(f64::from(*ty))),
        (tx, ty, _) => (tx.map(f64::from), ty.map(f64::from)),
    };

    let payload = AnnotationPayload {
        id: id.clone(),
        shape: *shape,
        x: lx,
        y: ly,
        width: width.map(scale_dim),
        height: height.map(scale_dim),
        to_x: l_to_x,
        to_y: l_to_y,
        label: label.clone(),
        step_number: *step_number,
        ttl_ms: *ttl_ms,
    };
    emit_annotation(app, payload, matched_monitor.as_ref());
}

fn confirm_highlight_action(req: &gliderun_core::ConfirmRequest) -> Option<Action> {
    match &req.action {
        Action::Click { x, y, .. } => Some(Action::Annotate {
            id: Some(format!("confirm-{}", req.id)),
            shape: gliderun_core::AnnotationShape::Highlight,
            x: x.saturating_sub(24),
            y: y.saturating_sub(24),
            width: Some(48),
            height: Some(48),
            to_x: None,
            to_y: None,
            label: Some(req.description.clone()),
            step_number: None,
            ttl_ms: None,
            surface: None,
            to_surface: None,
        }),
        Action::Scroll { x, y, .. } => Some(Action::Annotate {
            id: Some(format!("confirm-{}", req.id)),
            shape: gliderun_core::AnnotationShape::Highlight,
            x: x.saturating_sub(28),
            y: y.saturating_sub(28),
            width: Some(56),
            height: Some(56),
            to_x: None,
            to_y: None,
            label: Some(req.description.clone()),
            step_number: None,
            ttl_ms: None,
            surface: None,
            to_surface: None,
        }),
        Action::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
            ..
        } => {
            let min_x = (*from_x).min(*to_x);
            let min_y = (*from_y).min(*to_y);
            let w = (*from_x - *to_x).abs().max(24);
            let h = (*from_y - *to_y).abs().max(24);
            Some(Action::Annotate {
                id: Some(format!("confirm-{}", req.id)),
                shape: gliderun_core::AnnotationShape::Highlight,
                x: min_x,
                y: min_y,
                width: Some(w),
                height: Some(h),
                to_x: None,
                to_y: None,
                label: Some(req.description.clone()),
                step_number: None,
                ttl_ms: None,
                surface: None,
                to_surface: None,
            })
        }
        _ => None,
    }
}

fn hide_overlay_window(app: &tauri::AppHandle) {
    if let Some(pending) = app.try_state::<PendingOverlayPayload>()
        && let Ok(mut guard) = pending.0.lock()
    {
        *guard = None;
    }
    if let Some(win) = app.get_webview_window("overlay") {
        let _ = app.emit_to(
            "overlay",
            "gliderun://overlay",
            OverlayPayload {
                text: String::new(),
                clear: true,
                click: false,
            },
        );
        let _ = win.hide();
    }
}

fn ensure_hud_window(app: &tauri::AppHandle) -> Result<WebviewWindow, String> {
    if let Some(win) = app.get_webview_window("hud") {
        return Ok(win);
    }
    if let Some(ready) = app.try_state::<HudReady>() {
        ready.0.store(false, Ordering::Relaxed);
    }
    let hide = app
        .try_state::<HideFromCapture>()
        .is_some_and(|s| s.0.load(Ordering::Relaxed));
    let builder = WebviewWindowBuilder::new(app, "hud", WebviewUrl::App("overlay.html".into()))
        .title("GlideRun HUD")
        .inner_size(420.0, 168.0)
        .decorations(false)
        .transparent(true)
        .shadow(false)
        .always_on_top(true)
        .skip_taskbar(true)
        .focusable(false)
        .resizable(false)
        .visible(false)
        .content_protected(hide)
        .browser_accelerator_keys(false)
        .initialization_script(INIT_DISABLE_CONTEXT_MENU_JS);
    #[cfg(target_os = "windows")]
    let builder = builder.additional_browser_args(WIN_WEBVIEW2_ARGS);
    let win = builder
        .on_page_load(|window, payload| {
            if !matches!(payload.event(), tauri::webview::PageLoadEvent::Finished) {
                return;
            }
            if let Some(ready) = window.app_handle().try_state::<HudReady>() {
                ready.0.store(true, Ordering::Relaxed);
            }
            let pending = window
                .app_handle()
                .try_state::<PendingHudPayload>()
                .and_then(|s| s.0.lock().ok().and_then(|mut g| g.take()));
            if let Some(val) = pending {
                if val.get("clear").and_then(|v| v.as_bool()) != Some(true)
                    && val.get("kind").and_then(|v| v.as_str()) == Some("hud")
                {
                    let status = val
                        .get("status")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default();
                    let caption = val
                        .get("caption")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default();
                    let anchor = val
                        .get("anchor")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default();
                    if let (Ok(s_js), Ok(c_js), Ok(a_js)) = (
                        serde_json::to_string(status),
                        serde_json::to_string(caption),
                        serde_json::to_string(anchor),
                    ) {
                        let _ = window.eval(format!(
                            "if (typeof showHud === 'function') showHud({s_js}, {c_js}, {a_js});"
                        ));
                    }
                }
                let _ = window
                    .app_handle()
                    .emit_to("hud", "gliderun://overlay", val);
            }
        })
        .build()
        .map_err(|err| err.to_string())?;
    let _ = win.set_content_protected(hide);
    let _ = win.set_ignore_cursor_events(true);
    Ok(win)
}

fn destroy_hud_window(app: &tauri::AppHandle) {
    if let Some(ready) = app.try_state::<HudReady>() {
        ready.0.store(false, Ordering::Relaxed);
    }
    if let Some(pending) = app.try_state::<PendingHudPayload>()
        && let Ok(mut guard) = pending.0.lock()
    {
        *guard = None;
    }
    if let Some(win) = app.get_webview_window("hud") {
        let _ = win.destroy();
    }
}

fn hide_hud_window(app: &tauri::AppHandle) {
    if let Some(pending) = app.try_state::<PendingHudPayload>()
        && let Ok(mut guard) = pending.0.lock()
    {
        *guard = None;
    }
    if let Some(win) = app.get_webview_window("hud") {
        let _ = app.emit_to(
            "hud",
            "gliderun://overlay",
            HudOverlayPayload {
                kind: "hud",
                status: String::new(),
                caption: String::new(),
                clear: true,
                anchor: "above".to_string(),
            },
        );
        let _ = win.hide();
    }
}

#[tauri::command]
fn set_hud_captions_enabled(app: tauri::AppHandle, enabled: bool) {
    if let Some(state) = app.try_state::<HudCaptionsEnabled>() {
        state.0.store(enabled, Ordering::Relaxed);
    }
    if !enabled {
        destroy_hud_window(&app);
    }
}

fn position_hud_window(app: &tauri::AppHandle, hud: &WebviewWindow) -> &'static str {
    let mut anchor = "above";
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
        let ov_size = hud.outer_size().ok();
        let ov_w = ov_size
            .filter(|s| s.width > 1)
            .map_or_else(|| (420.0 * scale).round() as i32, |s| s.width as i32);
        let ov_h = ov_size
            .filter(|s| s.height > 1)
            .map_or_else(|| (168.0 * scale).round() as i32, |s| s.height as i32);
        let gap = (8.0 * scale).round() as i32;
        let compact_pad = (20.0 * scale).round() as i32;
        let raw_x = orb_pos.x + (orb_size.width as i32 - ov_w) / 2;
        let above_threshold = (178.0 * scale).round() as i32;
        let (x, y, chosen_anchor) = if let Some(m) = monitor {
            let mon_x = m.position().x;
            let mon_y = m.position().y;
            let mon_w = m.size().width as i32;
            let mon_h = m.size().height as i32;
            let is_above = orb_pos.y - mon_y >= above_threshold;
            let raw_y = if is_above {
                orb_pos.y + compact_pad - ov_h - gap
            } else {
                orb_pos.y + orb_size.height as i32 - compact_pad + gap
            };
            let max_x = (mon_x + mon_w - ov_w).max(mon_x);
            let max_y = (mon_y + mon_h - ov_h).max(mon_y);
            (
                raw_x.clamp(mon_x, max_x),
                raw_y.clamp(mon_y, max_y),
                if is_above { "above" } else { "below" },
            )
        } else {
            let is_above = orb_pos.y >= above_threshold;
            let raw_y = if is_above {
                orb_pos.y + compact_pad - ov_h - gap
            } else {
                orb_pos.y + orb_size.height as i32 - compact_pad + gap
            };
            (
                raw_x.max(0),
                raw_y.max(0),
                if is_above { "above" } else { "below" },
            )
        };
        anchor = chosen_anchor;
        let _ = hud.set_position(Position::Physical(PhysicalPosition::new(x, y)));
    }
    anchor
}

fn emit_hud_overlay(app: &tauri::AppHandle, status: impl Into<String>, caption: impl Into<String>) {
    if let Some(ep) = app.try_state::<HudEpoch>() {
        ep.0.fetch_add(1, Ordering::Relaxed);
    }
    let captions_enabled = app
        .try_state::<HudCaptionsEnabled>()
        .is_none_or(|s| s.0.load(Ordering::Relaxed));
    if !captions_enabled {
        return;
    }
    let is_collapsed = app
        .try_state::<PillCollapsed>()
        .is_some_and(|s| s.0.load(Ordering::Relaxed));
    if !is_collapsed {
        return;
    }
    let Ok(hud) = ensure_hud_window(app) else {
        return;
    };
    let anchor = position_hud_window(app, &hud);
    if hud.show().is_ok() {
        let _ = hud.set_ignore_cursor_events(true);
    }
    let payload = HudOverlayPayload {
        kind: "hud",
        status: status.into(),
        caption: caption.into(),
        clear: false,
        anchor: anchor.to_string(),
    };
    let is_ready = app
        .try_state::<HudReady>()
        .is_some_and(|s| s.0.load(Ordering::Relaxed));
    if !is_ready
        && let Some(pending) = app.try_state::<PendingHudPayload>()
        && let Ok(mut guard) = pending.0.lock()
    {
        *guard = serde_json::to_value(&payload).ok();
    }
    let _ = app.emit_to("hud", "gliderun://overlay", payload);
}

async fn capture_last_target_window(app: &tauri::AppHandle, backend: &DesktopBackend) {
    if let Ok(Some(w)) = gliderun_core::ScreenCapture::active_window(backend).await {
        let title = w.title.trim();
        if !gliderun_core::is_shell_noise_window(&w) && !title.is_empty() {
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
    let trimmed_prompt = user_prompt.trim();
    let trimmed_reply = reply.trim();
    if trimmed_prompt.is_empty() && trimmed_reply.is_empty() && actions.is_empty() {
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
    let _ = app.emit_to("main", "gliderun://session-updated", ());
}

fn clear_hud_overlay(app: &tauri::AppHandle) {
    hide_hud_window(app);
}

fn emit_overlay(app: &tauri::AppHandle, text: String, pos: Option<(i32, i32)>) {
    let Ok(win) = ensure_overlay_window(app) else {
        return;
    };
    if let Some((x, y)) = pos {
        let target_x = x.saturating_sub(10);
        let target_y = y.saturating_sub(10);
        let (cx, cy) = match win.current_monitor().ok().flatten() {
            Some(mon) => {
                let mpos = mon.position();
                let msize = mon.size();
                let max_x = mpos
                    .x
                    .saturating_add(msize.width.saturating_sub(1).min(i32::MAX as u32) as i32);
                let max_y = mpos
                    .y
                    .saturating_add(msize.height.saturating_sub(1).min(i32::MAX as u32) as i32);
                (target_x.clamp(mpos.x, max_x), target_y.clamp(mpos.y, max_y))
            }
            None => (target_x.max(0), target_y.max(0)),
        };
        let _ = win.set_position(Position::Physical(PhysicalPosition::new(cx, cy)));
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
    let _ = app.emit_to("overlay", "gliderun://overlay", payload);
    if let Some(epoch_state) = app.try_state::<OverlayEpoch>() {
        let epoch = epoch_state.0.fetch_add(1, Ordering::Relaxed) + 1;
        let app_handle = app.clone();
        tauri::async_runtime::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(4500)).await;
            if let Some(state) = app_handle.try_state::<OverlayEpoch>()
                && state.0.load(Ordering::Relaxed) == epoch
            {
                hide_overlay_window(&app_handle);
            }
        });
    }
}

fn hide_overlay(app: &tauri::AppHandle) {
    hide_overlay_window(app);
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
fn respond_confirm(
    app: tauri::AppHandle,
    supervisor: State<'_, SharedTaskSupervisor>,
    id: String,
    decision: ConfirmDecision,
) {
    clear_annotations_inner(&app);
    supervisor.0.respond_confirm(&id, decision);
    if let Some(eng_state) = app.try_state::<SharedEngagement>() {
        let now = std::time::Instant::now();
        let snap = {
            let mut guard = eng_state.0.lock().unwrap_or_else(|p| p.into_inner());
            let before = guard.phase();
            guard.on_reply_submitted();
            if guard.phase() != before {
                Some(engagement_snapshot_at(&guard, now))
            } else {
                None
            }
        };
        if let Some((ui_state, remaining_ms)) = snap {
            emit_engagement_state(&app, ui_state, remaining_ms);
        }
    }
}

#[tauri::command]
fn respond_ask_user(
    app: tauri::AppHandle,
    supervisor: State<'_, SharedTaskSupervisor>,
    id: String,
    kind: String,
    text: Option<String>,
) -> Result<(), String> {
    let reply = match kind.as_str() {
        "reply" => gliderun_core::AskUserReply::Reply {
            text: text.unwrap_or_default(),
        },
        "resume" => gliderun_core::AskUserReply::ResumedAfterManualAction,
        _ => gliderun_core::AskUserReply::Cancel,
    };
    supervisor.0.respond_ask_user(&id, reply);
    if let Some(eng_state) = app.try_state::<SharedEngagement>() {
        let now = std::time::Instant::now();
        let snap = {
            let mut guard = eng_state.0.lock().unwrap_or_else(|p| p.into_inner());
            let before = guard.phase();
            guard.on_reply_submitted();
            if guard.phase() != before {
                Some(engagement_snapshot_at(&guard, now))
            } else {
                None
            }
        };
        if let Some((ui_state, remaining_ms)) = snap {
            emit_engagement_state(&app, ui_state, remaining_ms);
        }
    }
    Ok(())
}

fn stop_run_inner(app: &tauri::AppHandle, supervisor: &SharedTaskSupervisor) {
    cancel_active_tts(app);
    supervisor.0.cancel(None);
    if let Some(spec) = app.try_state::<SharedSpeculationController>() {
        spec.clear_ledger();
    }
    if let Some(live_state) = app.try_state::<LiveSessionState>() {
        let state = Arc::clone(&live_state.0);
        let app_handle = app.clone();
        tauri::async_runtime::spawn(async move {
            let handle = state.lock().await.take();
            if let Some(handle) = handle {
                let _ = handle.session.close().await;
                handle.reader.abort();
                if let Some(ft) = handle.frame_task {
                    ft.abort();
                }
                let _ = app_handle.emit(
                    "gliderun://live-event",
                    gliderun_core::LiveEvent::Closed {
                        reason: "stopped by user".to_string(),
                    },
                );
            }
        });
    }
    hide_overlay(app);
}

fn open_settings_inner(app: &tauri::AppHandle) {
    if let Ok(win) = ensure_settings_window(app) {
        // Hide main cleanly so it never fights settings or native OS dialogs.
        if let Some(main) = app.get_webview_window("main") {
            let _ = main.hide();
        }
        let _ = win.show();
        let _ = win.set_focus();
    }
}

fn open_settings_at_tab(app: &tauri::AppHandle, tab: &str) -> Result<(), String> {
    if let Some(win) = app.get_webview_window("settings") {
        if let Some(pending) = app.try_state::<PendingSettingsTab>()
            && let Ok(mut guard) = pending.0.lock()
        {
            *guard = None;
        }
        if let Some(main) = app.get_webview_window("main") {
            let _ = main.hide();
        }
        let _ = win.show();
        let _ = win.set_focus();
        let _ = app.emit_to("settings", "gliderun://open-settings-tab", tab.to_string());
    } else {
        if let Some(pending) = app.try_state::<PendingSettingsTab>()
            && let Ok(mut guard) = pending.0.lock()
        {
            *guard = Some(tab.to_string());
        }
        open_settings_inner(app);
    }
    Ok(())
}

#[tauri::command]
fn take_pending_settings_tab(state: State<'_, PendingSettingsTab>) -> Option<String> {
    state.0.lock().ok().and_then(|mut g| g.take())
}

#[tauri::command]
fn get_boot_id(state: tauri::State<'_, AppBootId>) -> String {
    state.0.clone()
}

#[tauri::command]
async fn open_settings_tab(app: tauri::AppHandle, tab: String) -> Result<(), String> {
    open_settings_at_tab(&app, &tab)
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
async fn set_active_capture_scope(
    app: tauri::AppHandle,
    backend: State<'_, SharedBackend>,
    scope_state: State<'_, ActiveExecutionScope>,
    capture_kind: Option<String>,
    monitor_id: Option<String>,
    monitor_ids: Option<Vec<String>>,
    target_window_id: Option<String>,
    target_window_ids: Option<Vec<String>>,
    allow_focus_fallback: Option<bool>,
) -> Result<(), String> {
    let (norm_monitor_id, norm_monitor_ids, norm_window_id, norm_window_ids) =
        match capture_kind.as_deref() {
            Some("auto") => (None, None, None, None),
            Some("all_monitors") => (Some("__all__".to_string()), None, None, None),
            Some("monitor") | Some("monitors") => (monitor_id, monitor_ids, None, None),
            Some("window") | Some("windows") => (None, None, target_window_id, target_window_ids),
            _ => (monitor_id, monitor_ids, target_window_id, target_window_ids),
        };
    let b = backend
        .0
        .as_ref()
        .ok_or_else(|| "backend unavailable".to_string())?
        .as_ref();
    let (resolved_scope, _) = resolve_desktop_execution_scope(
        &app,
        &scope_state,
        b,
        norm_monitor_id,
        norm_monitor_ids,
        norm_window_id,
        norm_window_ids,
        allow_focus_fallback.unwrap_or(false),
    )
    .await?;
    if let Ok(mut guard) = scope_state.0.write() {
        *guard = resolved_scope;
    }
    Ok(())
}

fn set_tray_mode_checked(app: &tauri::AppHandle, mode: &str) {
    if let Some(items) = app.try_state::<TrayModeItems>()
        && let Ok(guard) = items.0.lock()
    {
        for (k, item) in guard.iter() {
            let _ = item.set_checked(*k == mode);
        }
    }
}

#[tauri::command]
fn sync_tray_mode(app: tauri::AppHandle, mode: String) {
    set_tray_mode_checked(&app, &mode);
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
    supervisor: State<'_, SharedTaskSupervisor>,
) -> Result<(), String> {
    stop_run_inner(&app, &supervisor);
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
    _description: &str,
    mode: ExecutionMode,
) -> Result<String, String> {
    let mutates = matches!(
        action,
        Action::Click { .. }
            | Action::Drag { .. }
            | Action::Scroll { .. }
            | Action::TypeText { .. }
            | Action::Hotkey { .. }
            | Action::A11yInvoke { .. }
            | Action::A11ySetValue { .. }
            | Action::OpenTarget { .. }
    );
    if mode == ExecutionMode::Guide && mutates {
        return Err("Guide mode is read-only; desktop mutation refused".into());
    }
    let injects_input = matches!(
        action,
        Action::Click { .. }
            | Action::Drag { .. }
            | Action::Scroll { .. }
            | Action::TypeText { .. }
            | Action::Hotkey { .. }
    );
    if (injects_input || matches!(action, Action::OpenTarget { .. }))
        && let Ok(Some(active)) = gliderun_core::ScreenCapture::active_window(backend).await
        && is_gliderun_window(&active)
    {
        if let Some(target) = app
            .try_state::<LastTargetWindow>()
            .and_then(|s| s.0.lock().ok().and_then(|g| g.clone()))
        {
            let _ = WindowManager::focus_window(backend, &target).await;
            tokio::time::sleep(std::time::Duration::from_millis(80)).await;
        }
        if injects_input
            && let Ok(Some(still_active)) =
                gliderun_core::ScreenCapture::active_window(backend).await
            && is_gliderun_window(&still_active)
        {
            return Err(
                "refused to send live input to GlideRun's own window — focus a target app first"
                    .into(),
            );
        }
    }
    match action {
        Action::Click {
            x,
            y,
            button,
            double,
            ..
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
            Ok(res.output)
        }
        Action::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
            button,
            duration_ms,
            ..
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
        Action::Scroll { x, y, clicks, .. } => {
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
        Action::Annotate {
            shape, x, y, label, ..
        } => {
            emit_annotation_for_action(app, Some(backend), action).await;
            Ok(format!(
                "annotation displayed: {shape:?} at ({x}, {y}){}",
                label
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|l| format!(" \"{l}\""))
                    .unwrap_or_default()
            ))
        }
        Action::ClearAnnotations => {
            clear_annotations_inner(app);
            Ok("annotations cleared".to_string())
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

fn reset_scope_to_auto_and_emit(app: &tauri::AppHandle, scope_state: &ActiveExecutionScope) {
    if let Ok(mut guard) = scope_state.0.write() {
        *guard = gliderun_core::ExecutionScope::FullDesktop;
    }
    let _ = app.emit(
        "gliderun://capture-scope-reset",
        serde_json::json!({
            "kind": "auto",
            "reason": "pinned_window_closed",
        }),
    );
}

#[allow(clippy::too_many_arguments)]
async fn resolve_desktop_execution_scope(
    app: &tauri::AppHandle,
    scope_state: &ActiveExecutionScope,
    backend: &DesktopBackend,
    monitor_id: Option<String>,
    monitor_ids: Option<Vec<String>>,
    window_id: Option<String>,
    window_ids: Option<Vec<String>>,
    allow_focus_fallback: bool,
) -> Result<(gliderun_core::ExecutionScope, Option<String>), String> {
    let win_list: Vec<String> = window_ids
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if win_list.len() >= 2 {
        let all_windows = gliderun_core::WindowManager::list_windows(backend)
            .await
            .map_err(|e| e.to_string())?;
        let resolved: Vec<gliderun_core::runner::PinnedWindowTarget> = win_list
            .iter()
            .filter_map(|id| {
                all_windows
                    .iter()
                    .find(|w| {
                        w.window_id
                            .as_deref()
                            .is_some_and(|wid| gliderun_core::window_id_matches(wid, id))
                    })
                    .and_then(|w| {
                        Some(gliderun_core::runner::PinnedWindowTarget {
                            window_id: w.window_id.clone()?,
                            pid: w.pid.unwrap_or(0),
                            process_start_time_ms: w.process_start_time_ms,
                        })
                    })
            })
            .collect();
        if resolved.len() >= 2 {
            return Ok((
                gliderun_core::ExecutionScope::Windows {
                    windows: resolved,
                    allow_focus_fallback,
                },
                None,
            ));
        }
        if let Some(only) = resolved.into_iter().next() {
            let scope = gliderun_core::resolve_background_window_scope(
                backend,
                &only.window_id,
                allow_focus_fallback,
            )
            .await
            .map_err(|err| err.to_string())?;
            return Ok(gliderun_core::normalize_scope_and_monitor(
                scope, monitor_id,
            ));
        }
        reset_scope_to_auto_and_emit(app, scope_state);
        return Err(
            "Pinned window was closed — capture target reset to Auto. Send again to run on Auto."
                .to_string(),
        );
    }
    let single_win = win_list.into_iter().next().or_else(|| {
        window_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    });
    if let Some(win_id) = single_win {
        let all_windows = gliderun_core::WindowManager::list_windows(backend)
            .await
            .map_err(|e| e.to_string())?;
        let exists = all_windows.iter().any(|w| {
            w.window_id
                .as_deref()
                .is_some_and(|wid| gliderun_core::window_id_matches(wid, &win_id))
        });
        if !exists {
            reset_scope_to_auto_and_emit(app, scope_state);
            return Err(
                "Pinned window was closed — capture target reset to Auto. Send again to run on Auto."
                    .to_string(),
            );
        }
        let scope =
            gliderun_core::resolve_background_window_scope(backend, &win_id, allow_focus_fallback)
                .await
                .map_err(|err| err.to_string())?;
        return Ok(gliderun_core::normalize_scope_and_monitor(
            scope, monitor_id,
        ));
    }

    let mon_list: Vec<String> = monitor_ids
        .unwrap_or_default()
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if mon_list.len() >= 2 {
        let all_monitors = gliderun_core::ScreenCapture::list_monitors(backend)
            .await
            .unwrap_or_default();
        let covers_all = !all_monitors.is_empty()
            && all_monitors
                .iter()
                .all(|m| mon_list.iter().any(|id| id == &m.id));
        let scope = if covers_all {
            gliderun_core::ExecutionScope::AllMonitors
        } else {
            gliderun_core::ExecutionScope::Monitors {
                monitor_ids: mon_list,
            }
        };
        return Ok((scope, None));
    }
    let single_mon = mon_list.into_iter().next().or(monitor_id);
    Ok(gliderun_core::normalize_scope_and_monitor(
        gliderun_core::ExecutionScope::FullDesktop,
        single_mon,
    ))
}

#[allow(clippy::too_many_arguments)]
#[tauri::command]
async fn start_live_session(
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
    let desktop_lease = supervisor.0.desktop_lease().clone();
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
    let recent_copy_window: Arc<std::sync::Mutex<Option<String>>> =
        Arc::new(std::sync::Mutex::new(None));
    let recent_typed_in_shell = Arc::new(std::sync::Mutex::new(String::new()));
    let reader_last_transcript = Arc::clone(&last_transcript);
    let reader_live_actions_buf = Arc::clone(&live_actions_buf);
    let worker_live_actions_buf = Arc::clone(&live_actions_buf);
    let worker_recent_copy_window = Arc::clone(&recent_copy_window);
    let worker_recent_typed_in_shell = Arc::clone(&recent_typed_in_shell);
    let worker_app = app.clone();
    let worker_session = Arc::clone(&session_clone);
    let (action_tx, mut action_rx) = tokio::sync::mpsc::channel::<LiveActionJob>(16);

    emit_hud_overlay(&app, "Listening", "");
    let action_worker = tokio::spawn(async move {
        let approve_all = false;
        let semantic_judge = gliderun_core::HeuristicSemanticSafetyJudge;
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
            let desktop_lease_guard = if job.actions.is_empty() {
                None
            } else {
                Some(desktop_lease.acquire_owned().await)
            };
            if job.batch_cancel.is_cancelled()
                || worker_generation_id.load(Ordering::Acquire) != job.batch_gen
            {
                drop(desktop_lease_guard);
                if let Ok(mut slot) = worker_active_cancel.lock()
                    && slot.as_ref().is_some_and(|(g, _)| *g == job.batch_gen)
                {
                    slot.take();
                }
                continue;
            }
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
                            match action {
                                Action::Click {
                                    x,
                                    y,
                                    button,
                                    double,
                                    ..
                                } => {
                                    let (dx, dy) = layout
                                        .composite_px_to_desktop_input(f64::from(x), f64::from(y));
                                    Action::Click {
                                        x: dx,
                                        y: dy,
                                        button,
                                        double,
                                        surface: None,
                                    }
                                }
                                Action::Drag {
                                    from_x,
                                    from_y,
                                    to_x,
                                    to_y,
                                    button,
                                    duration_ms,
                                    ..
                                } => {
                                    let (fx, fy) = layout.composite_px_to_desktop_input(
                                        f64::from(from_x),
                                        f64::from(from_y),
                                    );
                                    let (tx, ty) = layout.composite_px_to_desktop_input(
                                        f64::from(to_x),
                                        f64::from(to_y),
                                    );
                                    Action::Drag {
                                        from_x: fx,
                                        from_y: fy,
                                        to_x: tx,
                                        to_y: ty,
                                        button,
                                        duration_ms,
                                        from_surface: None,
                                        to_surface: None,
                                    }
                                }
                                Action::Scroll { x, y, clicks, .. } => {
                                    let (sx, sy) = layout
                                        .composite_px_to_desktop_input(f64::from(x), f64::from(y));
                                    Action::Scroll {
                                        x: sx,
                                        y: sy,
                                        clicks,
                                        surface: None,
                                    }
                                }
                                a @ Action::Annotate { .. } => {
                                    layout.composite_annotate_to_desktop_input(&a)
                                }
                                other => other,
                            }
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
                let recent_copy_snapshot = worker_recent_copy_window
                    .lock()
                    .ok()
                    .and_then(|g| g.clone());
                let recent_typed_snapshot = worker_recent_typed_in_shell
                    .lock()
                    .ok()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let safety_ctx = gliderun_core::SafetyContext {
                    prompt_context: &job.prompt_context,
                    user_clarifications: &[],
                    target: target.as_ref(),
                    active_window_title: active_window.as_ref().map(|w| w.title.as_str()),
                    active_window_app: active_window.as_ref().and_then(|w| w.app_name.as_deref()),
                    modal_detected: modal_present,
                    recent_copy_window: recent_copy_snapshot.as_deref(),
                    recent_typed_in_shell: (!recent_typed_snapshot.is_empty())
                        .then_some(recent_typed_snapshot.as_str()),
                    trust_policy: worker_app
                        .try_state::<CachedTrustPolicy>()
                        .and_then(|c| c.0.read().ok().map(|g| g.clone()))
                        .unwrap_or_else(gliderun_core::TrustPolicy::load_default),
                    execution_mode: mode,
                };
                let mut safety = gliderun_core::evaluate_action_with_context(&action, &safety_ctx);
                if safety.risk == gliderun_core::RiskLevel::Safe
                    && gliderun_core::needs_semantic_review(&action, &safety_ctx)
                    && let gliderun_core::SemanticJudgeVerdict::ConfirmStrict { reason } =
                        gliderun_core::SemanticSafetyJudge::judge(
                            &semantic_judge,
                            &action,
                            &safety_ctx,
                        )
                        .await
                {
                    safety.risk = gliderun_core::RiskLevel::ConfirmStrict;
                    safety.reason = reason;
                }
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
                        let copied_from = active_window
                            .as_ref()
                            .map(|w| match w.app_name.as_deref().filter(|s| !s.is_empty()) {
                                Some(app) if !w.title.is_empty() => format!("{app}:{}", w.title),
                                Some(app) => app.to_owned(),
                                None => w.title.clone(),
                            })
                            .or_else(|| Some("unknown".to_string()));
                        if let Ok(mut guard) = worker_recent_copy_window.lock() {
                            *guard = copied_from;
                        }
                    }
                }
                let desc = gliderun_core::state::format_action_human(&action, target.as_ref());
                let step_idx = worker_live_actions_buf
                    .lock()
                    .ok()
                    .map(|g| g.len() + 1)
                    .unwrap_or(1);
                let now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
                    .unwrap_or(0);
                record_live_trace_event(
                    &worker_app,
                    gliderun_core::TraceEvent::ActionPlanned {
                        turn: 1,
                        step: step_idx,
                        dsl: desc.clone(),
                        timestamp_ms: now_ms,
                    },
                );
                record_live_trace_event(
                    &worker_app,
                    gliderun_core::TraceEvent::GuardianChecked {
                        turn: 1,
                        step: step_idx,
                        dsl: desc.clone(),
                        risk: safety.risk,
                        reason: safety.reason.clone(),
                        target_summary: target.as_ref().map(gliderun_core::TargetInfo::summary),
                        timestamp_ms: now_ms,
                    },
                );
                let allowed = match safety.risk {
                    gliderun_core::RiskLevel::Blocked => false,
                    gliderun_core::RiskLevel::Confirm | gliderun_core::RiskLevel::ConfirmStrict => {
                        let is_strict = safety.risk == gliderun_core::RiskLevel::ConfirmStrict;
                        if approve_all && !is_strict {
                            true
                        } else {
                            // Live mode permits non-strict confirm actions; strict/confirm mode fails closed.
                            mode == ExecutionMode::Live && !is_strict
                        }
                    }
                    gliderun_core::RiskLevel::Safe => true,
                };
                if !allowed {
                    let notice = match safety.risk {
                        gliderun_core::RiskLevel::Confirm => format!(
                            "Blocked: {} — switch execution mode to Live, or run this from the Pill to confirm.",
                            action.describe()
                        ),
                        gliderun_core::RiskLevel::ConfirmStrict
                        | gliderun_core::RiskLevel::Blocked => {
                            if safety.block_kind
                                == Some(gliderun_core::SafetyBlockKind::GuideMutationForbidden)
                            {
                                format!(
                                    "Blocked in Guide mode: {} — use annotate or clear_annotations instead.",
                                    action.describe()
                                )
                            } else {
                                format!(
                                    "Blocked (high risk): {} — cannot run autonomously in Live voice; run from the Pill to review and confirm.",
                                    action.describe()
                                )
                            }
                        }
                        gliderun_core::RiskLevel::Safe => continue,
                    };
                    emit_hud_overlay(&worker_app, "Blocked", notice.clone());
                    let _ = worker_app.emit(
                        "gliderun://live-event",
                        serde_json::json!({
                            "type": "notice",
                            "kind": "notice",
                            "text": notice,
                        }),
                    );
                    continue;
                }
                emit_hud_overlay(&worker_app, "Working…", "");
                let exec_t0 = std::time::Instant::now();
                let (executed, output) = if mode == ExecutionMode::DryRun {
                    (false, "preview only".to_string())
                } else {
                    match execute_live_action(&worker_app, &backend_reader, &action, &desc, mode)
                        .await
                    {
                        Ok(out) => (true, out),
                        Err(err) => (false, format!("error: {err}")),
                    }
                };
                tool_results.push(serde_json::json!({
                    "action": desc,
                    "ok": executed,
                    "output": output,
                }));
                let exec_latency_ms =
                    u64::try_from(exec_t0.elapsed().as_millis()).unwrap_or(u64::MAX);
                let exec_now_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
                    .unwrap_or(0);
                record_live_trace_event(
                    &worker_app,
                    gliderun_core::TraceEvent::ActionExecuted {
                        turn: 1,
                        step: step_idx,
                        dsl: desc.clone(),
                        outcome: if executed {
                            gliderun_core::state::StepOutcomeKind::Succeeded
                        } else {
                            gliderun_core::state::StepOutcomeKind::Blocked
                        },
                        patch_changed: None,
                        patch_delta: None,
                        latency_ms: exec_latency_ms,
                        timestamp_ms: exec_now_ms,
                    },
                );
                if executed {
                    if let Ok(mut guard) = worker_live_actions_buf.lock() {
                        guard.push(gliderun_core::session::describe_action_redacted(&action));
                    }
                    if gliderun_core::safety::is_terminal_window(&gliderun_core::SafetyContext {
                        active_window_title: active_window.as_ref().map(|w| w.title.as_str()),
                        active_window_app: active_window
                            .as_ref()
                            .and_then(|w| w.app_name.as_deref()),
                        ..gliderun_core::SafetyContext::default()
                    }) && let Ok(mut typed) = worker_recent_typed_in_shell.lock()
                    {
                        match &action {
                            Action::TypeText { text, press_enter } => {
                                typed.push_str(text);
                                if *press_enter {
                                    typed.push('\n');
                                }
                                truncate_tail_chars(&mut typed, 256);
                            }
                            Action::A11ySetValue { text, .. } => {
                                typed.push_str(text);
                                truncate_tail_chars(&mut typed, 256);
                            }
                            _ => {}
                        }
                    }
                }
                approved.push(action);
            }
            // Release desktop lease before awaiting network tool_result backpressure.
            drop(desktop_lease_guard);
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
async fn send_live_audio(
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

#[tauri::command]
async fn clear_overlay(app: tauri::AppHandle) {
    hide_overlay(&app);
}

#[tauri::command]
async fn clear_annotations(app: tauri::AppHandle) {
    clear_annotations_inner(&app);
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
fn get_providers_config() -> Result<ProvidersConfig, String> {
    load_providers_config(None)
        .map(|opt| opt.unwrap_or_default())
        .map_err(|err| err.to_string())
}

#[tauri::command]
fn get_provider_config(id: String) -> Result<serde_json::Value, String> {
    let detail = gliderun_core::config_ops::get_provider_config_detail(&id)
        .map_err(|err| err.to_string())?;
    serde_json::to_value(detail).map_err(|err| err.to_string())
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
fn delete_provider_config(warm: State<'_, WarmRegistries>, id: String) -> Result<String, String> {
    let deleted_id =
        gliderun_core::config_ops::delete_provider_config(&id).map_err(|err| err.to_string())?;
    warm.reload_planners()?;
    Ok(deleted_id)
}

#[tauri::command]
fn set_provider_disabled(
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

fn parse_thinking_level(raw: &str) -> Result<Option<gliderun_core::ThinkingLevel>, String> {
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
fn get_model_thinking(provider: String, model: String) -> Result<Option<String>, String> {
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
fn set_model_thinking(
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
fn save_credential_cmd(env_name: String, secret: String) -> Result<(), String> {
    gliderun_core::config_ops::set_or_clear_credential(&env_name, &secret)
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
async fn list_provider_models(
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
async fn install_whisper_models(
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
async fn select_whisper_model(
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
async fn list_windows(
    backend: State<'_, SharedBackend>,
) -> Result<Vec<gliderun_core::WindowInfo>, String> {
    use gliderun_core::WindowManager;
    let Some(backend) = &backend.0 else {
        return Err("desktop backend unavailable".into());
    };
    backend.list_windows().await.map_err(|err| err.to_string())
}

#[derive(Debug, Serialize)]
struct CaptureMonitorTarget {
    id: String,
    name: String,
    is_primary: bool,
    width: u32,
    height: u32,
    scale_factor: f32,
}

#[derive(Debug, Serialize)]
struct CaptureWindowTarget {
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
struct CaptureTargetsResponse {
    monitors: Vec<CaptureMonitorTarget>,
    windows: Vec<CaptureWindowTarget>,
}

#[derive(Debug, Serialize)]
struct CapturePreviewResponse {
    data_url: Option<String>,
    hidden_reason: Option<String>,
    width: u32,
    height: u32,
    masked: bool,
}

fn unavailable_preview(reason: &str) -> CapturePreviewResponse {
    CapturePreviewResponse {
        data_url: None,
        hidden_reason: Some(reason.to_string()),
        width: 0,
        height: 0,
        masked: false,
    }
}

fn hidden_preview() -> CapturePreviewResponse {
    CapturePreviewResponse {
        data_url: None,
        hidden_reason: Some("Preview hidden (protected/sensitive window)".to_string()),
        width: 0,
        height: 0,
        masked: true,
    }
}

#[tauri::command]
async fn list_capture_targets(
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

async fn probe_foreground_a11y_for_preview(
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
async fn capture_target_preview(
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
fn reset_session(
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
async fn open_releases_page(url: Option<String>) -> Result<(), String> {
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
fn take_pending_open_updates(state: State<'_, PendingOpenUpdates>) -> bool {
    state.0.swap(false, Ordering::AcqRel)
}

#[tauri::command]
fn resize_pill(app: tauri::AppHandle, width: u32, height: u32) -> Result<(), String> {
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
fn spawn_session_trace_capture(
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

fn record_live_trace_event(app: &tauri::AppHandle, ev: gliderun_core::TraceEvent) {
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
async fn run_prompt_inner(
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
    let fallback_provider = runtime_cfg
        .execution
        .fallback_provider
        .as_deref()
        .and_then(|s| {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return None;
            }
            match gliderun_core::ProviderSpec::parse(trimmed) {
                Ok(parsed) => Some(parsed),
                Err(err) => {
                    eprintln!(
                        "gliderun-desktop: ignoring invalid fallback_provider {trimmed:?}: {err}"
                    );
                    None
                }
            }
        });
    let run_spec = gliderun_core::RunSpec {
        prompt,
        source,
        kind: gliderun_core::TaskKind::ComputerUse,
        mode,
        provider: spec,
        backend_kind,
        scope: scope.clone(),
        config: gliderun_core::RunConfig {
            max_turns: runtime_cfg.execution.max_turns,
            monitor_id,
            scope,
            system1: runtime_cfg.system1,
            system1_provider: runtime_cfg.execution.system1_provider.clone(),
            fallback_provider,
            model_thinking_override,
            progressive_perception: runtime_cfg.execution.progressive_perception
                && !matches!(
                    runtime_cfg.execution.routing_profile,
                    gliderun_core::RoutingProfile::Cloud
                ),
            action_speed: action_speed.unwrap_or(runtime_cfg.execution.speed),
            cdp: runtime_cfg.cdp,
            privacy: runtime_cfg.privacy,
            all_displays_mode: runtime_cfg.execution.all_displays_mode,
            preferred_languages: runtime_cfg.voice.preferred_languages,
            response_language_policy: runtime_cfg.voice.response_language_policy,
            ..Default::default()
        },
        trust_policy: Some(
            app.try_state::<CachedTrustPolicy>()
                .and_then(|s| s.0.read().ok().map(|g| g.clone()))
                .unwrap_or_else(gliderun_core::TrustPolicy::load_default),
        ),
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
async fn run_prompt(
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
async fn run_audio(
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
struct SpeakReplyPayload {
    wav_base64: String,
    speed_applied: bool,
    engine: String,
}

#[derive(Debug, Clone, serde::Serialize)]
struct SpeakStreamPayload {
    sample_rate: u32,
    speed_applied: bool,
    engine: String,
}

#[tauri::command]
async fn speak_reply(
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
async fn speak_reply_stream(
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
fn cancel_tts_stream(app: tauri::AppHandle) {
    cancel_active_tts(&app);
}

#[tauri::command]
async fn tts_voices(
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
async fn tts_status() -> Result<gliderun_core::TtsStatus, String> {
    Ok(gliderun_core::tts_status())
}

#[tauri::command]
async fn install_tts_models(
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
async fn transcribe_wav_bytes_inner(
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

const VOICE_WAKE_WORDS: &[&str] = &[
    "hey gliderun",
    "hi gliderun",
    "gliderun",
    "hey glide",
    "hey computer",
    "computer",
];

#[derive(Serialize)]
struct TranscribedVoice {
    text: String,
    wake_word_addressed: bool,
}

fn evaluate_and_emit_engagement(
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
async fn transcribe_audio_bytes(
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
async fn run_audio_bytes(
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

struct CachedTrustPolicy(std::sync::RwLock<gliderun_core::TrustPolicy>);

#[tauri::command]
async fn get_runtime_config() -> Result<gliderun_core::RuntimeConfig, String> {
    gliderun_core::load_runtime_config(None)
        .map(|o| o.unwrap_or_default())
        .map_err(|e| e.to_string())
}

static RUNTIME_CONFIG_SAVE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

async fn persist_whisper_model_pref(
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
async fn save_runtime_config(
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
fn get_trust_policy(
    cached: State<'_, CachedTrustPolicy>,
) -> Result<gliderun_core::TrustPolicy, String> {
    Ok(cached
        .0
        .read()
        .map(|g| g.clone())
        .unwrap_or_else(|_| gliderun_core::TrustPolicy::load_default()))
}

#[tauri::command]
fn save_trust_policy(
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
fn get_conversation_history(
    session: State<'_, SharedSession>,
) -> Result<Vec<gliderun_core::ConversationTurn>, String> {
    Ok(session
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .turns_snapshot())
}

#[derive(Clone)]
struct SessionTraceState {
    events: Arc<std::sync::Mutex<std::collections::VecDeque<gliderun_core::TraceEvent>>>,
    jsonl_path: Arc<std::sync::Mutex<std::path::PathBuf>>,
    pub write_lock: Arc<std::sync::Mutex<()>>,
    rotation_seq: Arc<AtomicU64>,
    trace_bus: gliderun_core::TraceBus,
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

    fn rotate(&self, reason: &str) -> std::path::PathBuf {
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

fn voice_turn_action_to_json(action: Option<gliderun_core::VoiceTurnAction>) -> serde_json::Value {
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
fn smart_turn_status() -> gliderun_core::SmartTurnStatus {
    gliderun_core::smart_turn_status()
}

#[tauri::command]
async fn install_smart_turn(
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
async fn prewarm_voice(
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
async fn push_voice_pcm(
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
                                window_id: None,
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
                        } else if let Some(sup) = app_handle.try_state::<SharedTaskSupervisor>()
                            && matches!(
                                sup.0.try_execute_speculative_action(action.clone()).await,
                                Ok(true)
                            )
                        {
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
async fn poll_voice_turn_timeout(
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
fn reset_voice_engagement(app: tauri::AppHandle, engagement: State<'_, SharedEngagement>) {
    let now = std::time::Instant::now();
    let snap = {
        let mut guard = engagement.0.lock().unwrap_or_else(|p| p.into_inner());
        guard.reset_to_standby();
        engagement_snapshot_at(&guard, now)
    };
    emit_engagement_state(&app, snap.0, snap.1);
}

#[tauri::command]
async fn set_smart_turn_enabled(
    enabled: bool,
    pipeline: State<'_, SharedVoicePipeline>,
) -> Result<(), String> {
    let mut guard = pipeline.0.lock().await;
    guard.set_smart_turn_enabled(enabled);
    Ok(())
}

static VOICE_OUTPUT_STATE_SEQ: AtomicU64 = AtomicU64::new(0);

#[tauri::command]
async fn set_voice_output_state(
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
async fn set_voice_listen_mode(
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
fn record_voice_trace(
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

#[tauri::command]
fn export_session_log(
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
async fn show_pill_context_menu(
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
async fn show_mode_menu(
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
async fn show_edit_context_menu(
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
async fn show_copy_context_menu(window: tauri::WebviewWindow) -> Result<(), String> {
    let copy = PredefinedMenuItem::copy(&window, None).map_err(|e| e.to_string())?;
    let menu = MenuBuilder::new(&window)
        .item(&copy)
        .build()
        .map_err(|e| e.to_string())?;
    window.popup_menu(&menu).map_err(|e| e.to_string())
}

#[derive(Serialize)]
struct SessionLogSummary {
    id: String,
    filename: String,
    path: String,
    started_at_ms: u64,
    event_count: usize,
    first_prompt: String,
    outcome: String,
    is_live: bool,
}

fn summarize_trace_events(events: &[gliderun_core::TraceEvent]) -> (u64, String, String) {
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

fn read_trace_file_events(path: &std::path::Path) -> Vec<gliderun_core::TraceEvent> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    raw.lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str::<gliderun_core::TraceEvent>(l).ok())
        .collect()
}

fn resolve_session_events(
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

fn validate_trace_log_id(id: &str) -> Result<(), String> {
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

fn format_events_by_format(events: &[gliderun_core::TraceEvent], format: &str) -> String {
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

fn validate_dest_path(dest_path: &str) -> Result<std::path::PathBuf, String> {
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
async fn list_session_logs(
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
async fn read_session_log(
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
async fn save_session_log_to_path(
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
async fn export_all_session_logs_to_path(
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
async fn delete_session_log(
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
async fn clear_all_session_logs(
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
fn get_hide_from_capture(state: State<'_, HideFromCapture>) -> bool {
    state.0.load(Ordering::Relaxed)
}

#[tauri::command]
fn set_hide_from_capture(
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
            ),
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
            annotations_ready,
            annotations_empty,
            doctor,
            providers,
            prewarm_provider,
            voice_engines,
            live_providers,
            list_monitors,
            list_windows,
            list_capture_targets,
            capture_target_preview,
            run_prompt,
            run_audio,
            run_audio_bytes,
            transcribe_audio_bytes,
            get_runtime_config,
            save_runtime_config,
            get_trust_policy,
            save_trust_policy,
            get_conversation_history,
            speak_reply,
            speak_reply_stream,
            cancel_tts_stream,
            tts_voices,
            tts_status,
            install_tts_models,
            start_live_session,
            send_live_audio,
            stop_live_session,
            respond_confirm,
            respond_ask_user,
            stop_run,
            clear_overlay,
            clear_annotations,
            open_settings,
            open_settings_tab,
            get_boot_id,
            set_active_capture_scope,
            show_mode_menu,
            take_pending_settings_tab,
            sync_tray_mode,
            close_settings,
            resize_pill,
            set_pill_collapsed,
            set_hud_captions_enabled,
            reset_session,
            session_turn_count,
            get_providers_config,
            get_provider_config,
            save_provider_config,
            delete_provider_config,
            set_provider_disabled,
            get_model_thinking,
            set_model_thinking,
            save_voice_provider,
            save_credential_cmd,
            test_provider,
            list_provider_models,
            open_permission_settings,
            open_releases_page,
            take_pending_open_updates,
            install_ocr_models,
            install_vad_model,
            install_whisper_models,
            select_whisper_model,
            smart_turn_status,
            install_smart_turn,
            prewarm_voice,
            push_voice_pcm,
            poll_voice_turn_timeout,
            set_smart_turn_enabled,
            set_voice_output_state,
            reset_voice_engagement,
            set_voice_listen_mode,
            record_voice_trace,
            get_autostart,
            set_autostart,
            get_hide_from_capture,
            set_hide_from_capture,
            app_version,
            check_update,
            install_update,
            export_session_log,
            show_pill_context_menu,
            show_edit_context_menu,
            show_copy_context_menu,
            list_session_logs,
            read_session_log,
            save_session_log_to_path,
            export_all_session_logs_to_path,
            delete_session_log,
            clear_all_session_logs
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

fn generate_random_hex_token() -> String {
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let mut buf = [0u8; 32];
            if f.read_exact(&mut buf).is_ok() {
                return buf.iter().map(|b| format!("{b:02x}")).collect();
            }
        }
    }
    format!(
        "{:x}{:x}",
        uuid::Uuid::new_v4().as_simple(),
        uuid::Uuid::new_v4().as_simple()
    )
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn truncate_tail_chars(buf: &mut String, max_chars: usize) {
    let count = buf.chars().count();
    if count > max_chars {
        let drop_chars = count - max_chars;
        if let Some((idx, _)) = buf.char_indices().nth(drop_chars) {
            buf.drain(..idx);
        }
    }
}

fn ui_bridge_token_path() -> std::path::PathBuf {
    #[cfg(unix)]
    if let Some(runtime_dir) = std::env::var_os("XDG_RUNTIME_DIR")
        && !runtime_dir.is_empty()
    {
        let dir = std::path::PathBuf::from(runtime_dir).join("gliderun");
        if dir.is_absolute() {
            return dir.join("ui-bridge.token");
        }
    }
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    home.join(".config")
        .join("gliderun")
        .join("ui-bridge.token")
}

fn write_ui_bridge_token(token: &str) -> std::io::Result<()> {
    use std::io::Write;
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let token_path = ui_bridge_token_path();
    let parent = token_path
        .parent()
        .ok_or_else(|| std::io::Error::other("ui bridge token path has no parent directory"))?;
    std::fs::create_dir_all(parent)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".ui-bridge.token.{}.{seq}.tmp", std::process::id()));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut file = opts.open(&tmp_path)?;
    if let Err(err) = file
        .write_all(token.as_bytes())
        .and_then(|()| file.sync_all())
    {
        drop(file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    drop(file);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
    }
    if let Err(err) = std::fs::rename(&tmp_path, &token_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn is_http_prefixed_line(trimmed: &str) -> bool {
    let prefix: String = trimmed
        .chars()
        .take(16)
        .collect::<String>()
        .to_ascii_lowercase();
    trimmed.starts_with("GET ")
        || trimmed.starts_with("POST ")
        || trimmed.starts_with("HEAD ")
        || trimmed.starts_with("PUT ")
        || trimmed.starts_with("OPTIONS ")
        || trimmed.starts_with("Host:")
        || trimmed.starts_with("Origin:")
        || prefix.starts_with("get ")
        || prefix.starts_with("post ")
        || prefix.starts_with("head ")
        || prefix.starts_with("put ")
        || prefix.starts_with("options ")
        || prefix.starts_with("host:")
        || prefix.starts_with("origin:")
}

/// Loopback-only (`127.0.0.1`) newline-delimited JSON bridge so CLI/external runners
/// can mirror live `listening` / `running` / `idle` states onto the floating pill.
fn spawn_loopback_ui_bridge(app: tauri::AppHandle, backend: Option<Arc<DesktopBackend>>) {
    let port: u16 = std::env::var("GLIDERUN_UI_PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(47891);
    tauri::async_runtime::spawn(async move {
        const MAX_LINE_BYTES: usize = 64 * 1024;
        const MAX_CONCURRENT_CONNS: usize = 16;
        let Ok(listener) = tokio::net::TcpListener::bind(("127.0.0.1", port)).await else {
            return;
        };
        let bridge_token = Arc::new(generate_random_hex_token());
        if write_ui_bridge_token(&bridge_token).is_err() {
            return;
        }
        let conn_sem = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_CONNS));
        loop {
            let Ok((stream, _addr)) = listener.accept().await else {
                continue;
            };
            let Ok(permit) = Arc::clone(&conn_sem).try_acquire_owned() else {
                drop(stream);
                continue;
            };
            let app = app.clone();
            let backend = backend.clone();
            let bridge_token = Arc::clone(&bridge_token);
            tauri::async_runtime::spawn(async move {
                let _permit = permit;
                let mut pending = Vec::<u8>::new();
                let mut chunk = [0u8; 4096];
                loop {
                    let line_bytes = loop {
                        if let Some(nl_pos) = pending.iter().position(|&b| b == b'\n') {
                            let line: Vec<u8> = pending.drain(..=nl_pos).collect();
                            break Some(line);
                        }
                        if pending.len() > MAX_LINE_BYTES {
                            break None;
                        }
                        let ready = tokio::time::timeout(
                            std::time::Duration::from_secs(2),
                            stream.readable(),
                        )
                        .await;
                        if !matches!(ready, Ok(Ok(()))) {
                            break None;
                        }
                        match stream.try_read(&mut chunk) {
                            Ok(0) => {
                                if pending.is_empty() {
                                    break None;
                                }
                                break Some(std::mem::take(&mut pending));
                            }
                            Ok(n) => {
                                if pending.len() + n > MAX_LINE_BYTES + 1 {
                                    if let Some(nl_pos) =
                                        chunk[..n].iter().position(|&b| b == b'\n')
                                        && pending.len() + nl_pos <= MAX_LINE_BYTES
                                    {
                                        pending.extend_from_slice(&chunk[..=nl_pos]);
                                        continue;
                                    }
                                    break None;
                                }
                                pending.extend_from_slice(&chunk[..n]);
                            }
                            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
                            Err(_) => break None,
                        }
                    };
                    let Some(buf) = line_bytes else {
                        break;
                    };
                    let Ok(line) = std::str::from_utf8(&buf) else {
                        break;
                    };
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if is_http_prefixed_line(trimmed) {
                        break;
                    }
                    let Ok(mut payload) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                        break;
                    };
                    let valid_token =
                        payload
                            .get("token")
                            .and_then(|v| v.as_str())
                            .is_some_and(|tok| {
                                constant_time_eq(tok.as_bytes(), bridge_token.as_bytes())
                            });
                    if !valid_token {
                        break;
                    }
                    if let Some(obj) = payload.as_object_mut() {
                        obj.remove("token");
                    }
                    if payload.get("kind").and_then(|v| v.as_str()) == Some("annotation") {
                        if payload.get("clear").and_then(|v| v.as_bool()) == Some(true) {
                            clear_annotations_inner(&app);
                            continue;
                        }
                        if let Some(actions_val) = payload.get("actions") {
                            if let Ok(actions) =
                                serde_json::from_value::<Vec<Action>>(actions_val.clone())
                                && (1..=16).contains(&actions.len())
                                && actions.iter().all(|a| {
                                    matches!(a, Action::Annotate { .. } | Action::ClearAnnotations)
                                })
                            {
                                for action in &actions {
                                    match action {
                                        Action::ClearAnnotations => {
                                            clear_annotations_inner(&app);
                                        }
                                        Action::Annotate { .. } => {
                                            emit_annotation_for_action(
                                                &app,
                                                backend.as_deref(),
                                                action,
                                            )
                                            .await;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            continue;
                        }
                        let action_val = payload
                            .get("action")
                            .cloned()
                            .unwrap_or_else(|| payload.clone());
                        if let Ok(action) = serde_json::from_value::<Action>(action_val) {
                            match &action {
                                Action::ClearAnnotations => {
                                    clear_annotations_inner(&app);
                                }
                                Action::Annotate { .. } => {
                                    emit_annotation_for_action(&app, backend.as_deref(), &action)
                                        .await;
                                }
                                _ => {}
                            }
                        }
                        continue;
                    }
                    let _ = app.emit_to("main", "gliderun://ui-state", payload);
                }
            });
        }
    });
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
