//! Tauri v2 desktop shell embedding `gliderun-core` (`axp-cu`) in-process.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::commands::record_live_trace_event;
use gliderun_core::{
    Action, ConfirmDecision, DesktopBackend, DoctorReport, PlannerRegistry, ProviderSpec,
    ProviderStatus, ScreenCapture, SharedSession, VoiceRegistry, VoiceStatus,
    run_doctor_async_with_registry,
};
use serde::Serialize;

#[cfg(target_os = "windows")]
pub(crate) const WIN_WEBVIEW2_ARGS: &str = "--disable-features=msWebOOUI,msPdfOOUI,msSmartScreenProtection --autoplay-policy=no-user-gesture-required --disable-gpu-compositing";

pub(crate) const INIT_DISABLE_CONTEXT_MENU_JS: &str = "window.addEventListener('contextmenu', function(e){ e.preventDefault(); }, { capture: true });";
use tauri::{
    Emitter, Manager, PhysicalPosition, Position, Size, State, WebviewUrl, WebviewWindow,
    WebviewWindowBuilder,
};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut};

pub(crate) struct SharedTaskSupervisor(pub(crate) Arc<gliderun_core::TaskSupervisor>);
pub(crate) struct PreviewCaptureLimiter(pub(crate) Arc<tokio::sync::Semaphore>);

pub(crate) struct PillCollapsed(pub(crate) AtomicBool);
pub(crate) struct TrayCollapseItem(
    pub(crate) std::sync::Mutex<Option<tauri::menu::MenuItem<tauri::Wry>>>,
);

pub(crate) struct OverlayReady(pub(crate) AtomicBool);

pub(crate) struct OverlayEpoch(pub(crate) AtomicU64);

pub(crate) struct HudReady(pub(crate) AtomicBool);

pub(crate) struct HudEpoch(pub(crate) AtomicU64);

pub(crate) struct HudCaptionsEnabled(pub(crate) AtomicBool);

pub(crate) struct HideFromCapture(pub(crate) AtomicBool);

#[derive(Default)]
pub(crate) struct AnnotationsSyncState {
    pub(crate) ready: std::collections::HashSet<String>,
    pub(crate) visible_windows: std::collections::HashSet<String>,
    pub(crate) pending: Vec<(String, AnnotationPayload)>,
}

pub(crate) struct SharedAnnotationsSync(pub(crate) std::sync::Mutex<AnnotationsSyncState>);

pub(crate) struct AnnotationsContentProtected(pub(crate) AtomicBool);

pub(crate) struct AnnotationsVisible(pub(crate) AtomicBool);

pub(crate) struct SharedAnnotationWindows(pub(crate) std::sync::Mutex<Vec<String>>);

pub(crate) static WARNED_ANNOTATION_POSITION: AtomicBool = AtomicBool::new(false);

pub(crate) struct SharedRuntimeConfig(
    pub(crate) Arc<std::sync::RwLock<gliderun_core::RuntimeConfig>>,
);

pub(crate) struct SharedTtsCancel(pub(crate) std::sync::Mutex<Arc<AtomicBool>>);

pub(crate) fn cancel_active_tts(app: &tauri::AppHandle) {
    if let Some(state) = app.try_state::<SharedTtsCancel>()
        && let Ok(guard) = state.0.lock()
    {
        guard.store(true, Ordering::Relaxed);
    }
}

pub(crate) fn reset_tts_cancel(app: &tauri::AppHandle) -> Arc<AtomicBool> {
    let next = Arc::new(AtomicBool::new(false));
    if let Some(state) = app.try_state::<SharedTtsCancel>()
        && let Ok(mut guard) = state.0.lock()
    {
        guard.store(true, Ordering::Relaxed);
        *guard = Arc::clone(&next);
    }
    next
}

pub(crate) struct PendingOverlayPayload(pub(crate) std::sync::Mutex<Option<serde_json::Value>>);

pub(crate) struct PendingHudPayload(pub(crate) std::sync::Mutex<Option<serde_json::Value>>);

#[derive(Debug, Clone, Serialize)]
pub(crate) struct AnnotationPayload {
    pub(crate) id: Option<String>,
    pub(crate) shape: gliderun_core::AnnotationShape,
    pub(crate) x: f64,
    pub(crate) y: f64,
    pub(crate) width: Option<f64>,
    pub(crate) height: Option<f64>,
    pub(crate) to_x: Option<f64>,
    pub(crate) to_y: Option<f64>,
    pub(crate) label: Option<String>,
    pub(crate) step_number: Option<u32>,
    pub(crate) ttl_ms: Option<u64>,
}

pub(crate) struct TauriCaptureVisibilityGuard {
    pub(crate) app: tauri::AppHandle,
    pub(crate) hidden_labels: std::sync::Mutex<Vec<String>>,
}

impl TauriCaptureVisibilityGuard {
    pub(crate) fn new(app: tauri::AppHandle) -> Self {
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

pub(crate) struct PendingOpenUpdates(pub(crate) AtomicBool);

pub(crate) struct PendingSettingsTab(pub(crate) std::sync::Mutex<Option<String>>);

pub(crate) struct TrayModeItems(
    pub(crate)  std::sync::Mutex<
        std::collections::HashMap<&'static str, tauri::menu::CheckMenuItem<tauri::Wry>>,
    >,
);

pub(crate) struct LastTargetWindow(pub(crate) std::sync::Mutex<Option<String>>);

pub(crate) struct ActiveLiveHandle {
    pub(crate) session: Arc<dyn gliderun_core::LiveSession>,
    pub(crate) reader: tokio::task::JoinHandle<()>,
    pub(crate) action_worker: tokio::task::JoinHandle<()>,
    pub(crate) frame_task: Option<tokio::task::JoinHandle<()>>,
    pub(crate) generation_id: Arc<AtomicU64>,
    pub(crate) active_cancel: Arc<std::sync::Mutex<Option<(u64, gliderun_core::CancelSignal)>>>,
    pub(crate) action_active: Arc<AtomicBool>,
}

pub(crate) struct LiveSessionState(pub(crate) Arc<tokio::sync::Mutex<Option<ActiveLiveHandle>>>);

pub(crate) struct SharedVadGate(pub(crate) Arc<tokio::sync::Mutex<gliderun_core::VoicePreGate>>);

pub(crate) struct SharedSmartTurnState(pub(crate) gliderun_core::SharedSmartTurn);

pub(crate) struct SharedVoicePipeline(
    pub(crate) Arc<tokio::sync::Mutex<gliderun_core::VoiceCapturePipeline>>,
);

pub(crate) struct SharedEngagement(
    pub(crate) Arc<std::sync::Mutex<gliderun_core::ConversationEngagement>>,
);

pub(crate) fn emit_engagement_state(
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

pub(crate) fn engagement_snapshot_at(
    eng: &gliderun_core::ConversationEngagement,
    now: std::time::Instant,
) -> (gliderun_core::EngagementUiState, Option<u64>) {
    let ui_state = eng.ui_state_at(now);
    let remaining_ms = eng.remaining_ms_at(now);
    (ui_state, remaining_ms)
}

pub(crate) fn parse_addressing_mode(raw: Option<&str>) -> gliderun_core::AddressingMode {
    match raw
        .map(str::trim)
        .unwrap_or("smart")
        .to_ascii_lowercase()
        .as_str()
    {
        "wake_word" | "wakeword" => gliderun_core::AddressingMode::WakeWord,
        "always" => gliderun_core::AddressingMode::Always,
        _ => gliderun_core::AddressingMode::Smart,
    }
}

pub(crate) fn parse_listen_mode(raw: Option<&str>) -> gliderun_core::VoiceListenMode {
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

pub(crate) fn record_voice_engagement_trace(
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

pub(crate) struct SpeculationControllerState {
    pub(crate) speculator: gliderun_core::IncrementalSpeculator,
    pub(crate) ledger: gliderun_core::ConsumedPrefixLedger,
    pub(crate) allowed_gui_apps: Vec<String>,
}

#[derive(Clone)]
pub(crate) struct SharedSpeculationController {
    pub(crate) inner: Arc<std::sync::Mutex<SpeculationControllerState>>,
    pub(crate) utterance_gen: Arc<AtomicU64>,
}

impl SharedSpeculationController {
    pub(crate) fn new(config: gliderun_core::SpeculationConfig) -> Self {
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

    pub(crate) fn bump_utterance_gen(&self) -> u64 {
        self.utterance_gen.fetch_add(1, Ordering::SeqCst) + 1
    }

    pub(crate) fn utterance_gen(&self) -> u64 {
        self.utterance_gen.load(Ordering::SeqCst)
    }

    pub(crate) fn set_config(&self, config: gliderun_core::SpeculationConfig) {
        if let Ok(mut g) = self.inner.lock() {
            let allowed = g.allowed_gui_apps.clone();
            g.speculator = gliderun_core::IncrementalSpeculator::new(config, allowed);
        }
    }

    pub(crate) fn reset_and_clear_ledger(&self) {
        self.bump_utterance_gen();
        if let Ok(mut g) = self.inner.lock() {
            g.speculator.reset();
            g.ledger.clear();
        }
    }

    pub(crate) fn clear_ledger(&self) {
        if let Ok(mut g) = self.inner.lock() {
            g.ledger.clear();
        }
    }

    pub(crate) fn reconcile_final(
        &self,
        final_text: &str,
    ) -> Option<gliderun_core::TailReconciliation> {
        let mut g = self.inner.lock().ok()?;
        g.ledger.reconcile(final_text, std::time::Instant::now())
    }
}

pub(crate) struct WhisperBreakerState {
    pub(crate) consecutive_slow: u8,
    pub(crate) disabled_for_session: bool,
}

pub(crate) struct WhisperGateState {
    pub(crate) sem: Arc<tokio::sync::Semaphore>,
    pub(crate) breaker: std::sync::Mutex<WhisperBreakerState>,
}

#[derive(Clone)]
pub(crate) struct SharedWhisperGate(pub(crate) Arc<WhisperGateState>);

impl SharedWhisperGate {
    pub(crate) fn new() -> Self {
        Self(Arc::new(WhisperGateState {
            sem: Arc::new(tokio::sync::Semaphore::new(1)),
            breaker: std::sync::Mutex::new(WhisperBreakerState {
                consecutive_slow: 0,
                disabled_for_session: false,
            }),
        }))
    }

    pub(crate) fn is_disabled(&self) -> bool {
        self.0.breaker.lock().is_ok_and(|g| g.disabled_for_session)
    }

    pub(crate) fn record_partial_latency_ms(&self, elapsed_ms: u64) {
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

pub(crate) struct SharedBackend(pub(crate) Option<Arc<DesktopBackend>>);

pub(crate) struct AppBootId(pub(crate) String);

pub(crate) struct ActiveExecutionScope(
    pub(crate) Arc<std::sync::RwLock<gliderun_core::ExecutionScope>>,
);

pub(crate) struct SharedScreenHub(pub(crate) Option<Arc<gliderun_core::WarmScreenHub>>);

pub(crate) type CachedOcrSlot =
    Arc<std::sync::RwLock<Option<Option<Arc<dyn gliderun_core::OcrEngine>>>>>;

pub(crate) struct WarmRegistries {
    pub(crate) planners: Arc<std::sync::RwLock<Arc<PlannerRegistry>>>,
    pub(crate) voice: Arc<std::sync::RwLock<Arc<VoiceRegistry>>>,
    pub(crate) live: Arc<gliderun_core::LiveRegistry>,
    pub(crate) ocr: CachedOcrSlot,
    pub(crate) active_provider: Arc<std::sync::RwLock<Option<String>>>,
}

impl WarmRegistries {
    pub(crate) fn planners_snapshot(&self) -> Arc<PlannerRegistry> {
        self.planners
            .read()
            .map(|g| Arc::clone(&*g))
            .unwrap_or_else(|e| Arc::clone(&*e.into_inner()))
    }

    pub(crate) fn set_active_provider(&self, provider_spec: &str) {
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

    pub(crate) fn active_or_default_provider(&self) -> Option<String> {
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

    pub(crate) fn voice_snapshot(&self) -> Arc<VoiceRegistry> {
        self.voice
            .read()
            .map(|g| Arc::clone(&*g))
            .unwrap_or_else(|e| Arc::clone(&*e.into_inner()))
    }

    pub(crate) async fn ocr_snapshot(&self) -> Option<Arc<dyn gliderun_core::OcrEngine>> {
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

    pub(crate) async fn reload_ocr(&self) {
        let loaded = tokio::task::spawn_blocking(gliderun_core::load_default_ocr_engine)
            .await
            .ok()
            .flatten();
        let mut guard = self.ocr.write().unwrap_or_else(|e| e.into_inner());
        *guard = Some(loaded);
    }

    pub(crate) fn reload_planners(&self) -> Result<(), String> {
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

    pub(crate) fn reload_voice(&self) {
        let mut guard = self.voice.write().unwrap_or_else(|e| e.into_inner());
        *guard = Arc::new(VoiceRegistry::with_defaults());
    }
}

pub(crate) fn prewarm_provider_if_codex(warm: &WarmRegistries, provider_spec: &str) {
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
pub(crate) fn prewarm_provider(provider: String, warm: State<'_, WarmRegistries>) {
    let trimmed = provider.trim();
    if trimmed.is_empty() {
        return;
    }
    warm.set_active_provider(trimmed);
    prewarm_provider_if_codex(&warm, trimmed);
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct OverlayPayload {
    pub(crate) text: String,
    pub(crate) clear: bool,
    pub(crate) click: bool,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct HudOverlayPayload {
    pub(crate) kind: &'static str,
    pub(crate) status: String,
    pub(crate) caption: String,
    pub(crate) clear: bool,
    pub(crate) anchor: String,
}

pub(crate) fn ensure_settings_window(app: &tauri::AppHandle) -> Result<WebviewWindow, String> {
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

pub(crate) fn ensure_overlay_window(app: &tauri::AppHandle) -> Result<WebviewWindow, String> {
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

pub(crate) fn ensure_annotations_window(
    app: &tauri::AppHandle,
    label: &str,
) -> Result<WebviewWindow, String> {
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

pub(crate) fn position_annotations_window(
    win: &WebviewWindow,
    target_monitor: Option<&tauri::Monitor>,
) {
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

pub(crate) fn find_matching_tauri_monitor(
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

pub(crate) fn emit_annotation(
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
pub(crate) fn annotations_ready(app: tauri::AppHandle, window: tauri::WebviewWindow) {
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
pub(crate) fn annotations_empty(app: tauri::AppHandle, window: tauri::WebviewWindow) {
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

pub(crate) fn clear_annotations_inner(app: &tauri::AppHandle) {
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

pub(crate) fn input_to_monitor_clamped_logical(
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

pub(crate) async fn emit_annotation_for_action(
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

pub(crate) fn confirm_highlight_action(req: &gliderun_core::ConfirmRequest) -> Option<Action> {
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

pub(crate) fn hide_overlay_window(app: &tauri::AppHandle) {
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

pub(crate) fn ensure_hud_window(app: &tauri::AppHandle) -> Result<WebviewWindow, String> {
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

pub(crate) fn destroy_hud_window(app: &tauri::AppHandle) {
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

pub(crate) fn hide_hud_window(app: &tauri::AppHandle) {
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
pub(crate) fn set_hud_captions_enabled(app: tauri::AppHandle, enabled: bool) {
    if let Some(state) = app.try_state::<HudCaptionsEnabled>() {
        state.0.store(enabled, Ordering::Relaxed);
    }
    if !enabled {
        destroy_hud_window(&app);
    }
}

pub(crate) fn position_hud_window(app: &tauri::AppHandle, hud: &WebviewWindow) -> &'static str {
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

pub(crate) fn emit_hud_overlay(
    app: &tauri::AppHandle,
    status: impl Into<String>,
    caption: impl Into<String>,
) {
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

pub(crate) async fn capture_last_target_window(app: &tauri::AppHandle, backend: &DesktopBackend) {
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

pub(crate) fn record_live_turn(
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

pub(crate) fn clear_hud_overlay(app: &tauri::AppHandle) {
    hide_hud_window(app);
}

pub(crate) fn emit_overlay(app: &tauri::AppHandle, text: String, pos: Option<(i32, i32)>) {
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

pub(crate) fn hide_overlay(app: &tauri::AppHandle) {
    hide_overlay_window(app);
}

#[tauri::command]
pub(crate) async fn doctor(warm: State<'_, WarmRegistries>) -> Result<DoctorReport, String> {
    let planners = warm.planners_snapshot();
    let voice = warm.voice_snapshot();
    Ok(run_doctor_async_with_registry(&planners, &voice).await)
}

#[tauri::command]
pub(crate) async fn providers(
    warm: State<'_, WarmRegistries>,
) -> Result<Vec<ProviderStatus>, String> {
    let planners = warm.planners_snapshot();
    Ok(planners.probe_statuses().await)
}

#[tauri::command]
pub(crate) fn voice_engines(warm: State<'_, WarmRegistries>) -> Vec<VoiceStatus> {
    warm.voice_snapshot().statuses()
}

#[tauri::command]
pub(crate) fn live_providers(warm: State<'_, WarmRegistries>) -> Vec<ProviderStatus> {
    warm.live.statuses()
}

#[tauri::command]
pub(crate) fn respond_confirm(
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
pub(crate) fn respond_ask_user(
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

pub(crate) fn stop_run_inner(app: &tauri::AppHandle, supervisor: &SharedTaskSupervisor) {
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

pub(crate) fn open_settings_inner(app: &tauri::AppHandle) {
    if let Ok(win) = ensure_settings_window(app) {
        // Hide main cleanly so it never fights settings or native OS dialogs.
        if let Some(main) = app.get_webview_window("main") {
            let _ = main.hide();
        }
        let _ = win.show();
        let _ = win.set_focus();
    }
}

pub(crate) fn open_settings_at_tab(app: &tauri::AppHandle, tab: &str) -> Result<(), String> {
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
pub(crate) fn take_pending_settings_tab(state: State<'_, PendingSettingsTab>) -> Option<String> {
    state.0.lock().ok().and_then(|mut g| g.take())
}

#[tauri::command]
pub(crate) fn get_boot_id(state: tauri::State<'_, AppBootId>) -> String {
    state.0.clone()
}

#[tauri::command]
pub(crate) async fn open_settings_tab(app: tauri::AppHandle, tab: String) -> Result<(), String> {
    open_settings_at_tab(&app, &tab)
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub(crate) async fn set_active_capture_scope(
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

pub(crate) fn set_tray_mode_checked(app: &tauri::AppHandle, mode: &str) {
    if let Some(items) = app.try_state::<TrayModeItems>()
        && let Ok(guard) = items.0.lock()
    {
        for (k, item) in guard.iter() {
            let _ = item.set_checked(*k == mode);
        }
    }
}

#[tauri::command]
pub(crate) fn sync_tray_mode(app: tauri::AppHandle, mode: String) {
    set_tray_mode_checked(&app, &mode);
}

#[tauri::command]
pub(crate) async fn close_settings(app: tauri::AppHandle) {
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
pub(crate) async fn stop_run(
    app: tauri::AppHandle,
    supervisor: State<'_, SharedTaskSupervisor>,
) -> Result<(), String> {
    stop_run_inner(&app, &supervisor);
    Ok(())
}

pub(crate) static ESC_GUARD_COUNT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(crate) struct EscKillSwitchGuard(pub(crate) tauri::AppHandle);

impl EscKillSwitchGuard {
    pub(crate) fn new(app: tauri::AppHandle) -> Self {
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

pub(crate) fn fnv1a_hash(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub(crate) fn reset_scope_to_auto_and_emit(
    app: &tauri::AppHandle,
    scope_state: &ActiveExecutionScope,
) {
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
pub(crate) async fn resolve_desktop_execution_scope(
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
