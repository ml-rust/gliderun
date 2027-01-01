//! Warm screen frame hub shared across turns and background UI previews.
//!
//! Runs an adaptive Tokio polling loop directly against `Arc<DesktopBackend>`
//! using `axp_cu::ScreenCapture::capture_raw` and `axp_cu::{LumaGrid, hash_frame, StreamFrame}`.
//! Static screens refresh `last_verified_at` without cloning the `RawFrame` or
//! bumping `frame_seq`. On backends where `capture_raw()` returns `Ok(None)`
//! (e.g. Wayland without raw capture), `raw_capture_supported` is cleared and
//! the active cadence is clamped to at least [`ACTIVE_FALLBACK_INTERVAL_MS`].

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use axp_cu::reactive::ActionCandidate;
use axp_cu::{
    A11yFilter, A11yReader, A11ySnapshot, LumaGrid, ScreenCapture, StreamFrame,
    compact_a11y_snapshot, hash_frame,
};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use crate::backend::DesktopBackend;

/// Cached, redacted accessibility snapshot bound to a specific `(frame_seq, active_window_id)`.
#[derive(Debug, Clone)]
pub struct WarmA11ySnapshot {
    pub raw_a11y: A11ySnapshot,
    pub candidates: Vec<ActionCandidate>,
    pub captured_at: Instant,
    pub bound_frame_seq: u64,
    pub bound_window_id: Option<String>,
    pub active_window_title: String,
}

/// Default idle cadence constant retained for API compatibility.
///
/// In [`HubCadence::Idle`], [`WarmScreenHub`] parks event-driven (zero periodic `capture_raw()`
/// polling) and only captures on A11y events, explicit [`WarmScreenHub::request_refresh`], or
/// transition to [`HubCadence::Active`].
pub const IDLE_INTERVAL_MS: u64 = 1000;
/// Default poll interval during an active run on raw-capture backends.
pub const ACTIVE_RAW_INTERVAL_MS: u64 = 200;
/// Minimum active poll interval when `capture_raw()` returns `Ok(None)` (<= 1.5 FPS).
pub const ACTIVE_FALLBACK_INTERVAL_MS: u64 = 667;

/// Adaptive polling cadence for [`WarmScreenHub`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum HubCadence {
    #[default]
    Idle = 0,
    Active = 1,
}

impl HubCadence {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Active,
            _ => Self::Idle,
        }
    }
}

/// Snapshot of the latest warm frame state maintained by [`WarmScreenHub`].
#[derive(Debug, Clone)]
pub struct WarmFrameState {
    pub frame: Option<StreamFrame>,
    pub frame_seq: u64,
    pub last_verified_at: Instant,
    pub active_window_id: Option<String>,
    pub active_window_title: Option<String>,
    pub active_window_app: Option<String>,
    pub raw_capture_supported: bool,
}

impl Default for WarmFrameState {
    fn default() -> Self {
        Self {
            frame: None,
            frame_seq: 0,
            last_verified_at: Instant::now(),
            active_window_id: None,
            active_window_title: None,
            active_window_app: None,
            raw_capture_supported: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HubIntervals {
    active_raw_ms: u64,
    active_fallback_ms: u64,
}

impl Default for HubIntervals {
    fn default() -> Self {
        Self {
            active_raw_ms: ACTIVE_RAW_INTERVAL_MS,
            active_fallback_ms: ACTIVE_FALLBACK_INTERVAL_MS,
        }
    }
}

struct HubInner {
    state: RwLock<WarmFrameState>,
    a11y: RwLock<Option<WarmA11ySnapshot>>,
    revision_tracker: RwLock<crate::perception::ObservationRevisionTracker>,
    a11y_sub: Mutex<Option<axp_cu::A11yEventSubscription>>,
    a11y_event_epoch: AtomicU64,
    a11y_prefetch_in_flight: AtomicBool,
    a11y_last_prefetch_at: RwLock<Option<Instant>>,
    cadence_lock: Mutex<()>,
    cadence: AtomicU8,
    active_guards: std::sync::atomic::AtomicUsize,
    manual_active: AtomicBool,
    refresh_requested: AtomicBool,
    stopped: AtomicBool,
    notify: Notify,
    change_tx: tokio::sync::watch::Sender<u64>,
}

/// RAII guard keeping a [`WarmScreenHub`] in [`HubCadence::Active`] while live.
///
/// Uses an internal active-consumer refcount so nested callers (e.g. `TaskSupervisor`
/// and `GlideRunner`) never prematurely drop the hub back to [`HubCadence::Idle`].
pub struct ActiveCadenceGuard {
    inner: Arc<HubInner>,
}

impl Drop for ActiveCadenceGuard {
    fn drop(&mut self) {
        let _lock = self
            .inner
            .cadence_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev = self.inner.active_guards.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 && !self.inner.manual_active.load(Ordering::Acquire) {
            self.inner
                .cadence
                .store(HubCadence::Idle as u8, Ordering::Release);
            self.inner.notify.notify_waiters();
        }
    }
}

fn drop_a11y_sub_blocking(sub: axp_cu::A11yEventSubscription) {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn_blocking(move || drop(sub));
    } else {
        let _ = std::thread::spawn(move || drop(sub));
    }
}

fn take_and_drop_a11y_sub(inner: &HubInner) {
    let sub = inner
        .a11y_sub
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(sub) = sub {
        drop_a11y_sub_blocking(sub);
    }
}

/// Shared adaptive frame-polling hub backed by `Arc<DesktopBackend>`.
pub struct WarmScreenHub {
    backend: Arc<DesktopBackend>,
    inner: Arc<HubInner>,
    task: RwLock<Option<JoinHandle<()>>>,
}

impl WarmScreenHub {
    /// Starts a [`WarmScreenHub`] with default production intervals.
    #[must_use]
    pub fn start(backend: Arc<DesktopBackend>) -> Self {
        Self::start_with_intervals(
            backend,
            IDLE_INTERVAL_MS,
            ACTIVE_RAW_INTERVAL_MS,
            ACTIVE_FALLBACK_INTERVAL_MS,
        )
    }

    /// Starts a [`WarmScreenHub`] with custom poll intervals (used by deterministic tests).
    #[must_use]
    pub(crate) fn start_with_intervals(
        backend: Arc<DesktopBackend>,
        _idle_ms: u64,
        active_raw_ms: u64,
        active_fallback_ms: u64,
    ) -> Self {
        let intervals = HubIntervals {
            active_raw_ms,
            active_fallback_ms: active_fallback_ms.max(ACTIVE_FALLBACK_INTERVAL_MS),
        };
        let (change_tx, _) = tokio::sync::watch::channel(0u64);
        let inner = Arc::new(HubInner {
            state: RwLock::new(WarmFrameState::default()),
            a11y: RwLock::new(None),
            revision_tracker: RwLock::new(crate::perception::ObservationRevisionTracker::default()),
            a11y_sub: Mutex::new(None),
            a11y_event_epoch: AtomicU64::new(0),
            a11y_prefetch_in_flight: AtomicBool::new(false),
            a11y_last_prefetch_at: RwLock::new(None),
            cadence_lock: Mutex::new(()),
            cadence: AtomicU8::new(HubCadence::Idle as u8),
            active_guards: std::sync::atomic::AtomicUsize::new(0),
            manual_active: AtomicBool::new(false),
            refresh_requested: AtomicBool::new(false),
            stopped: AtomicBool::new(false),
            notify: Notify::new(),
            change_tx,
        });
        let loop_inner = Arc::clone(&inner);
        let loop_backend = Arc::clone(&backend);
        let handle = tokio::spawn(async move {
            poll_loop(loop_backend, loop_inner, intervals).await;
        });
        Self {
            backend,
            inner,
            task: RwLock::new(Some(handle)),
        }
    }

    /// Updates the adaptive polling cadence and wakes the poll loop immediately.
    ///
    /// While one or more [`ActiveCadenceGuard`]s are live, calling
    /// `set_cadence(HubCadence::Idle)` clears the manual active override and defers
    /// returning to [`HubCadence::Idle`] until the last guard drops.
    pub fn set_cadence(&self, cadence: HubCadence) {
        let _lock = self
            .inner
            .cadence_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        match cadence {
            HubCadence::Active => {
                self.inner.manual_active.store(true, Ordering::Release);
                self.inner
                    .cadence
                    .store(HubCadence::Active as u8, Ordering::Release);
            }
            HubCadence::Idle => {
                self.inner.manual_active.store(false, Ordering::Release);
                if self.inner.active_guards.load(Ordering::Acquire) == 0 {
                    self.inner
                        .cadence
                        .store(HubCadence::Idle as u8, Ordering::Release);
                }
            }
        }
        self.inner.notify.notify_waiters();
    }

    /// Acquires a refcounted RAII guard that switches this hub to [`HubCadence::Active`]
    /// and returns it to [`HubCadence::Idle`] when the last guard drops (unless a manual
    /// [`HubCadence::Active`] override is set via [`Self::set_cadence`]).
    #[must_use]
    pub fn acquire_active_guard(&self) -> ActiveCadenceGuard {
        let _lock = self
            .inner
            .cadence_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev = self.inner.active_guards.fetch_add(1, Ordering::AcqRel);
        if prev == 0 {
            self.inner
                .cadence
                .store(HubCadence::Active as u8, Ordering::Release);
            self.inner.notify.notify_waiters();
        }
        ActiveCadenceGuard {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Returns the currently configured polling cadence.
    #[must_use]
    pub fn cadence(&self) -> HubCadence {
        HubCadence::from_u8(self.inner.cadence.load(Ordering::Acquire))
    }

    /// Subscribes to monotonically increasing notifications emitted on
    /// `frame_seq` or `active_window_id` changes.
    #[must_use]
    pub fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
        self.inner.change_tx.subscribe()
    }

    /// Returns cached `(active_window_app, active_window_title)` without cloning frame buffers.
    #[must_use]
    pub fn latest_screen_terms(&self) -> Vec<String> {
        let guard = self.inner.state.read().unwrap_or_else(|e| e.into_inner());
        let mut terms = Vec::new();
        if let Some(app_name) = guard.active_window_app.as_deref().filter(|s| !s.is_empty()) {
            terms.push(app_name.to_string());
        }
        if let Some(title) = guard
            .active_window_title
            .as_deref()
            .filter(|s| !s.is_empty())
            && !terms.iter().any(|t| t.eq_ignore_ascii_case(title))
        {
            terms.push(title.to_string());
        }
        terms
    }

    /// Returns the latest warm frame state snapshot.
    #[must_use]
    pub fn latest(&self) -> WarmFrameState {
        self.inner
            .state
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Returns the latest perception-owned [`gliderun_types::ObservationIdentity`].
    #[must_use]
    pub fn latest_observation_identity(&self) -> gliderun_types::ObservationIdentity {
        self.inner
            .revision_tracker
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .current()
    }

    /// Records the control that has the focus now and returns the updated identity.
    pub(crate) fn observe_focus(
        &self,
        active_window: Option<&axp_cu::WindowInfo>,
        focused_node_id: &str,
        focused_role_or_name: &str,
    ) -> gliderun_types::ObservationIdentity {
        self.inner
            .revision_tracker
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .observe_focus(active_window, focused_node_id, focused_role_or_name)
    }

    /// Requests a single on-demand capture refresh without switching out of [`HubCadence::Idle`].
    pub fn request_refresh(&self) {
        self.inner.refresh_requested.store(true, Ordering::Release);
        self.inner.notify.notify_waiters();
    }

    /// Returns the latest frame state if `last_verified_at` is within `max_age_ms`.
    ///
    /// When in [`HubCadence::Idle`] and the cached frame is missing or stale, triggers a
    /// non-blocking on-demand refresh via [`Self::request_refresh`].
    #[must_use]
    pub fn latest_fresh(&self, max_age_ms: u64) -> Option<WarmFrameState> {
        let fresh = {
            let guard = self.inner.state.read().unwrap_or_else(|e| e.into_inner());
            if guard.frame.is_some()
                && guard.last_verified_at.elapsed() <= Duration::from_millis(max_age_ms)
            {
                Some(guard.clone())
            } else {
                None
            }
        };
        if fresh.is_none() && self.cadence() == HubCadence::Idle {
            self.request_refresh();
        }
        fresh
    }

    /// Returns the latest frame state if a frame was captured at or after `since`.
    #[must_use]
    pub fn latest_since(&self, since: Instant) -> Option<WarmFrameState> {
        let guard = self.inner.state.read().unwrap_or_else(|e| e.into_inner());
        if let Some(frame) = &guard.frame
            && frame.captured_at >= since
        {
            Some(guard.clone())
        } else {
            None
        }
    }

    /// Triggers a single-flight, non-blocking speculative A11y prefetch bound to the
    /// current raw frame and active window. No-ops on non-raw backends (`frame_seq == 0`).
    pub fn trigger_a11y_prefetch(&self) {
        let snap = self.latest();
        if !snap.raw_capture_supported || snap.frame.is_none() || snap.frame_seq == 0 {
            return;
        }
        {
            let last = self
                .inner
                .a11y_last_prefetch_at
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(ts) = *last
                && ts.elapsed() < Duration::from_millis(500)
            {
                return;
            }
        }
        if self
            .inner
            .a11y_prefetch_in_flight
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }
        *self
            .inner
            .a11y_last_prefetch_at
            .write()
            .unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());

        let backend = Arc::clone(&self.backend);
        let inner = Arc::clone(&self.inner);
        let bound_frame_seq = snap.frame_seq;
        let bound_event_epoch = inner.a11y_event_epoch.load(Ordering::Acquire);
        let display_for_a11y = snap.frame.as_ref().and_then(|f| f.frame.display);

        tokio::spawn(async move {
            struct ResetGuard(Arc<HubInner>);
            impl Drop for ResetGuard {
                fn drop(&mut self) {
                    self.0
                        .a11y_prefetch_in_flight
                        .store(false, Ordering::Release);
                }
            }
            let _guard = ResetGuard(Arc::clone(&inner));

            let active_win = backend.active_window().await.ok().flatten();
            let bound_window_id = active_win.as_ref().and_then(|w| w.window_id.clone());
            let active_window_title = active_win
                .as_ref()
                .map(|w| w.title.clone())
                .unwrap_or_default();

            let Some(mut raw_a11y) =
                tokio::time::timeout(crate::runner::A11Y_READ_TIMEOUT, backend.read_a11y())
                    .await
                    .ok()
                    .and_then(Result::ok)
            else {
                return;
            };
            let _ = crate::secure_mask::redact_secure_a11y_snapshot(&mut raw_a11y);

            let compact = compact_a11y_snapshot(
                &raw_a11y,
                A11yFilter {
                    interactive_only: true,
                    drop_empty_labels: true,
                    max_text_len: 120,
                    max_nodes: None,
                },
            );
            let candidates =
                axp_cu::reactive::candidates_from_a11y(&compact, display_for_a11y.as_ref());

            // Re-verify frame_seq, active_window_id, and event epoch did not drift mid-read.
            let current = inner.state.read().unwrap_or_else(|e| e.into_inner());
            if current.frame_seq != bound_frame_seq
                || current.active_window_id != bound_window_id
                || inner.a11y_event_epoch.load(Ordering::Acquire) != bound_event_epoch
            {
                return;
            }
            drop(current);

            let mut a11y_guard = inner.a11y.write().unwrap_or_else(|e| e.into_inner());
            if inner.a11y_event_epoch.load(Ordering::Acquire) != bound_event_epoch {
                return;
            }
            let mut layout_rects = Vec::new();
            let mut modal_bounds = Vec::new();
            let mut modal_detected = false;
            let mut focused_node_id: Option<String> = None;
            let mut focused_role_or_name: Option<String> = None;
            for node in &raw_a11y.nodes {
                let rect = (node.w > 0 && node.h > 0).then_some(axp_cu::Rect {
                    x: node.x,
                    y: node.y,
                    width: node.w as u32,
                    height: node.h as u32,
                });
                if let Some(r) = rect {
                    layout_rects.push(r);
                }
                if matches!(
                    node.role.to_ascii_lowercase().as_str(),
                    "dialog" | "alertdialog"
                ) {
                    modal_detected = true;
                    if let Some(r) = rect {
                        modal_bounds.push(r);
                    }
                }
                if node.focused && focused_node_id.is_none() {
                    focused_node_id = Some(format!(
                        "{}:{}:{},{},{}x{}",
                        node.role, node.name, node.x, node.y, node.w, node.h
                    ));
                    focused_role_or_name = Some(format!("{}:{}", node.role, node.name));
                }
            }
            let _ = inner
                .revision_tracker
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .update(
                    bound_frame_seq,
                    active_win.as_ref(),
                    None,
                    &layout_rects,
                    focused_node_id.as_deref(),
                    focused_role_or_name.as_deref(),
                    &modal_bounds,
                    modal_detected,
                );
            *a11y_guard = Some(WarmA11ySnapshot {
                raw_a11y,
                candidates,
                captured_at: Instant::now(),
                bound_frame_seq,
                bound_window_id,
                active_window_title,
            });
        });
    }

    /// Clears the cached [`WarmA11ySnapshot`] and advances the event epoch so
    /// any in-flight prefetch cannot overwrite the invalidation.
    pub fn invalidate_a11y(&self) {
        self.inner.a11y_event_epoch.fetch_add(1, Ordering::Release);
        *self.inner.a11y.write().unwrap_or_else(|e| e.into_inner()) = None;
    }

    /// Returns the cached [`WarmA11ySnapshot`] only if `expected_frame_seq > 0`,
    /// both `frame_seq` and `active_window_id` match, and it is within `max_age_ms`.
    #[must_use]
    pub fn latest_a11y_fresh(
        &self,
        max_age_ms: u64,
        expected_frame_seq: u64,
        expected_window_id: Option<&str>,
    ) -> Option<WarmA11ySnapshot> {
        if expected_frame_seq == 0 {
            return None;
        }
        let guard = self.inner.a11y.read().unwrap_or_else(|e| e.into_inner());
        let snap = guard.as_ref()?;
        if snap.bound_frame_seq == expected_frame_seq
            && snap.bound_window_id.as_deref() == expected_window_id
            && snap.captured_at.elapsed() <= Duration::from_millis(max_age_ms)
        {
            Some(snap.clone())
        } else {
            None
        }
    }

    /// Signals the polling loop to stop and aborts its background task.
    pub fn stop(&self) {
        self.inner.stopped.store(true, Ordering::Release);
        self.inner.notify.notify_waiters();
        take_and_drop_a11y_sub(&self.inner);
        if let Some(handle) = self.task.write().unwrap_or_else(|e| e.into_inner()).take() {
            handle.abort();
        }
    }
}

impl Drop for WarmScreenHub {
    fn drop(&mut self) {
        self.stop();
    }
}

async fn poll_loop(backend: Arc<DesktopBackend>, inner: Arc<HubInner>, intervals: HubIntervals) {
    let (a11y_tx, mut a11y_rx) = tokio::sync::mpsc::channel(64);
    let sub_backend = Arc::clone(&backend);
    let a11y_sub = tokio::task::spawn_blocking(move || {
        sub_backend.subscribe_a11y_events(a11y_tx).ok().flatten()
    })
    .await
    .ok()
    .flatten();
    let mut has_a11y_sub = a11y_sub.is_some();
    if let Some(sub) = a11y_sub {
        if inner.stopped.load(Ordering::Acquire) {
            drop_a11y_sub_blocking(sub);
            return;
        }
        *inner.a11y_sub.lock().unwrap_or_else(|e| e.into_inner()) = Some(sub);
    }

    let mut last_hash: Option<u64> = None;
    let mut last_luma: Option<LumaGrid> = None;

    loop {
        if inner.stopped.load(Ordering::Acquire) {
            break;
        }

        let is_active =
            HubCadence::from_u8(inner.cadence.load(Ordering::Acquire)) == HubCadence::Active;
        let demanded = inner.refresh_requested.swap(false, Ordering::AcqRel);

        if is_active || demanded {
            let active_window = backend.active_window().await.ok().flatten();
            let active_window_id = active_window.as_ref().and_then(|w| w.window_id.clone());
            let active_window_title = active_window
                .as_ref()
                .map(|w| w.title.trim().to_string())
                .filter(|s| !s.is_empty());
            let active_window_app = active_window
                .as_ref()
                .and_then(|w| w.app_name.as_deref())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());

            match backend.capture_raw().await {
                Ok(Some(raw)) => {
                    let now = Instant::now();
                    let processed = tokio::task::spawn_blocking(move || {
                        let frame_hash = hash_frame(&raw.bytes);
                        let luma_res =
                            LumaGrid::from_raw(&raw.bytes, raw.width, raw.height, raw.format);
                        (raw, frame_hash, luma_res)
                    })
                    .await;
                    if let Ok((raw, frame_hash, Ok(luma))) = processed {
                        let unchanged = last_hash == Some(frame_hash);

                        let (notify_change, curr_seq) = {
                            let mut guard = inner.state.write().unwrap_or_else(|e| e.into_inner());
                            let mut changed = guard.active_window_id != active_window_id;
                            guard.raw_capture_supported = true;
                            guard.active_window_id = active_window_id;
                            guard.active_window_title = active_window_title;
                            guard.active_window_app = active_window_app;
                            guard.last_verified_at = now;

                            if !unchanged || guard.frame.is_none() {
                                let changed_from_prev = last_luma.as_ref().is_none_or(|prev| {
                                    prev.max_abs_diff(&luma) > axp_cu::DEFAULT_LUMA_THRESHOLD
                                });
                                let seq = guard.frame_seq.saturating_add(1);
                                guard.frame_seq = seq;
                                guard.frame = Some(StreamFrame {
                                    seq,
                                    frame: Arc::new(raw),
                                    frame_hash,
                                    luma: luma.clone(),
                                    captured_at: now,
                                    changed_from_prev,
                                });
                                last_hash = Some(frame_hash);
                                last_luma = Some(luma);
                                changed = true;
                            }
                            (changed, guard.frame_seq)
                        };
                        let _ = inner
                            .revision_tracker
                            .write()
                            .unwrap_or_else(|e| e.into_inner())
                            .update_frame_and_window(curr_seq, active_window.as_ref(), None);
                        if notify_change {
                            while a11y_rx.try_recv().is_ok() {}
                            inner.a11y_event_epoch.fetch_add(1, Ordering::Release);
                            *inner.a11y.write().unwrap_or_else(|e| e.into_inner()) = None;
                            inner.change_tx.send_modify(|v| *v = v.wrapping_add(1));
                        }
                    }
                }
                Ok(None) => {
                    let now = Instant::now();
                    let (notify_change, curr_seq) = {
                        let mut guard = inner.state.write().unwrap_or_else(|e| e.into_inner());
                        let changed = guard.active_window_id != active_window_id;
                        guard.raw_capture_supported = false;
                        guard.frame = None;
                        guard.active_window_id = active_window_id;
                        guard.active_window_title = active_window_title;
                        guard.active_window_app = active_window_app;
                        guard.last_verified_at = now;
                        (changed, guard.frame_seq)
                    };
                    let _ = inner
                        .revision_tracker
                        .write()
                        .unwrap_or_else(|e| e.into_inner())
                        .update_frame_and_window(curr_seq, active_window.as_ref(), None);
                    if notify_change {
                        while a11y_rx.try_recv().is_ok() {}
                        inner.a11y_event_epoch.fetch_add(1, Ordering::Release);
                        *inner.a11y.write().unwrap_or_else(|e| e.into_inner()) = None;
                        inner.change_tx.send_modify(|v| *v = v.wrapping_add(1));
                    }
                }
                Err(_) => {
                    // Intentionally do NOT update `last_verified_at` on backend errors.
                }
            }
        }

        let notified = inner.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if inner.stopped.load(Ordering::Acquire) {
            break;
        }
        if inner.refresh_requested.load(Ordering::Acquire) {
            continue;
        }

        match HubCadence::from_u8(inner.cadence.load(Ordering::Acquire)) {
            HubCadence::Idle => {
                // Event-driven / demand-gated park: zero periodic captures while idle.
                if has_a11y_sub {
                    tokio::select! {
                        _ = &mut notified => {}
                        ev = a11y_rx.recv() => {
                            match ev {
                                Some(_ev) => {
                                    while a11y_rx.try_recv().is_ok() {}
                                    inner.a11y_event_epoch.fetch_add(1, Ordering::Release);
                                    *inner.a11y.write().unwrap_or_else(|e| e.into_inner()) = None;
                                    inner.refresh_requested.store(true, Ordering::Release);
                                }
                                None => {
                                    has_a11y_sub = false;
                                    take_and_drop_a11y_sub(&inner);
                                    notified.await;
                                }
                            }
                        }
                    }
                } else {
                    notified.await;
                }
            }
            HubCadence::Active => {
                let raw_supported = inner
                    .state
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .raw_capture_supported;
                let wait_ms = if raw_supported {
                    intervals.active_raw_ms
                } else {
                    intervals
                        .active_fallback_ms
                        .max(ACTIVE_FALLBACK_INTERVAL_MS)
                };
                if has_a11y_sub {
                    let deadline = tokio::time::Instant::now() + Duration::from_millis(wait_ms);
                    loop {
                        tokio::select! {
                            _ = tokio::time::sleep_until(deadline) => break,
                            _ = &mut notified => break,
                            ev = a11y_rx.recv() => {
                                match ev {
                                    Some(_ev) => {
                                        while a11y_rx.try_recv().is_ok() {}
                                        inner.a11y_event_epoch.fetch_add(1, Ordering::Release);
                                        *inner.a11y.write().unwrap_or_else(|e| e.into_inner()) = None;
                                    }
                                    None => {
                                        has_a11y_sub = false;
                                        take_and_drop_a11y_sub(&inner);
                                        let _ = tokio::time::timeout_at(deadline, &mut notified).await;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    let _ = tokio::time::timeout(Duration::from_millis(wait_ms), notified).await;
                }
            }
        }
    }

    let sub = inner
        .a11y_sub
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take();
    if let Some(sub) = sub {
        let _ = tokio::task::spawn_blocking(move || drop(sub)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axp_cu::{
        A11yEvent, A11yEventSubscription, A11yNode, A11yReader, A11ySnapshot, BoxFuture,
        ClickButton, Clipboard, CuResult, CursorState, ExecResult, InputInjector, MonitorInfo,
        PermissionReport, PhysicalInputEvent, PhysicalInputSubscription, PixelFormat, RawFrame,
        Screenshot, ShellExecutor, TypeMode, WindowInfo, WindowManager,
    };
    use std::sync::atomic::AtomicUsize;

    struct ScriptedBackend {
        inner: DesktopBackend,
        raw_value: AtomicU8,
        raw_none: AtomicBool,
        raw_calls: AtomicUsize,
        a11y_tx: std::sync::Mutex<Option<tokio::sync::mpsc::Sender<A11yEvent>>>,
    }

    impl ScriptedBackend {
        fn new(initial: u8, raw_none: bool) -> Self {
            Self {
                inner: DesktopBackend::Demo,
                raw_value: AtomicU8::new(initial),
                raw_none: AtomicBool::new(raw_none),
                raw_calls: AtomicUsize::new(0),
                a11y_tx: std::sync::Mutex::new(None),
            }
        }

        fn emit_a11y_event(&self, ev: A11yEvent) -> bool {
            let tx = self
                .a11y_tx
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone();
            if let Some(tx) = tx {
                tx.try_send(ev).is_ok()
            } else {
                false
            }
        }
    }

    impl ScreenCapture for ScriptedBackend {
        fn capture_screen(&self) -> BoxFuture<'_, CuResult<Screenshot>> {
            self.inner.capture_screen()
        }
        fn capture_raw(&self) -> BoxFuture<'_, CuResult<Option<RawFrame>>> {
            self.raw_calls.fetch_add(1, Ordering::Relaxed);
            if self.raw_none.load(Ordering::Acquire) {
                return Box::pin(async { Ok(None) });
            }
            let v = self.raw_value.load(Ordering::Acquire);
            Box::pin(async move {
                Ok(Some(RawFrame {
                    width: 2,
                    height: 2,
                    bytes: vec![v; 2 * 2 * 4],
                    format: PixelFormat::Rgba8,
                    display: None,
                }))
            })
        }
        fn cursor_state(&self) -> BoxFuture<'_, CuResult<Option<CursorState>>> {
            self.inner.cursor_state()
        }
        fn active_window(&self) -> BoxFuture<'_, CuResult<Option<WindowInfo>>> {
            self.inner.active_window()
        }
        fn is_escape_pressed(&self) -> BoxFuture<'_, CuResult<Option<bool>>> {
            self.inner.is_escape_pressed()
        }
        fn subscribe_physical_input(
            &self,
            tx: tokio::sync::mpsc::Sender<PhysicalInputEvent>,
        ) -> CuResult<Option<PhysicalInputSubscription>> {
            self.inner.subscribe_physical_input(tx)
        }
        fn check_permissions(&self) -> BoxFuture<'_, CuResult<PermissionReport>> {
            self.inner.check_permissions()
        }
        fn list_monitors(&self) -> BoxFuture<'_, CuResult<Vec<MonitorInfo>>> {
            self.inner.list_monitors()
        }
        fn capture_monitor<'a>(
            &'a self,
            monitor_id: &'a str,
        ) -> BoxFuture<'a, CuResult<Screenshot>> {
            self.inner.capture_monitor(monitor_id)
        }
        fn capture_monitor_raw<'a>(
            &'a self,
            monitor_id: &'a str,
        ) -> BoxFuture<'a, CuResult<Option<RawFrame>>> {
            self.inner.capture_monitor_raw(monitor_id)
        }
    }

    impl InputInjector for ScriptedBackend {
        fn click(
            &self,
            x: i32,
            y: i32,
            button: ClickButton,
            double: bool,
        ) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.click(x, y, button, double)
        }
        fn type_text(&self, text: &str, press_enter: bool) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.type_text(text, press_enter)
        }
        fn hotkey(&self, keys: &[String]) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.hotkey(keys)
        }
        fn scroll(&self, x: i32, y: i32, clicks: i32) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.scroll(x, y, clicks)
        }
        fn mouse_drag(
            &self,
            from_x: i32,
            from_y: i32,
            to_x: i32,
            to_y: i32,
            button: ClickButton,
            duration_ms: u32,
            steps: u16,
        ) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner
                .mouse_drag(from_x, from_y, to_x, to_y, button, duration_ms, steps)
        }
        fn mouse_move(&self, x: i32, y: i32) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.mouse_move(x, y)
        }
        fn mouse_move_rel(&self, dx: i32, dy: i32) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.mouse_move_rel(dx, dy)
        }
        fn mouse_down(
            &self,
            x: i32,
            y: i32,
            button: ClickButton,
        ) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.mouse_down(x, y, button)
        }
        fn mouse_up(
            &self,
            x: i32,
            y: i32,
            button: ClickButton,
        ) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.mouse_up(x, y, button)
        }
        fn mouse_up_current(&self, button: ClickButton) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.mouse_up_current(button)
        }
        fn mouse_drag_path(
            &self,
            points: &[(i32, i32)],
            button: ClickButton,
            duration_ms: u32,
        ) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.mouse_drag_path(points, button, duration_ms)
        }
        fn key_press(&self, key: &str, hold_ms: u32) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.key_press(key, hold_ms)
        }
        fn key_down(&self, key: &str) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.key_down(key)
        }
        fn key_up(&self, key: &str) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.key_up(key)
        }
        fn type_text_with_mode(
            &self,
            text: &str,
            press_enter: bool,
            mode: TypeMode,
            restore_clipboard: bool,
        ) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner
                .type_text_with_mode(text, press_enter, mode, restore_clipboard)
        }
        fn release_all_inputs(&self) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.release_all_inputs()
        }
    }

    impl A11yReader for ScriptedBackend {
        fn read_a11y(&self) -> BoxFuture<'_, CuResult<A11ySnapshot>> {
            self.inner.read_a11y()
        }
        fn a11y_invoke(&self, node_id: &str) -> BoxFuture<'_, CuResult<()>> {
            self.inner.a11y_invoke(node_id)
        }
        fn a11y_set_value(&self, node_id: &str, text: &str) -> BoxFuture<'_, CuResult<()>> {
            self.inner.a11y_set_value(node_id, text)
        }
        fn subscribe_a11y_events(
            &self,
            tx: tokio::sync::mpsc::Sender<A11yEvent>,
        ) -> CuResult<Option<A11yEventSubscription>> {
            *self.a11y_tx.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);
            Ok(Some(A11yEventSubscription::new(Box::new(|| {}))))
        }
        fn focused_node(&self) -> BoxFuture<'_, CuResult<Option<A11yNode>>> {
            self.inner.focused_node()
        }
    }

    impl ShellExecutor for ScriptedBackend {
        fn exec_shell(&self, command: &str) -> BoxFuture<'_, CuResult<ExecResult>> {
            self.inner.exec_shell(command)
        }
    }

    impl Clipboard for ScriptedBackend {
        fn read_clipboard(&self) -> BoxFuture<'_, CuResult<Option<String>>> {
            self.inner.read_clipboard()
        }
        fn write_clipboard<'a>(&'a self, text: &'a str) -> BoxFuture<'a, CuResult<()>> {
            self.inner.write_clipboard(text)
        }
    }

    impl WindowManager for ScriptedBackend {
        fn list_windows(&self) -> BoxFuture<'_, CuResult<Vec<WindowInfo>>> {
            self.inner.list_windows()
        }
        fn focus_window<'a>(&'a self, id_or_title: &'a str) -> BoxFuture<'a, CuResult<WindowInfo>> {
            self.inner.focus_window(id_or_title)
        }
    }

    #[tokio::test]
    async fn static_screen_refreshes_last_verified_at_without_bumping_seq() {
        let mock = Arc::new(ScriptedBackend::new(10, false));
        let backend = Arc::new(DesktopBackend::Mock(mock));
        let hub = WarmScreenHub::start_with_intervals(backend, 20, 20, ACTIVE_FALLBACK_INTERVAL_MS);
        hub.set_cadence(HubCadence::Active);

        tokio::time::sleep(Duration::from_millis(35)).await;
        let first = hub.latest();
        assert!(first.frame.is_some());
        assert_eq!(first.frame_seq, 1);
        assert!(first.raw_capture_supported);

        tokio::time::sleep(Duration::from_millis(55)).await;
        let second = hub.latest();
        assert_eq!(second.frame_seq, 1, "unchanged frame must not bump seq");
        assert!(
            second.last_verified_at > first.last_verified_at,
            "unchanged poll must refresh last_verified_at"
        );
        hub.stop();
    }

    #[tokio::test]
    async fn changed_frame_increments_seq_and_satisfies_latest_since() {
        let mock = Arc::new(ScriptedBackend::new(10, false));
        let backend = Arc::new(DesktopBackend::Mock(mock.clone()));
        let hub = WarmScreenHub::start_with_intervals(backend, 20, 20, ACTIVE_FALLBACK_INTERVAL_MS);
        hub.set_cadence(HubCadence::Active);

        tokio::time::sleep(Duration::from_millis(35)).await;
        let initial = hub.latest();
        assert!(initial.frame.is_some());
        assert_eq!(initial.frame_seq, 1);
        let before_change = Instant::now();
        assert!(hub.latest_since(before_change).is_none());

        mock.raw_value.store(220, Ordering::Release);
        tokio::time::sleep(Duration::from_millis(50)).await;
        let after = hub.latest();
        assert!(after.frame_seq > initial.frame_seq);
        assert!(after.frame.as_ref().is_some_and(|f| f.changed_from_prev));
        assert!(hub.latest_fresh(500).is_some());
        assert!(hub.latest_since(before_change).is_some());
        hub.stop();
    }

    #[tokio::test]
    async fn wayland_none_clears_raw_support_and_caps_active_cadence() {
        let mock = Arc::new(ScriptedBackend::new(0, true));
        let backend = Arc::new(DesktopBackend::Mock(mock.clone()));
        let hub = WarmScreenHub::start_with_intervals(backend, 20, 20, 50);
        hub.set_cadence(HubCadence::Active);
        assert_eq!(hub.cadence(), HubCadence::Active);

        tokio::time::sleep(Duration::from_millis(40)).await;
        let state = hub.latest();
        assert!(!state.raw_capture_supported);
        let calls_after_first = mock.raw_calls.load(Ordering::Relaxed);

        tokio::time::sleep(Duration::from_millis(120)).await;
        let calls_later = mock.raw_calls.load(Ordering::Relaxed);
        assert_eq!(
            calls_later, calls_after_first,
            "Active cadence must be capped to >= ACTIVE_FALLBACK_INTERVAL_MS when capture_raw returns Ok(None)"
        );
        const { assert!(ACTIVE_FALLBACK_INTERVAL_MS >= 650) };
        hub.stop();
    }

    #[tokio::test]
    async fn stop_and_drop_terminate_loop_cleanly() {
        let mock = Arc::new(ScriptedBackend::new(10, false));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&mock) as Arc<dyn crate::backend::MockBackend>
        ));
        let hub = WarmScreenHub::start_with_intervals(backend, 15, 15, ACTIVE_FALLBACK_INTERVAL_MS);
        hub.set_cadence(HubCadence::Active);
        tokio::time::sleep(Duration::from_millis(40)).await;
        hub.stop();
        assert!(hub.task.read().unwrap_or_else(|e| e.into_inner()).is_none());
        let calls_at_stop = mock.raw_calls.load(Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(
            mock.raw_calls.load(Ordering::Relaxed),
            calls_at_stop,
            "raw_calls must stop incrementing after hub.stop()"
        );
        drop(hub);
    }

    #[tokio::test]
    async fn latest_a11y_fresh_enforces_frame_seq_window_and_age_guards() {
        let mock = Arc::new(ScriptedBackend::new(10, false));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&mock) as Arc<dyn crate::backend::MockBackend>
        ));
        let hub = WarmScreenHub::start_with_intervals(backend, 50, 50, ACTIVE_FALLBACK_INTERVAL_MS);
        hub.set_cadence(HubCadence::Active);
        tokio::time::sleep(Duration::from_millis(80)).await;

        let snap = hub.latest();
        // frame_seq == 0 guard (Wayland / non-raw backends) always returns None.
        assert!(
            hub.latest_a11y_fresh(2500, 0, snap.active_window_id.as_deref())
                .is_none()
        );

        // Populate a warm snapshot bound to the current frame_seq and window_id.
        if snap.frame_seq > 0 {
            let win_id = snap.active_window_id.clone();
            {
                let mut guard = hub.inner.a11y.write().unwrap_or_else(|e| e.into_inner());
                *guard = Some(WarmA11ySnapshot {
                    raw_a11y: A11ySnapshot {
                        truncated: false,
                        nodes: Vec::new(),
                    },
                    candidates: Vec::new(),
                    captured_at: Instant::now(),
                    bound_frame_seq: snap.frame_seq,
                    bound_window_id: win_id.clone(),
                    active_window_title: "Test".into(),
                });
            }
            assert!(
                hub.latest_a11y_fresh(2500, snap.frame_seq, win_id.as_deref())
                    .is_some()
            );
            assert!(
                hub.latest_a11y_fresh(2500, snap.frame_seq + 1, win_id.as_deref())
                    .is_none()
            );
            assert!(
                hub.latest_a11y_fresh(2500, snap.frame_seq, Some("other-window"))
                    .is_none()
            );
        }
        hub.stop();
    }

    #[tokio::test]
    async fn a11y_event_push_invalidates_cached_a11y_immediately() {
        let mock = Arc::new(ScriptedBackend::new(10, false));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&mock) as Arc<dyn crate::backend::MockBackend>
        ));
        // Long idle interval ensures invalidation comes from the pushed event, not a poll tick.
        let hub = WarmScreenHub::start_with_intervals(backend, 5_000, 5_000, 5_000);
        hub.request_refresh();
        tokio::time::sleep(Duration::from_millis(50)).await;

        let snap = hub.latest();
        assert!(snap.frame_seq > 0);
        let win_id = snap.active_window_id.clone();
        {
            let mut guard = hub.inner.a11y.write().unwrap_or_else(|e| e.into_inner());
            *guard = Some(WarmA11ySnapshot {
                raw_a11y: A11ySnapshot {
                    truncated: false,
                    nodes: Vec::new(),
                },
                candidates: Vec::new(),
                captured_at: Instant::now(),
                bound_frame_seq: snap.frame_seq,
                bound_window_id: win_id.clone(),
                active_window_title: "Test".into(),
            });
        }
        assert!(
            hub.latest_a11y_fresh(10_000, snap.frame_seq, win_id.as_deref())
                .is_some()
        );

        let sent = mock.emit_a11y_event(A11yEvent {
            kind: axp_cu::A11yEventKind::FocusChanged,
            timestamp_ms: 1,
            app_name: Some("Test".into()),
            detail: Some("button OK".into()),
        });
        assert!(sent, "poll_loop must subscribe to a11y events");

        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            hub.latest_a11y_fresh(10_000, snap.frame_seq, win_id.as_deref())
                .is_none(),
            "pushing an A11yEvent must invalidate cached a11y immediately"
        );
        hub.stop();
    }

    #[tokio::test]
    async fn idle_mode_performs_zero_periodic_captures_until_demand_or_active() {
        let mock = Arc::new(ScriptedBackend::new(10, false));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&mock) as Arc<dyn crate::backend::MockBackend>
        ));
        let hub = WarmScreenHub::start_with_intervals(backend, 15, 15, ACTIVE_FALLBACK_INTERVAL_MS);
        assert_eq!(hub.cadence(), HubCadence::Idle);

        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(
            mock.raw_calls.load(Ordering::Relaxed),
            0,
            "Idle mode must not poll capture_raw periodically"
        );

        hub.request_refresh();
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(mock.raw_calls.load(Ordering::Relaxed), 1);
        assert_eq!(hub.latest().frame_seq, 1);

        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(
            mock.raw_calls.load(Ordering::Relaxed),
            1,
            "Idle mode must return to parked state after single demand refresh"
        );

        // Stale latest_fresh in Idle triggers a single non-blocking demand refresh.
        assert!(hub.latest_fresh(0).is_none());
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(mock.raw_calls.load(Ordering::Relaxed), 2);

        // Transitioning to Active resumes periodic polling.
        hub.set_cadence(HubCadence::Active);
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(mock.raw_calls.load(Ordering::Relaxed) > 2);
        hub.stop();
    }

    #[tokio::test]
    async fn idle_a11y_event_triggers_event_driven_refresh() {
        let mock = Arc::new(ScriptedBackend::new(10, false));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&mock) as Arc<dyn crate::backend::MockBackend>
        ));
        let hub = WarmScreenHub::start_with_intervals(backend, 15, 5_000, 5_000);
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(mock.raw_calls.load(Ordering::Relaxed), 0);

        assert!(mock.emit_a11y_event(A11yEvent {
            kind: axp_cu::A11yEventKind::FocusChanged,
            timestamp_ms: 2,
            app_name: Some("Test".into()),
            detail: Some("window changed".into()),
        }));
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(mock.raw_calls.load(Ordering::Relaxed), 1);
        assert_eq!(hub.latest().frame_seq, 1);
        hub.stop();
    }

    #[tokio::test]
    async fn active_cadence_guard_refcounts_nested_consumers_and_respects_manual_override() {
        let mock = Arc::new(ScriptedBackend::new(10, false));
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&mock) as Arc<dyn crate::backend::MockBackend>
        ));
        let hub = WarmScreenHub::start_with_intervals(backend, 15, 15, ACTIVE_FALLBACK_INTERVAL_MS);
        assert_eq!(hub.cadence(), HubCadence::Idle);

        // 0 -> 1 -> Active
        let g1 = hub.acquire_active_guard();
        assert_eq!(hub.cadence(), HubCadence::Active);
        // 1 -> 2 -> Active
        let g2 = hub.acquire_active_guard();
        assert_eq!(hub.cadence(), HubCadence::Active);
        // 2 -> 1 -> stays Active
        drop(g2);
        assert_eq!(hub.cadence(), HubCadence::Active);
        // 1 -> 0 -> returns to Idle (no manual Active override)
        drop(g1);
        assert_eq!(hub.cadence(), HubCadence::Idle);

        // Manual Active override keeps hub Active after guard drops.
        let g3 = hub.acquire_active_guard();
        hub.set_cadence(HubCadence::Active);
        drop(g3);
        assert_eq!(hub.cadence(), HubCadence::Active);

        // Clearing manual override while guard is held defers Idle until drop.
        let g4 = hub.acquire_active_guard();
        hub.set_cadence(HubCadence::Idle);
        assert_eq!(hub.cadence(), HubCadence::Active);
        drop(g4);
        assert_eq!(hub.cadence(), HubCadence::Idle);

        hub.stop();
    }
}
