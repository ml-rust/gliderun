//! Unified task supervision, exclusive desktop-control leasing, and event reduction.
//!
//! `TaskSupervisor` owns:
//! - [`DesktopControlLease`]: `Semaphore(1)` serializing all [`TaskKind::ComputerUse`] workers.
//! - Concurrent [`TaskKind::Background`] workers that never touch the desktop lease.
//! - Pending `Confirm` / `AskUser` oneshot gates drained atomically on cancel or replacement.
//! - [`EventReducer`] translating internal [`RunEvent`]s into clean [`WorkerEvent`]s.

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, broadcast, oneshot};

use axp_cu::{A11yReader, InputInjector};

use crate::action::Action;
use crate::backend::{BackendKind, DesktopBackend};
use crate::error::{GlideError, GlideResult};
use crate::provider::{PlannerRegistry, ProviderSpec};
use crate::runner::{
    AskUserHandler, AskUserReply, AskUserRequest, CancelSignal, ConfirmDecision, ConfirmHandler,
    ConfirmRequest, ExecutionMode, GlideRunner, RunConfig, RunEvent, RunOutcome,
};
use crate::safety::{SemanticSafetyJudge, TrustPolicy};
use crate::session::{InputSource, SharedSession, TurnOutcome};
use crate::state::RunState;
use crate::trace::TraceBus;
use crate::voice::VoiceRegistry;

pub type RunId = u64;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    /// Touches physical OS mouse, keyboard, or window focus — requires exclusive DesktopControlLease.
    ComputerUse,
    /// Protocol / API / search / AXP / MCP background task — runs concurrently without desktop lease.
    Background,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskPhase {
    #[default]
    Idle,
    Thinking,
    Working,
    AwaitingConfirm,
    AwaitingAskUser,
    Completed,
    Cancelled,
    Failed,
}

/// Exclusive lease guarding physical OS mouse/keyboard/focus control.
/// Only [`TaskKind::ComputerUse`] workers acquire this lease (`Semaphore::new(1)`).
#[derive(Clone)]
pub struct DesktopControlLease {
    sem: Arc<Semaphore>,
}

impl Default for DesktopControlLease {
    fn default() -> Self {
        Self::new()
    }
}

impl DesktopControlLease {
    #[must_use]
    pub fn new() -> Self {
        Self {
            sem: Arc::new(Semaphore::new(1)),
        }
    }

    pub fn try_acquire_owned(&self) -> Option<OwnedSemaphorePermit> {
        Arc::clone(&self.sem).try_acquire_owned().ok()
    }

    pub async fn acquire_owned(&self) -> OwnedSemaphorePermit {
        Arc::clone(&self.sem)
            .acquire_owned()
            .await
            .expect("desktop lease closed")
    }

    #[must_use]
    pub fn is_locked(&self) -> bool {
        self.sem.available_permits() == 0
    }
}

pub struct RunSpec {
    pub prompt: String,
    pub source: InputSource,
    pub kind: TaskKind,
    pub mode: ExecutionMode,
    pub provider: ProviderSpec,
    pub backend_kind: BackendKind,
    pub config: RunConfig,
    pub trust_policy: Option<TrustPolicy>,
    pub target_window: Option<String>,
    pub scope: crate::runner::ExecutionScope,
    pub scope_override: Option<Arc<std::sync::RwLock<crate::runner::ExecutionScope>>>,
    pub use_session: bool,
    pub initial_run_state: Option<RunState>,
    pub semantic_judge: Option<Arc<dyn SemanticSafetyJudge>>,
    pub custom_planners: Option<Arc<PlannerRegistry>>,
    pub voice: Option<Arc<VoiceRegistry>>,
    pub cached_ocr: Option<Option<Arc<dyn axp_cu::reactive::OcrEngine>>>,
    pub trace_bus: Option<TraceBus>,
    pub screen_hub: Option<Arc<crate::screen_hub::WarmScreenHub>>,
    pub capture_guard: Option<Arc<dyn crate::runner::CaptureVisibilityGuard>>,
}

/// Specification for executing a bounded batch (`1..=8`) of direct [`Action`]s
/// under [`DesktopControlLease`].
pub struct ActionBatchSpec {
    pub actions: Vec<Action>,
    pub mode: ExecutionMode,
    pub backend: BackendKind,
    pub expected_frame_seq: Option<u64>,
    pub wait_for_confirm: bool,
    pub screen_hub: Option<Arc<crate::screen_hub::WarmScreenHub>>,
    pub capture_guard: Option<Arc<dyn crate::runner::CaptureVisibilityGuard>>,
    pub trace_bus: Option<TraceBus>,
    pub config: RunConfig,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerEvent {
    RunStarted {
        run_id: RunId,
        prompt: String,
        source: InputSource,
        kind: TaskKind,
    },
    StatusChanged {
        run_id: RunId,
        phase: TaskPhase,
        label: String,
    },
    StepSummary {
        run_id: RunId,
        turn: usize,
        verb: String,
        summary: String,
        target_xy: Option<(i32, i32)>,
    },
    AnnotationEmitted {
        run_id: RunId,
        action: Action,
    },
    AnnotationsCleared {
        run_id: RunId,
    },
    ConfirmRequested {
        run_id: RunId,
        req: ConfirmRequest,
    },
    AskUserRequested {
        run_id: RunId,
        req: AskUserRequest,
    },
    RunFinished {
        run_id: RunId,
        outcome: RunOutcome,
    },
    RunCancelled {
        run_id: RunId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    RunFailed {
        run_id: RunId,
        message: String,
    },
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TaskSnapshot {
    pub active_run_id: Option<RunId>,
    pub phase: TaskPhase,
    pub label: String,
    pub active_background_runs: Vec<RunId>,
    pub pending_confirm: Option<ConfirmRequest>,
    pub pending_ask_user: Option<AskUserRequest>,
}

pub struct TaskHandle {
    pub run_id: RunId,
    pub kind: TaskKind,
    outcome_rx: oneshot::Receiver<GlideResult<RunOutcome>>,
}

impl TaskHandle {
    pub async fn wait(self) -> GlideResult<RunOutcome> {
        self.outcome_rx
            .await
            .map_err(|_| GlideError::Provider("task dropped before reporting outcome".into()))?
    }
}

/// Pure reducer mapping internal [`RunEvent`]s to [`WorkerEvent`]s.
pub struct EventReducer {
    run_id: RunId,
    interrupted_reason: Option<String>,
}

impl EventReducer {
    #[must_use]
    pub fn new(run_id: RunId) -> Self {
        Self {
            run_id,
            interrupted_reason: None,
        }
    }

    #[must_use]
    pub fn reduce_run_event(&mut self, event: &RunEvent) -> Option<WorkerEvent> {
        match event {
            RunEvent::TurnStarted { .. } => Some(WorkerEvent::StatusChanged {
                run_id: self.run_id,
                phase: TaskPhase::Thinking,
                label: "Thinking…".to_string(),
            }),
            RunEvent::StepCompleted(report) => {
                let (verb, target_xy) = match &report.action {
                    Action::Click {
                        x,
                        y,
                        double,
                        button,
                        ..
                    } => {
                        let v = if *double {
                            "Double-click"
                        } else if button.eq_ignore_ascii_case("right") {
                            "Right-click"
                        } else {
                            "Click"
                        };
                        (v, Some((*x, *y)))
                    }
                    Action::Drag { to_x, to_y, .. } => ("Drag", Some((*to_x, *to_y))),
                    Action::Scroll { x, y, .. } => ("Scroll", Some((*x, *y))),
                    Action::TypeText { .. } => ("Type", None),
                    Action::Hotkey { .. } => ("Hotkey", None),
                    Action::A11yInvoke { .. } => ("Invoke", None),
                    Action::A11ySetValue { .. } => ("Set value", None),
                    Action::OpenTarget { .. } => ("Open", None),
                    Action::Label { .. } => ("Label", None),
                    Action::Annotate { x, y, .. } => ("Annotate", Some((*x, *y))),
                    Action::ClearAnnotations => ("Clear annotations", None),
                    Action::Capture => ("Capture", None),
                    Action::AskUser { .. } => ("Ask", None),
                    Action::Done { .. } => ("Done", None),
                };
                let summary = if let Action::Label { text } = &report.action {
                    text.clone()
                } else if report.description.trim().is_empty() {
                    report.action.describe()
                } else {
                    report.description.clone()
                };
                Some(WorkerEvent::StepSummary {
                    run_id: self.run_id,
                    turn: report.turn,
                    verb: verb.to_string(),
                    summary,
                    target_xy,
                })
            }
            RunEvent::Interrupted { reason } => {
                self.interrupted_reason = Some(reason.clone());
                Some(WorkerEvent::StatusChanged {
                    run_id: self.run_id,
                    phase: TaskPhase::Cancelled,
                    label: format!("Paused — {reason}"),
                })
            }
            RunEvent::Planned { .. } | RunEvent::AwaitingUser(_) | RunEvent::Finished { .. } => {
                None
            }
        }
    }

    #[must_use]
    pub fn reduce_terminal(&self, result: &GlideResult<RunOutcome>) -> WorkerEvent {
        match result {
            Ok(outcome) => {
                if outcome.done_summary.as_deref() == Some("Cancelled by user") {
                    WorkerEvent::RunCancelled {
                        run_id: self.run_id,
                        reason: Some("Cancelled by user".to_string()),
                    }
                } else {
                    WorkerEvent::RunFinished {
                        run_id: self.run_id,
                        outcome: outcome.clone(),
                    }
                }
            }
            Err(GlideError::Cancelled) => {
                let reason = self.interrupted_reason.as_ref().map(|r| {
                    if r.to_ascii_lowercase().contains("takeover") {
                        "user_takeover".to_string()
                    } else {
                        r.clone()
                    }
                });
                WorkerEvent::RunCancelled {
                    run_id: self.run_id,
                    reason,
                }
            }
            Err(err) => WorkerEvent::RunFailed {
                run_id: self.run_id,
                message: err.to_string(),
            },
        }
    }
}

struct ActiveDesktopSlot {
    run_id: RunId,
    cancel: CancelSignal,
    done: Arc<AtomicBool>,
    done_notify: Arc<Notify>,
}

struct BackgroundSlot {
    cancel: CancelSignal,
}

struct PendingConfirmEntry {
    run_id: RunId,
    tx: oneshot::Sender<ConfirmDecision>,
}

struct PendingAskUserEntry {
    run_id: RunId,
    tx: oneshot::Sender<AskUserReply>,
}

struct SupervisorConfirmBridge {
    run_id: RunId,
    cancel: CancelSignal,
    pending: Arc<Mutex<HashMap<String, PendingConfirmEntry>>>,
    events_tx: broadcast::Sender<WorkerEvent>,
    snapshot: Arc<Mutex<TaskSnapshot>>,
}

impl ConfirmHandler for SupervisorConfirmBridge {
    fn confirm<'a>(
        &'a self,
        req: &'a ConfirmRequest,
    ) -> axp_cu::BoxFuture<'a, GlideResult<ConfirmDecision>> {
        Box::pin(async move {
            if self.cancel.is_cancelled() {
                return Ok(ConfirmDecision::Deny);
            }
            let (tx, rx) = oneshot::channel();
            if let Ok(mut guard) = self.pending.lock() {
                guard.insert(
                    req.id.clone(),
                    PendingConfirmEntry {
                        run_id: self.run_id,
                        tx,
                    },
                );
            }
            if let Ok(mut snap) = self.snapshot.lock() {
                snap.phase = TaskPhase::AwaitingConfirm;
                snap.pending_confirm = Some(req.clone());
            }
            let _ = self.events_tx.send(WorkerEvent::ConfirmRequested {
                run_id: self.run_id,
                req: req.clone(),
            });
            tokio::select! {
                res = rx => Ok(res.unwrap_or(ConfirmDecision::Deny)),
                _ = self.cancel.cancelled() => {
                    if let Ok(mut guard) = self.pending.lock() {
                        guard.remove(&req.id);
                    }
                    if let Ok(mut snap) = self.snapshot.lock()
                        && snap.pending_confirm.as_ref().is_some_and(|r| r.id == req.id)
                    {
                        snap.pending_confirm = None;
                    }
                    Ok(ConfirmDecision::Deny)
                }
            }
        })
    }
}

struct SupervisorAskUserBridge {
    run_id: RunId,
    cancel: CancelSignal,
    pending: Arc<Mutex<HashMap<String, PendingAskUserEntry>>>,
    events_tx: broadcast::Sender<WorkerEvent>,
    snapshot: Arc<Mutex<TaskSnapshot>>,
}

impl AskUserHandler for SupervisorAskUserBridge {
    fn on_timeout(&self, id: &str) {
        if let Ok(mut guard) = self.pending.lock() {
            guard.remove(id);
        }
        if let Ok(mut snap) = self.snapshot.lock()
            && snap.pending_ask_user.as_ref().is_some_and(|r| r.id == id)
        {
            snap.pending_ask_user = None;
        }
    }

    fn ask_user<'a>(
        &'a self,
        req: &'a AskUserRequest,
    ) -> axp_cu::BoxFuture<'a, GlideResult<AskUserReply>> {
        Box::pin(async move {
            if self.cancel.is_cancelled() {
                return Ok(AskUserReply::Cancel);
            }
            let (tx, rx) = oneshot::channel();
            if let Ok(mut guard) = self.pending.lock() {
                guard.insert(
                    req.id.clone(),
                    PendingAskUserEntry {
                        run_id: self.run_id,
                        tx,
                    },
                );
            }
            if let Ok(mut snap) = self.snapshot.lock() {
                snap.phase = TaskPhase::AwaitingAskUser;
                snap.pending_ask_user = Some(req.clone());
            }
            let _ = self.events_tx.send(WorkerEvent::AskUserRequested {
                run_id: self.run_id,
                req: req.clone(),
            });
            tokio::select! {
                res = rx => Ok(res.unwrap_or(AskUserReply::Cancel)),
                _ = self.cancel.cancelled() => {
                    if let Ok(mut guard) = self.pending.lock() {
                        guard.remove(&req.id);
                    }
                    if let Ok(mut snap) = self.snapshot.lock()
                        && snap.pending_ask_user.as_ref().is_some_and(|r| r.id == req.id)
                    {
                        snap.pending_ask_user = None;
                    }
                    Ok(AskUserReply::Cancel)
                }
            }
        })
    }
}

pub struct TaskSupervisor {
    next_run_id: AtomicU64,
    desktop_lease: DesktopControlLease,
    active_desktop: Arc<Mutex<Option<ActiveDesktopSlot>>>,
    background_tasks: Arc<Mutex<HashMap<RunId, BackgroundSlot>>>,
    pending_confirm: Arc<Mutex<HashMap<String, PendingConfirmEntry>>>,
    pending_ask_user: Arc<Mutex<HashMap<String, PendingAskUserEntry>>>,
    events_tx: broadcast::Sender<WorkerEvent>,
    snapshot: Arc<Mutex<TaskSnapshot>>,
    session: SharedSession,
    shared_backend: Option<Arc<DesktopBackend>>,
}

impl TaskSupervisor {
    #[must_use]
    pub fn new(session: SharedSession, shared_backend: Option<Arc<DesktopBackend>>) -> Self {
        let (events_tx, _) = broadcast::channel(256);
        Self {
            next_run_id: AtomicU64::new(1),
            desktop_lease: DesktopControlLease::new(),
            active_desktop: Arc::new(Mutex::new(None)),
            background_tasks: Arc::new(Mutex::new(HashMap::new())),
            pending_confirm: Arc::new(Mutex::new(HashMap::new())),
            pending_ask_user: Arc::new(Mutex::new(HashMap::new())),
            events_tx,
            snapshot: Arc::new(Mutex::new(TaskSnapshot::default())),
            session,
            shared_backend,
        }
    }

    pub fn submit_computer_use(&self, spec: RunSpec) -> GlideResult<TaskHandle> {
        let run_id = self.next_run_id.fetch_add(1, Ordering::Relaxed);
        let cancel = CancelSignal::new();
        let done = Arc::new(AtomicBool::new(false));
        let done_notify = Arc::new(Notify::new());

        let prior_done = {
            let mut active = self
                .active_desktop
                .lock()
                .map_err(|_| GlideError::Provider("active_desktop mutex poisoned".into()))?;
            let prior = active.take().map(|old| {
                old.cancel.cancel();
                self.drain_pending_for_run(old.run_id);
                (old.done, old.done_notify)
            });
            *active = Some(ActiveDesktopSlot {
                run_id,
                cancel: cancel.clone(),
                done: Arc::clone(&done),
                done_notify: Arc::clone(&done_notify),
            });
            prior
        };

        if let Ok(mut snap) = self.snapshot.lock() {
            snap.active_run_id = Some(run_id);
            snap.phase = TaskPhase::Thinking;
            snap.label = "Thinking…".to_string();
            snap.pending_confirm = None;
            snap.pending_ask_user = None;
        }

        let _ = self.events_tx.send(WorkerEvent::RunStarted {
            run_id,
            prompt: spec.prompt.clone(),
            source: spec.source,
            kind: TaskKind::ComputerUse,
        });

        let (outcome_tx, outcome_rx) = oneshot::channel();
        let desktop_lease = self.desktop_lease.clone();
        let active_desktop = Arc::clone(&self.active_desktop);
        let pending_confirm = Arc::clone(&self.pending_confirm);
        let pending_ask_user = Arc::clone(&self.pending_ask_user);
        let events_tx = self.events_tx.clone();
        let snapshot = Arc::clone(&self.snapshot);
        let session = Arc::clone(&self.session);
        let shared_backend = self.shared_backend.clone();

        tokio::spawn(async move {
            if let Some((old_done, old_notify)) = prior_done {
                let wait_fut = async {
                    while !old_done.load(Ordering::Acquire) {
                        let notified = old_notify.notified();
                        tokio::pin!(notified);
                        notified.as_mut().enable();
                        if old_done.load(Ordering::Acquire) {
                            break;
                        }
                        notified.await;
                    }
                };
                tokio::select! {
                    res = tokio::time::timeout(std::time::Duration::from_secs(5), wait_fut) => {
                        if res.is_err() {
                            eprintln!(
                                "warn: run_id={run_id} timed out after 5s waiting for prior task to finish; proceeding with desktop_lease"
                            );
                        }
                    }
                    () = cancel.cancelled() => {}
                }
            }

            let _permit = if cancel.is_cancelled() {
                None
            } else {
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => None,
                    res = tokio::time::timeout(
                        std::time::Duration::from_secs(10),
                        desktop_lease.acquire_owned(),
                    ) => res.ok(),
                }
            };

            let mut reducer = EventReducer::new(run_id);
            let result = if cancel.is_cancelled() {
                if let Some(bus) = spec.trace_bus.as_ref() {
                    let now_ms = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis() as u64;
                    bus.emit(crate::trace::TraceEvent::RunStarted {
                        run_id,
                        prompt: spec.prompt.clone(),
                        input_source: spec.source,
                        mode: spec.mode,
                        provider: format!("{:?}", spec.provider),
                        timestamp_ms: now_ms,
                    });
                    bus.emit(crate::trace::TraceEvent::RunFinished {
                        run_id,
                        outcome: TurnOutcome::Cancelled,
                        turns: 0,
                        reason: Some("cancelled_before_lease".to_string()),
                        timestamp_ms: now_ms,
                    });
                }
                if spec.use_session
                    && let Ok(mut guard) = session.lock()
                {
                    guard.record_turn_with_meta(
                        spec.prompt.clone(),
                        None,
                        Vec::new(),
                        None,
                        spec.source,
                        TurnOutcome::Cancelled,
                    );
                }
                Err(GlideError::Cancelled)
            } else {
                let backend = if spec.backend_kind == BackendKind::Auto {
                    if let Some(b) = shared_backend {
                        Ok(b)
                    } else {
                        DesktopBackend::resolve(BackendKind::Auto).map(Arc::new)
                    }
                } else {
                    DesktopBackend::resolve(spec.backend_kind).map(Arc::new)
                };

                match backend {
                    Ok(backend) => {
                        let mut config = spec.config;
                        config.input_source = spec.source;
                        if let Some(policy) = spec.trust_policy {
                            config.trust_policy = policy;
                        }
                        let hub_eligible = crate::runner::is_single_monitor_hub_eligible(
                            &spec.scope,
                            config.monitor_id.as_deref(),
                        );
                        let planners = spec
                            .custom_planners
                            .unwrap_or_else(|| Arc::new(PlannerRegistry::with_defaults()));
                        let voice = spec
                            .voice
                            .unwrap_or_else(|| Arc::new(VoiceRegistry::with_defaults()));
                        let mut runner = GlideRunner::from_shared_backend(
                            backend,
                            planners,
                            voice,
                            spec.provider,
                            spec.mode,
                        )
                        .with_config(config)
                        .with_cancel_signal(cancel.clone())
                        .with_confirm_handler(Arc::new(SupervisorConfirmBridge {
                            run_id,
                            cancel: cancel.clone(),
                            pending: Arc::clone(&pending_confirm),
                            events_tx: events_tx.clone(),
                            snapshot: Arc::clone(&snapshot),
                        }))
                        .with_ask_user_handler(Arc::new(SupervisorAskUserBridge {
                            run_id,
                            cancel: cancel.clone(),
                            pending: Arc::clone(&pending_ask_user),
                            events_tx: events_tx.clone(),
                            snapshot: Arc::clone(&snapshot),
                        }))
                        .with_target_window(spec.target_window);

                        if spec.use_session {
                            runner = runner.with_session(Arc::clone(&session));
                        }
                        if let Some(state) = spec.initial_run_state {
                            runner = runner.with_initial_run_state(state);
                        }
                        if let Some(judge) = spec.semantic_judge {
                            runner = runner.with_semantic_judge(judge);
                        }
                        if let Some(ocr) = spec.cached_ocr {
                            runner = runner.with_cached_ocr(ocr);
                        }
                        runner = runner.with_scope(spec.scope);
                        if let Some(scope_override) = spec.scope_override {
                            runner = runner.with_scope_override(scope_override);
                        }
                        struct CadenceGuard(Arc<crate::screen_hub::WarmScreenHub>);
                        impl Drop for CadenceGuard {
                            fn drop(&mut self) {
                                self.0.set_cadence(crate::screen_hub::HubCadence::Idle);
                            }
                        }
                        let effective_hub = if hub_eligible { spec.screen_hub } else { None };
                        let _cadence_guard = effective_hub.as_ref().map(|hub| {
                            hub.set_cadence(crate::screen_hub::HubCadence::Active);
                            CadenceGuard(Arc::clone(hub))
                        });
                        if let Some(hub) = effective_hub {
                            runner = runner.with_screen_hub(hub);
                        }
                        if let Some(guard) = spec.capture_guard {
                            runner = runner.with_capture_guard(guard);
                        }
                        runner = runner.with_run_id(run_id);
                        if let Some(bus) = spec.trace_bus {
                            runner = runner.with_trace_bus(bus);
                        }

                        runner
                            .run_with_events_and_source(&spec.prompt, spec.source, |ev| {
                                if let RunEvent::StepCompleted(report) = ev
                                    && report.executed
                                {
                                    match &report.action {
                                        Action::Annotate { .. } => {
                                            let _ =
                                                events_tx.send(WorkerEvent::AnnotationEmitted {
                                                    run_id,
                                                    action: report.action.clone(),
                                                });
                                        }
                                        Action::ClearAnnotations => {
                                            let _ = events_tx
                                                .send(WorkerEvent::AnnotationsCleared { run_id });
                                        }
                                        _ => {}
                                    }
                                }
                                if let Some(worker_ev) = reducer.reduce_run_event(ev) {
                                    if let Ok(mut snap) = snapshot.lock() {
                                        match &worker_ev {
                                            WorkerEvent::StatusChanged { phase, label, .. } => {
                                                snap.phase = *phase;
                                                snap.label = label.clone();
                                            }
                                            WorkerEvent::StepSummary { verb, .. } => {
                                                snap.phase = TaskPhase::Working;
                                                snap.label = format!("{verb}…");
                                            }
                                            _ => {}
                                        }
                                    }
                                    let _ = events_tx.send(worker_ev);
                                }
                            })
                            .await
                    }
                    Err(err) => Err(err.into()),
                }
            };

            let terminal = reducer.reduce_terminal(&result);

            drop(_permit);
            drain_pending_maps(&pending_confirm, &pending_ask_user, run_id);

            if let Ok(mut snap) = snapshot.lock()
                && snap.active_run_id == Some(run_id)
            {
                snap.active_run_id = None;
                snap.pending_confirm = None;
                snap.pending_ask_user = None;
                snap.phase = match &terminal {
                    WorkerEvent::RunFinished { .. } => TaskPhase::Completed,
                    WorkerEvent::RunCancelled { .. } => TaskPhase::Cancelled,
                    WorkerEvent::RunFailed { .. } => TaskPhase::Failed,
                    _ => TaskPhase::Idle,
                };
                snap.label.clear();
            }

            let _ = events_tx.send(terminal);

            if let Ok(mut active) = active_desktop.lock()
                && active.as_ref().is_some_and(|slot| slot.run_id == run_id)
            {
                *active = None;
            }
            done.store(true, Ordering::Release);
            done_notify.notify_waiters();

            let _ = outcome_tx.send(result);
        });

        Ok(TaskHandle {
            run_id,
            kind: TaskKind::ComputerUse,
            outcome_rx,
        })
    }

    /// Executes a bounded batch (`1..=8`) of direct [`Action`]s under [`DesktopControlLease`].
    ///
    /// Attaches [`SupervisorConfirmBridge`] ONLY when `spec.wait_for_confirm` is `true`;
    /// when `false`, `run_step` returns structured [`GlideError::ConfirmationRequired`].
    pub fn submit_computer_use_actions(&self, spec: ActionBatchSpec) -> GlideResult<TaskHandle> {
        let run_id = self.next_run_id.fetch_add(1, Ordering::Relaxed);
        let cancel = CancelSignal::new();
        let done = Arc::new(AtomicBool::new(false));
        let done_notify = Arc::new(Notify::new());

        let prior_done = {
            let mut active = self
                .active_desktop
                .lock()
                .map_err(|_| GlideError::Provider("active_desktop mutex poisoned".into()))?;
            let prior = active.take().map(|old| {
                old.cancel.cancel();
                self.drain_pending_for_run(old.run_id);
                (old.done, old.done_notify)
            });
            *active = Some(ActiveDesktopSlot {
                run_id,
                cancel: cancel.clone(),
                done: Arc::clone(&done),
                done_notify: Arc::clone(&done_notify),
            });
            prior
        };

        if let Ok(mut snap) = self.snapshot.lock() {
            snap.active_run_id = Some(run_id);
            snap.phase = TaskPhase::Working;
            snap.label = "Acting…".to_string();
            snap.pending_confirm = None;
            snap.pending_ask_user = None;
        }

        let _ = self.events_tx.send(WorkerEvent::RunStarted {
            run_id,
            prompt: String::new(),
            source: InputSource::Typed,
            kind: TaskKind::ComputerUse,
        });

        let (outcome_tx, outcome_rx) = oneshot::channel();
        let desktop_lease = self.desktop_lease.clone();
        let active_desktop = Arc::clone(&self.active_desktop);
        let pending_confirm = Arc::clone(&self.pending_confirm);
        let pending_ask_user = Arc::clone(&self.pending_ask_user);
        let events_tx = self.events_tx.clone();
        let snapshot = Arc::clone(&self.snapshot);
        let shared_backend = self.shared_backend.clone();

        tokio::spawn(async move {
            if let Some((old_done, old_notify)) = prior_done {
                let wait_fut = async {
                    while !old_done.load(Ordering::Acquire) {
                        let notified = old_notify.notified();
                        tokio::pin!(notified);
                        notified.as_mut().enable();
                        if old_done.load(Ordering::Acquire) {
                            break;
                        }
                        notified.await;
                    }
                };
                tokio::select! {
                    res = tokio::time::timeout(std::time::Duration::from_secs(5), wait_fut) => {
                        if res.is_err() {
                            eprintln!(
                                "warn: run_id={run_id} timed out after 5s waiting for prior task to finish; proceeding with desktop_lease"
                            );
                        }
                    }
                    () = cancel.cancelled() => {}
                }
            }

            let (_permit, lease_timed_out) = if cancel.is_cancelled() {
                (None, false)
            } else {
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => (None, false),
                    res = tokio::time::timeout(
                        std::time::Duration::from_secs(10),
                        desktop_lease.acquire_owned(),
                    ) => match res {
                        Ok(p) => (Some(p), false),
                        Err(_) => (None, true),
                    },
                }
            };

            let mut reducer = EventReducer::new(run_id);
            let result = if cancel.is_cancelled() {
                Err(GlideError::Cancelled)
            } else if lease_timed_out {
                Err(GlideError::Provider(
                    "timed out waiting for desktop lease after 10s".to_string(),
                ))
            } else {
                let backend = if spec.backend == BackendKind::Auto {
                    if let Some(b) = shared_backend {
                        Ok(b)
                    } else {
                        DesktopBackend::resolve(BackendKind::Auto).map(Arc::new)
                    }
                } else {
                    DesktopBackend::resolve(spec.backend).map(Arc::new)
                };

                match backend {
                    Ok(backend) => {
                        let planners = Arc::new(PlannerRegistry::with_defaults());
                        let voice = Arc::new(VoiceRegistry::with_defaults());
                        let mut runner = GlideRunner::from_shared_backend(
                            backend,
                            planners,
                            voice,
                            ProviderSpec::demo(),
                            spec.mode,
                        )
                        .with_config(spec.config)
                        .with_cancel_signal(cancel.clone())
                        .with_run_id(run_id);

                        if spec.wait_for_confirm {
                            runner =
                                runner.with_confirm_handler(Arc::new(SupervisorConfirmBridge {
                                    run_id,
                                    cancel: cancel.clone(),
                                    pending: Arc::clone(&pending_confirm),
                                    events_tx: events_tx.clone(),
                                    snapshot: Arc::clone(&snapshot),
                                }));
                        }

                        struct CadenceGuard(Arc<crate::screen_hub::WarmScreenHub>);
                        impl Drop for CadenceGuard {
                            fn drop(&mut self) {
                                self.0.set_cadence(crate::screen_hub::HubCadence::Idle);
                            }
                        }
                        let _cadence_guard = spec.screen_hub.as_ref().map(|hub| {
                            hub.set_cadence(crate::screen_hub::HubCadence::Active);
                            CadenceGuard(Arc::clone(hub))
                        });
                        if let Some(hub) = spec.screen_hub {
                            runner = runner.with_screen_hub(hub);
                        }
                        if let Some(guard) = spec.capture_guard {
                            runner = runner.with_capture_guard(guard);
                        }
                        if let Some(bus) = spec.trace_bus {
                            runner = runner.with_trace_bus(bus);
                        }

                        runner
                            .run_actions(spec.actions, spec.expected_frame_seq, |ev| {
                                if let RunEvent::StepCompleted(report) = ev
                                    && report.executed
                                {
                                    match &report.action {
                                        Action::Annotate { .. } => {
                                            let _ =
                                                events_tx.send(WorkerEvent::AnnotationEmitted {
                                                    run_id,
                                                    action: report.action.clone(),
                                                });
                                        }
                                        Action::ClearAnnotations => {
                                            let _ = events_tx
                                                .send(WorkerEvent::AnnotationsCleared { run_id });
                                        }
                                        _ => {}
                                    }
                                }
                                if let Some(worker_ev) = reducer.reduce_run_event(ev) {
                                    if let Ok(mut snap) = snapshot.lock() {
                                        match &worker_ev {
                                            WorkerEvent::StatusChanged { phase, label, .. } => {
                                                snap.phase = *phase;
                                                snap.label = label.clone();
                                            }
                                            WorkerEvent::StepSummary { verb, .. } => {
                                                snap.phase = TaskPhase::Working;
                                                snap.label = format!("{verb}…");
                                            }
                                            _ => {}
                                        }
                                    }
                                    let _ = events_tx.send(worker_ev);
                                }
                            })
                            .await
                    }
                    Err(err) => Err(err.into()),
                }
            };

            let terminal = reducer.reduce_terminal(&result);

            drop(_permit);
            drain_pending_maps(&pending_confirm, &pending_ask_user, run_id);

            if let Ok(mut snap) = snapshot.lock()
                && snap.active_run_id == Some(run_id)
            {
                snap.active_run_id = None;
                snap.pending_confirm = None;
                snap.pending_ask_user = None;
                snap.phase = match &terminal {
                    WorkerEvent::RunFinished { .. } => TaskPhase::Completed,
                    WorkerEvent::RunCancelled { .. } => TaskPhase::Cancelled,
                    WorkerEvent::RunFailed { .. } => TaskPhase::Failed,
                    _ => TaskPhase::Idle,
                };
                snap.label.clear();
            }

            let _ = events_tx.send(terminal);

            if let Ok(mut active) = active_desktop.lock()
                && active.as_ref().is_some_and(|slot| slot.run_id == run_id)
            {
                *active = None;
            }
            done.store(true, Ordering::Release);
            done_notify.notify_waiters();

            let _ = outcome_tx.send(result);
        });

        Ok(TaskHandle {
            run_id,
            kind: TaskKind::ComputerUse,
            outcome_rx,
        })
    }

    pub fn submit_background<F, Fut>(
        &self,
        prompt: String,
        source: InputSource,
        work: F,
    ) -> TaskHandle
    where
        F: FnOnce(RunId, CancelSignal) -> Fut + Send + 'static,
        Fut: Future<Output = GlideResult<RunOutcome>> + Send + 'static,
    {
        let run_id = self.next_run_id.fetch_add(1, Ordering::Relaxed);
        let cancel = CancelSignal::new();

        if let Ok(mut bg) = self.background_tasks.lock() {
            bg.insert(
                run_id,
                BackgroundSlot {
                    cancel: cancel.clone(),
                },
            );
        }
        if let Ok(mut snap) = self.snapshot.lock() {
            snap.active_background_runs.push(run_id);
        }

        let _ = self.events_tx.send(WorkerEvent::RunStarted {
            run_id,
            prompt,
            source,
            kind: TaskKind::Background,
        });

        let (outcome_tx, outcome_rx) = oneshot::channel();
        let background_tasks = Arc::clone(&self.background_tasks);
        let events_tx = self.events_tx.clone();
        let snapshot = Arc::clone(&self.snapshot);

        tokio::spawn(async move {
            let result = work(run_id, cancel).await;
            if let Ok(mut bg) = background_tasks.lock() {
                bg.remove(&run_id);
            }
            if let Ok(mut snap) = snapshot.lock() {
                snap.active_background_runs.retain(|id| *id != run_id);
            }
            let reducer = EventReducer::new(run_id);
            let _ = events_tx.send(reducer.reduce_terminal(&result));
            let _ = outcome_tx.send(result);
        });

        TaskHandle {
            run_id,
            kind: TaskKind::Background,
            outcome_rx,
        }
    }

    pub fn cancel(&self, run_id: Option<RunId>) -> bool {
        let target_id = match run_id {
            Some(id) => Some(id),
            None => self
                .active_desktop
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(|s| s.run_id)),
        };
        let Some(id) = target_id else {
            return false;
        };

        let mut cancelled = false;
        if let Ok(active) = self.active_desktop.lock()
            && let Some(slot) = active.as_ref()
            && slot.run_id == id
        {
            slot.cancel.cancel();
            cancelled = true;
        }
        if let Ok(bg) = self.background_tasks.lock()
            && let Some(slot) = bg.get(&id)
        {
            slot.cancel.cancel();
            cancelled = true;
        }
        if cancelled {
            self.drain_pending_for_run(id);
        }
        cancelled
    }

    fn drain_pending_for_run(&self, run_id: RunId) {
        drain_pending_maps(&self.pending_confirm, &self.pending_ask_user, run_id);
    }
}

fn drain_pending_maps(
    pending_confirm: &Mutex<HashMap<String, PendingConfirmEntry>>,
    pending_ask_user: &Mutex<HashMap<String, PendingAskUserEntry>>,
    run_id: RunId,
) {
    if let Ok(mut confirms) = pending_confirm.lock() {
        let keys: Vec<String> = confirms
            .iter()
            .filter(|(_, e)| e.run_id == run_id)
            .map(|(k, _)| k.clone())
            .collect();
        for key in keys {
            if let Some(entry) = confirms.remove(&key) {
                let _ = entry.tx.send(ConfirmDecision::Deny);
            }
        }
    }
    if let Ok(mut asks) = pending_ask_user.lock() {
        let keys: Vec<String> = asks
            .iter()
            .filter(|(_, e)| e.run_id == run_id)
            .map(|(k, _)| k.clone())
            .collect();
        for key in keys {
            if let Some(entry) = asks.remove(&key) {
                let _ = entry.tx.send(AskUserReply::Cancel);
            }
        }
    }
}

impl TaskSupervisor {
    pub fn pending_confirm_snapshot(&self) -> Option<ConfirmRequest> {
        self.snapshot
            .lock()
            .ok()
            .and_then(|s| s.pending_confirm.clone())
    }

    pub fn pending_ask_user_snapshot(&self) -> Option<AskUserRequest> {
        self.snapshot
            .lock()
            .ok()
            .and_then(|s| s.pending_ask_user.clone())
    }

    pub fn respond_confirm(&self, id: &str, decision: ConfirmDecision) -> bool {
        let entry = self
            .pending_confirm
            .lock()
            .ok()
            .and_then(|mut g| g.remove(id));
        if let Some(entry) = entry {
            let run_id = entry.run_id;
            if let Ok(mut snap) = self.snapshot.lock()
                && snap.pending_confirm.as_ref().is_some_and(|r| r.id == id)
            {
                snap.pending_confirm = None;
                snap.phase = TaskPhase::Working;
            }
            let should_emit = matches!(
                decision,
                ConfirmDecision::Approve | ConfirmDecision::ApproveAll
            );
            let _ = entry.tx.send(decision);
            if should_emit {
                let _ = self.events_tx.send(WorkerEvent::StatusChanged {
                    run_id,
                    phase: TaskPhase::Working,
                    label: "Working…".to_string(),
                });
            }
            true
        } else {
            false
        }
    }

    pub fn respond_ask_user(&self, id: &str, reply: AskUserReply) -> bool {
        let entry = self
            .pending_ask_user
            .lock()
            .ok()
            .and_then(|mut g| g.remove(id));
        if let Some(entry) = entry {
            let run_id = entry.run_id;
            if let Ok(mut snap) = self.snapshot.lock()
                && snap.pending_ask_user.as_ref().is_some_and(|r| r.id == id)
            {
                snap.pending_ask_user = None;
                snap.phase = TaskPhase::Working;
            }
            let should_emit = matches!(
                reply,
                AskUserReply::Reply { .. } | AskUserReply::ResumedAfterManualAction
            );
            let _ = entry.tx.send(reply);
            if should_emit {
                let _ = self.events_tx.send(WorkerEvent::StatusChanged {
                    run_id,
                    phase: TaskPhase::Working,
                    label: "Working…".to_string(),
                });
            }
            true
        } else {
            false
        }
    }

    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<WorkerEvent> {
        self.events_tx.subscribe()
    }

    #[must_use]
    pub fn snapshot(&self) -> TaskSnapshot {
        self.snapshot.lock().map(|g| g.clone()).unwrap_or_default()
    }

    #[must_use]
    pub fn desktop_lease(&self) -> &DesktopControlLease {
        &self.desktop_lease
    }

    /// Attempts to execute a single safe, reversible speculative action without
    /// blocking, emitting `WorkerEvent::RunStarted`/`RunFinished`, or mutating
    /// `TaskSnapshot` into `Working`/`Completed`.
    ///
    /// Returns `Ok(false)` immediately if an active desktop task exists or the
    /// `desktop_lease` is already held.
    pub async fn try_execute_speculative_action(&self, action: Action) -> GlideResult<bool> {
        let is_safe_variant = matches!(
            action,
            Action::OpenTarget { .. } | Action::A11yInvoke { .. } | Action::Scroll { .. }
        );
        if !is_safe_variant {
            return Ok(false);
        }
        {
            let active = self
                .active_desktop
                .lock()
                .map_err(|_| GlideError::Provider("active_desktop mutex poisoned".into()))?;
            if active.is_some() {
                return Ok(false);
            }
        }
        let Some(_permit) = self.desktop_lease.try_acquire_owned() else {
            return Ok(false);
        };
        let Some(backend) = self.shared_backend.as_ref() else {
            return Ok(false);
        };
        match action {
            Action::OpenTarget { target } => {
                backend
                    .open_target(&target)
                    .await
                    .map_err(|e| GlideError::Provider(format!("speculative open_target: {e}")))?;
            }
            Action::A11yInvoke { node_id } => {
                backend
                    .a11y_invoke(&node_id)
                    .await
                    .map_err(|e| GlideError::Provider(format!("speculative a11y_invoke: {e}")))?;
            }
            Action::Scroll { x, y, clicks, .. } => {
                backend
                    .scroll(x, y, clicks)
                    .await
                    .map_err(|e| GlideError::Provider(format!("speculative scroll: {e}")))?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::Action;
    use crate::runner::StepReport;
    use crate::safety::RiskLevel;
    use crate::session::ConversationSession;

    #[tokio::test]
    async fn desktop_control_lease_is_exclusive() {
        let lease = DesktopControlLease::new();
        assert!(!lease.is_locked());
        let permit = lease.acquire_owned().await;
        assert!(lease.is_locked());
        assert!(lease.try_acquire_owned().is_none());
        drop(permit);
        assert!(!lease.is_locked());
        assert!(lease.try_acquire_owned().is_some());
    }

    #[tokio::test]
    async fn background_task_runs_concurrently_while_desktop_lease_held() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, None);
        let _held = supervisor.desktop_lease().acquire_owned().await;
        assert!(supervisor.desktop_lease().is_locked());

        let bg = supervisor.submit_background(
            "background check".into(),
            InputSource::Api,
            |_id, _cancel| async {
                Ok(RunOutcome {
                    prompt: "background check".into(),
                    source: "api".into(),
                    mode: ExecutionMode::Confirm,
                    backend: "mock".into(),
                    turns: 1,
                    steps: Vec::new(),
                    done_summary: Some("bg ok".into()),
                })
            },
        );
        let outcome = bg.wait().await.expect("background task completes");
        assert_eq!(outcome.done_summary.as_deref(), Some("bg ok"));
    }

    #[tokio::test]
    async fn cancel_drains_pending_confirm_and_ask_user() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, None);
        let (c_tx, c_rx) = oneshot::channel();
        let (a_tx, a_rx) = oneshot::channel();
        supervisor.pending_confirm.lock().unwrap().insert(
            "c1".into(),
            PendingConfirmEntry {
                run_id: 42,
                tx: c_tx,
            },
        );
        supervisor.pending_ask_user.lock().unwrap().insert(
            "a1".into(),
            PendingAskUserEntry {
                run_id: 42,
                tx: a_tx,
            },
        );
        supervisor.drain_pending_for_run(42);
        assert_eq!(c_rx.await.unwrap(), ConfirmDecision::Deny);
        assert_eq!(a_rx.await.unwrap(), AskUserReply::Cancel);
    }

    #[test]
    fn event_reducer_suppresses_raw_clicks_and_maps_aborted_to_cancelled() {
        let mut reducer = EventReducer::new(7);
        let step_ev = RunEvent::StepCompleted(StepReport {
            turn: 1,
            action: Action::Click {
                x: 10,
                y: 20,
                button: "left".into(),
                double: false,
                surface: None,
            },
            description: "click".into(),
            safety: crate::safety::SafetyDecision {
                risk: RiskLevel::Safe,
                reason: "safe".into(),
                block_kind: None,
            },
            executed: true,
            output: "clicked".into(),
        });
        match reducer.reduce_run_event(&step_ev) {
            Some(WorkerEvent::StepSummary {
                verb, target_xy, ..
            }) => {
                assert_eq!(verb, "Click");
                assert_eq!(target_xy, Some((10, 20)));
            }
            other => panic!("unexpected reduced event: {other:?}"),
        }

        let aborted = Ok(RunOutcome {
            prompt: "test".into(),
            source: "api".into(),
            mode: ExecutionMode::Confirm,
            backend: "mock".into(),
            turns: 1,
            steps: Vec::new(),
            done_summary: Some("Cancelled by user".into()),
        });
        match reducer.reduce_terminal(&aborted) {
            WorkerEvent::RunCancelled { run_id, .. } => assert_eq!(run_id, 7),
            other => panic!("expected RunCancelled, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn confirm_bridge_cancel_before_response_clears_pending() {
        let cancel = CancelSignal::new();
        let pending = Arc::new(Mutex::new(HashMap::new()));
        let (events_tx, _rx) = broadcast::channel(8);
        let snapshot = Arc::new(Mutex::new(TaskSnapshot::default()));
        let bridge = SupervisorConfirmBridge {
            run_id: 1,
            cancel: cancel.clone(),
            pending: Arc::clone(&pending),
            events_tx,
            snapshot: Arc::clone(&snapshot),
        };
        let req = ConfirmRequest {
            id: "req-1".into(),
            turn: 1,
            action: Action::Click {
                x: 10,
                y: 10,
                button: Default::default(),
                double: false,
                surface: None,
            },
            description: "click(10, 10)".into(),
            safety: crate::safety::SafetyDecision {
                risk: crate::safety::RiskLevel::Confirm,
                reason: "test".into(),
                block_kind: None,
            },
        };
        let cancel_clone = cancel.clone();
        tokio::spawn(async move {
            tokio::task::yield_now().await;
            cancel_clone.cancel();
        });
        let decision = bridge.confirm(&req).await.unwrap();
        assert_eq!(decision, ConfirmDecision::Deny);
        assert!(pending.lock().unwrap().is_empty());
        assert!(snapshot.lock().unwrap().pending_confirm.is_none());
    }

    #[tokio::test]
    async fn submit_computer_use_rapid_sequential_replacement_does_not_deadlock() {
        let session = Arc::new(Mutex::new(
            crate::session::ConversationSession::new_in_memory(),
        ));
        let supervisor = TaskSupervisor::new(session, None);
        let make_spec = |prompt: &str| RunSpec {
            prompt: prompt.to_string(),
            source: InputSource::Typed,
            kind: TaskKind::ComputerUse,
            mode: ExecutionMode::Confirm,
            provider: ProviderSpec::demo(),
            backend_kind: BackendKind::Demo,
            config: RunConfig::default(),
            trust_policy: None,
            target_window: None,
            scope: crate::runner::ExecutionScope::FullDesktop,
            scope_override: None,
            use_session: false,
            initial_run_state: None,
            semantic_judge: None,
            custom_planners: None,
            voice: None,
            cached_ocr: None,
            trace_bus: None,
            screen_hub: None,
            capture_guard: None,
        };
        let h1 = supervisor.submit_computer_use(make_spec("first")).unwrap();
        let h2 = supervisor.submit_computer_use(make_spec("second")).unwrap();
        let _ = h1.wait().await;
        let _ = h2.wait().await;
    }

    #[test]
    fn event_reducer_preserves_user_takeover_reason() {
        let mut reducer = EventReducer::new(42);
        let _ = reducer.reduce_run_event(&RunEvent::Interrupted {
            reason: "User takeover detected".to_string(),
        });
        match reducer.reduce_terminal(&Err(GlideError::Cancelled)) {
            WorkerEvent::RunCancelled { run_id, reason } => {
                assert_eq!(run_id, 42);
                assert_eq!(reason.as_deref(), Some("user_takeover"));
            }
            other => panic!("unexpected terminal event: {other:?}"),
        }

        let mut other_reducer = EventReducer::new(43);
        let _ = other_reducer.reduce_run_event(&RunEvent::Interrupted {
            reason: "hotkey".to_string(),
        });
        match other_reducer.reduce_terminal(&Err(GlideError::Cancelled)) {
            WorkerEvent::RunCancelled { run_id, reason } => {
                assert_eq!(run_id, 43);
                assert_eq!(reason.as_deref(), Some("hotkey"));
            }
            other => panic!("unexpected terminal event: {other:?}"),
        }
    }
}
