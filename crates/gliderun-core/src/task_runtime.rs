//! Unified task supervision, exclusive desktop-control leasing, and event reduction.
//!
//! `TaskSupervisor` owns:
//! - [`DesktopControlLease`]: `Semaphore(1)` serializing all [`TaskKind::ComputerUse`] workers.
//! - Concurrent [`TaskKind::Background`] workers that never touch the desktop lease.
//! - Pending `Confirm` / `AskUser` oneshot gates drained atomically on cancel or replacement.
//! - [`EventReducer`] translating internal [`RunEvent`]s into clean [`WorkerEvent`]s.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axp_cu::ScreenCapture;
use serde::{Deserialize, Serialize};
use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore, broadcast, oneshot};

use crate::action::Action;
use crate::axp_native::AxpNativeRegistry;
use crate::backend::{BackendKind, DesktopBackend};
use crate::config::ActionSpeed;
use crate::error::{GlideError, GlideResult};
use crate::execution::{
    ActionExecutor, ActionOutcome, ActionProposal, DEFAULT_LEASE_TIMEOUT,
    DEFAULT_LIVE_ACTION_TIMEOUT, DEFAULT_SPECULATIVE_TIMEOUT, ExecutionPolicyInput,
    ExecutionResult, Preconditions, ProposalOrigin, ResourceScheduler,
};
use crate::provider::{PlannerRegistry, ProviderSpec};
use crate::runner::{
    AskUserHandler, AskUserReply, AskUserRequest, CancelSignal, ConfirmDecision, ConfirmHandler,
    ConfirmRequest, ExecutionMode, ExecutionScope, GlideRunner, RunConfig, RunEvent, RunOutcome,
};
use crate::safety::{SemanticSafetyJudge, TrustPolicy};
use crate::session::{InputSource, SharedSession, TurnOutcome};
use crate::state::RunState;
use crate::trace::{TraceBus, TraceEvent, now_timestamp_ms};
use crate::voice::VoiceRegistry;
use gliderun_types::SubmissionPolicy;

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
/// Supports priority reservation so active tasks release the lease during LLM
/// planning without low-priority speculative actions cutting in and thrashing.
#[derive(Clone)]
pub struct DesktopControlLease {
    sem: Arc<Semaphore>,
    priority_run_id: Arc<AtomicU64>,
    priority_notify: Arc<Notify>,
}

/// RAII guard clearing a [`DesktopControlLease`] priority reservation on drop.
pub struct PriorityLeaseGuard {
    lease: DesktopControlLease,
    run_id: RunId,
}

impl Drop for PriorityLeaseGuard {
    fn drop(&mut self) {
        self.lease.clear_priority_run(self.run_id);
    }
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
            priority_run_id: Arc::new(AtomicU64::new(0)),
            priority_notify: Arc::new(Notify::new()),
        }
    }

    pub fn try_acquire_owned(&self) -> Option<OwnedSemaphorePermit> {
        Arc::clone(&self.sem).try_acquire_owned().ok()
    }

    /// Tries to acquire the lease only when no *other* task holds a priority reservation.
    pub fn try_acquire_owned_for(&self, task_id: RunId) -> Option<OwnedSemaphorePermit> {
        if self.has_conflicting_priority(task_id) {
            return None;
        }
        let permit = self.try_acquire_owned()?;
        if self.has_conflicting_priority(task_id) {
            drop(permit);
            return None;
        }
        Some(permit)
    }

    pub async fn acquire_owned(&self) -> OwnedSemaphorePermit {
        Arc::clone(&self.sem)
            .acquire_owned()
            .await
            .expect("desktop lease closed")
    }

    /// Reserves priority for `run_id` while it alternates between planning and execution.
    pub fn set_priority_run(&self, run_id: RunId) {
        self.priority_run_id.store(run_id, Ordering::Release);
    }

    /// Clears the priority reservation if it is currently held by `run_id`.
    pub fn clear_priority_run(&self, run_id: RunId) {
        if self
            .priority_run_id
            .compare_exchange(run_id, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            self.priority_notify.notify_waiters();
        }
    }

    /// Reserves priority for `run_id` and returns an RAII guard clearing it on drop.
    #[must_use]
    pub fn reserve_priority(&self, run_id: RunId) -> PriorityLeaseGuard {
        self.set_priority_run(run_id);
        PriorityLeaseGuard {
            lease: self.clone(),
            run_id,
        }
    }

    #[must_use]
    pub fn has_conflicting_priority(&self, task_id: RunId) -> bool {
        let holder = self.priority_run_id.load(Ordering::Acquire);
        holder != 0 && holder != task_id
    }

    /// Acquires the lease fail-closed with a timeout and cancellation signal,
    /// respecting any conflicting priority reservation until it clears or expires.
    pub async fn acquire_owned_for_task(
        &self,
        task_id: RunId,
        timeout: Duration,
        cancel: &CancelSignal,
    ) -> GlideResult<OwnedSemaphorePermit> {
        let timeout_msg = || {
            if timeout == Duration::from_secs(10) {
                "timed out waiting for desktop lease after 10s".to_string()
            } else {
                format!(
                    "timed out waiting for desktop lease after {}ms",
                    timeout.as_millis()
                )
            }
        };
        if cancel.is_cancelled() {
            return Err(GlideError::Cancelled);
        }
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            while self.has_conflicting_priority(task_id) {
                let notified = self.priority_notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if !self.has_conflicting_priority(task_id) {
                    break;
                }
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => return Err(GlideError::Cancelled),
                    () = tokio::time::sleep_until(deadline) => {
                        return Err(GlideError::Provider(timeout_msg()));
                    }
                    () = notified => {}
                }
            }

            let permit = tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(GlideError::Cancelled),
                () = tokio::time::sleep_until(deadline) => {
                    return Err(GlideError::Provider(timeout_msg()));
                }
                p = self.acquire_owned() => p,
            };

            // Recheck after acquiring to prevent racing with a priority reservation.
            if self.has_conflicting_priority(task_id) {
                drop(permit);
                continue;
            }
            return Ok(permit);
        }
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
    pub submission_policy: SubmissionPolicy,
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
    pub semantic_judge: Option<Arc<dyn SemanticSafetyJudge>>,
    pub use_session: bool,
    pub initial_run_state: Option<RunState>,
    pub target_window: Option<String>,
    pub submission_policy: SubmissionPolicy,
}

/// Specification for executing a single live-session action through [`ActionExecutor`].
pub struct LiveActionSpec {
    pub action: Action,
    pub mode: ExecutionMode,
    pub trust_policy: TrustPolicy,
    pub prompt_context: String,
    pub scope: ExecutionScope,
    pub expected_frame_seq: Option<u64>,
    pub expected_window_id: Option<String>,
    pub require_no_modal: bool,
    pub modal_detected: bool,
    pub active_window: Option<axp_cu::WindowInfo>,
    pub raw_a11y: Option<axp_cu::A11ySnapshot>,
    pub compact_a11y: Option<axp_cu::CompactA11ySnapshot>,
    pub ocr_candidates: Vec<axp_cu::reactive::ActionCandidate>,
    pub display: Option<axp_cu::DisplayGeometry>,
    pub target: Option<crate::safety::TargetInfo>,
    pub semantic_judge: Option<Arc<dyn SemanticSafetyJudge>>,
    pub screen_hub: Option<Arc<crate::screen_hub::WarmScreenHub>>,
    pub trace_bus: Option<TraceBus>,
    pub action_speed: ActionSpeed,
    pub recent_typed_in_shell: Option<String>,
    pub user_clarifications: Vec<(String, String)>,
    pub monitor_id: Option<String>,
    pub preferred_target_window: Option<String>,
    pub wait_for_confirm: bool,
    pub skip_settle: bool,
    pub cancel_signal: Option<CancelSignal>,
    pub dispatch_timeout: Option<Duration>,
    pub lease_timeout: Option<Duration>,
    pub backend_kind: BackendKind,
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
                    Action::AxpInvoke { .. } => ("AXP", None),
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

type PriorTaskWait = (RunId, Arc<AtomicBool>, Arc<Notify>);

struct TaskEntry {
    cancel: CancelSignal,
    done: Arc<AtomicBool>,
    done_notify: Arc<Notify>,
    #[allow(dead_code)]
    is_concurrent: bool,
}

#[derive(Default)]
struct SchedulerState {
    tasks: HashMap<RunId, TaskEntry>,
    foreground: Option<RunId>,
    queue: VecDeque<RunId>,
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
    scheduler: ResourceScheduler,
    sched_state: Arc<Mutex<SchedulerState>>,
    queue_notify: Arc<Notify>,
    children: Arc<Mutex<HashMap<RunId, Vec<RunId>>>>,
    pending_confirm: Arc<Mutex<HashMap<String, PendingConfirmEntry>>>,
    pending_ask_user: Arc<Mutex<HashMap<String, PendingAskUserEntry>>>,
    events_tx: broadcast::Sender<WorkerEvent>,
    snapshot: Arc<Mutex<TaskSnapshot>>,
    session: SharedSession,
    shared_backend: Option<Arc<DesktopBackend>>,
    axp_native: Option<Arc<AxpNativeRegistry>>,
    screen_hub: Option<Arc<crate::screen_hub::WarmScreenHub>>,
}

impl TaskSupervisor {
    #[must_use]
    pub fn new(session: SharedSession, shared_backend: Option<Arc<DesktopBackend>>) -> Self {
        let (events_tx, _) = broadcast::channel(256);
        let desktop_lease = DesktopControlLease::new();
        let scheduler = ResourceScheduler::new(desktop_lease.clone());
        Self {
            next_run_id: AtomicU64::new(1),
            desktop_lease,
            scheduler,
            sched_state: Arc::new(Mutex::new(SchedulerState::default())),
            queue_notify: Arc::new(Notify::new()),
            children: Arc::new(Mutex::new(HashMap::new())),
            pending_confirm: Arc::new(Mutex::new(HashMap::new())),
            pending_ask_user: Arc::new(Mutex::new(HashMap::new())),
            events_tx,
            snapshot: Arc::new(Mutex::new(TaskSnapshot::default())),
            session,
            shared_backend,
            axp_native: None,
            screen_hub: None,
        }
    }

    /// Attaches an outbound [`AxpNativeRegistry`] forwarded to all spawned runners/executors.
    #[must_use]
    pub fn with_axp_native(mut self, registry: Arc<AxpNativeRegistry>) -> Self {
        self.axp_native = Some(registry);
        self
    }

    #[must_use]
    pub fn axp_native(&self) -> Option<&Arc<AxpNativeRegistry>> {
        self.axp_native.as_ref()
    }

    /// Attaches a shared [`crate::screen_hub::WarmScreenHub`] used for fresh speculative commit evidence.
    #[must_use]
    pub fn with_screen_hub(mut self, hub: Arc<crate::screen_hub::WarmScreenHub>) -> Self {
        self.screen_hub = Some(hub);
        self
    }

    /// Registers `child` under `parent` so cancelling `parent` cancels its subtree.
    pub fn register_child(&self, parent: RunId, child: RunId) {
        if parent == child {
            return;
        }
        if let Ok(mut map) = self.children.lock() {
            let entry = map.entry(parent).or_default();
            if !entry.contains(&child) {
                entry.push(child);
            }
        }
    }

    /// Returns a [`TaskSupervisor`] action executor sharing this supervisor's backend, lease, and scheduler.
    #[must_use]
    pub fn action_executor(&self) -> Option<ActionExecutor> {
        self.shared_backend.as_ref().map(|b| {
            let exec = ActionExecutor::new(Arc::clone(b), self.desktop_lease.clone())
                .with_scheduler(self.scheduler.clone());
            match &self.axp_native {
                Some(reg) => exec.with_axp_native(Arc::clone(reg)),
                None => exec,
            }
        })
    }

    fn enqueue_or_claim_task(
        &self,
        run_id: RunId,
        policy: SubmissionPolicy,
        cancel: &CancelSignal,
        done: &Arc<AtomicBool>,
        done_notify: &Arc<Notify>,
    ) -> GlideResult<(Option<PriorTaskWait>, bool)> {
        if policy == SubmissionPolicy::Concurrent {
            let mut st = self
                .sched_state
                .lock()
                .map_err(|_| GlideError::Provider("sched_state mutex poisoned".into()))?;
            st.tasks.insert(
                run_id,
                TaskEntry {
                    cancel: cancel.clone(),
                    done: Arc::clone(done),
                    done_notify: Arc::clone(done_notify),
                    is_concurrent: true,
                },
            );
            drop(st);
            if let Ok(mut snap) = self.snapshot.lock() {
                snap.active_background_runs.push(run_id);
            }
            return Ok((None, false));
        }

        let (replace_target, must_wait) = {
            let mut st = self
                .sched_state
                .lock()
                .map_err(|_| GlideError::Provider("sched_state mutex poisoned".into()))?;
            match policy {
                SubmissionPolicy::RejectIfBusy => {
                    if st.foreground.is_some() || !st.queue.is_empty() {
                        return Err(GlideError::Provider("desktop busy".into()));
                    }
                    st.tasks.insert(
                        run_id,
                        TaskEntry {
                            cancel: cancel.clone(),
                            done: Arc::clone(done),
                            done_notify: Arc::clone(done_notify),
                            is_concurrent: false,
                        },
                    );
                    st.foreground = Some(run_id);
                    (None, false)
                }
                SubmissionPolicy::ReplaceForeground => {
                    let prior = st.foreground.take().and_then(|old_id| {
                        st.tasks.get(&old_id).map(|entry| {
                            entry.cancel.cancel();
                            (
                                old_id,
                                Arc::clone(&entry.done),
                                Arc::clone(&entry.done_notify),
                            )
                        })
                    });
                    st.tasks.insert(
                        run_id,
                        TaskEntry {
                            cancel: cancel.clone(),
                            done: Arc::clone(done),
                            done_notify: Arc::clone(done_notify),
                            is_concurrent: false,
                        },
                    );
                    st.foreground = Some(run_id);
                    (prior, false)
                }
                SubmissionPolicy::Enqueue => {
                    st.tasks.insert(
                        run_id,
                        TaskEntry {
                            cancel: cancel.clone(),
                            done: Arc::clone(done),
                            done_notify: Arc::clone(done_notify),
                            is_concurrent: false,
                        },
                    );
                    if st.foreground.is_none() && st.queue.is_empty() {
                        st.foreground = Some(run_id);
                        (None, false)
                    } else {
                        st.queue.push_back(run_id);
                        (None, true)
                    }
                }
                SubmissionPolicy::Concurrent => unreachable!(),
            }
        };
        if let Some((old_id, _, _)) = &replace_target {
            self.drain_pending_for_run(*old_id);
            self.cancel_children_of(*old_id);
        }
        Ok((replace_target, must_wait))
    }

    pub fn submit_computer_use(&self, spec: RunSpec) -> GlideResult<TaskHandle> {
        let run_id = self.next_run_id.fetch_add(1, Ordering::Relaxed);
        let cancel = CancelSignal::new();
        let done = Arc::new(AtomicBool::new(false));
        let done_notify = Arc::new(Notify::new());
        let is_concurrent = spec.submission_policy == SubmissionPolicy::Concurrent;

        let (replace_target, must_wait_queue) = self.enqueue_or_claim_task(
            run_id,
            spec.submission_policy,
            &cancel,
            &done,
            &done_notify,
        )?;

        let effective_kind = if is_concurrent {
            TaskKind::Background
        } else {
            spec.kind
        };
        let _ = self.events_tx.send(WorkerEvent::RunStarted {
            run_id,
            prompt: spec.prompt.clone(),
            source: spec.source,
            kind: effective_kind,
        });

        let (outcome_tx, outcome_rx) = oneshot::channel();
        let desktop_lease = self.desktop_lease.clone();
        let scheduler = self.scheduler.clone();
        let sched_state = Arc::clone(&self.sched_state);
        let queue_notify = Arc::clone(&self.queue_notify);
        let children = Arc::clone(&self.children);
        let pending_confirm = Arc::clone(&self.pending_confirm);
        let pending_ask_user = Arc::clone(&self.pending_ask_user);
        let events_tx = self.events_tx.clone();
        let snapshot = Arc::clone(&self.snapshot);
        let session = Arc::clone(&self.session);
        let shared_backend = self.shared_backend.clone();
        let axp_native = self.axp_native.clone();

        tokio::spawn(async move {
            let mut cancelled_in_queue = false;
            if let Some((_, old_done, old_notify)) = replace_target {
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
                    res = tokio::time::timeout(Duration::from_secs(5), wait_fut) => {
                        if res.is_err() {
                            eprintln!(
                                "warn: run_id={run_id} timed out after 5s waiting for prior task to finish; acquiring desktop_lease fail-closed"
                            );
                        }
                    }
                    () = cancel.cancelled() => {}
                }
            } else if must_wait_queue {
                loop {
                    if cancel.is_cancelled() {
                        cancelled_in_queue = true;
                        break;
                    }
                    let notified = queue_notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    {
                        let mut st = sched_state.lock().unwrap_or_else(|e| e.into_inner());
                        if st.foreground.is_none() && st.queue.front() == Some(&run_id) {
                            let _ = st.queue.pop_front();
                            st.foreground = Some(run_id);
                            break;
                        }
                    }
                    tokio::select! {
                        biased;
                        () = cancel.cancelled() => {
                            cancelled_in_queue = true;
                            break;
                        }
                        () = notified => {}
                    }
                }
            }

            let lease_res = if cancelled_in_queue {
                Err(GlideError::Cancelled)
            } else if is_concurrent {
                if cancel.is_cancelled() {
                    Err(GlideError::Cancelled)
                } else {
                    Ok(None)
                }
            } else {
                desktop_lease
                    .acquire_owned_for_task(run_id, DEFAULT_LEASE_TIMEOUT, &cancel)
                    .await
                    .map(Some)
            };

            let mut reducer = EventReducer::new(run_id);
            let result = match lease_res {
                Err(GlideError::Cancelled) => {
                    emit_terminal_trace(
                        spec.trace_bus.as_ref(),
                        run_id,
                        &spec.prompt,
                        spec.source,
                        spec.mode,
                        &format!("{:?}", spec.provider),
                        TurnOutcome::Cancelled,
                        "cancelled_before_lease",
                    );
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
                }
                Err(err) => {
                    emit_terminal_trace(
                        spec.trace_bus.as_ref(),
                        run_id,
                        &spec.prompt,
                        spec.source,
                        spec.mode,
                        &format!("{:?}", spec.provider),
                        TurnOutcome::Failed,
                        "desktop_lease_timeout",
                    );
                    if spec.use_session
                        && let Ok(mut guard) = session.lock()
                    {
                        guard.record_turn_with_meta(
                            spec.prompt.clone(),
                            None,
                            Vec::new(),
                            None,
                            spec.source,
                            TurnOutcome::Failed,
                        );
                    }
                    Err(err)
                }
                Ok(initial_permit) => {
                    let _priority_guard = if is_concurrent {
                        None
                    } else {
                        if let Ok(mut snap) = snapshot.lock() {
                            snap.active_run_id = Some(run_id);
                            snap.phase = TaskPhase::Thinking;
                            snap.label = "Thinking…".to_string();
                            snap.pending_confirm = None;
                            snap.pending_ask_user = None;
                        }
                        drop(initial_permit);
                        Some(desktop_lease.reserve_priority(run_id))
                    };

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
                            .with_desktop_lease(desktop_lease.clone())
                            .with_scheduler(scheduler.clone())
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
                            if let Some(reg) = axp_native {
                                runner = runner.with_axp_native(reg);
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
                                                let _ = events_tx.send(
                                                    WorkerEvent::AnnotationEmitted {
                                                        run_id,
                                                        action: report.action.clone(),
                                                    },
                                                );
                                            }
                                            Action::ClearAnnotations => {
                                                let _ = events_tx.send(
                                                    WorkerEvent::AnnotationsCleared { run_id },
                                                );
                                            }
                                            _ => {}
                                        }
                                    }
                                    if let Some(worker_ev) = reducer.reduce_run_event(ev) {
                                        if let Ok(mut snap) = snapshot.lock() {
                                            match &worker_ev {
                                                WorkerEvent::StatusChanged {
                                                    phase, label, ..
                                                } => {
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
                }
            };

            let terminal = reducer.reduce_terminal(&result);

            drain_pending_maps(&pending_confirm, &pending_ask_user, run_id);
            if let Ok(mut st) = sched_state.lock() {
                st.tasks.remove(&run_id);
                st.queue.retain(|id| *id != run_id);
                if st.foreground == Some(run_id) {
                    st.foreground = None;
                }
                queue_notify.notify_waiters();
            }
            if is_concurrent {
                if let Ok(mut map) = children.lock() {
                    map.remove(&run_id);
                    for list in map.values_mut() {
                        list.retain(|id| *id != run_id);
                    }
                }
                if let Ok(mut snap) = snapshot.lock() {
                    snap.active_background_runs.retain(|id| *id != run_id);
                }
            } else {
                if let Ok(mut map) = children.lock() {
                    map.remove(&run_id);
                }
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
            }

            let _ = events_tx.send(terminal);

            done.store(true, Ordering::Release);
            done_notify.notify_waiters();

            let _ = outcome_tx.send(result);
        });

        Ok(TaskHandle {
            run_id,
            kind: effective_kind,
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
        let is_concurrent = spec.submission_policy == SubmissionPolicy::Concurrent;

        let (replace_target, must_wait_queue) = self.enqueue_or_claim_task(
            run_id,
            spec.submission_policy,
            &cancel,
            &done,
            &done_notify,
        )?;

        let effective_kind = if is_concurrent {
            TaskKind::Background
        } else {
            TaskKind::ComputerUse
        };
        let _ = self.events_tx.send(WorkerEvent::RunStarted {
            run_id,
            prompt: String::new(),
            source: InputSource::Typed,
            kind: effective_kind,
        });

        let (outcome_tx, outcome_rx) = oneshot::channel();
        let desktop_lease = self.desktop_lease.clone();
        let scheduler = self.scheduler.clone();
        let sched_state = Arc::clone(&self.sched_state);
        let queue_notify = Arc::clone(&self.queue_notify);
        let children = Arc::clone(&self.children);
        let pending_confirm = Arc::clone(&self.pending_confirm);
        let pending_ask_user = Arc::clone(&self.pending_ask_user);
        let events_tx = self.events_tx.clone();
        let snapshot = Arc::clone(&self.snapshot);
        let session = Arc::clone(&self.session);
        let shared_backend = self.shared_backend.clone();
        let axp_native = self.axp_native.clone();

        tokio::spawn(async move {
            let mut cancelled_in_queue = false;
            if let Some((_, old_done, old_notify)) = replace_target {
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
                    res = tokio::time::timeout(Duration::from_secs(5), wait_fut) => {
                        if res.is_err() {
                            eprintln!(
                                "warn: run_id={run_id} timed out after 5s waiting for prior task to finish; acquiring desktop_lease fail-closed"
                            );
                        }
                    }
                    () = cancel.cancelled() => {}
                }
            } else if must_wait_queue {
                loop {
                    if cancel.is_cancelled() {
                        cancelled_in_queue = true;
                        break;
                    }
                    let notified = queue_notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    {
                        let mut st = sched_state.lock().unwrap_or_else(|e| e.into_inner());
                        if st.foreground.is_none() && st.queue.front() == Some(&run_id) {
                            let _ = st.queue.pop_front();
                            st.foreground = Some(run_id);
                            break;
                        }
                    }
                    tokio::select! {
                        biased;
                        () = cancel.cancelled() => {
                            cancelled_in_queue = true;
                            break;
                        }
                        () = notified => {}
                    }
                }
            }

            let lease_res = if cancelled_in_queue {
                Err(GlideError::Cancelled)
            } else if is_concurrent {
                if cancel.is_cancelled() {
                    Err(GlideError::Cancelled)
                } else {
                    Ok(None)
                }
            } else {
                desktop_lease
                    .acquire_owned_for_task(run_id, DEFAULT_LEASE_TIMEOUT, &cancel)
                    .await
                    .map(Some)
            };

            let mut reducer = EventReducer::new(run_id);
            let result = match lease_res {
                Err(GlideError::Cancelled) => {
                    emit_terminal_trace(
                        spec.trace_bus.as_ref(),
                        run_id,
                        "",
                        InputSource::Typed,
                        spec.mode,
                        "axp_act",
                        TurnOutcome::Cancelled,
                        "cancelled_before_lease",
                    );
                    Err(GlideError::Cancelled)
                }
                Err(err) => {
                    emit_terminal_trace(
                        spec.trace_bus.as_ref(),
                        run_id,
                        "",
                        InputSource::Typed,
                        spec.mode,
                        "axp_act",
                        TurnOutcome::Failed,
                        "desktop_lease_timeout",
                    );
                    Err(err)
                }
                Ok(initial_permit) => {
                    let _priority_guard = if is_concurrent {
                        None
                    } else {
                        if let Ok(mut snap) = snapshot.lock() {
                            snap.active_run_id = Some(run_id);
                            snap.phase = TaskPhase::Working;
                            snap.label = "Acting…".to_string();
                            snap.pending_confirm = None;
                            snap.pending_ask_user = None;
                        }
                        drop(initial_permit);
                        Some(desktop_lease.reserve_priority(run_id))
                    };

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
                            .with_desktop_lease(desktop_lease.clone())
                            .with_scheduler(scheduler.clone())
                            .with_config(spec.config)
                            .with_cancel_signal(cancel.clone())
                            .with_run_id(run_id)
                            .with_target_window(spec.target_window);

                            if spec.use_session {
                                runner = runner.with_session(Arc::clone(&session));
                            }
                            if let Some(state) = spec.initial_run_state {
                                runner = runner.with_initial_run_state(state);
                            }
                            if let Some(reg) = axp_native {
                                runner = runner.with_axp_native(reg);
                            }
                            if let Some(judge) = spec.semantic_judge {
                                runner = runner.with_semantic_judge(judge);
                            }
                            if spec.wait_for_confirm {
                                runner = runner.with_confirm_handler(Arc::new(
                                    SupervisorConfirmBridge {
                                        run_id,
                                        cancel: cancel.clone(),
                                        pending: Arc::clone(&pending_confirm),
                                        events_tx: events_tx.clone(),
                                        snapshot: Arc::clone(&snapshot),
                                    },
                                ));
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
                            let trace_bus_for_finish = spec.trace_bus.clone();
                            if let Some(bus) = spec.trace_bus {
                                bus.emit(TraceEvent::RunStarted {
                                    run_id,
                                    prompt: String::new(),
                                    input_source: InputSource::Typed,
                                    mode: spec.mode,
                                    provider: "axp_act".to_string(),
                                    timestamp_ms: now_timestamp_ms(),
                                });
                                runner = runner.with_trace_bus(bus);
                            }

                            let run_res = runner
                                .run_actions(spec.actions, spec.expected_frame_seq, |ev| {
                                    if let RunEvent::StepCompleted(report) = ev
                                        && report.executed
                                    {
                                        match &report.action {
                                            Action::Annotate { .. } => {
                                                let _ = events_tx.send(
                                                    WorkerEvent::AnnotationEmitted {
                                                        run_id,
                                                        action: report.action.clone(),
                                                    },
                                                );
                                            }
                                            Action::ClearAnnotations => {
                                                let _ = events_tx.send(
                                                    WorkerEvent::AnnotationsCleared { run_id },
                                                );
                                            }
                                            _ => {}
                                        }
                                    }
                                    if let Some(worker_ev) = reducer.reduce_run_event(ev) {
                                        if let Ok(mut snap) = snapshot.lock() {
                                            match &worker_ev {
                                                WorkerEvent::StatusChanged {
                                                    phase, label, ..
                                                } => {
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
                                .await;

                            if let Some(bus) = trace_bus_for_finish {
                                let (outcome, turns, reason) = match &run_res {
                                    Ok(out) => (TurnOutcome::Completed, out.turns, None),
                                    Err(GlideError::Cancelled) => {
                                        (TurnOutcome::Cancelled, 0, Some("cancelled".to_string()))
                                    }
                                    Err(err) => (TurnOutcome::Failed, 0, Some(err.to_string())),
                                };
                                bus.emit(TraceEvent::RunFinished {
                                    run_id,
                                    outcome,
                                    turns,
                                    reason,
                                    timestamp_ms: now_timestamp_ms(),
                                });
                            }
                            run_res
                        }
                        Err(err) => Err(err.into()),
                    }
                }
            };

            let terminal = reducer.reduce_terminal(&result);

            drain_pending_maps(&pending_confirm, &pending_ask_user, run_id);
            if let Ok(mut st) = sched_state.lock() {
                st.tasks.remove(&run_id);
                st.queue.retain(|id| *id != run_id);
                if st.foreground == Some(run_id) {
                    st.foreground = None;
                }
                queue_notify.notify_waiters();
            }
            if is_concurrent {
                if let Ok(mut map) = children.lock() {
                    map.remove(&run_id);
                    for list in map.values_mut() {
                        list.retain(|id| *id != run_id);
                    }
                }
                if let Ok(mut snap) = snapshot.lock() {
                    snap.active_background_runs.retain(|id| *id != run_id);
                }
            } else {
                if let Ok(mut map) = children.lock() {
                    map.remove(&run_id);
                }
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
            }

            let _ = events_tx.send(terminal);

            done.store(true, Ordering::Release);
            done_notify.notify_waiters();

            let _ = outcome_tx.send(result);
        });

        Ok(TaskHandle {
            run_id,
            kind: effective_kind,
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
        let done = Arc::new(AtomicBool::new(false));
        let done_notify = Arc::new(Notify::new());

        if let Ok(mut st) = self.sched_state.lock() {
            st.tasks.insert(
                run_id,
                TaskEntry {
                    cancel: cancel.clone(),
                    done: Arc::clone(&done),
                    done_notify: Arc::clone(&done_notify),
                    is_concurrent: true,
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
        let sched_state = Arc::clone(&self.sched_state);
        let children = Arc::clone(&self.children);
        let events_tx = self.events_tx.clone();
        let snapshot = Arc::clone(&self.snapshot);

        tokio::spawn(async move {
            let result = work(run_id, cancel).await;
            if let Ok(mut st) = sched_state.lock() {
                st.tasks.remove(&run_id);
            }
            if let Ok(mut map) = children.lock() {
                map.remove(&run_id);
                for list in map.values_mut() {
                    list.retain(|id| *id != run_id);
                }
            }
            if let Ok(mut snap) = snapshot.lock() {
                snap.active_background_runs.retain(|id| *id != run_id);
            }
            done.store(true, Ordering::Release);
            done_notify.notify_waiters();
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

    fn collect_descendants(&self, root: RunId) -> Vec<RunId> {
        let mut visited = HashSet::new();
        let mut stack = vec![root];
        let mut out = Vec::new();
        let map = self.children.lock().ok();
        while let Some(curr) = stack.pop() {
            if !visited.insert(curr) {
                continue;
            }
            out.push(curr);
            if let Some(ref map) = map
                && let Some(kids) = map.get(&curr)
            {
                stack.extend(kids.iter().copied());
            }
        }
        out
    }

    fn cancel_children_of(&self, parent: RunId) {
        let ids: Vec<RunId> = self
            .collect_descendants(parent)
            .into_iter()
            .filter(|id| *id != parent)
            .collect();
        for id in ids {
            self.cancel_single_id(id);
        }
    }

    fn cancel_single_id(&self, id: RunId) -> bool {
        let mut cancelled = false;
        if let Ok(st) = self.sched_state.lock()
            && let Some(entry) = st.tasks.get(&id)
        {
            entry.cancel.cancel();
            cancelled = true;
        }
        if cancelled {
            self.drain_pending_for_run(id);
        }
        cancelled
    }

    /// Cancels every running foreground, queued FIFO, and concurrent task.
    pub fn cancel_all(&self) -> usize {
        let ids: Vec<RunId> = self
            .sched_state
            .lock()
            .map(|st| st.tasks.keys().copied().collect())
            .unwrap_or_default();
        let mut count = 0usize;
        for id in ids {
            if self.cancel_single_id(id) {
                count += 1;
            }
        }
        count
    }

    pub fn cancel(&self, run_id: Option<RunId>) -> bool {
        let Some(root_id) = run_id else {
            return self.cancel_all() > 0;
        };
        let mut any = false;
        for id in self.collect_descendants(root_id) {
            if self.cancel_single_id(id) {
                any = true;
            }
        }
        any
    }

    fn drain_pending_for_run(&self, run_id: RunId) {
        drain_pending_maps(&self.pending_confirm, &self.pending_ask_user, run_id);
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_terminal_trace(
    bus: Option<&TraceBus>,
    run_id: RunId,
    prompt: &str,
    input_source: InputSource,
    mode: ExecutionMode,
    provider: &str,
    outcome: TurnOutcome,
    reason: &str,
) {
    let Some(bus) = bus else {
        return;
    };
    let now_ms = now_timestamp_ms();
    bus.emit(TraceEvent::RunStarted {
        run_id,
        prompt: prompt.to_string(),
        input_source,
        mode,
        provider: provider.to_string(),
        timestamp_ms: now_ms,
    });
    bus.emit(TraceEvent::RunFinished {
        run_id,
        outcome,
        turns: 0,
        reason: Some(reason.to_string()),
        timestamp_ms: now_ms,
    });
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

    #[must_use]
    pub fn scheduler(&self) -> &ResourceScheduler {
        &self.scheduler
    }

    /// Executes a single live-session action through [`ActionExecutor`], enforcing
    /// lease acquisition, precondition revalidation, policy/semantic-judge evaluation,
    /// `Confirm` prompting (never auto-allowing `Confirm`), self-window bounds, and
    /// `OwnedInputGuard` drag button tracking.
    pub async fn execute_live_action(&self, spec: LiveActionSpec) -> GlideResult<ExecutionResult> {
        let run_id = self.next_run_id.fetch_add(1, Ordering::Relaxed);
        let cancel = spec.cancel_signal.unwrap_or_default();
        let backend = if spec.backend_kind == BackendKind::Auto {
            if let Some(b) = self.shared_backend.as_ref() {
                Arc::clone(b)
            } else {
                Arc::new(DesktopBackend::resolve(BackendKind::Auto)?)
            }
        } else {
            Arc::new(DesktopBackend::resolve(spec.backend_kind)?)
        };
        let mut executor = ActionExecutor::new(backend, self.desktop_lease.clone())
            .with_scheduler(self.scheduler.clone());
        if let Some(reg) = self.axp_native.as_ref() {
            executor = executor.with_axp_native(Arc::clone(reg));
        }
        let confirm_bridge = spec.wait_for_confirm.then(|| SupervisorConfirmBridge {
            run_id,
            cancel: cancel.clone(),
            pending: Arc::clone(&self.pending_confirm),
            events_tx: self.events_tx.clone(),
            snapshot: Arc::clone(&self.snapshot),
        });
        let proposal = ActionProposal {
            id: format!("live-{run_id}"),
            task_id: run_id,
            action: spec.action,
            target: spec.target,
            preconditions: Preconditions {
                expected_frame_seq: spec.expected_frame_seq,
                expected_window_id: spec.expected_window_id,
                pinned_window_id: None,
                execution_scope: spec.scope,
                require_no_modal: spec.require_no_modal,
                observation: None,
            },
            expected_effect: None,
            origin: ProposalOrigin::Live,
        };
        let approve_all = AtomicBool::new(false);
        let mut expected_cursor: Option<(i32, i32)> = None;
        let takeover = AtomicBool::new(false);
        let mut recent_copy_window: Option<String> = None;
        let mut last_editable: Option<String> = None;
        let input = ExecutionPolicyInput {
            turn: 1,
            step: 1,
            mode: spec.mode,
            trust_policy: &spec.trust_policy,
            action_speed: spec.action_speed,
            prompt_context: &spec.prompt_context,
            raw_a11y: spec.raw_a11y.as_ref(),
            compact_a11y: spec.compact_a11y.as_ref(),
            active_window: spec.active_window.as_ref(),
            modal_detected: spec.modal_detected,
            recent_copy_window: &mut recent_copy_window,
            recent_typed_in_shell: spec.recent_typed_in_shell.as_deref(),
            user_clarifications: &spec.user_clarifications,
            ocr_candidates: &spec.ocr_candidates,
            display: spec.display.as_ref(),
            monitor_id: spec.monitor_id.as_deref(),
            preferred_target_window: spec.preferred_target_window.as_deref(),
            skip_settle: spec.skip_settle,
            approve_all: &approve_all,
            expected_cursor: &mut expected_cursor,
            takeover: &takeover,
            last_targeted_editable_node_id: &mut last_editable,
            monitor: None,
            reused_pre_frame: None,
            screen_hub: spec.screen_hub.as_ref(),
            confirm_handler: confirm_bridge.as_ref().map(|b| b as &dyn ConfirmHandler),
            semantic_judge: spec.semantic_judge.as_deref(),
            trace_bus: spec.trace_bus.as_ref(),
            cancel_signal: &cancel,
            dispatch_timeout: spec.dispatch_timeout.or(Some(DEFAULT_LIVE_ACTION_TIMEOUT)),
        };
        let result = executor
            .execute(
                proposal,
                spec.lease_timeout.unwrap_or(DEFAULT_LEASE_TIMEOUT),
                input,
            )
            .await;
        drain_pending_maps(&self.pending_confirm, &self.pending_ask_user, run_id);
        result
    }

    /// Executes a speculative [`ActionProposal`] through [`ActionExecutor`], enforcing
    /// lease availability, policy checks, self-window bounds, `CancelSignal`, and a
    /// bounded dispatch timeout so speculation never hangs holding the lease.
    pub async fn try_execute_speculative_proposal(
        &self,
        proposal: ActionProposal,
    ) -> GlideResult<ActionOutcome> {
        let is_safe_variant = matches!(
            proposal.action,
            Action::OpenTarget { .. } | Action::A11yInvoke { .. } | Action::Scroll { .. }
        );
        if !is_safe_variant {
            return Ok(ActionOutcome::Rejected {
                risk: crate::safety::RiskLevel::Blocked,
                reason: "action variant not eligible for speculative execution".to_string(),
                block_kind: None,
            });
        }
        {
            let st = self
                .sched_state
                .lock()
                .map_err(|_| GlideError::Provider("sched_state mutex poisoned".into()))?;
            if st.foreground.is_some() {
                return Ok(ActionOutcome::PreconditionChanged {
                    reason: "active desktop task running".to_string(),
                });
            }
        }
        if self.desktop_lease.has_conflicting_priority(0) {
            return Ok(ActionOutcome::PreconditionChanged {
                reason: "desktop lease reserved by active task".to_string(),
            });
        }
        let Some(permit) = self.desktop_lease.try_acquire_owned_for(0) else {
            return Ok(ActionOutcome::PreconditionChanged {
                reason: "desktop lease busy".to_string(),
            });
        };
        let Some(backend) = self.shared_backend.as_ref() else {
            return Ok(ActionOutcome::PreconditionChanged {
                reason: "no shared backend configured".to_string(),
            });
        };

        let mut executor = ActionExecutor::new(Arc::clone(backend), self.desktop_lease.clone())
            .with_scheduler(self.scheduler.clone());
        if let Some(reg) = self.axp_native.as_ref() {
            executor = executor.with_axp_native(Arc::clone(reg));
        }
        let trust_policy = TrustPolicy::load_default();
        let cancel = CancelSignal::new();
        let approve_all = AtomicBool::new(false);
        let mut expected_cursor: Option<(i32, i32)> = None;
        let takeover = AtomicBool::new(false);
        let mut recent_copy_window: Option<String> = None;
        let mut last_editable: Option<String> = None;
        let active_window = if matches!(**backend, DesktopBackend::Demo) {
            None
        } else {
            backend.active_window().await.ok().flatten()
        };
        let input = ExecutionPolicyInput {
            turn: 1,
            step: 1,
            mode: ExecutionMode::Confirm,
            trust_policy: &trust_policy,
            action_speed: ActionSpeed::default(),
            prompt_context: "",
            raw_a11y: None,
            compact_a11y: None,
            active_window: active_window.as_ref(),
            modal_detected: false,
            recent_copy_window: &mut recent_copy_window,
            recent_typed_in_shell: None,
            user_clarifications: &[],
            ocr_candidates: &[],
            display: None,
            monitor_id: None,
            preferred_target_window: None,
            skip_settle: true,
            approve_all: &approve_all,
            expected_cursor: &mut expected_cursor,
            takeover: &takeover,
            last_targeted_editable_node_id: &mut last_editable,
            monitor: None,
            reused_pre_frame: None,
            screen_hub: self.screen_hub.as_ref(),
            confirm_handler: None,
            semantic_judge: None,
            trace_bus: None,
            cancel_signal: &cancel,
            dispatch_timeout: Some(DEFAULT_SPECULATIVE_TIMEOUT),
        };
        let mut spec_proposal = proposal;
        spec_proposal.origin = ProposalOrigin::Speculative;
        spec_proposal.preconditions.require_no_modal = true;
        let res = executor
            .execute_with_lease(spec_proposal, &permit, input)
            .await?;
        Ok(res.outcome)
    }

    /// Attempts to execute a single safe, reversible speculative action through
    /// [`ActionExecutor`] without blocking, emitting `WorkerEvent::RunStarted`/`RunFinished`,
    /// or mutating `TaskSnapshot` into `Working`/`Completed`.
    ///
    /// Returns `Ok(false)` immediately if an active desktop task exists, the lease is busy,
    /// or policy/preconditions reject the action.
    pub async fn try_execute_speculative_action(&self, action: Action) -> GlideResult<bool> {
        let proposal = ActionProposal {
            id: format!("spec-{}", self.next_run_id.fetch_add(1, Ordering::Relaxed)),
            task_id: 0,
            action,
            target: None,
            preconditions: Preconditions {
                require_no_modal: true,
                ..Preconditions::default()
            },
            expected_effect: None,
            origin: ProposalOrigin::Speculative,
        };
        match self.try_execute_speculative_proposal(proposal).await? {
            ActionOutcome::Succeeded { .. } => Ok(true),
            ActionOutcome::Rejected { .. }
            | ActionOutcome::PreconditionChanged { .. }
            | ActionOutcome::Cancelled { .. } => Ok(false),
            ActionOutcome::UnknownEffect { reason, .. } | ActionOutcome::Failed { reason } => Err(
                GlideError::Provider(format!("speculative action: {reason}")),
            ),
        }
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
            outcome: None,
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
            submission_policy: SubmissionPolicy::ReplaceForeground,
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

    #[tokio::test]
    async fn desktop_lease_priority_blocks_conflicting_try_acquire() {
        let lease = DesktopControlLease::new();
        let guard = lease.reserve_priority(7);
        assert!(lease.has_conflicting_priority(0));
        assert!(lease.has_conflicting_priority(8));
        assert!(!lease.has_conflicting_priority(7));
        assert!(lease.try_acquire_owned_for(0).is_none());
        let p = lease.try_acquire_owned_for(7);
        assert!(p.is_some());
        drop(p);
        drop(guard);
        assert!(!lease.has_conflicting_priority(0));
        assert!(lease.try_acquire_owned_for(0).is_some());
    }

    #[tokio::test]
    async fn acquire_owned_for_task_respects_conflicting_priority() {
        let lease = DesktopControlLease::new();
        let guard = lease.reserve_priority(10);
        let cancel = CancelSignal::new();

        // Competing task times out even though semaphore is unlocked.
        let err = lease
            .acquire_owned_for_task(11, Duration::from_millis(40), &cancel)
            .await
            .expect_err("conflicting priority must block competing task");
        assert!(
            err.to_string()
                .contains("timed out waiting for desktop lease")
        );

        // Priority owner acquires immediately.
        let owner_permit = lease
            .acquire_owned_for_task(10, Duration::from_millis(100), &cancel)
            .await
            .expect("priority owner must acquire immediately");
        drop(owner_permit);

        // Once priority guard drops, competing task wakes and acquires.
        let lease_clone = lease.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            drop(guard);
        });
        let waiter_permit = lease_clone
            .acquire_owned_for_task(11, Duration::from_secs(1), &cancel)
            .await
            .expect("competing task acquires after priority clears");
        drop(waiter_permit);
    }

    #[tokio::test]
    async fn cancel_all_and_child_tree_cancel_background_tasks() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, None);

        let parent = supervisor.submit_background(
            "parent".into(),
            InputSource::Api,
            |_id, cancel| async move {
                cancel.cancelled().await;
                Err(GlideError::Cancelled)
            },
        );
        let child = supervisor.submit_background(
            "child".into(),
            InputSource::Api,
            |_id, cancel| async move {
                cancel.cancelled().await;
                Err(GlideError::Cancelled)
            },
        );
        supervisor.register_child(parent.run_id, child.run_id);
        assert!(supervisor.cancel(Some(parent.run_id)));
        assert!(matches!(parent.wait().await, Err(GlideError::Cancelled)));
        assert!(matches!(child.wait().await, Err(GlideError::Cancelled)));

        let bg = supervisor.submit_background(
            "bg-cancel-all".into(),
            InputSource::Api,
            |_id, cancel| async move {
                cancel.cancelled().await;
                Err(GlideError::Cancelled)
            },
        );
        assert!(supervisor.cancel(None));
        assert!(matches!(bg.wait().await, Err(GlideError::Cancelled)));
    }

    #[tokio::test]
    async fn speculative_action_rejects_blocked_open_target() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo)));
        let ran = supervisor
            .try_execute_speculative_action(Action::OpenTarget {
                target: "javascript:alert(1)".into(),
            })
            .await
            .expect("returns false instead of bypassing safety");
        assert!(!ran);
    }

    #[tokio::test]
    async fn execute_live_action_rejects_confirm_without_handler_in_live_mode() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo)));
        let res = supervisor
            .execute_live_action(LiveActionSpec {
                action: Action::Hotkey {
                    keys: vec!["ctrl".into(), "q".into()],
                },
                mode: ExecutionMode::Live,
                trust_policy: TrustPolicy::default(),
                prompt_context: "quit".into(),
                scope: ExecutionScope::FullDesktop,
                expected_frame_seq: None,
                expected_window_id: None,
                require_no_modal: false,
                modal_detected: false,
                active_window: None,
                raw_a11y: None,
                compact_a11y: None,
                ocr_candidates: Vec::new(),
                display: None,
                target: None,
                semantic_judge: None,
                screen_hub: None,
                trace_bus: None,
                action_speed: ActionSpeed::default(),
                recent_typed_in_shell: None,
                user_clarifications: Vec::new(),
                monitor_id: None,
                preferred_target_window: None,
                wait_for_confirm: false,
                skip_settle: true,
                cancel_signal: None,
                dispatch_timeout: None,
                lease_timeout: Some(Duration::from_secs(1)),
                backend_kind: BackendKind::Demo,
            })
            .await
            .expect("returns rejected result");
        assert!(!res.step_report.executed);
        assert!(matches!(
            res.outcome,
            ActionOutcome::Rejected {
                risk: crate::safety::RiskLevel::Confirm,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn submit_computer_use_lease_timeout_fails_closed_and_keeps_snapshot() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo)));
        let bus = TraceBus::default();
        let mut rx = bus.subscribe();
        let _held = supervisor.desktop_lease().acquire_owned().await;

        let handle = supervisor
            .submit_computer_use(RunSpec {
                prompt: "should wait for lease".into(),
                source: InputSource::Typed,
                kind: TaskKind::ComputerUse,
                mode: ExecutionMode::Live,
                provider: ProviderSpec::demo(),
                backend_kind: BackendKind::Demo,
                config: RunConfig::default(),
                trust_policy: None,
                target_window: None,
                scope: ExecutionScope::FullDesktop,
                scope_override: None,
                use_session: false,
                initial_run_state: None,
                semantic_judge: None,
                custom_planners: None,
                voice: None,
                cached_ocr: None,
                trace_bus: Some(bus),
                screen_hub: None,
                capture_guard: None,
                submission_policy: SubmissionPolicy::ReplaceForeground,
            })
            .unwrap();
        // Snapshot must NOT claim active_run_id before the lease is acquired.
        assert_eq!(supervisor.snapshot().active_run_id, None);
        // Cancel promptly so test stays fast while verifying cancelled trace emission.
        assert!(supervisor.cancel(Some(handle.run_id)));
        assert!(matches!(handle.wait().await, Err(GlideError::Cancelled)));

        let mut saw_finished = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, TraceEvent::RunFinished { .. }) {
                saw_finished = true;
            }
        }
        assert!(saw_finished);
    }

    #[tokio::test]
    async fn submit_computer_use_actions_emits_run_finished_on_cancel() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo)));
        let bus = TraceBus::default();
        let mut rx = bus.subscribe();
        let _held = supervisor.desktop_lease().acquire_owned().await;

        let handle = supervisor
            .submit_computer_use_actions(ActionBatchSpec {
                actions: vec![Action::Scroll {
                    x: 10,
                    y: 10,
                    clicks: -1,
                    surface: None,
                }],
                mode: ExecutionMode::Live,
                backend: BackendKind::Demo,
                expected_frame_seq: None,
                wait_for_confirm: false,
                screen_hub: None,
                capture_guard: None,
                trace_bus: Some(bus),
                config: RunConfig::default(),
                semantic_judge: None,
                use_session: false,
                initial_run_state: None,
                target_window: None,
                submission_policy: SubmissionPolicy::ReplaceForeground,
            })
            .unwrap();
        assert_eq!(supervisor.snapshot().active_run_id, None);
        assert!(supervisor.cancel(Some(handle.run_id)));
        assert!(matches!(handle.wait().await, Err(GlideError::Cancelled)));

        let mut saw_finished = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, TraceEvent::RunFinished { .. }) {
                saw_finished = true;
            }
        }
        assert!(saw_finished);
    }

    struct BarrierAxpClient {
        app_id: &'static str,
        barrier: Arc<tokio::sync::Barrier>,
    }

    impl crate::axp_native::AxpNativeClient for BarrierAxpClient {
        fn app_id(&self) -> &str {
            self.app_id
        }

        fn discover_capabilities(
            &self,
        ) -> axp_cu::BoxFuture<'_, GlideResult<Vec<gliderun_types::AxpCapabilityDescriptor>>>
        {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn invoke(
            &self,
            _capability: &str,
            _operation: &str,
            _params: serde_json::Value,
        ) -> axp_cu::BoxFuture<'_, GlideResult<gliderun_types::AxpInvokeResult>> {
            let barrier = Arc::clone(&self.barrier);
            Box::pin(async move {
                barrier.wait().await;
                Ok(gliderun_types::AxpInvokeResult {
                    ok: true,
                    output: serde_json::json!({ "ok": true }),
                    state_changed: false,
                    error: None,
                })
            })
        }
    }

    #[tokio::test]
    async fn submission_policy_concurrent_runs_independent_axp_tasks() {
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let reg = Arc::new(AxpNativeRegistry::new());
        reg.register(Arc::new(BarrierAxpClient {
            app_id: "app-a",
            barrier: Arc::clone(&barrier),
        }));
        reg.register(Arc::new(BarrierAxpClient {
            app_id: "app-b",
            barrier: Arc::clone(&barrier),
        }));

        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor =
            TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo))).with_axp_native(reg);
        let _held = supervisor.desktop_lease().acquire_owned().await;

        let make_batch = |app: &'static str| ActionBatchSpec {
            actions: vec![Action::AxpInvoke {
                app_id: app.into(),
                capability: "docs".into(),
                operation: "get_title".into(),
                params: serde_json::Value::Null,
            }],
            mode: ExecutionMode::Live,
            backend: BackendKind::Demo,
            expected_frame_seq: None,
            wait_for_confirm: false,
            screen_hub: None,
            capture_guard: None,
            trace_bus: None,
            config: RunConfig::default(),
            semantic_judge: None,
            use_session: false,
            initial_run_state: None,
            target_window: None,
            submission_policy: SubmissionPolicy::Concurrent,
        };

        let h1 = supervisor
            .submit_computer_use_actions(make_batch("app-a"))
            .expect("concurrent task a");
        let h2 = supervisor
            .submit_computer_use_actions(make_batch("app-b"))
            .expect("concurrent task b");
        assert_eq!(h1.kind, TaskKind::Background);
        assert_eq!(h2.kind, TaskKind::Background);

        let (r1, r2) = tokio::time::timeout(Duration::from_secs(2), async {
            (h1.wait().await, h2.wait().await)
        })
        .await
        .expect("both concurrent AXP tasks must cross the barrier without blocking");
        assert!(r1.expect("task a ok").steps[0].executed);
        assert!(r2.expect("task b ok").steps[0].executed);
    }

    #[tokio::test]
    async fn submission_policy_reject_if_busy_and_enqueue() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo)));
        let _held = supervisor.desktop_lease().acquire_owned().await;

        let make_batch = |policy| ActionBatchSpec {
            actions: vec![Action::Label {
                text: "step".into(),
            }],
            mode: ExecutionMode::Live,
            backend: BackendKind::Demo,
            expected_frame_seq: None,
            wait_for_confirm: false,
            screen_hub: None,
            capture_guard: None,
            trace_bus: None,
            config: RunConfig::default(),
            semantic_judge: None,
            use_session: false,
            initial_run_state: None,
            target_window: None,
            submission_policy: policy,
        };

        let h1 = supervisor
            .submit_computer_use_actions(make_batch(SubmissionPolicy::ReplaceForeground))
            .expect("first task submitted");
        let busy_err = supervisor
            .submit_computer_use_actions(make_batch(SubmissionPolicy::RejectIfBusy))
            .err()
            .expect("RejectIfBusy must fail while active_desktop is occupied");
        assert!(busy_err.to_string().contains("desktop busy"));

        // Enqueue must NOT cancel h1; both finish cleanly in order once lease releases.
        let h2 = supervisor
            .submit_computer_use_actions(make_batch(SubmissionPolicy::Enqueue))
            .expect("enqueued task submitted");
        drop(_held);

        let r1 = h1
            .wait()
            .await
            .expect("h1 must finish without cancellation");
        let r2 = h2.wait().await.expect("h2 must finish after h1");
        assert_eq!(r1.turns, 1);
        assert_eq!(r2.turns, 1);
    }

    fn label_batch(policy: SubmissionPolicy, label: &str) -> ActionBatchSpec {
        ActionBatchSpec {
            actions: vec![Action::Label { text: label.into() }],
            mode: ExecutionMode::Live,
            backend: BackendKind::Demo,
            expected_frame_seq: None,
            wait_for_confirm: false,
            screen_hub: None,
            capture_guard: None,
            trace_bus: None,
            config: RunConfig::default(),
            semantic_judge: None,
            use_session: false,
            initial_run_state: None,
            target_window: None,
            submission_policy: policy,
        }
    }

    #[tokio::test]
    async fn t17_enqueue_cancel_all_cancels_running_and_all_queued_tasks() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo)));
        let _held = supervisor.desktop_lease().acquire_owned().await;

        let a = supervisor
            .submit_computer_use_actions(label_batch(SubmissionPolicy::ReplaceForeground, "a"))
            .expect("submit a");
        let b = supervisor
            .submit_computer_use_actions(label_batch(SubmissionPolicy::Enqueue, "b"))
            .expect("enqueue b");
        let c = supervisor
            .submit_computer_use_actions(label_batch(SubmissionPolicy::Enqueue, "c"))
            .expect("enqueue c");

        let cancelled = supervisor.cancel_all();
        assert_eq!(cancelled, 3, "cancel_all must cancel A, B, and C");
        assert!(matches!(a.wait().await, Err(GlideError::Cancelled)));
        assert!(matches!(b.wait().await, Err(GlideError::Cancelled)));
        assert!(matches!(c.wait().await, Err(GlideError::Cancelled)));
    }

    #[tokio::test]
    async fn t18_cancelling_middle_queued_task_keeps_later_task_waiting_for_running_task() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo)));
        let _held = supervisor.desktop_lease().acquire_owned().await;

        let a = supervisor
            .submit_computer_use_actions(label_batch(SubmissionPolicy::ReplaceForeground, "a"))
            .expect("submit a");
        let b = supervisor
            .submit_computer_use_actions(label_batch(SubmissionPolicy::Enqueue, "b"))
            .expect("enqueue b");
        let c = supervisor
            .submit_computer_use_actions(label_batch(SubmissionPolicy::Enqueue, "c"))
            .expect("enqueue c");

        // Cancel middle task B while A still owns foreground.
        assert!(supervisor.cancel(Some(b.run_id)));
        assert!(matches!(b.wait().await, Err(GlideError::Cancelled)));

        // Foreground must still be A (not C!).
        let fg = supervisor.sched_state.lock().unwrap().foreground;
        assert_eq!(fg, Some(a.run_id));

        // Release desktop lease: A completes first, then C runs strictly after A.
        drop(_held);
        let ra = a.wait().await.expect("a completes");
        let rc = c.wait().await.expect("c completes after a");
        assert_eq!(ra.turns, 1);
        assert_eq!(rc.turns, 1);
    }

    #[tokio::test]
    async fn t19_cancelling_running_task_by_id_works_after_subsequent_tasks_enqueued() {
        let session = Arc::new(Mutex::new(ConversationSession::new_in_memory()));
        let supervisor = TaskSupervisor::new(session, Some(Arc::new(DesktopBackend::Demo)));
        let _held = supervisor.desktop_lease().acquire_owned().await;

        let a = supervisor
            .submit_computer_use_actions(label_batch(SubmissionPolicy::ReplaceForeground, "a"))
            .expect("submit a");
        let b = supervisor
            .submit_computer_use_actions(label_batch(SubmissionPolicy::Enqueue, "b"))
            .expect("enqueue b");

        // Cancelling A by ID must still find and cancel A even after B enqueued behind it.
        assert!(supervisor.cancel(Some(a.run_id)));
        assert!(matches!(a.wait().await, Err(GlideError::Cancelled)));

        // Once lease drops, queued B becomes foreground and completes cleanly.
        drop(_held);
        let rb = b.wait().await.expect("b promotes and completes");
        assert_eq!(rb.turns, 1);
    }
}
