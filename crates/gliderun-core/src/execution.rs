//! Unified action execution pipeline enforcing desktop leases, preconditions,
//! safety policy, confirmation gates, self-window protection, and bounded
//! dispatch with `UnknownEffect` classification.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axp_cu::reactive::candidates_from_a11y;
use axp_cu::{
    A11yFilter, A11yReader, A11ySnapshot, CompactA11ySnapshot, InputInjector, PatchVerifyConfig,
    ProbeTarget, RawFrame, ScreenCapture, UserTakeoverMonitor, WindowInfo, WindowManager,
    capture_pre_action, compact_a11y_snapshot, verify_patch, verify_post_action,
};
use tokio::sync::{OwnedRwLockReadGuard, OwnedRwLockWriteGuard, OwnedSemaphorePermit, RwLock};

use crate::action::Action;
use crate::axp_native::{AxpNativeRegistry, GenerationInvokeError};
use crate::backend::DesktopBackend;
use crate::config::ActionSpeed;
use crate::error::{GlideError, GlideResult};
use crate::perception::{
    CoordTransform, detect_foreground_modal_bounds, resolve_target_info_with_ocr_and_focused,
};
use crate::runner::{
    A11Y_READ_TIMEOUT, BackgroundActionTranslation, CancelSignal, ConfirmDecision, ConfirmHandler,
    ConfirmRequest, ExecutionMode, ExecutionScope, FOCUSED_NODE_TIMEOUT, ScopeCapture, StepReport,
    action_needs_pre_frame, effective_drag_duration_ms, is_copy_or_cut_hotkey,
    is_gliderun_protected_window, is_gliderun_window, post_action_check_for, settle_timeout_ms,
    translate_action_for_background_window, verify_pinned_window,
};
use crate::safety::{
    RiskLevel, SafetyContext, SafetyDecision, SemanticJudgeVerdict, SemanticSafetyJudge,
    TargetInfo, TrustPolicy, evaluate_action_with_context, needs_semantic_review,
    sanitize_untrusted_text,
};
use crate::screen_hub::WarmScreenHub;
use crate::state::format_action_human;
use crate::task_runtime::DesktopControlLease;
use crate::trace::{TraceBus, TraceEvent, now_timestamp_ms};

/// Default timeout for acquiring [`DesktopControlLease`] before failing closed.
pub const DEFAULT_LEASE_TIMEOUT: Duration = Duration::from_secs(10);
/// Default dispatch timeout for speculative actions so they never hold the desktop lease indefinitely.
pub const DEFAULT_SPECULATIVE_TIMEOUT: Duration = Duration::from_secs(5);
/// Default dispatch timeout for live-session actions.
pub const DEFAULT_LIVE_ACTION_TIMEOUT: Duration = Duration::from_secs(10);

pub use gliderun_types::{
    ActionOutcome, ActionProposal, EffectClass, ExecutionPhase, Preconditions, ProposalOrigin,
    ResourceRequirement,
};

static CONFIRM_SEQ: AtomicU64 = AtomicU64::new(1);

/// Lock-free tracker recording the current [`ExecutionPhase`] of an in-flight action.
#[derive(Clone, Debug)]
pub struct ExecutionPhaseTracker(Arc<AtomicU8>);

impl Default for ExecutionPhaseTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecutionPhaseTracker {
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(AtomicU8::new(Self::encode(
            ExecutionPhase::Preparing,
        ))))
    }

    pub fn set(&self, phase: ExecutionPhase) {
        self.0.store(Self::encode(phase), Ordering::Release);
    }

    #[must_use]
    pub fn get(&self) -> ExecutionPhase {
        Self::decode(self.0.load(Ordering::Acquire))
    }

    #[must_use]
    pub fn is_dispatching_or_later(&self) -> bool {
        self.0.load(Ordering::Acquire) >= Self::encode(ExecutionPhase::Dispatching)
    }

    const fn encode(phase: ExecutionPhase) -> u8 {
        match phase {
            ExecutionPhase::Preparing => 0,
            ExecutionPhase::Authorizing => 1,
            ExecutionPhase::WaitingResource => 2,
            ExecutionPhase::Dispatching => 3,
            ExecutionPhase::Verifying => 4,
            ExecutionPhase::Completed => 5,
        }
    }

    const fn decode(raw: u8) -> ExecutionPhase {
        match raw {
            0 => ExecutionPhase::Preparing,
            1 => ExecutionPhase::Authorizing,
            2 => ExecutionPhase::WaitingResource,
            3 => ExecutionPhase::Dispatching,
            4 => ExecutionPhase::Verifying,
            _ => ExecutionPhase::Completed,
        }
    }
}

/// RAII resource permit returned by [`ResourceScheduler`].
pub enum ResourcePermit {
    ObservationShared,
    DesktopInput(OwnedSemaphorePermit),
    AppShared(OwnedRwLockReadGuard<()>),
    AppExclusive(OwnedRwLockWriteGuard<()>),
}

/// Coordinates exclusive desktop input leases alongside per-app shared/exclusive locks
/// so structured AXP Native calls and read-only observations run without stalling on
/// physical OS input locks.
#[derive(Clone)]
pub struct ResourceScheduler {
    desktop_lease: DesktopControlLease,
    app_locks: Arc<Mutex<HashMap<String, Arc<RwLock<()>>>>>,
}

impl Default for ResourceScheduler {
    fn default() -> Self {
        Self::new(DesktopControlLease::new())
    }
}

impl ResourceScheduler {
    #[must_use]
    pub fn new(desktop_lease: DesktopControlLease) -> Self {
        Self {
            desktop_lease,
            app_locks: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    #[must_use]
    pub fn desktop_lease(&self) -> &DesktopControlLease {
        &self.desktop_lease
    }

    fn app_lock(&self, app_id: &str) -> Arc<RwLock<()>> {
        let key = app_id.trim().to_ascii_lowercase();
        let mut guard = self.app_locks.lock().unwrap_or_else(|e| e.into_inner());
        Arc::clone(
            guard
                .entry(key)
                .or_insert_with(|| Arc::new(RwLock::new(()))),
        )
    }

    /// Attempts to acquire the requested resource without waiting.
    #[must_use]
    pub fn try_acquire_for(
        &self,
        task_id: u64,
        req: &ResourceRequirement,
    ) -> Option<ResourcePermit> {
        match req {
            ResourceRequirement::ObservationShared => Some(ResourcePermit::ObservationShared),
            ResourceRequirement::DesktopInput => self
                .desktop_lease
                .try_acquire_owned_for(task_id)
                .map(ResourcePermit::DesktopInput),
            ResourceRequirement::AppShared(app_id) => self
                .app_lock(app_id)
                .try_read_owned()
                .ok()
                .map(ResourcePermit::AppShared),
            ResourceRequirement::AppExclusive(app_id) => self
                .app_lock(app_id)
                .try_write_owned()
                .ok()
                .map(ResourcePermit::AppExclusive),
        }
    }

    /// Acquires the requested resource with timeout and cancellation safety.
    pub async fn acquire(
        &self,
        task_id: u64,
        req: &ResourceRequirement,
        timeout: Duration,
        cancel: &CancelSignal,
    ) -> GlideResult<ResourcePermit> {
        if cancel.is_cancelled() {
            return Err(GlideError::Cancelled);
        }
        match req {
            ResourceRequirement::ObservationShared => Ok(ResourcePermit::ObservationShared),
            ResourceRequirement::DesktopInput => self
                .desktop_lease
                .acquire_owned_for_task(task_id, timeout, cancel)
                .await
                .map(ResourcePermit::DesktopInput),
            ResourceRequirement::AppShared(app_id) => {
                let lock = self.app_lock(app_id);
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => Err(GlideError::Cancelled),
                    () = tokio::time::sleep(timeout) => Err(GlideError::Provider(format!(
                        "timed out waiting for shared app lock `{app_id}` after {}ms",
                        timeout.as_millis()
                    ))),
                    guard = lock.read_owned() => Ok(ResourcePermit::AppShared(guard)),
                }
            }
            ResourceRequirement::AppExclusive(app_id) => {
                let lock = self.app_lock(app_id);
                tokio::select! {
                    biased;
                    () = cancel.cancelled() => Err(GlideError::Cancelled),
                    () = tokio::time::sleep(timeout) => Err(GlideError::Provider(format!(
                        "timed out waiting for exclusive app lock `{app_id}` after {}ms",
                        timeout.as_millis()
                    ))),
                    guard = lock.write_owned() => Ok(ResourcePermit::AppExclusive(guard)),
                }
            }
        }
    }
}

/// Complete execution record returned by [`ActionExecutor`].
#[derive(Debug)]
pub struct ExecutionResult {
    pub outcome: ActionOutcome,
    pub step_report: StepReport,
    pub safety: SafetyDecision,
    pub target: Option<TargetInfo>,
    pub target_editable: Option<bool>,
    pub post_frame: Option<RawFrame>,
}

/// Per-action context and hooks required to evaluate and execute an [`ActionProposal`].
pub struct ExecutionPolicyInput<'a> {
    pub turn: usize,
    pub step: usize,
    pub mode: ExecutionMode,
    pub trust_policy: &'a TrustPolicy,
    pub action_speed: ActionSpeed,
    pub prompt_context: &'a str,
    pub raw_a11y: Option<&'a A11ySnapshot>,
    pub compact_a11y: Option<&'a CompactA11ySnapshot>,
    pub active_window: Option<&'a WindowInfo>,
    pub modal_detected: bool,
    pub recent_copy_window: &'a mut Option<String>,
    pub recent_typed_in_shell: Option<&'a str>,
    pub user_clarifications: &'a [(String, String)],
    pub ocr_candidates: &'a [axp_cu::reactive::ActionCandidate],
    pub display: Option<&'a axp_cu::DisplayGeometry>,
    pub monitor_id: Option<&'a str>,
    pub preferred_target_window: Option<&'a str>,
    pub skip_settle: bool,
    pub approve_all: &'a AtomicBool,
    pub expected_cursor: &'a mut Option<(i32, i32)>,
    pub takeover: &'a AtomicBool,
    pub last_targeted_editable_node_id: &'a mut Option<String>,
    pub monitor: Option<&'a UserTakeoverMonitor>,
    pub reused_pre_frame: Option<RawFrame>,
    pub screen_hub: Option<&'a Arc<WarmScreenHub>>,
    pub confirm_handler: Option<&'a dyn ConfirmHandler>,
    pub semantic_judge: Option<&'a dyn SemanticSafetyJudge>,
    pub trace_bus: Option<&'a TraceBus>,
    pub cancel_signal: &'a CancelSignal,
    pub dispatch_timeout: Option<Duration>,
}

enum DispatchError {
    InvalidOrUnsupported(String),
    Blocked(String),
    PreconditionChanged(String),
    UnknownEffect(String),
}

struct PreparedExecution {
    action: Action,
    description: String,
    safety: SafetyDecision,
    target: Option<TargetInfo>,
    target_editable: Option<bool>,
    did_confirm: bool,
    axp_generation: Option<u64>,
}

enum PrepareOutcome {
    Ready(Box<PreparedExecution>),
    Early(Box<ExecutionResult>),
}

/// Single authoritative action execution pipeline shared by `GlideRunner`,
/// action batches, speculative execution, and live sessions.
#[derive(Clone)]
pub struct ActionExecutor {
    backend: Arc<DesktopBackend>,
    lease: DesktopControlLease,
    scheduler: ResourceScheduler,
    axp_native: Option<Arc<AxpNativeRegistry>>,
    phase_tracker: Option<ExecutionPhaseTracker>,
}

impl ActionExecutor {
    #[must_use]
    pub fn new(backend: Arc<DesktopBackend>, lease: DesktopControlLease) -> Self {
        let scheduler = ResourceScheduler::new(lease.clone());
        Self {
            backend,
            lease,
            scheduler,
            axp_native: None,
            phase_tracker: None,
        }
    }

    /// Attaches an [`ExecutionPhaseTracker`] updated across every execution phase.
    #[must_use]
    pub fn with_phase_tracker(mut self, tracker: ExecutionPhaseTracker) -> Self {
        self.phase_tracker = Some(tracker);
        self
    }

    #[must_use]
    pub fn phase_tracker(&self) -> Option<&ExecutionPhaseTracker> {
        self.phase_tracker.as_ref()
    }

    fn set_phase(&self, phase: ExecutionPhase) {
        if let Some(tracker) = &self.phase_tracker {
            tracker.set(phase);
        }
    }

    /// Attaches a shared [`ResourceScheduler`] (and syncs its desktop lease).
    #[must_use]
    pub fn with_scheduler(mut self, scheduler: ResourceScheduler) -> Self {
        self.lease = scheduler.desktop_lease().clone();
        self.scheduler = scheduler;
        self
    }

    /// Attaches an outbound [`AxpNativeRegistry`] for dispatching [`Action::AxpInvoke`].
    #[must_use]
    pub fn with_axp_native(mut self, registry: Arc<AxpNativeRegistry>) -> Self {
        self.axp_native = Some(registry);
        self
    }

    #[must_use]
    pub fn backend(&self) -> &Arc<DesktopBackend> {
        &self.backend
    }

    #[must_use]
    pub fn lease(&self) -> &DesktopControlLease {
        &self.lease
    }

    #[must_use]
    pub fn scheduler(&self) -> &ResourceScheduler {
        &self.scheduler
    }

    /// Classifies the [`ResourceRequirement`] for an [`Action`] before acquisition.
    #[must_use]
    pub fn resource_requirement(&self, action: &Action) -> ResourceRequirement {
        match action {
            Action::AxpInvoke {
                app_id,
                capability,
                operation,
                ..
            } => {
                if let Some(reg) = self.axp_native.as_ref() {
                    reg.resource_requirement_for_axp(app_id, capability, operation)
                } else {
                    ResourceRequirement::AppExclusive(app_id.trim().to_ascii_lowercase())
                }
            }
            Action::Capture
            | Action::Label { .. }
            | Action::Annotate { .. }
            | Action::ClearAnnotations
            | Action::AskUser { .. }
            | Action::Done { .. } => ResourceRequirement::ObservationShared,
            Action::Click { .. }
            | Action::Drag { .. }
            | Action::Scroll { .. }
            | Action::TypeText { .. }
            | Action::Hotkey { .. }
            | Action::A11yInvoke { .. }
            | Action::A11ySetValue { .. }
            | Action::OpenTarget { .. } => ResourceRequirement::DesktopInput,
        }
    }

    /// Evaluates policy and confirmation without holding a resource permit, then
    /// acquires the required [`ResourcePermit`] (failing closed on timeout/cancel),
    /// revalidates preconditions and fresh evidence, and executes the action.
    pub async fn execute(
        &self,
        proposal: ActionProposal,
        lease_timeout: Duration,
        mut input: ExecutionPolicyInput<'_>,
    ) -> GlideResult<ExecutionResult> {
        self.set_phase(ExecutionPhase::Preparing);
        if input.cancel_signal.is_cancelled() {
            self.set_phase(ExecutionPhase::Completed);
            return Ok(cancelled_result(
                input.turn,
                proposal.action,
                "cancelled before policy check",
            ));
        }

        // Phase 1: check preconditions + safety policy + user confirmation WITHOUT holding the lease.
        let prepared = match self.prepare_and_gate(&proposal, &mut input).await? {
            PrepareOutcome::Ready(p) => *p,
            PrepareOutcome::Early(res) => {
                self.set_phase(ExecutionPhase::Completed);
                return Ok(*res);
            }
        };

        // Phase 2: acquire the appropriate resource permit fail-closed before dispatch.
        self.set_phase(ExecutionPhase::WaitingResource);
        let req = self.resource_requirement(&prepared.action);
        let permit = match self
            .scheduler
            .acquire(proposal.task_id, &req, lease_timeout, input.cancel_signal)
            .await
        {
            Ok(p) => p,
            Err(GlideError::Cancelled) => {
                self.set_phase(ExecutionPhase::Completed);
                return Ok(cancelled_result(
                    input.turn,
                    prepared.action,
                    "cancelled waiting for resource permit",
                ));
            }
            Err(err) => {
                self.set_phase(ExecutionPhase::Completed);
                return Err(err);
            }
        };

        // Phase 3: revalidate preconditions and fresh evidence under permit and dispatch.
        let res = self
            .dispatch_under_permit(proposal, prepared, &permit, input)
            .await;
        self.set_phase(ExecutionPhase::Completed);
        res
    }

    /// Executes an [`ActionProposal`] using an already-held [`OwnedSemaphorePermit`].
    pub async fn execute_with_lease(
        &self,
        proposal: ActionProposal,
        _permit: &OwnedSemaphorePermit,
        mut input: ExecutionPolicyInput<'_>,
    ) -> GlideResult<ExecutionResult> {
        self.set_phase(ExecutionPhase::Preparing);
        if input.cancel_signal.is_cancelled() {
            self.set_phase(ExecutionPhase::Completed);
            return Ok(cancelled_result(
                input.turn,
                proposal.action,
                "cancelled before execution",
            ));
        }

        let prepared = match self.prepare_and_gate(&proposal, &mut input).await? {
            PrepareOutcome::Ready(p) => *p,
            PrepareOutcome::Early(res) => {
                self.set_phase(ExecutionPhase::Completed);
                return Ok(*res);
            }
        };

        let res = self
            .dispatch_under_permit(
                proposal,
                prepared,
                &ResourcePermit::ObservationShared,
                input,
            )
            .await;
        self.set_phase(ExecutionPhase::Completed);
        res
    }

    async fn check_preconditions(
        &self,
        proposal: &ActionProposal,
        input: &ExecutionPolicyInput<'_>,
        refresh_active_window: bool,
    ) -> Option<String> {
        let pre = &proposal.preconditions;
        let is_demo = matches!(*self.backend, DesktopBackend::Demo);

        if pre.require_no_modal && input.modal_detected {
            return Some("modal dialog detected".to_string());
        }

        if let Some(expected_seq) = pre.expected_frame_seq
            && !is_demo
        {
            let actual_seq = input.screen_hub.map(|hub| hub.latest().frame_seq);
            if actual_seq != Some(expected_seq) {
                return Some(format!(
                    "stale frame_seq: expected {expected_seq}, got {}",
                    actual_seq
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| "none".to_string())
                ));
            }
        }

        if let Some(expected_wid) = pre.expected_window_id.as_deref()
            && !is_demo
        {
            let fetched;
            let actual_win = if refresh_active_window || input.active_window.is_none() {
                fetched = self.backend.active_window().await.ok().flatten();
                fetched.as_ref()
            } else {
                input.active_window
            };
            let actual_wid = actual_win.and_then(|w| w.window_id.as_deref());
            let matched = actual_wid.is_some_and(|actual| {
                actual == expected_wid || axp_cu::window_id_matches(actual, expected_wid)
            });
            if !matched {
                return Some(format!(
                    "active window changed: expected {expected_wid}, got {}",
                    actual_wid.unwrap_or("none")
                ));
            }
        }

        if let Some(pinned_wid) = pre.pinned_window_id.as_deref()
            && !is_demo
        {
            let scope_to_verify = if is_background_scope(&pre.execution_scope) {
                pre.execution_scope.clone()
            } else {
                ExecutionScope::BackgroundWindow {
                    window_id: pinned_wid.to_string(),
                    pid: 0,
                    process_start_time_ms: None,
                    allow_focus_fallback: false,
                }
            };
            if let Err(err) = verify_pinned_window(&self.backend, &scope_to_verify).await {
                return Some(format!("pinned window check failed: {err}"));
            }
        } else if is_background_scope(&pre.execution_scope)
            && !is_demo
            && let Err(err) = verify_pinned_window(&self.backend, &pre.execution_scope).await
        {
            return Some(format!("pinned window check failed: {err}"));
        }

        // Action-specific observation identity validation (P0-B).
        if let Some(obs) = pre.observation.as_ref() {
            match &proposal.action {
                Action::AxpInvoke { app_id, .. } => {
                    if let Some(expected_gen) = obs.app_generation
                        && let Some(reg) = self.axp_native.as_ref()
                    {
                        let current_gen = reg.app_generation(app_id);
                        if current_gen != Some(expected_gen) {
                            return Some(format!(
                                "AXP app `{app_id}` generation changed: expected {expected_gen}, got {}",
                                current_gen
                                    .map(|g| g.to_string())
                                    .unwrap_or_else(|| "none".to_string())
                            ));
                        }
                    }
                }
                Action::Capture
                | Action::Label { .. }
                | Action::Annotate { .. }
                | Action::ClearAnnotations
                | Action::AskUser { .. }
                | Action::Done { .. } => {}
                action if !is_demo => {
                    let check_win_id = !is_background_scope(&pre.execution_scope)
                        && pre.expected_window_id.is_none();
                    if check_win_id && let Some(expected_wid) = obs.window_id.as_deref() {
                        let fetched;
                        let actual_win = if refresh_active_window || input.active_window.is_none() {
                            fetched = self.backend.active_window().await.ok().flatten();
                            fetched.as_ref()
                        } else {
                            input.active_window
                        };
                        let actual_wid = actual_win.and_then(|w| w.window_id.as_deref());
                        let matched = actual_wid.is_some_and(|actual| {
                            actual == expected_wid
                                || axp_cu::window_id_matches(actual, expected_wid)
                        });
                        if !matched {
                            return Some(format!(
                                "observed window changed: expected {expected_wid}, got {}",
                                actual_wid.unwrap_or("none")
                            ));
                        }
                    }

                    let hub_obs = input.screen_hub.map(|h| h.latest_observation_identity());
                    match action {
                        Action::TypeText { .. } => {
                            if let Some(cur) = hub_obs.as_ref()
                                && obs.focus_revision > 0
                                && cur.focus_revision != obs.focus_revision
                            {
                                return Some(format!(
                                    "focus revision changed before type_text: expected {}, got {}",
                                    obs.focus_revision, cur.focus_revision
                                ));
                            }
                            if refresh_active_window
                                && let Some(expected_focus) = obs.focused_node_id.as_deref()
                            {
                                let fresh_focus = tokio::time::timeout(
                                    FOCUSED_NODE_TIMEOUT,
                                    self.backend.focused_node(),
                                )
                                .await
                                .ok()
                                .and_then(Result::ok)
                                .flatten();
                                let actual_focus = fresh_focus.as_ref().map(format_focused_node_id);
                                if actual_focus.as_deref() != Some(expected_focus) {
                                    return Some(format!(
                                        "focused node changed before type_text: expected {expected_focus}, got {}",
                                        actual_focus.as_deref().unwrap_or("none")
                                    ));
                                }
                            }
                        }
                        Action::Click { .. } | Action::Drag { .. } => {
                            if let Some(cur) = hub_obs.as_ref()
                                && obs.layout_revision > 0
                                && cur.layout_revision != obs.layout_revision
                            {
                                return Some(format!(
                                    "layout revision changed: expected {}, got {}",
                                    obs.layout_revision, cur.layout_revision
                                ));
                            }
                        }
                        Action::A11yInvoke { .. } | Action::A11ySetValue { .. } => {
                            if let Some(cur) = hub_obs.as_ref()
                                && obs.modal_revision > 0
                                && cur.modal_revision != obs.modal_revision
                            {
                                return Some(format!(
                                    "modal revision changed: expected {}, got {}",
                                    obs.modal_revision, cur.modal_revision
                                ));
                            }
                        }
                        Action::Scroll { .. } => {
                            if let Some(cur) = hub_obs.as_ref()
                                && let Some(expected_surf) = obs.surface_id.as_deref()
                                && let Some(actual_surf) = cur.surface_id.as_deref()
                                && actual_surf != expected_surf
                            {
                                return Some(format!(
                                    "surface changed before scroll: expected {expected_surf}, got {actual_surf}"
                                ));
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }

        None
    }

    async fn prepare_and_gate(
        &self,
        proposal: &ActionProposal,
        input: &mut ExecutionPolicyInput<'_>,
    ) -> GlideResult<PrepareOutcome> {
        let turn_scope = &proposal.preconditions.execution_scope;
        let mut action = proposal.action.clone();

        if let Some(reason) = self.check_preconditions(proposal, input, false).await {
            let desc = format_action_human(&action, proposal.target.as_ref());
            let safety = SafetyDecision {
                risk: RiskLevel::Blocked,
                reason: reason.clone(),
                block_kind: None,
            };
            let outcome = ActionOutcome::PreconditionChanged {
                reason: reason.clone(),
            };
            return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                outcome: outcome.clone(),
                step_report: StepReport {
                    turn: input.turn,
                    action,
                    description: desc,
                    safety: safety.clone(),
                    executed: false,
                    output: format!("precondition changed: {reason}"),
                    outcome: Some(outcome),
                },
                safety,
                target: proposal.target.clone(),
                target_editable: proposal.target.as_ref().and_then(|t| t.editable),
                post_frame: None,
            })));
        }

        if is_background_scope(turn_scope) {
            let allow_focus_fallback = background_scope_tuple(turn_scope)
                .map(|(_, _, _, allow)| allow)
                .unwrap_or(false);
            let original_action = action.clone();
            match translate_action_for_background_window(
                action,
                input.mode,
                allow_focus_fallback,
                input.display,
                input.ocr_candidates,
                input.last_targeted_editable_node_id,
            ) {
                BackgroundActionTranslation::Execute(translated) => {
                    action = translated;
                }
                BackgroundActionTranslation::Blocked {
                    action: action_desc,
                    reason,
                } => {
                    if let Some(bus) = input.trace_bus {
                        bus.emit(TraceEvent::BackgroundFallbackBlocked {
                            timestamp_ms: now_timestamp_ms(),
                            action: action_desc.clone(),
                            reason: reason.clone(),
                        });
                    }
                    let safety = SafetyDecision {
                        risk: RiskLevel::Blocked,
                        reason: reason.clone(),
                        block_kind: None,
                    };
                    let outcome = ActionOutcome::Rejected {
                        risk: RiskLevel::Blocked,
                        reason: reason.clone(),
                        block_kind: None,
                    };
                    return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                        outcome: outcome.clone(),
                        step_report: StepReport {
                            turn: input.turn,
                            action: original_action,
                            description: action_desc,
                            safety: safety.clone(),
                            executed: false,
                            output: format!("background window blocked: {reason}"),
                            outcome: Some(outcome),
                        },
                        safety,
                        target: None,
                        target_editable: None,
                        post_frame: None,
                    })));
                }
            }
        }

        self.set_phase(ExecutionPhase::Authorizing);
        let focused = if matches!(action, Action::TypeText { .. }) {
            tokio::time::timeout(FOCUSED_NODE_TIMEOUT, self.backend.focused_node())
                .await
                .ok()
                .and_then(Result::ok)
                .flatten()
        } else {
            None
        };
        let target = resolve_target_info_with_ocr_and_focused(
            &action,
            input.compact_a11y,
            input.raw_a11y,
            input.display,
            input.ocr_candidates,
            focused.as_ref(),
        )
        .or_else(|| proposal.target.clone());
        let target_editable = target.as_ref().and_then(|t| t.editable);

        let axp_effect_class = match &action {
            Action::AxpInvoke {
                app_id,
                capability,
                operation,
                ..
            } => Some(
                self.axp_native
                    .as_ref()
                    .map(|r| r.effect_class_for_axp(app_id, capability, operation))
                    .unwrap_or(EffectClass::Unknown),
            ),
            _ => None,
        };
        let axp_generation = match &action {
            Action::AxpInvoke { app_id, .. } => proposal
                .preconditions
                .observation
                .as_ref()
                .and_then(|o| o.app_generation)
                .or_else(|| {
                    self.axp_native
                        .as_ref()
                        .and_then(|r| r.app_generation(app_id))
                }),
            _ => None,
        };
        let safety_ctx = SafetyContext {
            prompt_context: input.prompt_context,
            target: target.as_ref(),
            active_window_title: input.active_window.map(|w| w.title.as_str()),
            active_window_app: input.active_window.and_then(|w| w.app_name.as_deref()),
            modal_detected: input.modal_detected,
            recent_copy_window: input.recent_copy_window.as_deref(),
            recent_typed_in_shell: input.recent_typed_in_shell,
            user_clarifications: input.user_clarifications,
            trust_policy: input.trust_policy.clone(),
            execution_mode: input.mode,
            axp_effect_class,
        };
        let mut safety = evaluate_action_with_context(&action, &safety_ctx);
        if safety.risk == RiskLevel::Safe
            && let Some(judge) = input.semantic_judge
            && needs_semantic_review(&action, &safety_ctx)
        {
            match tokio::time::timeout(
                Duration::from_millis(1200),
                judge.judge(&action, &safety_ctx),
            )
            .await
            {
                Ok(SemanticJudgeVerdict::ConfirmStrict { reason }) => {
                    safety = SafetyDecision {
                        risk: RiskLevel::ConfirmStrict,
                        reason,
                        block_kind: None,
                    };
                }
                Ok(SemanticJudgeVerdict::Safe) => {}
                Err(_) => {
                    safety = SafetyDecision {
                        risk: RiskLevel::ConfirmStrict,
                        reason: if safety_ctx.modal_detected {
                            "semantic safety judge timed out on modal".into()
                        } else {
                            "semantic safety judge timed out (failing closed)".into()
                        },
                        block_kind: None,
                    };
                }
            }
        }

        let description = format_action_human(&action, target.as_ref());
        if let Some(bus) = input.trace_bus {
            bus.emit(TraceEvent::GuardianChecked {
                turn: input.turn,
                step: input.step,
                dsl: description.clone(),
                risk: safety.risk,
                reason: safety.reason.clone(),
                target_summary: target.as_ref().map(TargetInfo::summary),
                timestamp_ms: now_timestamp_ms(),
            });
        }

        if safety.risk == RiskLevel::Blocked {
            let outcome = ActionOutcome::Rejected {
                risk: RiskLevel::Blocked,
                reason: safety.reason.clone(),
                block_kind: safety.block_kind,
            };
            return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                outcome: outcome.clone(),
                step_report: StepReport {
                    turn: input.turn,
                    action,
                    description,
                    safety: safety.clone(),
                    executed: false,
                    output: safety.reason.clone(),
                    outcome: Some(outcome),
                },
                safety,
                target,
                target_editable: None,
                post_frame: None,
            })));
        }

        if input.mode == ExecutionMode::DryRun {
            let outcome = ActionOutcome::Succeeded {
                output: "dry-run (not executed)".into(),
                changed: None,
                changed_ratio: None,
            };
            return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                outcome: outcome.clone(),
                step_report: StepReport {
                    turn: input.turn,
                    action,
                    description,
                    safety: safety.clone(),
                    executed: false,
                    output: "dry-run (not executed)".into(),
                    outcome: Some(outcome),
                },
                safety,
                target,
                target_editable: None,
                post_frame: None,
            })));
        }

        let is_strict = safety.risk == RiskLevel::ConfirmStrict;
        // Live and Speculative proposals must NEVER silently auto-allow Confirm actions.
        let strict_origin_confirm = matches!(
            proposal.origin,
            ProposalOrigin::Live | ProposalOrigin::Speculative
        );
        let needs_confirm = is_strict
            || (safety.risk == RiskLevel::Confirm
                && (strict_origin_confirm
                    || (input.mode == ExecutionMode::Confirm
                        && !input.approve_all.load(Ordering::Relaxed))));

        let mut did_confirm = false;
        if needs_confirm {
            let Some(handler) = input.confirm_handler else {
                let outcome = ActionOutcome::Rejected {
                    risk: safety.risk,
                    reason: safety.reason.clone(),
                    block_kind: safety.block_kind,
                };
                return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                    outcome: outcome.clone(),
                    step_report: StepReport {
                        turn: input.turn,
                        action,
                        description,
                        safety: safety.clone(),
                        executed: false,
                        output: format!("confirmation required: {}", safety.reason),
                        outcome: Some(outcome),
                    },
                    safety,
                    target,
                    target_editable: None,
                    post_frame: None,
                })));
            };
            let req = ConfirmRequest {
                id: format!("confirm-{}", CONFIRM_SEQ.fetch_add(1, Ordering::Relaxed)),
                turn: input.turn,
                action: action.clone(),
                description: description.clone(),
                safety: safety.clone(),
            };
            if input.cancel_signal.is_cancelled() {
                return Ok(PrepareOutcome::Early(Box::new(cancelled_result(
                    input.turn,
                    action,
                    "cancelled before confirmation",
                ))));
            }
            *input.expected_cursor = None;
            if let Some(m) = input.monitor {
                m.set_suspended(true);
            }
            let decision = handler.confirm(&req).await;
            if let Some(m) = input.monitor {
                m.set_suspended(false);
                m.clear_expected_cursor();
            }
            let decision = decision?;
            if input.cancel_signal.is_cancelled() {
                return Ok(PrepareOutcome::Early(Box::new(cancelled_result(
                    input.turn,
                    action,
                    "cancelled during confirmation",
                ))));
            }
            if let Some(bus) = input.trace_bus {
                let decision_label = match decision {
                    ConfirmDecision::Approve => "approve",
                    ConfirmDecision::ApproveAll => "approve_all",
                    ConfirmDecision::Deny => "deny",
                };
                bus.emit(TraceEvent::UserDecision {
                    timestamp_ms: now_timestamp_ms(),
                    turn: input.turn,
                    kind: "confirm".to_string(),
                    decision: decision_label.to_string(),
                    detail: None,
                });
            }
            match decision {
                ConfirmDecision::Approve => {
                    did_confirm = true;
                }
                ConfirmDecision::ApproveAll => {
                    did_confirm = true;
                    if !is_strict && !strict_origin_confirm {
                        input.approve_all.store(true, Ordering::Relaxed);
                    }
                }
                ConfirmDecision::Deny => {
                    let outcome = ActionOutcome::Rejected {
                        risk: safety.risk,
                        reason: "denied by user".into(),
                        block_kind: safety.block_kind,
                    };
                    return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                        outcome: outcome.clone(),
                        step_report: StepReport {
                            turn: input.turn,
                            action,
                            description,
                            safety: safety.clone(),
                            executed: false,
                            output: "denied by user".into(),
                            outcome: Some(outcome),
                        },
                        safety,
                        target,
                        target_editable: None,
                        post_frame: None,
                    })));
                }
            }
        }

        Ok(PrepareOutcome::Ready(Box::new(PreparedExecution {
            action,
            description,
            safety,
            target,
            target_editable,
            did_confirm,
            axp_generation,
        })))
    }

    async fn check_fresh_commit_evidence(
        &self,
        proposal: &ActionProposal,
        prepared: &PreparedExecution,
        input: &ExecutionPolicyInput<'_>,
    ) -> Option<String> {
        if matches!(*self.backend, DesktopBackend::Demo)
            || matches!(prepared.action, Action::AxpInvoke { .. })
        {
            return None;
        }
        let is_speculative = proposal.origin == ProposalOrigin::Speculative;
        let check_post_confirm = prepared.did_confirm && !input.modal_detected;
        if !is_speculative && !check_post_confirm {
            return None;
        }

        let fresh_win = self.backend.active_window().await.ok().flatten();
        if is_speculative {
            let Some(ref win) = fresh_win else {
                return Some("speculative commit aborted: active window unavailable".to_string());
            };
            let expected_wid = proposal
                .preconditions
                .expected_window_id
                .as_deref()
                .or_else(|| input.active_window.and_then(|w| w.window_id.as_deref()));
            if let Some(exp) = expected_wid {
                let actual = win.window_id.as_deref();
                let matched = actual.is_some_and(|a| a == exp || axp_cu::window_id_matches(a, exp));
                if !matched {
                    return Some(format!(
                        "speculative commit aborted: active window changed (expected {exp}, got {})",
                        actual.unwrap_or("none")
                    ));
                }
            }
        } else if let Some(exp) = input.active_window.and_then(|w| w.window_id.as_deref()) {
            let actual = fresh_win.as_ref().and_then(|w| w.window_id.as_deref());
            let matched = actual.is_some_and(|a| a == exp || axp_cu::window_id_matches(a, exp));
            if !matched {
                return Some(format!(
                    "post-confirm precondition changed: active window drifted (expected {exp}, got {})",
                    actual.unwrap_or("none")
                ));
            }
        }

        let active_wid = fresh_win.as_ref().and_then(|w| w.window_id.as_deref());
        let hub_state = input.screen_hub.map(|hub| hub.latest());
        let hub_frame_arc = hub_state
            .as_ref()
            .and_then(|st| st.frame.as_ref().map(|f| Arc::clone(&f.frame)));
        let mut fresh_candidates = Vec::new();
        let fresh_raw_a11y = if let Some(hub) = input.screen_hub
            && let Some(st) = hub_state.as_ref()
            && let Some(warm) = hub.latest_a11y_fresh(1_500, st.frame_seq, active_wid)
        {
            fresh_candidates = warm.candidates;
            Some(warm.raw_a11y)
        } else {
            tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y())
                .await
                .ok()
                .and_then(Result::ok)
        };

        if is_speculative && fresh_raw_a11y.is_none() {
            return Some(
                "speculative commit aborted: fresh accessibility evidence unavailable".to_string(),
            );
        }

        let fresh_compact = fresh_raw_a11y.as_ref().map(|snap| {
            compact_a11y_snapshot(
                snap,
                A11yFilter {
                    interactive_only: true,
                    drop_empty_labels: true,
                    max_text_len: 120,
                    max_nodes: Some(200),
                },
            )
        });
        if fresh_candidates.is_empty()
            && let Some(compact) = fresh_compact.as_ref()
        {
            fresh_candidates = candidates_from_a11y(compact, None);
        }
        let fresh_raw_frame: Option<RawFrame>;
        let frame_ref = if let Some(arc) = hub_frame_arc.as_deref() {
            Some(arc)
        } else {
            fresh_raw_frame =
                tokio::time::timeout(Duration::from_millis(500), self.backend.capture_raw())
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .flatten();
            fresh_raw_frame.as_ref()
        };
        let a11y_modal = fresh_raw_a11y.as_ref().is_some_and(|snap| {
            snap.nodes.iter().any(|n| {
                matches!(
                    n.role.to_ascii_lowercase().as_str(),
                    "dialog" | "alertdialog"
                )
            })
        });
        let modal_now =
            a11y_modal || detect_foreground_modal_bounds(frame_ref, &fresh_candidates).is_some();

        if modal_now {
            if is_speculative {
                return Some("speculative commit aborted: foreground modal detected".to_string());
            }
            if proposal.preconditions.require_no_modal {
                return Some(
                    "post-confirm precondition changed: foreground modal appeared".to_string(),
                );
            }
            let reeval_ctx = SafetyContext {
                prompt_context: input.prompt_context,
                target: prepared.target.as_ref(),
                active_window_title: fresh_win
                    .as_ref()
                    .or(input.active_window)
                    .map(|w| w.title.as_str()),
                active_window_app: fresh_win
                    .as_ref()
                    .or(input.active_window)
                    .and_then(|w| w.app_name.as_deref()),
                modal_detected: true,
                recent_copy_window: input.recent_copy_window.as_deref(),
                recent_typed_in_shell: input.recent_typed_in_shell,
                user_clarifications: input.user_clarifications,
                trust_policy: input.trust_policy.clone(),
                execution_mode: input.mode,
                axp_effect_class: None,
            };
            let new_safety = evaluate_action_with_context(&prepared.action, &reeval_ctx);
            if risk_rank(new_safety.risk) > risk_rank(prepared.safety.risk) {
                return Some(format!(
                    "post-confirm risk escalated ({:?} -> {:?}) after modal appeared: {}",
                    prepared.safety.risk, new_safety.risk, new_safety.reason
                ));
            }
        }

        None
    }

    async fn dispatch_under_permit(
        &self,
        proposal: ActionProposal,
        prepared: PreparedExecution,
        _permit: &ResourcePermit,
        input: ExecutionPolicyInput<'_>,
    ) -> GlideResult<ExecutionResult> {
        let turn_scope = &proposal.preconditions.execution_scope;

        if input.cancel_signal.is_cancelled() {
            return Ok(cancelled_result(
                input.turn,
                prepared.action,
                "cancelled after acquiring resource permit",
            ));
        }

        // Revalidate preconditions and fresh commit evidence under the held permit.
        let reval_reason = match self.check_preconditions(&proposal, &input, true).await {
            Some(reason) => Some(reason),
            None => {
                self.check_fresh_commit_evidence(&proposal, &prepared, &input)
                    .await
            }
        };
        let PreparedExecution {
            action,
            description,
            safety,
            target,
            target_editable,
            did_confirm: _,
            axp_generation,
        } = prepared;

        if let Some(reason) = reval_reason {
            let safety = SafetyDecision {
                risk: RiskLevel::Blocked,
                reason: reason.clone(),
                block_kind: None,
            };
            let outcome = ActionOutcome::PreconditionChanged {
                reason: reason.clone(),
            };
            return Ok(ExecutionResult {
                outcome: outcome.clone(),
                step_report: StepReport {
                    turn: input.turn,
                    action,
                    description,
                    safety: safety.clone(),
                    executed: false,
                    output: format!("precondition changed: {reason}"),
                    outcome: Some(outcome),
                },
                safety,
                target,
                target_editable: None,
                post_frame: None,
            });
        }

        let is_live_os = !matches!(*self.backend, DesktopBackend::Demo);
        if let Some(m) = input.monitor {
            if m.latest().is_some() {
                input.takeover.store(true, Ordering::Relaxed);
                input.cancel_signal.cancel();
                let _ = self.backend.release_all_inputs().await;
                return Ok(cancelled_result(input.turn, action, "user takeover"));
            }
        } else if is_live_os
            && let Some((ex, ey)) = *input.expected_cursor
            && let Ok(Some(cur)) = self.backend.cursor_state().await
        {
            let dx = i64::from(cur.x) - i64::from(ex);
            let dy = i64::from(cur.y) - i64::from(ey);
            if dx * dx + dy * dy > 48 * 48 {
                input.takeover.store(true, Ordering::Relaxed);
                input.cancel_signal.cancel();
                let _ = self.backend.release_all_inputs().await;
                return Ok(cancelled_result(input.turn, action, "user takeover"));
            }
        }

        let scoped_capture = ScopeCapture {
            inner: &self.backend,
            monitor_id: input.monitor_id,
            window_id: match turn_scope {
                ExecutionScope::BackgroundWindow { window_id, .. } => Some(window_id.as_str()),
                ExecutionScope::Windows { windows, .. } => {
                    windows.first().map(|w| w.window_id.as_str())
                }
                ExecutionScope::FullDesktop
                | ExecutionScope::AllMonitors
                | ExecutionScope::Monitor { .. }
                | ExecutionScope::Monitors { .. } => None,
            },
        };
        let needs_pre_frame = !input.skip_settle && is_live_os && action_needs_pre_frame(&action);
        let pre_frame = if needs_pre_frame {
            match input.reused_pre_frame {
                Some(frame) => Some(frame),
                None => scoped_capture.capture_raw().await.ok().flatten(),
            }
        } else {
            None
        };

        let post_check = if !input.skip_settle && is_live_os {
            post_action_check_for(
                &action,
                input.display.map(|d| d.input_space),
                is_background_scope(turn_scope),
            )
        } else {
            None
        };
        let probe = ProbeTarget::new()
            .with_screen(&scoped_capture)
            .with_windows(&*self.backend);
        let pre_snapshot = if input.skip_settle {
            None
        } else if let Some(check) = &post_check {
            if let Some(frame) = pre_frame.clone() {
                Some(axp_cu::PreActionSnapshot {
                    frame: Some(frame),
                    active_window: input.active_window.cloned(),
                    clipboard_digest: None,
                    geometry: input.display.cloned(),
                })
            } else {
                capture_pre_action(&probe, check).await.ok()
            }
        } else {
            None
        };

        let is_pointer_action = matches!(
            action,
            Action::Click { .. } | Action::Drag { .. } | Action::Scroll { .. }
        );
        let is_escape_hotkey = matches!(
            &action,
            Action::Hotkey { keys }
                if keys
                    .iter()
                    .any(|k| k.eq_ignore_ascii_case("escape") || k.eq_ignore_ascii_case("esc"))
        );
        if let Some(m) = input.monitor {
            if is_pointer_action {
                m.begin_agent_motion();
            }
            if is_escape_hotkey {
                m.begin_synthetic_escape();
            }
        }

        let prompt_lower = input.prompt_context.to_ascii_lowercase();
        let mut axp_changed: Option<bool> = None;
        self.set_phase(ExecutionPhase::Dispatching);
        let exec_res = if let Action::AxpInvoke {
            app_id,
            capability,
            operation,
            params,
        } = &action
        {
            let inv_fut =
                self.dispatch_axp_invoke(app_id, axp_generation, capability, operation, params);
            let res = match input.dispatch_timeout {
                Some(timeout) => {
                    tokio::select! {
                        biased;
                        () = input.cancel_signal.cancelled() => {
                            Err(DispatchError::UnknownEffect("cancelled during axp_invoke".into()))
                        }
                        timed = tokio::time::timeout(timeout, inv_fut) => match timed {
                            Ok(r) => r,
                            Err(_) => Err(DispatchError::UnknownEffect(format!(
                                "axp_invoke timed out after {}ms",
                                timeout.as_millis()
                            ))),
                        },
                    }
                }
                None => {
                    tokio::select! {
                        biased;
                        () = input.cancel_signal.cancelled() => {
                            Err(DispatchError::UnknownEffect("cancelled during axp_invoke".into()))
                        }
                        r = inv_fut => r,
                    }
                }
            };
            res.map(|(out, sc)| {
                axp_changed = Some(sc);
                out
            })
        } else {
            let dispatch_fut = self.dispatch_backend_action(
                &action,
                &prompt_lower,
                turn_scope,
                target.as_ref(),
                input.active_window,
                input.preferred_target_window,
                input.mode,
                input.action_speed,
            );
            match input.dispatch_timeout {
                Some(timeout) => {
                    tokio::select! {
                        biased;
                        () = input.cancel_signal.cancelled() => {
                            let _ = self.backend.release_all_inputs().await;
                            Err(DispatchError::UnknownEffect("cancelled during action dispatch".into()))
                        }
                        timed = tokio::time::timeout(timeout, dispatch_fut) => {
                            match timed {
                                Ok(res) => res,
                                Err(_) => {
                                    let _ = self.backend.release_all_inputs().await;
                                    Err(DispatchError::UnknownEffect(format!(
                                        "action dispatch timed out after {}ms",
                                        timeout.as_millis()
                                    )))
                                }
                            }
                        }
                    }
                }
                None => {
                    tokio::select! {
                        biased;
                        () = input.cancel_signal.cancelled() => {
                            let _ = self.backend.release_all_inputs().await;
                            Err(DispatchError::UnknownEffect("cancelled during action dispatch".into()))
                        }
                        res = dispatch_fut => res,
                    }
                }
            }
        };

        self.set_phase(ExecutionPhase::Verifying);
        if let Some(m) = input.monitor {
            if is_escape_hotkey {
                m.end_synthetic_escape();
            }
            if is_pointer_action {
                if let Ok(Some(cs)) = self.backend.cursor_state().await {
                    m.end_agent_motion(f64::from(cs.x), f64::from(cs.y), cs.coord_space);
                } else {
                    m.end_agent_motion(f64::NAN, f64::NAN, axp_cu::InputCoordSpace::PhysicalPixels);
                }
            }
        }

        let mut output = match exec_res {
            Ok(out) => out,
            Err(DispatchError::Blocked(reason)) => {
                let blocked_safety = SafetyDecision {
                    risk: RiskLevel::Blocked,
                    reason: reason.clone(),
                    block_kind: None,
                };
                let outcome = ActionOutcome::Rejected {
                    risk: RiskLevel::Blocked,
                    reason: reason.clone(),
                    block_kind: None,
                };
                return Ok(ExecutionResult {
                    outcome: outcome.clone(),
                    step_report: StepReport {
                        turn: input.turn,
                        action,
                        description,
                        safety: blocked_safety.clone(),
                        executed: false,
                        output: reason,
                        outcome: Some(outcome),
                    },
                    safety: blocked_safety,
                    target,
                    target_editable: None,
                    post_frame: None,
                });
            }
            Err(DispatchError::InvalidOrUnsupported(reason)) => {
                let outcome = ActionOutcome::Failed {
                    reason: reason.clone(),
                };
                return Ok(ExecutionResult {
                    outcome: outcome.clone(),
                    step_report: StepReport {
                        turn: input.turn,
                        action,
                        description,
                        safety: safety.clone(),
                        executed: false,
                        output: reason,
                        outcome: Some(outcome),
                    },
                    safety,
                    target: None,
                    target_editable: None,
                    post_frame: None,
                });
            }
            Err(DispatchError::PreconditionChanged(reason)) => {
                let pre_safety = SafetyDecision {
                    risk: RiskLevel::Blocked,
                    reason: reason.clone(),
                    block_kind: None,
                };
                let outcome = ActionOutcome::PreconditionChanged {
                    reason: reason.clone(),
                };
                return Ok(ExecutionResult {
                    outcome: outcome.clone(),
                    step_report: StepReport {
                        turn: input.turn,
                        action,
                        description,
                        safety: pre_safety.clone(),
                        executed: false,
                        output: format!("precondition changed: {reason}"),
                        outcome: Some(outcome),
                    },
                    safety: pre_safety,
                    target,
                    target_editable: None,
                    post_frame: None,
                });
            }
            Err(DispatchError::UnknownEffect(reason)) => {
                let outcome = ActionOutcome::UnknownEffect {
                    reason: reason.clone(),
                    requires_reconcile: true,
                };
                return Ok(ExecutionResult {
                    outcome: outcome.clone(),
                    step_report: StepReport {
                        turn: input.turn,
                        action,
                        description,
                        safety: safety.clone(),
                        executed: false,
                        output: format!("[unknown effect — reconcile before retry] {reason}"),
                        outcome: Some(outcome),
                    },
                    safety,
                    target,
                    target_editable,
                    post_frame: None,
                });
            }
        };

        if let Action::Hotkey { keys } = &action
            && is_copy_or_cut_hotkey(keys)
        {
            let win_label = input
                .active_window
                .map(|w| {
                    let app = w.app_name.as_deref().filter(|s| !s.is_empty());
                    match (app, w.title.is_empty()) {
                        (Some(app), false) => format!("{app}:{}", w.title),
                        (Some(app), true) => app.to_string(),
                        (None, false) => w.title.clone(),
                        (None, true) => String::new(),
                    }
                })
                .filter(|s| !s.is_empty());
            *input.recent_copy_window = win_label.or_else(|| Some("unknown".to_string()));
        }
        if let Some(fallback_xy) = match &action {
            Action::Click { x, y, .. } | Action::Scroll { x, y, .. } => Some((*x, *y)),
            Action::Drag { to_x, to_y, .. } => Some((*to_x, *to_y)),
            _ => None,
        } {
            let pos = if is_live_os {
                self.backend
                    .cursor_state()
                    .await
                    .ok()
                    .flatten()
                    .map(|c| (c.x, c.y))
                    .unwrap_or(fallback_xy)
            } else {
                fallback_xy
            };
            *input.expected_cursor = Some(pos);
        }

        let mut changed = axp_changed;
        let mut changed_ratio = None;
        let mut post_frame = None;
        if is_live_os && !input.skip_settle && axp_changed.is_none() {
            if let Some(pre) = pre_frame {
                let max_wait_ms = match &action {
                    Action::OpenTarget { .. } => 2200,
                    Action::Click { .. }
                    | Action::Drag { .. }
                    | Action::Scroll { .. }
                    | Action::TypeText { .. }
                    | Action::A11yInvoke { .. }
                    | Action::A11ySetValue { .. } => 450,
                    _ => 200,
                };
                let opts = axp_cu::SettleOptions {
                    initial_delay_ms: 40,
                    poll_interval_ms: 60,
                    max_wait_ms: settle_timeout_ms(input.action_speed, max_wait_ms),
                    stable_polls: 1,
                    ..axp_cu::SettleOptions::default()
                };
                if let Ok(outcome) =
                    axp_cu::wait_for_frame_settle(&scoped_capture, &pre, opts).await
                {
                    let tf = CoordTransform::new(pre.display, (pre.width, pre.height));
                    let patch_cfg = PatchVerifyConfig::default();
                    let patch_changed = match &action {
                        Action::Click { x, y, .. } | Action::Scroll { x, y, .. } => tf
                            .input_to_frame_px(*x, *y)
                            .and_then(|(px, py)| {
                                verify_patch(&pre, &outcome.frame, px, py, patch_cfg).ok()
                            })
                            .map(|r| !r.unchanged),
                        Action::Drag {
                            from_x,
                            from_y,
                            to_x,
                            to_y,
                            ..
                        } => {
                            let c1 = tf
                                .input_to_frame_px(*from_x, *from_y)
                                .and_then(|(px, py)| {
                                    verify_patch(&pre, &outcome.frame, px, py, patch_cfg).ok()
                                })
                                .map(|r| !r.unchanged);
                            let c2 = tf
                                .input_to_frame_px(*to_x, *to_y)
                                .and_then(|(px, py)| {
                                    verify_patch(&pre, &outcome.frame, px, py, patch_cfg).ok()
                                })
                                .map(|r| !r.unchanged);
                            match (c1, c2) {
                                (Some(a), Some(b)) => Some(a || b),
                                (Some(a), None) | (None, Some(a)) => Some(a),
                                (None, None) => None,
                            }
                        }
                        Action::A11yInvoke { .. } | Action::A11ySetValue { .. } => target
                            .as_ref()
                            .and_then(|t| t.bounds)
                            .and_then(|b| tf.input_to_frame_px(b[0] + b[2] / 2, b[1] + b[3] / 2))
                            .and_then(|(px, py)| {
                                verify_patch(&pre, &outcome.frame, px, py, patch_cfg).ok()
                            })
                            .map(|r| !r.unchanged),
                        _ => None,
                    };
                    changed = Some(outcome.changed || patch_changed.unwrap_or(false));
                    changed_ratio = Some(outcome.diff.changed_ratio);
                    post_frame = Some(outcome.frame);
                }
            } else {
                let settle_ms = match &action {
                    Action::OpenTarget { .. } => 1800,
                    Action::Click { .. }
                    | Action::Drag { .. }
                    | Action::TypeText { .. }
                    | Action::A11yInvoke { .. }
                    | Action::A11ySetValue { .. } => 150,
                    Action::Hotkey { .. } => 60,
                    _ => 0,
                };
                if settle_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(settle_ms)).await;
                }
            }
        }
        if !input.skip_settle
            && changed != Some(true)
            && let (Some(pre_snap), Some(check)) = (&pre_snapshot, &post_check)
            && let Ok(outcome) = verify_post_action(&probe, pre_snap, check, 120, 40).await
            && outcome.passed
        {
            changed = Some(true);
            let safe_reason = sanitize_untrusted_text(&outcome.reason, 120);
            output.push_str(&format!(" [verified: {safe_reason}]"));
        }

        if changed == Some(false)
            && matches!(
                action,
                Action::Click { .. }
                    | Action::Drag { .. }
                    | Action::Scroll { .. }
                    | Action::TypeText { .. }
                    | Action::A11yInvoke { .. }
                    | Action::A11ySetValue { .. }
            )
        {
            output.push_str(" [no visual change detected]");
        }

        let outcome = ActionOutcome::Succeeded {
            output: output.clone(),
            changed,
            changed_ratio,
        };
        Ok(ExecutionResult {
            outcome: outcome.clone(),
            step_report: StepReport {
                turn: input.turn,
                action,
                description,
                safety: safety.clone(),
                executed: true,
                output,
                outcome: Some(outcome),
            },
            safety,
            target,
            target_editable,
            post_frame,
        })
    }

    async fn ensure_non_gliderun_focus(
        &self,
        prompt_lower: &str,
        preferred_target_window: Option<&str>,
    ) -> Result<(), DispatchError> {
        if let Ok(Some(active)) = self.backend.active_window().await
            && is_gliderun_protected_window(&active, prompt_lower)
        {
            if let Some(target) = preferred_target_window {
                let trimmed = target.trim();
                if !trimmed.is_empty() && self.backend.focus_window(trimmed).await.is_ok() {
                    // Attempted preferred target focus.
                }
            } else if let Ok(windows) = self.backend.list_windows().await
                && let Some(target) = windows.into_iter().find(|w| {
                    !is_gliderun_protected_window(w, prompt_lower)
                        && !w.title.trim().is_empty()
                        && (is_gliderun_window(w) || !crate::perception::is_shell_noise_window(w))
                })
            {
                let _ = self
                    .backend
                    .focus_window(target.window_id.as_deref().unwrap_or(&target.title))
                    .await;
            }
            let mut switched = false;
            for _ in 0..8 {
                if let Ok(Some(win)) = self.backend.active_window().await
                    && !is_gliderun_protected_window(&win, prompt_lower)
                {
                    switched = true;
                    break;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            if !switched
                && let Ok(Some(still_active)) = self.backend.active_window().await
                && is_gliderun_protected_window(&still_active, prompt_lower)
            {
                return Err(DispatchError::Blocked(
                    "refused to send input to Gliderun's own window — focus a target app first"
                        .into(),
                ));
            }
        }
        Ok(())
    }

    async fn ensure_a11y_target_not_gliderun(
        &self,
        prompt_lower: &str,
        target: Option<&TargetInfo>,
        active_window: Option<&WindowInfo>,
    ) -> Result<(), DispatchError> {
        if prompt_lower.contains("gliderun") {
            return Ok(());
        }
        if let Some(bounds) = target.and_then(|t| t.bounds) {
            let cx = bounds[0].saturating_add(bounds[2] / 2);
            let cy = bounds[1].saturating_add(bounds[3] / 2);
            if let Ok(windows) = self.backend.list_windows().await
                && windows.iter().any(|w| {
                    is_gliderun_window(w)
                        && w.bounds.is_some_and(|b| {
                            cx >= b.x
                                && cx <= b.x.saturating_add(b.width as i32)
                                && cy >= b.y
                                && cy <= b.y.saturating_add(b.height as i32)
                        })
                })
            {
                return Err(DispatchError::Blocked(
                    "blocked accessibility action targeting Gliderun's own window".into(),
                ));
            }
            return Ok(());
        }
        if let Some(win) = active_window
            && is_gliderun_protected_window(win, prompt_lower)
        {
            return Err(DispatchError::Blocked(
                "blocked accessibility action while Gliderun's own window is active".into(),
            ));
        }
        if !matches!(*self.backend, DesktopBackend::Demo)
            && let Ok(Some(win)) = self.backend.active_window().await
            && is_gliderun_protected_window(&win, prompt_lower)
        {
            return Err(DispatchError::Blocked(
                "blocked accessibility action while Gliderun's own window is active".into(),
            ));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn dispatch_backend_action(
        &self,
        action: &Action,
        prompt_lower: &str,
        turn_scope: &ExecutionScope,
        target: Option<&TargetInfo>,
        active_window: Option<&WindowInfo>,
        preferred_target_window: Option<&str>,
        mode: ExecutionMode,
        action_speed: ActionSpeed,
    ) -> Result<String, DispatchError> {
        if let Some((window_id, _, _, allow_focus_fallback)) = background_scope_tuple(turn_scope) {
            if let Err(err) = verify_pinned_window(&self.backend, turn_scope).await {
                return Err(DispatchError::Blocked(err.to_string()));
            }
            let needs_focus = matches!(
                action,
                Action::Click { .. }
                    | Action::TypeText { .. }
                    | Action::Hotkey { .. }
                    | Action::Scroll { .. }
                    | Action::Drag { .. }
                    | Action::OpenTarget { .. }
            );
            if needs_focus && allow_focus_fallback {
                self.backend.focus_window(window_id).await.map_err(|e| {
                    DispatchError::UnknownEffect(format!(
                        "failed to focus pinned window `{window_id}` for fallback action: {e}"
                    ))
                })?;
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
                if !is_background_scope(turn_scope)
                    && !prompt_lower.contains("gliderun")
                    && let Ok(windows) = self.backend.list_windows().await
                    && windows.iter().any(|w| {
                        is_gliderun_window(w)
                            && w.bounds.is_some_and(|b| {
                                *x >= b.x
                                    && *x <= b.x.saturating_add(b.width as i32)
                                    && *y >= b.y
                                    && *y <= b.y.saturating_add(b.height as i32)
                            })
                    })
                {
                    return Err(DispatchError::Blocked(
                        "blocked click targeting Gliderun's own window".into(),
                    ));
                }
                let res = self
                    .backend
                    .click(*x, *y, Action::click_button(button), *double)
                    .await
                    .map_err(map_cu_err)?;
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
                if !is_background_scope(turn_scope)
                    && !prompt_lower.contains("gliderun")
                    && let Ok(windows) = self.backend.list_windows().await
                    && windows.iter().any(|w| {
                        is_gliderun_window(w)
                            && w.bounds.is_some_and(|b| {
                                (*from_x >= b.x
                                    && *from_x <= b.x.saturating_add(b.width as i32)
                                    && *from_y >= b.y
                                    && *from_y <= b.y.saturating_add(b.height as i32))
                                    || (*to_x >= b.x
                                        && *to_x <= b.x.saturating_add(b.width as i32)
                                        && *to_y >= b.y
                                        && *to_y <= b.y.saturating_add(b.height as i32))
                            })
                    })
                {
                    return Err(DispatchError::Blocked(
                        "blocked drag targeting Gliderun's own window".into(),
                    ));
                }
                let mut guard = axp_cu::OwnedInputGuard::new(Arc::clone(&self.backend));
                guard.track_button(Action::click_button(button));
                match self
                    .backend
                    .mouse_drag(
                        *from_x,
                        *from_y,
                        *to_x,
                        *to_y,
                        Action::click_button(button),
                        effective_drag_duration_ms(action_speed, *duration_ms),
                        12,
                    )
                    .await
                {
                    Ok(res) => {
                        guard.disarm();
                        Ok(res.output)
                    }
                    Err(e) => {
                        guard.release_now().await;
                        Err(map_cu_err(e))
                    }
                }
            }
            Action::TypeText { text, press_enter } => {
                if !is_background_scope(turn_scope)
                    && !matches!(mode, ExecutionMode::DryRun | ExecutionMode::Guide)
                {
                    self.ensure_non_gliderun_focus(prompt_lower, preferred_target_window)
                        .await?;
                }
                let res = self
                    .backend
                    .type_text(text, *press_enter)
                    .await
                    .map_err(map_cu_err)?;
                Ok(res.output)
            }
            Action::Hotkey { keys } => {
                if !is_background_scope(turn_scope)
                    && !matches!(mode, ExecutionMode::DryRun | ExecutionMode::Guide)
                {
                    self.ensure_non_gliderun_focus(prompt_lower, preferred_target_window)
                        .await?;
                }
                let res = self
                    .backend
                    .hotkey(keys)
                    .await
                    .map_err(map_recoverable_cu_err)?;
                Ok(res.output)
            }
            Action::Scroll { x, y, clicks, .. } => {
                if !is_background_scope(turn_scope)
                    && !matches!(mode, ExecutionMode::DryRun | ExecutionMode::Guide)
                {
                    self.ensure_non_gliderun_focus(prompt_lower, preferred_target_window)
                        .await?;
                }
                let res = self
                    .backend
                    .scroll(*x, *y, *clicks)
                    .await
                    .map_err(map_cu_err)?;
                Ok(res.output)
            }
            Action::A11yInvoke { node_id } => {
                if !is_background_scope(turn_scope)
                    && !matches!(mode, ExecutionMode::DryRun | ExecutionMode::Guide)
                {
                    self.ensure_a11y_target_not_gliderun(prompt_lower, target, active_window)
                        .await?;
                }
                self.backend
                    .a11y_invoke(node_id)
                    .await
                    .map_err(map_recoverable_cu_err)?;
                Ok(format!("a11y_invoke \"{node_id}\""))
            }
            Action::A11ySetValue { node_id, text } => {
                if !is_background_scope(turn_scope)
                    && !matches!(mode, ExecutionMode::DryRun | ExecutionMode::Guide)
                {
                    self.ensure_a11y_target_not_gliderun(prompt_lower, target, active_window)
                        .await?;
                }
                self.backend
                    .a11y_set_value(node_id, text)
                    .await
                    .map_err(map_recoverable_cu_err)?;
                Ok(format!("a11y_set_value \"{node_id}\""))
            }
            Action::OpenTarget { target } => {
                let res = self.backend.open_target(target).await.map_err(map_cu_err)?;
                Ok(res.output)
            }
            Action::Label { text } => Ok(format!("label displayed: {text}")),
            Action::Annotate {
                shape, x, y, label, ..
            } => Ok(format!(
                "annotation displayed: {shape:?} at ({x}, {y}){}",
                label
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .map(|l| format!(" \"{l}\""))
                    .unwrap_or_default()
            )),
            Action::ClearAnnotations => Ok("annotations cleared".to_string()),
            Action::Capture => {
                let shot = self.backend.capture_screen().await.map_err(map_cu_err)?;
                Ok(format!(
                    "captured {} ({} bytes)",
                    shot.mime_type,
                    shot.bytes.len()
                ))
            }
            Action::AskUser { question } => Ok(question.clone()),
            Action::Done { summary } => Ok(summary.clone()),
            Action::AxpInvoke {
                app_id,
                capability,
                operation,
                ..
            } => Err(DispatchError::InvalidOrUnsupported(format!(
                "axp_invoke {app_id}.{capability}.{operation} must be dispatched via AxpNativeRegistry"
            ))),
        }
    }

    async fn dispatch_axp_invoke(
        &self,
        app_id: &str,
        expected_generation: Option<u64>,
        capability: &str,
        operation: &str,
        params: &serde_json::Value,
    ) -> Result<(String, bool), DispatchError> {
        let Some(registry) = self.axp_native.as_ref() else {
            return Err(DispatchError::InvalidOrUnsupported(format!(
                "no AXP Native registry configured for `{app_id}`; fall back to computer use"
            )));
        };
        let Some(expected_gen) = expected_generation.or_else(|| registry.app_generation(app_id))
        else {
            return Err(DispatchError::InvalidOrUnsupported(format!(
                "AXP Native app `{app_id}` is not registered; fall back to computer use"
            )));
        };
        match registry
            .invoke_for_generation(app_id, expected_gen, capability, operation, params.clone())
            .await
        {
            Ok(res) if res.ok => Ok((
                format!(
                    "axp_invoke {app_id}.{capability}.{operation}: {}",
                    res.output
                ),
                res.state_changed,
            )),
            Ok(res) if !res.state_changed => Err(DispatchError::InvalidOrUnsupported(
                res.error.unwrap_or_else(|| {
                    format!("axp_invoke {app_id}.{capability}.{operation} failed")
                }),
            )),
            Ok(res) => Err(DispatchError::UnknownEffect(res.error.unwrap_or_else(
                || {
                    format!(
                        "axp_invoke {app_id}.{capability}.{operation} failed after state change"
                    )
                },
            ))),
            Err(GenerationInvokeError::GenerationMismatch {
                app_id,
                expected,
                actual,
            }) => Err(DispatchError::PreconditionChanged(format!(
                "AXP app `{app_id}` generation changed during dispatch (expected {expected}, got {})",
                actual
                    .map(|g| g.to_string())
                    .unwrap_or_else(|| "none".to_string())
            ))),
            Err(GenerationInvokeError::NotRegistered(msg)) => Err(
                DispatchError::InvalidOrUnsupported(format!("{msg}; fall back to computer use")),
            ),
            Err(GenerationInvokeError::Transport(err)) => {
                Err(DispatchError::UnknownEffect(err.to_string()))
            }
        }
    }
}

fn map_cu_err(err: axp_cu::CuError) -> DispatchError {
    DispatchError::UnknownEffect(err.to_string())
}

fn map_recoverable_cu_err(err: axp_cu::CuError) -> DispatchError {
    match err {
        axp_cu::CuError::InvalidInput(_) | axp_cu::CuError::Unsupported(_) => {
            DispatchError::InvalidOrUnsupported(err.to_string())
        }
        other => DispatchError::UnknownEffect(other.to_string()),
    }
}

pub(crate) fn format_focused_node_id(node: &axp_cu::A11yNode) -> String {
    format!(
        "{}:{}:{},{},{}x{}",
        node.role, node.name, node.x, node.y, node.w, node.h
    )
}

fn risk_rank(risk: RiskLevel) -> u8 {
    match risk {
        RiskLevel::Safe => 0,
        RiskLevel::Confirm => 1,
        RiskLevel::ConfirmStrict => 2,
        RiskLevel::Blocked => 3,
    }
}

fn cancelled_result(turn: usize, action: Action, reason: &str) -> ExecutionResult {
    let description = format_action_human(&action, None);
    let safety = SafetyDecision {
        risk: RiskLevel::Safe,
        reason: reason.to_string(),
        block_kind: None,
    };
    let outcome = ActionOutcome::Cancelled {
        reason: reason.to_string(),
    };
    ExecutionResult {
        outcome: outcome.clone(),
        step_report: StepReport {
            turn,
            action,
            description,
            safety: safety.clone(),
            executed: false,
            output: reason.to_string(),
            outcome: Some(outcome),
        },
        safety,
        target: None,
        target_editable: None,
        post_frame: None,
    }
}

fn is_background_scope(scope: &ExecutionScope) -> bool {
    matches!(
        scope,
        ExecutionScope::BackgroundWindow { .. } | ExecutionScope::Windows { .. }
    )
}

fn background_scope_tuple(scope: &ExecutionScope) -> Option<(&str, u32, Option<u64>, bool)> {
    match scope {
        ExecutionScope::BackgroundWindow {
            window_id,
            pid,
            process_start_time_ms,
            allow_focus_fallback,
        } => Some((
            window_id.as_str(),
            *pid,
            *process_start_time_ms,
            *allow_focus_fallback,
        )),
        ExecutionScope::Windows {
            windows,
            allow_focus_fallback,
        } => windows.first().map(|w| {
            (
                w.window_id.as_str(),
                w.pid,
                w.process_start_time_ms,
                *allow_focus_fallback,
            )
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn base_proposal(action: Action, origin: ProposalOrigin) -> ActionProposal {
        ActionProposal {
            id: "test-prop-1".to_string(),
            task_id: 1,
            action,
            target: None,
            preconditions: Preconditions::default(),
            expected_effect: None,
            origin,
        }
    }

    struct TestCtx {
        policy: TrustPolicy,
        copy_win: Option<String>,
        approve_all: AtomicBool,
        cursor: Option<(i32, i32)>,
        takeover: AtomicBool,
        last_editable: Option<String>,
        cancel: CancelSignal,
    }

    impl TestCtx {
        fn new() -> Self {
            Self {
                policy: TrustPolicy::default(),
                copy_win: None,
                approve_all: AtomicBool::new(false),
                cursor: None,
                takeover: AtomicBool::new(false),
                last_editable: None,
                cancel: CancelSignal::new(),
            }
        }

        fn input<'a>(
            &'a mut self,
            prompt_context: &'a str,
            active_window: Option<&'a WindowInfo>,
            modal_detected: bool,
        ) -> ExecutionPolicyInput<'a> {
            ExecutionPolicyInput {
                turn: 1,
                step: 1,
                mode: ExecutionMode::Live,
                trust_policy: &self.policy,
                action_speed: ActionSpeed::default(),
                prompt_context,
                raw_a11y: None,
                compact_a11y: None,
                active_window,
                modal_detected,
                recent_copy_window: &mut self.copy_win,
                recent_typed_in_shell: None,
                user_clarifications: &[],
                ocr_candidates: &[],
                display: None,
                monitor_id: None,
                preferred_target_window: None,
                skip_settle: true,
                approve_all: &self.approve_all,
                expected_cursor: &mut self.cursor,
                takeover: &self.takeover,
                last_targeted_editable_node_id: &mut self.last_editable,
                monitor: None,
                reused_pre_frame: None,
                screen_hub: None,
                confirm_handler: None,
                semantic_judge: None,
                trace_bus: None,
                cancel_signal: &self.cancel,
                dispatch_timeout: None,
            }
        }
    }

    #[tokio::test]
    async fn execute_fails_closed_when_lease_times_out() {
        let lease = DesktopControlLease::new();
        let _held = lease.acquire_owned().await;
        let exec = ActionExecutor::new(Arc::new(DesktopBackend::Demo), lease);
        let mut ctx = TestCtx::new();

        let err = exec
            .execute(
                base_proposal(
                    Action::Scroll {
                        x: 10,
                        y: 10,
                        clicks: -2,
                        surface: None,
                    },
                    ProposalOrigin::Planner,
                ),
                Duration::from_millis(30),
                ctx.input("scroll down", None, false),
            )
            .await
            .expect_err("lease timeout must fail closed");
        assert!(
            err.to_string()
                .contains("timed out waiting for desktop lease")
        );
    }

    #[tokio::test]
    async fn speculative_proposal_blocks_dangerous_open_target() {
        let exec = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new());
        let mut ctx = TestCtx::new();

        let res = exec
            .execute(
                base_proposal(
                    Action::OpenTarget {
                        target: "javascript:alert(1)".into(),
                    },
                    ProposalOrigin::Speculative,
                ),
                Duration::from_secs(1),
                ctx.input("open link", None, false),
            )
            .await
            .expect("returns rejected outcome");
        assert!(!res.step_report.executed);
        assert!(matches!(
            res.outcome,
            ActionOutcome::Rejected {
                risk: RiskLevel::Blocked,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn live_origin_never_auto_allows_confirm_risk() {
        let exec = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new());
        let mut ctx = TestCtx::new();
        ctx.approve_all = AtomicBool::new(true);

        let res = exec
            .execute(
                base_proposal(
                    Action::Hotkey {
                        keys: vec!["ctrl".into(), "q".into()],
                    },
                    ProposalOrigin::Live,
                ),
                Duration::from_secs(1),
                ctx.input("quit app", None, false),
            )
            .await
            .expect("returns rejected outcome");
        assert!(!res.step_report.executed);
        assert!(matches!(
            res.outcome,
            ActionOutcome::Rejected {
                risk: RiskLevel::Confirm,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn require_no_modal_rejects_with_precondition_changed() {
        let exec = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new());
        let mut ctx = TestCtx::new();
        let mut prop = base_proposal(
            Action::Scroll {
                x: 10,
                y: 10,
                clicks: -1,
                surface: None,
            },
            ProposalOrigin::Batch,
        );
        prop.preconditions.require_no_modal = true;

        let res = exec
            .execute(prop, Duration::from_secs(1), ctx.input("", None, true))
            .await
            .expect("returns precondition changed");
        assert!(!res.step_report.executed);
        assert!(matches!(
            res.outcome,
            ActionOutcome::PreconditionChanged { .. }
        ));
    }

    #[tokio::test]
    async fn a11y_invoke_blocks_when_gliderun_window_is_active() {
        let exec = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new());
        let mut ctx = TestCtx::new();
        let active = WindowInfo {
            title: "Gliderun".into(),
            app_name: Some("gliderun-desktop".into()),
            window_id: Some("gliderun-1".into()),
            pid: Some(100),
            bounds: None,
            focused: true,
            coord_space: Default::default(),
            process_start_time_ms: None,
        };

        let res = exec
            .execute(
                base_proposal(
                    Action::A11yInvoke {
                        node_id: "btn-stop".into(),
                    },
                    ProposalOrigin::Planner,
                ),
                Duration::from_secs(1),
                ctx.input("click button", Some(&active), false),
            )
            .await
            .expect("blocks gliderun self-invoke");
        assert!(!res.step_report.executed);
        assert!(matches!(
            res.outcome,
            ActionOutcome::Rejected {
                risk: RiskLevel::Blocked,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn skip_settle_returns_without_artificial_sleep() {
        let exec = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new());
        let mut ctx = TestCtx::new();

        let started = Instant::now();
        let res = exec
            .execute(
                base_proposal(
                    Action::Scroll {
                        x: 100,
                        y: 100,
                        clicks: -3,
                        surface: None,
                    },
                    ProposalOrigin::Instant,
                ),
                Duration::from_secs(1),
                ctx.input("scroll down", None, false),
            )
            .await
            .expect("instant scroll succeeds");
        assert!(res.outcome.is_succeeded());
        assert!(started.elapsed() < Duration::from_millis(25));
    }

    #[tokio::test]
    async fn cancel_before_dispatch_returns_cancelled_outcome() {
        let exec = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new());
        let mut ctx = TestCtx::new();
        ctx.cancel.cancel();

        let res = exec
            .execute(
                base_proposal(
                    Action::Scroll {
                        x: 10,
                        y: 10,
                        clicks: 1,
                        surface: None,
                    },
                    ProposalOrigin::Planner,
                ),
                Duration::from_secs(1),
                ctx.input("scroll", None, false),
            )
            .await
            .expect("returns cancelled");
        assert!(matches!(res.outcome, ActionOutcome::Cancelled { .. }));
    }

    #[tokio::test]
    async fn unknown_effect_helper_marks_requires_reconcile() {
        let outcome = ActionOutcome::UnknownEffect {
            reason: "timeout".into(),
            requires_reconcile: true,
        };
        assert!(outcome.requires_reconcile());
        assert!(!outcome.is_succeeded());
    }

    struct StubAxpClient {
        app_id: &'static str,
        outcome: Result<gliderun_types::AxpInvokeResult, String>,
    }

    impl crate::axp_native::AxpNativeClient for StubAxpClient {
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
            let res = self
                .outcome
                .clone()
                .map_err(gliderun_types::GlideError::Provider);
            Box::pin(async move { res })
        }
    }

    #[tokio::test]
    async fn axp_invoke_maps_ok_failed_and_unknown_effect() {
        let reg = Arc::new(AxpNativeRegistry::new());
        reg.register(Arc::new(StubAxpClient {
            app_id: "okapp",
            outcome: Ok(gliderun_types::AxpInvokeResult {
                ok: true,
                output: serde_json::json!({ "status": "ok" }),
                state_changed: true,
                error: None,
            }),
        }));
        reg.register(Arc::new(StubAxpClient {
            app_id: "cleanfail",
            outcome: Ok(gliderun_types::AxpInvokeResult {
                ok: false,
                output: serde_json::Value::Null,
                state_changed: false,
                error: Some("bad params".into()),
            }),
        }));
        reg.register(Arc::new(StubAxpClient {
            app_id: "dirtyfail",
            outcome: Ok(gliderun_types::AxpInvokeResult {
                ok: false,
                output: serde_json::Value::Null,
                state_changed: true,
                error: Some("partial write".into()),
            }),
        }));

        let exec = ActionExecutor::new(Arc::new(DesktopBackend::Demo), DesktopControlLease::new())
            .with_axp_native(reg);
        let mut ctx = TestCtx::new();

        let ok_res = exec
            .execute(
                base_proposal(
                    Action::AxpInvoke {
                        app_id: "okapp".into(),
                        capability: "docs".into(),
                        operation: "get_title".into(),
                        params: serde_json::Value::Null,
                    },
                    ProposalOrigin::Planner,
                ),
                Duration::from_secs(1),
                ctx.input("read doc title", None, false),
            )
            .await
            .expect("ok invoke");
        assert!(matches!(
            ok_res.outcome,
            ActionOutcome::Succeeded {
                changed: Some(true),
                ..
            }
        ));

        let clean_res = exec
            .execute(
                base_proposal(
                    Action::AxpInvoke {
                        app_id: "cleanfail".into(),
                        capability: "docs".into(),
                        operation: "get_title".into(),
                        params: serde_json::Value::Null,
                    },
                    ProposalOrigin::Planner,
                ),
                Duration::from_secs(1),
                ctx.input("read doc title", None, false),
            )
            .await
            .expect("clean fail");
        assert!(matches!(clean_res.outcome, ActionOutcome::Failed { .. }));

        let dirty_res = exec
            .execute(
                base_proposal(
                    Action::AxpInvoke {
                        app_id: "dirtyfail".into(),
                        capability: "docs".into(),
                        operation: "get_title".into(),
                        params: serde_json::Value::Null,
                    },
                    ProposalOrigin::Planner,
                ),
                Duration::from_secs(1),
                ctx.input("read doc title", None, false),
            )
            .await
            .expect("dirty fail");
        assert!(matches!(
            dirty_res.outcome,
            ActionOutcome::UnknownEffect {
                requires_reconcile: true,
                ..
            }
        ));

        let missing_res = exec
            .execute(
                base_proposal(
                    Action::AxpInvoke {
                        app_id: "unregistered".into(),
                        capability: "docs".into(),
                        operation: "get_title".into(),
                        params: serde_json::Value::Null,
                    },
                    ProposalOrigin::Planner,
                ),
                Duration::from_secs(1),
                ctx.input("read doc title", None, false),
            )
            .await
            .expect("missing app falls back cleanly");
        assert!(
            matches!(missing_res.outcome, ActionOutcome::Failed { reason } if reason.contains("fall back"))
        );
    }

    #[tokio::test]
    async fn resource_scheduler_isolates_apps_and_allows_axp_during_desktop_lease() {
        let sched = ResourceScheduler::new(DesktopControlLease::new());
        let cancel = CancelSignal::new();

        // Hold exclusive desktop input lease.
        let desktop_permit = sched
            .acquire(
                1,
                &ResourceRequirement::DesktopInput,
                Duration::from_secs(1),
                &cancel,
            )
            .await
            .expect("desktop permit");
        assert!(
            sched
                .try_acquire_for(2, &ResourceRequirement::DesktopInput)
                .is_none()
        );

        // Shared observation and per-app locks proceed while DesktopInput is held.
        let _obs = sched
            .try_acquire_for(2, &ResourceRequirement::ObservationShared)
            .expect("observation shared must not wait for desktop lease");
        let app_a_read_1 = sched
            .try_acquire_for(2, &ResourceRequirement::AppShared("docs".into()))
            .expect("first shared app lock");
        let app_a_read_2 = sched
            .try_acquire_for(3, &ResourceRequirement::AppShared("docs".into()))
            .expect("second shared app lock");
        assert!(
            sched
                .try_acquire_for(4, &ResourceRequirement::AppExclusive("docs".into()))
                .is_none()
        );
        let _app_b_write = sched
            .try_acquire_for(4, &ResourceRequirement::AppExclusive("mail".into()))
            .expect("different app exclusive lock must not contend");

        drop(app_a_read_1);
        drop(app_a_read_2);
        let _app_a_write = sched
            .try_acquire_for(4, &ResourceRequirement::AppExclusive("docs".into()))
            .expect("exclusive lock succeeds after readers drop");
        drop(desktop_permit);
        assert!(
            sched
                .try_acquire_for(2, &ResourceRequirement::DesktopInput)
                .is_some()
        );
    }

    #[tokio::test]
    async fn axp_read_only_executes_while_desktop_lease_is_held() {
        let reg = Arc::new(AxpNativeRegistry::new());
        reg.register(Arc::new(StubAxpClient {
            app_id: "notes",
            outcome: Ok(gliderun_types::AxpInvokeResult {
                ok: true,
                output: serde_json::json!({ "title": "hello" }),
                state_changed: false,
                error: None,
            }),
        }));

        let lease = DesktopControlLease::new();
        let _held = lease.acquire_owned().await;
        let exec = ActionExecutor::new(Arc::new(DesktopBackend::Demo), lease).with_axp_native(reg);
        let mut ctx = TestCtx::new();

        let res = exec
            .execute(
                base_proposal(
                    Action::AxpInvoke {
                        app_id: "notes".into(),
                        capability: "docs".into(),
                        operation: "get_title".into(),
                        params: serde_json::Value::Null,
                    },
                    ProposalOrigin::Planner,
                ),
                Duration::from_millis(50),
                ctx.input("read note title", None, false),
            )
            .await
            .expect("read-only axp_invoke must not wait for desktop lease");
        assert!(res.outcome.is_succeeded());
    }

    struct CommitEvidenceMockBackend {
        active_window: Mutex<Option<WindowInfo>>,
        a11y_nodes: Mutex<Option<Vec<axp_cu::A11yNode>>>,
        focused_node: Mutex<Option<axp_cu::A11yNode>>,
        modal_frame: AtomicBool,
        dispatch_count: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl CommitEvidenceMockBackend {
        fn new(win_id: &str) -> Self {
            Self {
                active_window: Mutex::new(Some(WindowInfo {
                    title: format!("App {win_id}"),
                    app_name: Some("testapp".into()),
                    window_id: Some(win_id.into()),
                    pid: Some(42),
                    bounds: None,
                    focused: true,
                    coord_space: Default::default(),
                    process_start_time_ms: None,
                })),
                a11y_nodes: Mutex::new(Some(Vec::new())),
                focused_node: Mutex::new(None),
                modal_frame: AtomicBool::new(false),
                dispatch_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            }
        }

        fn make_modal_frame() -> RawFrame {
            let (w, h) = (320usize, 180usize);
            let mut bytes = vec![85u8; w * h * 4];
            for y in 0..h {
                for x in 0..w {
                    let idx = (y * w + x) * 4;
                    let rgb = if y < 23 {
                        [50, 50, 50]
                    } else if x < 76 {
                        [40, 40, 40]
                    } else if (90..230).contains(&x) && (40..140).contains(&y) {
                        [235, 235, 235]
                    } else {
                        [85, 85, 85]
                    };
                    bytes[idx] = rgb[0];
                    bytes[idx + 1] = rgb[1];
                    bytes[idx + 2] = rgb[2];
                    bytes[idx + 3] = 255;
                }
            }
            RawFrame {
                width: w as u32,
                height: h as u32,
                format: axp_cu::PixelFormat::Rgba8,
                bytes,
                display: None,
            }
        }
    }

    impl axp_cu::ScreenCapture for CommitEvidenceMockBackend {
        fn capture_screen(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::Screenshot>> {
            Box::pin(async {
                Ok(axp_cu::Screenshot {
                    bytes: Vec::new(),
                    mime_type: "image/jpeg".into(),
                    width: Some(320),
                    height: Some(180),
                })
            })
        }

        fn capture_raw(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<RawFrame>>> {
            let is_modal = self.modal_frame.load(Ordering::Acquire);
            Box::pin(async move {
                Ok(Some(if is_modal {
                    Self::make_modal_frame()
                } else {
                    RawFrame {
                        width: 320,
                        height: 180,
                        format: axp_cu::PixelFormat::Rgba8,
                        bytes: vec![120u8; 320 * 180 * 4],
                        display: None,
                    }
                }))
            })
        }

        fn active_window(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<WindowInfo>>> {
            let win = self.active_window.lock().unwrap().clone();
            Box::pin(async move { Ok(win) })
        }

        fn cursor_state(
            &self,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::CursorState>>> {
            Box::pin(async { Ok(None) })
        }
    }

    impl axp_cu::InputInjector for CommitEvidenceMockBackend {
        fn click(
            &self,
            _x: i32,
            _y: i32,
            _button: axp_cu::ClickButton,
            _double: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            self.dispatch_count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "mock click".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn type_text(
            &self,
            _text: &str,
            _press_enter: bool,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            self.dispatch_count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "mock type".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn hotkey(
            &self,
            _keys: &[String],
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            self.dispatch_count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "mock hotkey".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }

        fn scroll(
            &self,
            _x: i32,
            _y: i32,
            _clicks: i32,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            self.dispatch_count.fetch_add(1, Ordering::SeqCst);
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: "mock scroll".into(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::A11yReader for CommitEvidenceMockBackend {
        fn read_a11y(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<A11ySnapshot>> {
            let nodes = self.a11y_nodes.lock().unwrap().clone();
            Box::pin(async move {
                match nodes {
                    Some(nodes) => Ok(A11ySnapshot {
                        nodes,
                        truncated: false,
                    }),
                    None => Err(axp_cu::CuError::Backend("a11y unavailable".into())),
                }
            })
        }

        fn focused_node(
            &self,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<axp_cu::A11yNode>>> {
            let node = self.focused_node.lock().unwrap().clone();
            Box::pin(async move { Ok(node) })
        }
    }

    impl axp_cu::ShellExecutor for CommitEvidenceMockBackend {
        fn exec_shell(
            &self,
            _command: &str,
        ) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<axp_cu::ExecResult>> {
            Box::pin(async {
                Ok(axp_cu::ExecResult {
                    status: "ok".into(),
                    output: String::new(),
                    error: String::new(),
                    returncode: 0,
                })
            })
        }
    }

    impl axp_cu::Clipboard for CommitEvidenceMockBackend {
        fn read_clipboard(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Option<String>>> {
            Box::pin(async { Ok(None) })
        }

        fn write_clipboard(&self, _text: &str) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    impl axp_cu::WindowManager for CommitEvidenceMockBackend {
        fn list_windows(&self) -> axp_cu::BoxFuture<'_, axp_cu::CuResult<Vec<WindowInfo>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn focus_window<'a>(
            &'a self,
            _id_or_title: &'a str,
        ) -> axp_cu::BoxFuture<'a, axp_cu::CuResult<WindowInfo>> {
            Box::pin(async { Err(axp_cu::CuError::Unsupported("mock".into())) })
        }
    }

    struct InjectModalConfirm {
        backend: Arc<CommitEvidenceMockBackend>,
    }

    impl ConfirmHandler for InjectModalConfirm {
        fn confirm<'a>(
            &'a self,
            _req: &'a ConfirmRequest,
        ) -> axp_cu::BoxFuture<'a, GlideResult<ConfirmDecision>> {
            let backend = Arc::clone(&self.backend);
            Box::pin(async move {
                *backend.a11y_nodes.lock().unwrap() = Some(vec![axp_cu::A11yNode {
                    role: "dialog".into(),
                    name: "Confirm Delete".into(),
                    text: "Are you sure?".into(),
                    x: 90,
                    y: 40,
                    w: 140,
                    h: 100,
                    editable: false,
                    focused: true,
                }]);
                backend.modal_frame.store(true, Ordering::Release);
                Ok(ConfirmDecision::Approve)
            })
        }
    }

    #[tokio::test]
    async fn modal_appearing_during_confirm_reevaluates_and_blocks_on_mock_backend() {
        let mock = Arc::new(CommitEvidenceMockBackend::new("win-a"));
        let dispatch_count = Arc::clone(&mock.dispatch_count);
        let win_a = mock.active_window.lock().unwrap().clone().unwrap();
        let confirm = InjectModalConfirm {
            backend: Arc::clone(&mock),
        };
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&mock) as Arc<dyn crate::backend::MockBackend>
        ));
        let exec = ActionExecutor::new(backend, DesktopControlLease::new());

        let mut prop = base_proposal(
            Action::Hotkey {
                keys: vec!["ctrl".into(), "q".into()],
            },
            ProposalOrigin::Planner,
        );
        prop.preconditions.expected_window_id = Some("win-a".into());
        prop.preconditions.require_no_modal = true;

        let mut ctx = TestCtx::new();
        let mut input = ctx.input("close app", Some(&win_a), false);
        input.mode = ExecutionMode::Confirm;
        input.confirm_handler = Some(&confirm);

        let res = exec
            .execute(prop, Duration::from_secs(1), input)
            .await
            .expect("returns precondition changed");
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);
        assert!(!res.step_report.executed);
        assert!(matches!(
            res.outcome,
            ActionOutcome::PreconditionChanged { ref reason } if reason.contains("modal")
        ));
    }

    #[tokio::test]
    async fn speculation_commit_checks_focus_drift_fresh_modal_and_missing_evidence_on_mock_backend()
     {
        let mock = Arc::new(CommitEvidenceMockBackend::new("win-a"));
        let dispatch_count = Arc::clone(&mock.dispatch_count);
        let win_a = mock.active_window.lock().unwrap().clone().unwrap();
        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&mock) as Arc<dyn crate::backend::MockBackend>
        ));
        let exec = ActionExecutor::new(backend, DesktopControlLease::new());

        let make_spec = || {
            let mut p = base_proposal(
                Action::Scroll {
                    x: 10,
                    y: 10,
                    clicks: -1,
                    surface: None,
                },
                ProposalOrigin::Speculative,
            );
            p.preconditions.expected_window_id = Some("win-a".into());
            p.preconditions.require_no_modal = true;
            p
        };

        // (a) Active window drifted between prep and commit.
        *mock.active_window.lock().unwrap() = Some(WindowInfo {
            title: "App win-b".into(),
            app_name: Some("otherapp".into()),
            window_id: Some("win-b".into()),
            pid: Some(99),
            bounds: None,
            focused: true,
            coord_space: Default::default(),
            process_start_time_ms: None,
        });
        let mut ctx = TestCtx::new();
        let drift_res = exec
            .execute(
                make_spec(),
                Duration::from_secs(1),
                ctx.input("", Some(&win_a), false),
            )
            .await
            .expect("drift result");
        assert!(matches!(
            drift_res.outcome,
            ActionOutcome::PreconditionChanged { .. }
        ));
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);

        // (b) Fresh modal detected at commit time.
        *mock.active_window.lock().unwrap() = Some(win_a.clone());
        *mock.a11y_nodes.lock().unwrap() = Some(vec![axp_cu::A11yNode {
            role: "dialog".into(),
            name: "Confirm".into(),
            text: String::new(),
            x: 90,
            y: 40,
            w: 140,
            h: 100,
            editable: false,
            focused: true,
        }]);
        mock.modal_frame.store(true, Ordering::Release);
        let mut ctx = TestCtx::new();
        let modal_res = exec
            .execute(
                make_spec(),
                Duration::from_secs(1),
                ctx.input("", Some(&win_a), false),
            )
            .await
            .expect("modal result");
        assert!(matches!(
            modal_res.outcome,
            ActionOutcome::PreconditionChanged { ref reason } if reason.contains("modal")
        ));
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);

        // (c) Missing/unavailable fresh A11y evidence at commit time.
        mock.modal_frame.store(false, Ordering::Release);
        *mock.a11y_nodes.lock().unwrap() = None;
        let mut ctx = TestCtx::new();
        let missing_res = exec
            .execute(
                make_spec(),
                Duration::from_secs(1),
                ctx.input("", Some(&win_a), false),
            )
            .await
            .expect("missing a11y result");
        assert!(matches!(
            missing_res.outcome,
            ActionOutcome::PreconditionChanged { ref reason }
                if reason.contains("accessibility evidence unavailable")
        ));
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn same_window_focus_change_rejects_stale_type_text_on_mock_backend() {
        let mock = Arc::new(CommitEvidenceMockBackend::new("win-a"));
        let dispatch_count = Arc::clone(&mock.dispatch_count);
        let win_a = mock.active_window.lock().unwrap().clone().unwrap();
        let email_node = axp_cu::A11yNode {
            role: "textfield".into(),
            name: "Email".into(),
            text: String::new(),
            x: 10,
            y: 20,
            w: 180,
            h: 30,
            editable: true,
            focused: true,
        };
        let password_node = axp_cu::A11yNode {
            role: "textfield".into(),
            name: "Notes".into(),
            text: String::new(),
            x: 10,
            y: 80,
            w: 180,
            h: 30,
            editable: true,
            focused: true,
        };
        // Focus moved inside the same window ("win-a") before commit.
        *mock.focused_node.lock().unwrap() = Some(password_node);
        let expected_focus_id = format_focused_node_id(&email_node);

        let backend = Arc::new(DesktopBackend::Mock(
            Arc::clone(&mock) as Arc<dyn crate::backend::MockBackend>
        ));
        let tracker = ExecutionPhaseTracker::new();
        let exec = ActionExecutor::new(backend, DesktopControlLease::new())
            .with_phase_tracker(tracker.clone());

        let mut prop = base_proposal(
            Action::TypeText {
                text: "hello@example.com".into(),
                press_enter: false,
            },
            ProposalOrigin::Planner,
        );
        prop.preconditions.expected_window_id = Some("win-a".into());
        prop.preconditions.observation = Some(gliderun_types::ObservationIdentity {
            revision: 1,
            window_id: Some("win-a".into()),
            focused_node_id: Some(expected_focus_id),
            focus_revision: 1,
            ..gliderun_types::ObservationIdentity::default()
        });

        let mut ctx = TestCtx::new();
        let res = exec
            .execute(
                prop,
                Duration::from_secs(1),
                ctx.input("type email", Some(&win_a), false),
            )
            .await
            .expect("returns precondition changed");
        assert_eq!(tracker.get(), ExecutionPhase::Completed);
        assert_eq!(dispatch_count.load(Ordering::SeqCst), 0);
        assert!(matches!(
            res.outcome,
            ActionOutcome::PreconditionChanged { ref reason }
                if reason.contains("focused node changed")
        ));
    }
}
