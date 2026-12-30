//! Unified action execution pipeline enforcing desktop leases, preconditions,
//! safety policy, confirmation gates, self-window protection, and bounded
//! dispatch with `UnknownEffect` classification.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use axp_cu::{
    A11yReader, A11ySnapshot, CompactA11ySnapshot, InputInjector, PatchVerifyConfig, ProbeTarget,
    RawFrame, ScreenCapture, UserTakeoverMonitor, WindowInfo, WindowManager, capture_pre_action,
    verify_patch, verify_post_action,
};
use tokio::sync::OwnedSemaphorePermit;

use crate::action::Action;
use crate::axp_native::AxpNativeRegistry;
use crate::backend::DesktopBackend;
use crate::config::ActionSpeed;
use crate::error::GlideResult;
use crate::perception::{CoordTransform, resolve_target_info_with_ocr_and_focused};
use crate::runner::{
    BackgroundActionTranslation, CancelSignal, ConfirmDecision, ConfirmHandler, ConfirmRequest,
    ExecutionMode, ExecutionScope, FOCUSED_NODE_TIMEOUT, ScopeCapture, StepReport,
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

pub use gliderun_types::{ActionOutcome, ActionProposal, Preconditions, ProposalOrigin};

static CONFIRM_SEQ: AtomicU64 = AtomicU64::new(1);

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
    UnknownEffect(String),
}

struct PreparedExecution {
    action: Action,
    description: String,
    safety: SafetyDecision,
    target: Option<TargetInfo>,
    target_editable: Option<bool>,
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
    axp_native: Option<Arc<AxpNativeRegistry>>,
}

impl ActionExecutor {
    #[must_use]
    pub fn new(backend: Arc<DesktopBackend>, lease: DesktopControlLease) -> Self {
        Self {
            backend,
            lease,
            axp_native: None,
        }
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

    /// Evaluates policy and confirmation without holding the desktop lease, then
    /// acquires [`DesktopControlLease`] (failing closed on timeout/cancel),
    /// revalidates preconditions, and executes the action.
    pub async fn execute(
        &self,
        proposal: ActionProposal,
        lease_timeout: Duration,
        mut input: ExecutionPolicyInput<'_>,
    ) -> GlideResult<ExecutionResult> {
        if input.cancel_signal.is_cancelled() {
            return Ok(cancelled_result(
                input.turn,
                proposal.action,
                "cancelled before policy check",
            ));
        }

        // Phase 1: check preconditions + safety policy + user confirmation WITHOUT holding the lease.
        let prepared = match self.prepare_and_gate(&proposal, &mut input).await? {
            PrepareOutcome::Ready(p) => *p,
            PrepareOutcome::Early(res) => return Ok(*res),
        };

        // Phase 2: acquire lease fail-closed before touching physical OS inputs.
        let permit = self
            .lease
            .acquire_owned_for_task(proposal.task_id, lease_timeout, input.cancel_signal)
            .await?;

        // Phase 3: revalidate preconditions under lease and dispatch.
        self.dispatch_under_lease(proposal, prepared, &permit, input)
            .await
    }

    /// Executes an [`ActionProposal`] using an already-held [`OwnedSemaphorePermit`].
    pub async fn execute_with_lease(
        &self,
        proposal: ActionProposal,
        permit: &OwnedSemaphorePermit,
        mut input: ExecutionPolicyInput<'_>,
    ) -> GlideResult<ExecutionResult> {
        if input.cancel_signal.is_cancelled() {
            return Ok(cancelled_result(
                input.turn,
                proposal.action,
                "cancelled before execution",
            ));
        }

        let prepared = match self.prepare_and_gate(&proposal, &mut input).await? {
            PrepareOutcome::Ready(p) => *p,
            PrepareOutcome::Early(res) => return Ok(*res),
        };

        self.dispatch_under_lease(proposal, prepared, permit, input)
            .await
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
            return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                outcome: ActionOutcome::PreconditionChanged {
                    reason: reason.clone(),
                },
                step_report: StepReport {
                    turn: input.turn,
                    action,
                    description: desc,
                    safety: safety.clone(),
                    executed: false,
                    output: format!("precondition changed: {reason}"),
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
                    return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                        outcome: ActionOutcome::Rejected {
                            risk: RiskLevel::Blocked,
                            reason: reason.clone(),
                            block_kind: None,
                        },
                        step_report: StepReport {
                            turn: input.turn,
                            action: original_action,
                            description: action_desc,
                            safety: safety.clone(),
                            executed: false,
                            output: format!("background window blocked: {reason}"),
                        },
                        safety,
                        target: None,
                        target_editable: None,
                        post_frame: None,
                    })));
                }
            }
        }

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
            return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                outcome: ActionOutcome::Rejected {
                    risk: RiskLevel::Blocked,
                    reason: safety.reason.clone(),
                    block_kind: safety.block_kind,
                },
                step_report: StepReport {
                    turn: input.turn,
                    action,
                    description,
                    safety: safety.clone(),
                    executed: false,
                    output: safety.reason.clone(),
                },
                safety,
                target,
                target_editable: None,
                post_frame: None,
            })));
        }

        if input.mode == ExecutionMode::DryRun {
            return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                outcome: ActionOutcome::Succeeded {
                    output: "dry-run (not executed)".into(),
                    changed: None,
                    changed_ratio: None,
                },
                step_report: StepReport {
                    turn: input.turn,
                    action,
                    description,
                    safety: safety.clone(),
                    executed: false,
                    output: "dry-run (not executed)".into(),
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

        if needs_confirm {
            let Some(handler) = input.confirm_handler else {
                return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                    outcome: ActionOutcome::Rejected {
                        risk: safety.risk,
                        reason: safety.reason.clone(),
                        block_kind: safety.block_kind,
                    },
                    step_report: StepReport {
                        turn: input.turn,
                        action,
                        description,
                        safety: safety.clone(),
                        executed: false,
                        output: format!("confirmation required: {}", safety.reason),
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
                ConfirmDecision::Approve => {}
                ConfirmDecision::ApproveAll => {
                    if !is_strict && !strict_origin_confirm {
                        input.approve_all.store(true, Ordering::Relaxed);
                    }
                }
                ConfirmDecision::Deny => {
                    return Ok(PrepareOutcome::Early(Box::new(ExecutionResult {
                        outcome: ActionOutcome::Rejected {
                            risk: safety.risk,
                            reason: "denied by user".into(),
                            block_kind: safety.block_kind,
                        },
                        step_report: StepReport {
                            turn: input.turn,
                            action,
                            description,
                            safety: safety.clone(),
                            executed: false,
                            output: "denied by user".into(),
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
        })))
    }

    async fn dispatch_under_lease(
        &self,
        proposal: ActionProposal,
        prepared: PreparedExecution,
        _permit: &OwnedSemaphorePermit,
        input: ExecutionPolicyInput<'_>,
    ) -> GlideResult<ExecutionResult> {
        let turn_scope = &proposal.preconditions.execution_scope;
        let PreparedExecution {
            action,
            description,
            safety,
            target,
            target_editable,
        } = prepared;

        if input.cancel_signal.is_cancelled() {
            return Ok(cancelled_result(
                input.turn,
                action,
                "cancelled after acquiring lease",
            ));
        }

        // Revalidate preconditions under the held lease to close TOCTOU windows.
        if let Some(reason) = self.check_preconditions(&proposal, &input, true).await {
            let safety = SafetyDecision {
                risk: RiskLevel::Blocked,
                reason: reason.clone(),
                block_kind: None,
            };
            return Ok(ExecutionResult {
                outcome: ActionOutcome::PreconditionChanged {
                    reason: reason.clone(),
                },
                step_report: StepReport {
                    turn: input.turn,
                    action,
                    description,
                    safety: safety.clone(),
                    executed: false,
                    output: format!("precondition changed: {reason}"),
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
        let exec_res = if let Action::AxpInvoke {
            app_id,
            capability,
            operation,
            params,
        } = &action
        {
            let inv_fut = self.dispatch_axp_invoke(app_id, capability, operation, params);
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
                return Ok(ExecutionResult {
                    outcome: ActionOutcome::Rejected {
                        risk: RiskLevel::Blocked,
                        reason: reason.clone(),
                        block_kind: None,
                    },
                    step_report: StepReport {
                        turn: input.turn,
                        action,
                        description,
                        safety: blocked_safety.clone(),
                        executed: false,
                        output: reason,
                    },
                    safety: blocked_safety,
                    target,
                    target_editable: None,
                    post_frame: None,
                });
            }
            Err(DispatchError::InvalidOrUnsupported(reason)) => {
                return Ok(ExecutionResult {
                    outcome: ActionOutcome::Failed {
                        reason: reason.clone(),
                    },
                    step_report: StepReport {
                        turn: input.turn,
                        action,
                        description,
                        safety: safety.clone(),
                        executed: false,
                        output: reason,
                    },
                    safety,
                    target: None,
                    target_editable: None,
                    post_frame: None,
                });
            }
            Err(DispatchError::UnknownEffect(reason)) => {
                return Ok(ExecutionResult {
                    outcome: ActionOutcome::UnknownEffect {
                        reason: reason.clone(),
                        requires_reconcile: true,
                    },
                    step_report: StepReport {
                        turn: input.turn,
                        action,
                        description,
                        safety: safety.clone(),
                        executed: false,
                        output: format!("[unknown effect — reconcile before retry] {reason}"),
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

        Ok(ExecutionResult {
            outcome: ActionOutcome::Succeeded {
                output: output.clone(),
                changed,
                changed_ratio,
            },
            step_report: StepReport {
                turn: input.turn,
                action,
                description,
                safety: safety.clone(),
                executed: true,
                output,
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
        capability: &str,
        operation: &str,
        params: &serde_json::Value,
    ) -> Result<(String, bool), DispatchError> {
        let Some(registry) = self.axp_native.as_ref() else {
            return Err(DispatchError::InvalidOrUnsupported(format!(
                "no AXP Native registry configured for `{app_id}`; fall back to computer use"
            )));
        };
        if !registry.has_app(app_id) {
            return Err(DispatchError::InvalidOrUnsupported(format!(
                "AXP Native app `{app_id}` is not registered; fall back to computer use"
            )));
        }
        match registry
            .invoke(app_id, capability, operation, params.clone())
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
            Err(err) => Err(DispatchError::UnknownEffect(err.to_string())),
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

fn cancelled_result(turn: usize, action: Action, reason: &str) -> ExecutionResult {
    let description = format_action_human(&action, None);
    let safety = SafetyDecision {
        risk: RiskLevel::Safe,
        reason: reason.to_string(),
        block_kind: None,
    };
    ExecutionResult {
        outcome: ActionOutcome::Cancelled {
            reason: reason.to_string(),
        },
        step_report: StepReport {
            turn,
            action,
            description,
            safety: safety.clone(),
            executed: false,
            output: reason.to_string(),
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
}
