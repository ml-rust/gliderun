//! Direct action batch execution and step delegation to `ActionExecutor`.

use std::sync::atomic::AtomicBool;

use axp_cu::reactive::candidates_from_a11y;
use axp_cu::{
    A11yFilter, A11yReader, A11ySnapshot, InputInjector, RawFrame, ScreenCapture, WindowManager,
    compact_a11y_snapshot,
};

use crate::action::Action;
use crate::backend::DesktopBackend;
use crate::error::{GlideError, GlideResult};
use crate::execution::{
    ActionOutcome, ActionProposal, DEFAULT_LEASE_TIMEOUT, ExecutionPolicyInput, Preconditions,
    ProposalOrigin,
};
use crate::perception::detect_foreground_modal_bounds;
use crate::safety::{RiskLevel, SafetyBlockKind};

use super::GlideRunner;
use super::config::*;
use super::observe::{is_gliderun_protected_window, is_gliderun_window};

impl GlideRunner {
    /// Executes a bounded batch (`1..=8`) of direct [`Action`]s through the unified
    /// [`ActionExecutor`] without invoking a planner.
    ///
    /// - Validates `1..=8` actions (returns [`GlideError::InvalidInput`] otherwise).
    /// - Refreshes `active_window`, `raw_a11y`, `compact_a11y`, `display`, and
    ///   `modal_detected` **before every action** in the batch.
    /// - Forces `SafetyContext.prompt_context` to `""` on every action so callers cannot
    ///   spoof user intent to bypass `Blocked` or `ConfirmStrict` gates.
    /// - Aborts the remaining batch immediately if `PreconditionChanged` fires
    ///   (stale `frame_seq`, active window drift, or newly opened modal).
    /// - Runs full settle / post-action verification on every action including the final action.
    pub async fn run_actions<F>(
        &self,
        actions: Vec<Action>,
        expected_frame_seq: Option<u64>,
        mut on_event: F,
    ) -> GlideResult<RunOutcome>
    where
        F: FnMut(&RunEvent),
    {
        if actions.is_empty() || actions.len() > 8 {
            return Err(GlideError::InvalidInput(format!(
                "action batch must contain 1..=8 actions, got {}",
                actions.len()
            )));
        }

        let is_demo = matches!(*self.backend, DesktopBackend::Demo);
        if let Some(expected_seq) = expected_frame_seq
            && !is_demo
        {
            let actual_seq = self.screen_hub.as_ref().map(|hub| hub.latest().frame_seq);
            if actual_seq != Some(expected_seq) {
                return Err(GlideError::InvalidInput(format!(
                    "stale frame_seq: expected {expected_seq}, got {}",
                    actual_seq
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| "none".to_string())
                )));
            }
        }

        let approve_all = AtomicBool::new(false);
        let takeover = AtomicBool::new(false);
        let mut expected_cursor: Option<(i32, i32)> = None;
        let mut recent_copy_window: Option<String> = None;
        let mut last_targeted_editable_node_id: Option<String> = None;
        let mut reused_pre_frame: Option<RawFrame> = None;
        let mut steps: Vec<StepReport> = Vec::with_capacity(actions.len());
        let mut stop_reason: Option<String> = None;
        let batch_scope = self.resolve_current_scope();
        let initial_window_id = if is_demo {
            None
        } else {
            self.backend
                .active_window()
                .await
                .ok()
                .flatten()
                .and_then(|w| w.window_id)
        };
        let mut initial_modal_detected = false;

        for (idx, action) in actions.into_iter().enumerate() {
            if self.cancel_signal.is_cancelled() {
                let _ = self.backend.release_all_inputs().await;
                return Err(GlideError::Cancelled);
            }
            let turn = idx + 1;

            // Refresh active window, a11y snapshot, display geometry, and modal state before EVERY action.
            let active_window = if is_demo {
                None
            } else {
                self.backend.active_window().await.ok().flatten()
            };
            let active_wid = active_window.as_ref().and_then(|w| w.window_id.as_deref());
            let mut ocr_candidates: Vec<axp_cu::reactive::ActionCandidate> = Vec::new();
            let raw_a11y: Option<A11ySnapshot> = if is_demo {
                None
            } else if let Some(hub) = self.screen_hub.as_ref() {
                let st = hub.latest();
                if let Some(warm) = hub.latest_a11y_fresh(1_500, st.frame_seq, active_wid) {
                    ocr_candidates = warm.candidates;
                    Some(warm.raw_a11y)
                } else {
                    tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y())
                        .await
                        .ok()
                        .and_then(Result::ok)
                }
            } else {
                tokio::time::timeout(A11Y_READ_TIMEOUT, self.backend.read_a11y())
                    .await
                    .ok()
                    .and_then(Result::ok)
            };
            let compact_a11y = raw_a11y.as_ref().map(|snap| {
                compact_a11y_snapshot(
                    snap,
                    A11yFilter {
                        interactive_only: true,
                        drop_empty_labels: true,
                        max_text_len: 120,
                        max_nodes: Some(self.config.max_a11y_nodes),
                    },
                )
            });
            let hub_frame_arc = self
                .screen_hub
                .as_ref()
                .and_then(|h| h.latest().frame.map(|f| f.frame));
            let frame_ref = reused_pre_frame.as_ref().or(hub_frame_arc.as_deref());
            let display = active_window.as_ref().zip(frame_ref).map(|(win, rf)| {
                crate::perception::display_geometry_from_window(win, rf.width, rf.height)
            });
            if ocr_candidates.is_empty()
                && let Some(compact) = compact_a11y.as_ref()
            {
                let display_for_a11y = display
                    .as_ref()
                    .filter(|d| d.input_space == axp_cu::InputCoordSpace::LogicalPoints);
                ocr_candidates = candidates_from_a11y(compact, display_for_a11y);
            }
            let modal_detected =
                detect_foreground_modal_bounds(frame_ref, &ocr_candidates).is_some();
            if idx == 0 {
                initial_modal_detected = modal_detected;
            }
            let pinned_window_id = match &batch_scope {
                ExecutionScope::BackgroundWindow { window_id, .. } => Some(window_id.clone()),
                ExecutionScope::Windows { windows, .. } => {
                    windows.first().map(|w| w.window_id.clone())
                }
                ExecutionScope::FullDesktop
                | ExecutionScope::AllMonitors
                | ExecutionScope::Monitor { .. }
                | ExecutionScope::Monitors { .. } => None,
            };

            let hub_frame_seq = self
                .screen_hub
                .as_ref()
                .map(|h| h.latest().frame_seq)
                .unwrap_or(0);
            let mut batch_obs = self.snapshot_turn_observation(
                hub_frame_seq,
                active_window.as_ref(),
                None,
                raw_a11y.as_ref(),
                modal_detected,
            );
            if let Action::AxpInvoke { app_id, .. } = &action {
                batch_obs.app_generation = self
                    .axp_native
                    .as_ref()
                    .and_then(|r| r.app_generation(app_id));
            }
            let preconditions = Preconditions {
                expected_frame_seq: if idx == 0 { expected_frame_seq } else { None },
                expected_window_id: initial_window_id.clone(),
                pinned_window_id,
                execution_scope: batch_scope.clone(),
                require_no_modal: !initial_modal_detected,
                observation: Some(batch_obs),
            };

            let (exec, outcome) = self
                .run_step_with_preconditions(
                    turn,
                    action,
                    ProposalOrigin::Batch,
                    preconditions,
                    &approve_all,
                    &mut expected_cursor,
                    &takeover,
                    &mut last_targeted_editable_node_id,
                    StepSafetyInput {
                        step: turn,
                        skip_settle: false,
                        prompt_context: "",
                        raw_a11y: raw_a11y.as_ref(),
                        compact_a11y: compact_a11y.as_ref(),
                        active_window: active_window.as_ref(),
                        modal_detected,
                        recent_copy_window: &mut recent_copy_window,
                        recent_typed_in_shell: None,
                        user_clarifications: &[],
                        monitor: None,
                        reused_pre_frame: reused_pre_frame.take(),
                        ocr_candidates: &ocr_candidates,
                        display: display.as_ref(),
                        monitor_id: if self.scope_override.is_none() {
                            self.config.monitor_id.as_deref()
                        } else {
                            None
                        },
                    },
                )
                .await?;
            if let ActionOutcome::PreconditionChanged { reason } = &outcome {
                return Err(GlideError::InvalidInput(format!(
                    "precondition changed before action #{turn}: {reason}"
                )));
            }
            reused_pre_frame = exec.post_frame;
            on_event(&RunEvent::StepCompleted(exec.step.clone()));
            steps.push(exec.step);
            if !outcome.is_succeeded() {
                stop_reason = Some(match outcome {
                    ActionOutcome::UnknownEffect { reason, .. } => {
                        format!("stopped after uncertain effect at action #{turn}: {reason}")
                    }
                    ActionOutcome::Failed { reason } => {
                        format!("stopped after failure at action #{turn}: {reason}")
                    }
                    ActionOutcome::Rejected { reason, .. } => {
                        format!("stopped after rejected action #{turn}: {reason}")
                    }
                    ActionOutcome::Cancelled { reason } => {
                        format!("stopped after cancellation at action #{turn}: {reason}")
                    }
                    ActionOutcome::PreconditionChanged { reason } => {
                        format!("stopped after precondition change at action #{turn}: {reason}")
                    }
                    ActionOutcome::Succeeded { .. } => unreachable!(),
                });
                break;
            }
        }

        let executed_count = steps.iter().filter(|s| s.executed).count();
        let done_summary = Some(match stop_reason {
            Some(reason) => format!("Executed {executed_count} action(s) ({reason})"),
            None => format!("Executed {executed_count} action(s)"),
        });
        Ok(RunOutcome {
            prompt: String::new(),
            source: "axp_act".to_string(),
            mode: self.mode,
            backend: self.backend.label().to_string(),
            turns: steps.len(),
            done_summary,
            steps,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn run_step(
        &self,
        turn: usize,
        action: Action,
        approve_all: &AtomicBool,
        expected_cursor: &mut Option<(i32, i32)>,
        takeover: &AtomicBool,
        last_targeted_editable_node_id: &mut Option<String>,
        turn_scope: &ExecutionScope,
        safety_input: StepSafetyInput<'_>,
    ) -> GlideResult<StepExec> {
        let origin = if safety_input.prompt_context.is_empty() {
            ProposalOrigin::Batch
        } else {
            ProposalOrigin::Planner
        };
        let preconditions = Preconditions {
            expected_frame_seq: None,
            expected_window_id: None,
            pinned_window_id: None,
            execution_scope: turn_scope.clone(),
            require_no_modal: false,
            observation: None,
        };
        let (exec, _outcome) = self
            .run_step_with_preconditions(
                turn,
                action,
                origin,
                preconditions,
                approve_all,
                expected_cursor,
                takeover,
                last_targeted_editable_node_id,
                safety_input,
            )
            .await?;
        Ok(exec)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn run_step_with_preconditions(
        &self,
        turn: usize,
        action: Action,
        origin: ProposalOrigin,
        preconditions: Preconditions,
        approve_all: &AtomicBool,
        expected_cursor: &mut Option<(i32, i32)>,
        takeover: &AtomicBool,
        last_targeted_editable_node_id: &mut Option<String>,
        safety_input: StepSafetyInput<'_>,
    ) -> GlideResult<(StepExec, ActionOutcome)> {
        let proposal = ActionProposal {
            id: format!("step-{turn}-{}", safety_input.step),
            task_id: self.run_id_override.unwrap_or(0),
            action,
            target: None,
            preconditions,
            expected_effect: None,
            origin,
        };
        let has_confirm_handler = self.confirm_handler.is_some();
        let policy_input = ExecutionPolicyInput {
            turn,
            step: safety_input.step,
            mode: self.mode,
            trust_policy: &self.config.trust_policy,
            action_speed: self.config.action_speed,
            prompt_context: safety_input.prompt_context,
            raw_a11y: safety_input.raw_a11y,
            compact_a11y: safety_input.compact_a11y,
            active_window: safety_input.active_window,
            modal_detected: safety_input.modal_detected,
            recent_copy_window: safety_input.recent_copy_window,
            recent_typed_in_shell: safety_input.recent_typed_in_shell,
            user_clarifications: safety_input.user_clarifications,
            ocr_candidates: safety_input.ocr_candidates,
            display: safety_input.display,
            monitor_id: safety_input.monitor_id,
            preferred_target_window: self.preferred_target_window.as_deref(),
            skip_settle: safety_input.skip_settle,
            approve_all,
            expected_cursor,
            takeover,
            last_targeted_editable_node_id,
            monitor: safety_input.monitor,
            reused_pre_frame: safety_input.reused_pre_frame,
            screen_hub: self.screen_hub.as_ref(),
            confirm_handler: self.confirm_handler.as_deref(),
            semantic_judge: self.semantic_judge.as_deref(),
            trace_bus: self.trace_bus.as_ref(),
            cancel_signal: &self.cancel_signal,
            dispatch_timeout: None,
        };
        let res = self
            .action_executor()
            .execute(proposal, DEFAULT_LEASE_TIMEOUT, policy_input)
            .await?;

        match &res.outcome {
            ActionOutcome::Cancelled { .. } => Err(GlideError::Cancelled),
            ActionOutcome::Rejected {
                risk: RiskLevel::Blocked,
                block_kind: Some(SafetyBlockKind::GuideMutationForbidden),
                ..
            } => Ok((
                StepExec {
                    step: res.step_report,
                    outcome: res.outcome.clone(),
                    changed: None,
                    changed_ratio: None,
                    post_frame: None,
                    target_editable: None,
                    target: res.target,
                },
                res.outcome,
            )),
            ActionOutcome::Rejected {
                risk: RiskLevel::Blocked,
                reason,
                ..
            } => Err(GlideError::Blocked(format!(
                "{}: {reason}",
                res.step_report.description
            ))),
            ActionOutcome::Rejected { risk, reason, .. }
                if !has_confirm_handler
                    && res.step_report.output.starts_with("confirmation required:") =>
            {
                Err(GlideError::ConfirmationRequired {
                    action_summary: res.step_report.description,
                    risk: *risk,
                    reason: reason.clone(),
                })
            }
            ActionOutcome::Rejected { .. } => Ok((
                StepExec {
                    step: res.step_report,
                    outcome: res.outcome.clone(),
                    changed: None,
                    changed_ratio: None,
                    post_frame: None,
                    target_editable: None,
                    target: res.target,
                },
                res.outcome,
            )),
            ActionOutcome::Succeeded {
                changed,
                changed_ratio,
                ..
            } => Ok((
                StepExec {
                    step: res.step_report,
                    outcome: res.outcome.clone(),
                    changed: *changed,
                    changed_ratio: *changed_ratio,
                    post_frame: res.post_frame,
                    target_editable: res.target_editable,
                    target: res.target,
                },
                res.outcome,
            )),
            ActionOutcome::Failed { .. }
            | ActionOutcome::UnknownEffect { .. }
            | ActionOutcome::PreconditionChanged { .. } => Ok((
                StepExec {
                    step: res.step_report,
                    outcome: res.outcome.clone(),
                    changed: Some(false),
                    changed_ratio: None,
                    post_frame: None,
                    target_editable: None,
                    target: res.target,
                },
                res.outcome,
            )),
        }
    }

    pub(super) async fn ensure_non_gliderun_focus(&self, prompt_lower: &str) -> GlideResult<()> {
        if let Ok(Some(active)) = self.backend.active_window().await
            && is_gliderun_protected_window(&active, prompt_lower)
        {
            let mut focused = false;
            if let Some(target) = &self.preferred_target_window {
                let trimmed = target.trim();
                if !trimmed.is_empty() && self.backend.focus_window(trimmed).await.is_ok() {
                    focused = true;
                }
            }
            if !focused
                && let Ok(windows) = self.backend.list_windows().await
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
                focused = true;
            }
            let _ = focused;
            let mut switched = false;
            for _ in 0..8 {
                if let Ok(Some(win)) = self.backend.active_window().await
                    && !is_gliderun_protected_window(&win, prompt_lower)
                {
                    switched = true;
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            if !switched
                && let Ok(Some(still_active)) = self.backend.active_window().await
                && is_gliderun_protected_window(&still_active, prompt_lower)
            {
                return Err(GlideError::Blocked(
                    "refused to send input to Gliderun's own window — focus a target app first"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}
