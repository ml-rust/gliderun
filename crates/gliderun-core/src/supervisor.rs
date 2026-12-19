use axp_cu::reactive::{ActionCandidate, RepeatGuard, RepeatGuardConfig, RepeatVerdict};

use crate::action::Action;
use crate::state::{CoachDirective, RecoveryLevel, RunState, normalized_action_key};

const TEMPLATE_STALLED: &str = "Previous action had no visible effect. Do not repeat it; choose a different target or approach.";
const TEMPLATE_OSCILLATING: &str = "Screen is oscillating between repeated states. Switch strategy: use a keyboard shortcut, accessibility action, or different control.";
const TEMPLATE_BLOCKED: &str = "Repeated action is blocked. Switch strategy: use a keyboard shortcut, accessibility action, or different control.";
const TEMPLATE_NON_EDITABLE_TYPE: &str = "Text input had no visible effect because the focused control was not editable. Click an editable text field or use a11y_set_value first.";

/// Outcome produced by [`RecoveryEngine::evaluate_step`] after each step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SupervisorOutcome {
    Continue,
    FlushBatch { reason: String },
    Replan(CoachDirective),
    AskUser { question: String, diagnosis: String },
    Abort { reason: String },
}

/// Inputs from a single executed step passed into [`RecoveryEngine::evaluate_step`].
#[derive(Debug)]
pub struct SupervisorStepInput<'a> {
    pub action: &'a Action,
    pub action_candidate: Option<&'a ActionCandidate>,
    pub frame_dims: (u32, u32),
    pub obs_hash: u64,
    pub structural_hash: Option<u64>,
    pub patch_changed: Option<bool>,
    pub window_changed: bool,
    pub target_editable: Option<bool>,
    pub remaining_in_batch: bool,
}

/// Graduated L0–L4 recovery supervisor wrapping `axp_cu::reactive::RepeatGuard`.
pub struct RecoveryEngine {
    repeat_guard: RepeatGuard,
    consecutive_no_ops: u32,
    prev_structural_hash: Option<u64>,
}

impl Default for RecoveryEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl RecoveryEngine {
    /// Creates a [`RecoveryEngine`] with Gliderun's graduated repeat/oscillation thresholds.
    pub fn new() -> Self {
        Self {
            repeat_guard: RepeatGuard::new(RepeatGuardConfig {
                max_unchanged_streak: 3,
                max_changing_streak: 12,
                oscillation_window: 8,
                max_actions_per_window: Some((30, 2_000)),
                ..RepeatGuardConfig::default()
            }),
            consecutive_no_ops: 0,
            prev_structural_hash: None,
        }
    }

    /// Evaluates a completed step and returns a [`SupervisorOutcome`].
    pub fn evaluate_step(
        &mut self,
        state: &mut RunState,
        input: &SupervisorStepInput<'_>,
    ) -> SupervisorOutcome {
        if input.window_changed {
            state.on_window_changed();
            self.consecutive_no_ops = 0;
            self.prev_structural_hash = input.structural_hash;
            state.recovery_level = RecoveryLevel::L0Healthy;
            state.active_directive = None;
            if input.remaining_in_batch {
                return SupervisorOutcome::FlushBatch {
                    reason: "active window changed mid-batch".into(),
                };
            }
        }

        if let Some(cand) = input.action_candidate {
            let (fw, fh) = input.frame_dims;
            match self
                .repeat_guard
                .check_graduated(cand, fw, fh, input.obs_hash)
            {
                RepeatVerdict::Allow => {}
                RepeatVerdict::RateLimited { reason, .. } => {
                    state.recovery_level = RecoveryLevel::L4Abort;
                    return SupervisorOutcome::Abort { reason };
                }
                RepeatVerdict::Oscillating { cycle_len, reason } => {
                    state.record_dead_end(
                        normalized_action_key(input.action),
                        input.structural_hash,
                        &reason,
                    );
                    if state.recovery_level < RecoveryLevel::L2Pivot {
                        state.recovery_level = RecoveryLevel::L2Pivot;
                        let dir = CoachDirective {
                            level: RecoveryLevel::L2Pivot,
                            reason: format!("oscillating (cycle_len={cycle_len}): {reason}"),
                            constraint: TEMPLATE_OSCILLATING.into(),
                            bump_thinking: true,
                        };
                        state.active_directive = Some(dir.clone());
                        return SupervisorOutcome::Replan(dir);
                    } else if state.recovery_level < RecoveryLevel::L3AskUser {
                        state.recovery_level = RecoveryLevel::L3AskUser;
                        return SupervisorOutcome::AskUser {
                            question: "The screen keeps oscillating between repeated states. Could you clarify what I should do next or adjust the screen?".into(),
                            diagnosis: reason,
                        };
                    } else {
                        state.recovery_level = RecoveryLevel::L4Abort;
                        return SupervisorOutcome::Abort { reason };
                    }
                }
                RepeatVerdict::Stalled { reason, .. } => {
                    state.record_dead_end(
                        normalized_action_key(input.action),
                        input.structural_hash,
                        &reason,
                    );
                    if state.recovery_level < RecoveryLevel::L1Nudge {
                        state.recovery_level = RecoveryLevel::L1Nudge;
                    }
                    let enriched_reason = if self.consecutive_no_ops > 0 {
                        format!(
                            "{reason} (after {} prior no-op step(s) in batch)",
                            self.consecutive_no_ops
                        )
                    } else {
                        reason
                    };
                    let dir = CoachDirective {
                        level: RecoveryLevel::L1Nudge,
                        reason: enriched_reason,
                        constraint: TEMPLATE_STALLED.into(),
                        bump_thinking: false,
                    };
                    state.active_directive = Some(dir.clone());
                    return SupervisorOutcome::Replan(dir);
                }
                RepeatVerdict::Blocked { reason, .. } => {
                    state.record_dead_end(
                        normalized_action_key(input.action),
                        input.structural_hash,
                        &reason,
                    );
                    if state.recovery_level <= RecoveryLevel::L1Nudge {
                        state.recovery_level = RecoveryLevel::L2Pivot;
                        let enriched_reason = if self.consecutive_no_ops > 0 {
                            format!(
                                "{reason} (after {} prior no-op step(s) in batch)",
                                self.consecutive_no_ops
                            )
                        } else {
                            reason
                        };
                        let dir = CoachDirective {
                            level: RecoveryLevel::L2Pivot,
                            reason: enriched_reason,
                            constraint: TEMPLATE_BLOCKED.into(),
                            bump_thinking: true,
                        };
                        state.active_directive = Some(dir.clone());
                        return SupervisorOutcome::Replan(dir);
                    } else if state.recovery_level == RecoveryLevel::L2Pivot {
                        state.recovery_level = RecoveryLevel::L3AskUser;
                        return SupervisorOutcome::AskUser {
                            question: "I am stuck repeating a blocked action. Could you clarify how to proceed?".into(),
                            diagnosis: reason,
                        };
                    } else {
                        state.recovery_level = RecoveryLevel::L4Abort;
                        return SupervisorOutcome::Abort { reason };
                    }
                }
            }
        }

        if matches!(input.action, Action::TypeText { .. })
            && input.target_editable == Some(false)
            && input.patch_changed == Some(false)
        {
            state.record_dead_end(
                normalized_action_key(input.action),
                input.structural_hash,
                "focused control not editable",
            );
            state.recovery_level = RecoveryLevel::L1Nudge;
            let dir = CoachDirective {
                level: RecoveryLevel::L1Nudge,
                reason: "TypeText on non-editable target produced no visible change".into(),
                constraint: TEMPLATE_NON_EDITABLE_TYPE.into(),
                bump_thinking: false,
            };
            state.active_directive = Some(dir.clone());
            return SupervisorOutcome::Replan(dir);
        }

        let struct_changed = self.prev_structural_hash != input.structural_hash;
        if input.structural_hash.is_some() {
            self.prev_structural_hash = input.structural_hash;
        }
        if input.patch_changed == Some(true) {
            let allow_reset = input.window_changed
                || struct_changed
                || input.structural_hash.is_none()
                || matches!(input.action, Action::TypeText { .. });
            if allow_reset {
                self.consecutive_no_ops = 0;
                state.recovery_level = RecoveryLevel::L0Healthy;
                state.active_directive = None;
            }
            return SupervisorOutcome::Continue;
        }

        if input.patch_changed == Some(false) {
            self.consecutive_no_ops = self.consecutive_no_ops.saturating_add(1);
            if self.consecutive_no_ops >= 2 {
                match state.recovery_level {
                    RecoveryLevel::L0Healthy => {
                        state.recovery_level = RecoveryLevel::L1Nudge;
                        let dir = CoachDirective {
                            level: RecoveryLevel::L1Nudge,
                            reason: "consecutive no-op steps".into(),
                            constraint: TEMPLATE_STALLED.into(),
                            bump_thinking: false,
                        };
                        state.active_directive = Some(dir.clone());
                        return SupervisorOutcome::Replan(dir);
                    }
                    RecoveryLevel::L1Nudge => {
                        state.recovery_level = RecoveryLevel::L2Pivot;
                        let dir = CoachDirective {
                            level: RecoveryLevel::L2Pivot,
                            reason: "repeated no-op steps after nudge".into(),
                            constraint: TEMPLATE_BLOCKED.into(),
                            bump_thinking: true,
                        };
                        state.active_directive = Some(dir.clone());
                        return SupervisorOutcome::Replan(dir);
                    }
                    RecoveryLevel::L2Pivot => {
                        state.recovery_level = RecoveryLevel::L3AskUser;
                        return SupervisorOutcome::AskUser {
                            question: "My recent actions had no visible effect. Could you clarify what I should do next?".into(),
                            diagnosis: "repeated no-op steps".into(),
                        };
                    }
                    RecoveryLevel::L3AskUser | RecoveryLevel::L4Abort => {
                        state.recovery_level = RecoveryLevel::L4Abort;
                        return SupervisorOutcome::Abort {
                            reason: "repeated no-op steps after user escalation".into(),
                        };
                    }
                }
            }
        }

        SupervisorOutcome::Continue
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recovery_engine_does_not_reset_on_identical_structural_hash() {
        let mut engine = RecoveryEngine::new();
        let mut state = RunState::new("test");
        state.recovery_level = RecoveryLevel::L2Pivot;
        engine.prev_structural_hash = Some(0xDEAD_BEEF);

        let click = Action::Click {
            x: 100,
            y: 200,
            button: "left".to_string(),
            double: false,
            surface: None,
        };
        let outcome = engine.evaluate_step(
            &mut state,
            &SupervisorStepInput {
                action: &click,
                action_candidate: None,
                frame_dims: (1280, 720),
                obs_hash: 42,
                structural_hash: Some(0xDEAD_BEEF),
                patch_changed: Some(true),
                window_changed: false,
                target_editable: None,
                remaining_in_batch: false,
            },
        );
        assert!(matches!(outcome, SupervisorOutcome::Continue));
        assert_eq!(
            state.recovery_level,
            RecoveryLevel::L2Pivot,
            "identical structural_hash + non-TypeText click must not reset recovery_level"
        );
    }
    use crate::runner::action_to_candidate;

    #[test]
    fn non_editable_type_text_triggers_l1_nudge() {
        let mut engine = RecoveryEngine::new();
        let mut state = RunState::new("type hello");
        let action = Action::TypeText {
            text: "hello".into(),
            press_enter: false,
        };
        let outcome = engine.evaluate_step(
            &mut state,
            &SupervisorStepInput {
                action: &action,
                action_candidate: None,
                frame_dims: (1280, 720),
                obs_hash: 1,
                structural_hash: Some(0xabc),
                patch_changed: Some(false),
                window_changed: false,
                target_editable: Some(false),
                remaining_in_batch: true,
            },
        );
        match outcome {
            SupervisorOutcome::Replan(dir) => {
                assert_eq!(dir.level, RecoveryLevel::L1Nudge);
                assert!(dir.constraint.contains("not editable"));
            }
            other => panic!("expected L1Nudge Replan, got {other:?}"),
        }
        assert_eq!(state.dead_ends.len(), 1);
    }

    #[test]
    fn oscillating_hashes_escalate_to_l2_pivot_then_l3_ask_user() {
        let mut engine = RecoveryEngine::new();
        let mut state = RunState::new("open settings");
        let action = Action::Click {
            x: 100,
            y: 100,
            button: "left".into(),
            double: false,
            surface: None,
        };
        let cand = action_to_candidate(&action).expect("click candidate");

        let mut saw_l2 = false;
        let mut saw_l3 = false;
        for i in 0..10_u64 {
            let obs_hash = if i % 2 == 0 { 0x1111 } else { 0x2222 };
            let outcome = engine.evaluate_step(
                &mut state,
                &SupervisorStepInput {
                    action: &action,
                    action_candidate: Some(&cand),
                    frame_dims: (1280, 720),
                    obs_hash,
                    structural_hash: Some(obs_hash),
                    patch_changed: Some(true),
                    window_changed: false,
                    target_editable: None,
                    remaining_in_batch: false,
                },
            );
            match outcome {
                SupervisorOutcome::Replan(dir) if dir.level == RecoveryLevel::L2Pivot => {
                    saw_l2 = true;
                }
                SupervisorOutcome::AskUser { .. } => {
                    saw_l3 = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_l2, "expected L2Pivot on oscillation");
        assert!(saw_l3, "expected L3AskUser on continued oscillation");
    }

    #[test]
    fn window_change_mid_batch_flushes_remaining_actions() {
        let mut engine = RecoveryEngine::new();
        let mut state = RunState::new("switch app");
        state.record_dead_end("click:1:1:left:false", Some(0x1), "old window");
        let action = Action::Hotkey {
            keys: vec!["alt".into(), "tab".into()],
        };
        let outcome = engine.evaluate_step(
            &mut state,
            &SupervisorStepInput {
                action: &action,
                action_candidate: None,
                frame_dims: (1280, 720),
                obs_hash: 42,
                structural_hash: Some(0x2),
                patch_changed: Some(true),
                window_changed: true,
                target_editable: None,
                remaining_in_batch: true,
            },
        );
        assert!(matches!(outcome, SupervisorOutcome::FlushBatch { .. }));
        assert!(state.dead_ends.is_empty());
        assert_eq!(state.recovery_level, RecoveryLevel::L0Healthy);
    }

    #[test]
    fn rate_limit_triggers_l4_abort() {
        let mut engine = RecoveryEngine::new();
        let mut state = RunState::new("spam");
        let action = Action::Scroll {
            x: 200,
            y: 200,
            clicks: 3,
            surface: None,
        };
        let cand = action_to_candidate(&action).expect("scroll candidate");

        let mut aborted = false;
        for obs in 1..=35_u64 {
            let outcome = engine.evaluate_step(
                &mut state,
                &SupervisorStepInput {
                    action: &action,
                    action_candidate: Some(&cand),
                    frame_dims: (1280, 720),
                    obs_hash: obs,
                    structural_hash: Some(obs),
                    patch_changed: Some(true),
                    window_changed: false,
                    target_editable: None,
                    remaining_in_batch: false,
                },
            );
            if matches!(outcome, SupervisorOutcome::Abort { .. }) {
                aborted = true;
                assert_eq!(state.recovery_level, RecoveryLevel::L4Abort);
                break;
            }
        }
        assert!(aborted, "expected L4Abort when exceeding rate limit");
    }

    #[test]
    fn same_window_title_change_does_not_flush_batch() {
        let mut engine = RecoveryEngine::new();
        let mut state = RunState::new("play 2048");
        let action = Action::Hotkey {
            keys: vec!["Left".to_string()],
        };
        let cand = action_to_candidate(&action).expect("hotkey candidate");

        let outcome = engine.evaluate_step(
            &mut state,
            &SupervisorStepInput {
                action: &action,
                action_candidate: Some(&cand),
                frame_dims: (1280, 720),
                obs_hash: 1,
                structural_hash: Some(100),
                patch_changed: Some(true),
                window_changed: false,
                target_editable: None,
                remaining_in_batch: true,
            },
        );
        assert!(
            !matches!(outcome, SupervisorOutcome::FlushBatch { .. }),
            "same-window title change must not flush intra-widget batch"
        );
    }
}
