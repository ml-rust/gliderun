//! Framework-agnostic orchestration helpers for live voice/vision sessions.
//!
//! Keeps coordinate scaling, shell-typing safety state, and `ActionOutcome` ->
//! tool-result/UI-effect mapping inside `gliderun-core` so Tauri and headless
//! surfaces share identical live-session behavior.

use axp_cu::{DisplayGeometry, InputCoordSpace, WindowInfo};
use serde_json::{Value, json};

use crate::action::Action;
use crate::error::GlideResult;
use crate::execution::{ActionOutcome, ExecutionResult};
use crate::perception::CoordTransform;
use crate::safety::{SafetyContext, is_terminal_window};
use gliderun_types::domain::{CompositeMonitorLayout, SafetyBlockKind};

/// Default maximum character window retained in [`ShellTypingBuffer`].
pub const DEFAULT_SHELL_TYPING_BUFFER_CHARS: usize = 256;

/// Geometry mapping a model-visible JPEG frame back to raw capture and OS input coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiveFrameGeometry {
    pub jpeg_w: u32,
    pub jpeg_h: u32,
    pub raw_w: u32,
    pub raw_h: u32,
    pub display: DisplayGeometry,
}

/// Translates an action emitted in JPEG pixel space into OS desktop input coordinates.
#[must_use]
pub fn translate_scaled_action_to_desktop(
    action: Action,
    geom: LiveFrameGeometry,
    target_surface: Option<&str>,
) -> Action {
    if geom.jpeg_w == 0 || geom.jpeg_h == 0 || geom.raw_w == 0 || geom.raw_h == 0 {
        return action;
    }
    let tx = CoordTransform::new(Some(geom.display), (geom.raw_w, geom.raw_h));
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
            let (tx_pt, ty_pt) = map_pt(to_x, to_y);
            Action::Drag {
                from_x: fx,
                from_y: fy,
                to_x: tx_pt,
                to_y: ty_pt,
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
                InputCoordSpace::LogicalPoints => {
                    let s = f64::from(geom.display.scale_factor);
                    if s.is_finite() && s > 0.0 { s } else { 1.0 }
                }
                InputCoordSpace::PhysicalPixels => 1.0,
            };
            let dw = width.map(|w| (f64::from(w) * scale_x / input_scale).round() as i32);
            let dh = height.map(|h| (f64::from(h) * scale_y / input_scale).round() as i32);
            let (d_to_x, d_to_y) = match (to_x, to_y) {
                (Some(tx_pt), Some(ty_pt)) => {
                    let (nx, ny) = map_pt(tx_pt, ty_pt);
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

/// Translates an action emitted in stitched multi-monitor composite space into desktop coordinates.
#[must_use]
pub fn translate_composite_action(action: Action, layout: &CompositeMonitorLayout) -> Action {
    match action {
        Action::Click {
            x,
            y,
            button,
            double,
            ..
        } => {
            let (dx, dy) = layout.composite_px_to_desktop_input(f64::from(x), f64::from(y));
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
            let (fx, fy) =
                layout.composite_px_to_desktop_input(f64::from(from_x), f64::from(from_y));
            let (tx, ty) = layout.composite_px_to_desktop_input(f64::from(to_x), f64::from(to_y));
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
            let (sx, sy) = layout.composite_px_to_desktop_input(f64::from(x), f64::from(y));
            Action::Scroll {
                x: sx,
                y: sy,
                clicks,
                surface: None,
            }
        }
        a @ Action::Annotate { .. } => layout.composite_annotate_to_desktop_input(&a),
        other => other,
    }
}

/// Bounded ring of text recently typed into a terminal window during a live session.
#[derive(Debug, Clone)]
pub struct ShellTypingBuffer {
    buf: String,
    max_chars: usize,
}

impl Default for ShellTypingBuffer {
    fn default() -> Self {
        Self::new(DEFAULT_SHELL_TYPING_BUFFER_CHARS)
    }
}

impl ShellTypingBuffer {
    #[must_use]
    pub fn new(max_chars: usize) -> Self {
        Self {
            buf: String::new(),
            max_chars: max_chars.max(1),
        }
    }

    /// Returns the buffered text, or `None` when empty.
    #[must_use]
    pub fn snapshot(&self) -> Option<String> {
        (!self.buf.is_empty()).then(|| self.buf.clone())
    }

    /// Clears all buffered text.
    pub fn clear(&mut self) {
        self.buf.clear();
    }

    /// Records text typed or set inside a terminal window.
    pub fn record_if_terminal(&mut self, action: &Action, active_window: Option<&WindowInfo>) {
        let is_term = is_terminal_window(&SafetyContext {
            active_window_title: active_window.map(|w| w.title.as_str()),
            active_window_app: active_window.and_then(|w| w.app_name.as_deref()),
            ..SafetyContext::default()
        });
        if !is_term {
            return;
        }
        match action {
            Action::TypeText { text, press_enter } => {
                self.buf.push_str(text);
                if *press_enter {
                    self.buf.push('\n');
                }
                truncate_tail(&mut self.buf, self.max_chars);
            }
            Action::A11ySetValue { text, .. } => {
                self.buf.push_str(text);
                truncate_tail(&mut self.buf, self.max_chars);
            }
            _ => {}
        }
    }
}

fn truncate_tail(buf: &mut String, max_chars: usize) {
    let char_count = buf.chars().count();
    if char_count > max_chars {
        let drop_n = char_count - max_chars;
        if let Some((byte_idx, _)) = buf.char_indices().nth(drop_n) {
            buf.drain(..byte_idx);
        }
    }
}

/// UI-only side effect requested after an approved live action succeeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiveUiEffect {
    DisplayLabel { text: String },
    ShowAnnotation,
    ClearAnnotations,
}

/// Normalized live-session outcome mapped from [`ActionOutcome`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveToolOutcome {
    pub executed: bool,
    pub outcome_tag: &'static str,
    pub output: String,
    pub notice: Option<(&'static str, String)>,
    pub ui_effect: Option<LiveUiEffect>,
    pub should_break: bool,
}

impl LiveToolOutcome {
    /// Maps a [`TaskSupervisor::execute_live_action`](crate::task_runtime::TaskSupervisor::execute_live_action)
    /// result into a structured tool outcome and optional UI notice/effect.
    #[must_use]
    pub fn from_action_result(action: &Action, exec_res: GlideResult<ExecutionResult>) -> Self {
        match exec_res {
            Ok(res) => match res.outcome {
                ActionOutcome::Succeeded { output, .. } => {
                    let (ui_output, ui_effect) = match action {
                        Action::Label { text } => (
                            format!("label displayed: {text}"),
                            Some(LiveUiEffect::DisplayLabel { text: text.clone() }),
                        ),
                        Action::Annotate { .. } => (output, Some(LiveUiEffect::ShowAnnotation)),
                        Action::ClearAnnotations => (
                            "annotations cleared".to_string(),
                            Some(LiveUiEffect::ClearAnnotations),
                        ),
                        _ => (output, None),
                    };
                    Self {
                        executed: true,
                        outcome_tag: "succeeded",
                        output: ui_output,
                        notice: None,
                        ui_effect,
                        should_break: false,
                    }
                }
                ActionOutcome::Rejected {
                    risk,
                    reason,
                    block_kind,
                } => {
                    let notice = if block_kind == Some(SafetyBlockKind::GuideMutationForbidden) {
                        format!(
                            "Blocked in Guide mode: {} — use annotate or clear_annotations instead.",
                            action.describe()
                        )
                    } else {
                        format!("Blocked ({risk:?}): {} — {reason}", action.describe())
                    };
                    Self {
                        executed: false,
                        outcome_tag: "rejected",
                        output: reason,
                        notice: Some(("Blocked", notice)),
                        ui_effect: None,
                        should_break: false,
                    }
                }
                ActionOutcome::PreconditionChanged { reason } => {
                    let notice = format!("Skipped (precondition changed): {reason}");
                    Self {
                        executed: false,
                        outcome_tag: "precondition_changed",
                        output: reason,
                        notice: Some(("Paused", notice)),
                        ui_effect: None,
                        should_break: true,
                    }
                }
                ActionOutcome::UnknownEffect {
                    reason,
                    requires_reconcile,
                } => {
                    let notice =
                        format!("Unknown effect (reconcile={requires_reconcile}): {reason}");
                    Self {
                        executed: false,
                        outcome_tag: "unknown_effect",
                        output: reason,
                        notice: Some(("Uncertain", notice)),
                        ui_effect: None,
                        should_break: true,
                    }
                }
                ActionOutcome::Cancelled { reason } => Self {
                    executed: false,
                    outcome_tag: "cancelled",
                    output: reason,
                    notice: None,
                    ui_effect: None,
                    should_break: true,
                },
                ActionOutcome::Failed { reason } => Self {
                    executed: false,
                    outcome_tag: "failed",
                    output: reason,
                    notice: None,
                    ui_effect: None,
                    should_break: false,
                },
            },
            Err(err) => Self {
                executed: false,
                outcome_tag: "error",
                output: format!("error: {err}"),
                notice: None,
                ui_effect: None,
                should_break: false,
            },
        }
    }

    /// Serializes this outcome into the JSON shape expected by live tool responses.
    #[must_use]
    pub fn to_tool_result_json(&self, desc: &str) -> Value {
        json!({
            "action": desc,
            "ok": self.executed,
            "outcome": self.outcome_tag,
            "output": self.output,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::GlideError;
    use crate::runner::StepReport;
    use crate::safety::{RiskLevel, SafetyDecision};
    use axp_cu::{InputCoordSpace, Rect};

    fn test_display(scale_factor: f32, input_space: InputCoordSpace) -> DisplayGeometry {
        DisplayGeometry {
            origin_x: 0,
            origin_y: 0,
            width_pt: (1920.0 / scale_factor) as u32,
            height_pt: (1080.0 / scale_factor) as u32,
            scale_factor,
            physical_origin_x: 0,
            physical_origin_y: 0,
            physical_width: 1920,
            physical_height: 1080,
            input_space,
        }
    }

    fn dummy_exec_result(outcome: ActionOutcome) -> ExecutionResult {
        ExecutionResult {
            outcome: outcome.clone(),
            step_report: StepReport {
                turn: 1,
                action: Action::Done {
                    summary: "noop".into(),
                },
                description: "noop".into(),
                safety: SafetyDecision {
                    risk: RiskLevel::Safe,
                    reason: "ok".into(),
                    block_kind: None,
                },
                executed: false,
                output: String::new(),
                outcome: Some(outcome.clone()),
            },
            safety: SafetyDecision {
                risk: RiskLevel::Safe,
                reason: "ok".into(),
                block_kind: None,
            },
            target: None,
            target_editable: None,
            post_frame: None,
        }
    }

    #[test]
    fn translate_scaled_action_maps_jpeg_to_logical_hidpi_coords() {
        let geom = LiveFrameGeometry {
            jpeg_w: 960,
            jpeg_h: 540,
            raw_w: 1920,
            raw_h: 1080,
            display: test_display(2.0, InputCoordSpace::LogicalPoints),
        };
        let click = Action::Click {
            x: 480,
            y: 270,
            button: "left".into(),
            double: false,
            surface: None,
        };
        match translate_scaled_action_to_desktop(click, geom, Some("monitor:d1")) {
            Action::Click { x, y, .. } => {
                assert_eq!((x, y), (480, 270));
            }
            other => panic!("unexpected action: {other:?}"),
        }
    }

    #[test]
    fn translate_scaled_action_passes_through_zero_dimensions() {
        let geom = LiveFrameGeometry {
            jpeg_w: 0,
            jpeg_h: 540,
            raw_w: 1920,
            raw_h: 1080,
            display: test_display(1.0, InputCoordSpace::PhysicalPixels),
        };
        let click = Action::Click {
            x: 100,
            y: 200,
            button: "left".into(),
            double: false,
            surface: None,
        };
        assert_eq!(
            translate_scaled_action_to_desktop(click.clone(), geom, None),
            click
        );
    }

    #[test]
    fn shell_typing_buffer_records_terminal_and_truncates_tail() {
        let term = WindowInfo {
            window_id: Some("w1".into()),
            title: "bash".into(),
            app_name: Some("Terminal".into()),
            bounds: Some(Rect {
                x: 0,
                y: 0,
                width: 800,
                height: 600,
            }),
            coord_space: InputCoordSpace::PhysicalPixels,
            focused: true,
            pid: Some(100),
            process_start_time_ms: None,
        };
        let browser = WindowInfo {
            title: "Docs".into(),
            app_name: Some("Firefox".into()),
            ..term.clone()
        };
        let mut buf = ShellTypingBuffer::new(8);
        assert_eq!(buf.snapshot(), None);
        buf.record_if_terminal(
            &Action::TypeText {
                text: "secret".into(),
                press_enter: false,
            },
            Some(&browser),
        );
        assert_eq!(buf.snapshot(), None);
        buf.record_if_terminal(
            &Action::TypeText {
                text: "echo 12345".into(),
                press_enter: true,
            },
            Some(&term),
        );
        assert_eq!(buf.snapshot().as_deref(), Some("o 12345\n"));
        buf.clear();
        assert_eq!(buf.snapshot(), None);
    }

    #[test]
    fn live_tool_outcome_maps_all_action_outcomes() {
        let label = Action::Label { text: "hi".into() };
        let ok = LiveToolOutcome::from_action_result(
            &label,
            Ok(dummy_exec_result(ActionOutcome::Succeeded {
                output: "ok".into(),
                changed: None,
                changed_ratio: None,
            })),
        );
        assert!(ok.executed);
        assert_eq!(ok.outcome_tag, "succeeded");
        assert_eq!(
            ok.ui_effect,
            Some(LiveUiEffect::DisplayLabel { text: "hi".into() })
        );
        assert!(!ok.should_break);

        let rej = LiveToolOutcome::from_action_result(
            &Action::Click {
                x: 1,
                y: 2,
                button: "left".into(),
                double: false,
                surface: None,
            },
            Ok(dummy_exec_result(ActionOutcome::Rejected {
                risk: RiskLevel::Blocked,
                reason: "read-only".into(),
                block_kind: Some(SafetyBlockKind::GuideMutationForbidden),
            })),
        );
        assert!(!rej.executed);
        assert_eq!(rej.outcome_tag, "rejected");
        assert!(rej.notice.is_some());
        assert!(rej.notice.as_ref().unwrap().1.contains("Guide mode"));

        let pre = LiveToolOutcome::from_action_result(
            &label,
            Ok(dummy_exec_result(ActionOutcome::PreconditionChanged {
                reason: "window changed".into(),
            })),
        );
        assert!(pre.should_break);
        assert_eq!(pre.outcome_tag, "precondition_changed");

        let unk = LiveToolOutcome::from_action_result(
            &label,
            Ok(dummy_exec_result(ActionOutcome::UnknownEffect {
                reason: "timeout".into(),
                requires_reconcile: true,
            })),
        );
        assert!(unk.should_break);
        assert_eq!(unk.outcome_tag, "unknown_effect");

        let err =
            LiveToolOutcome::from_action_result(&label, Err(GlideError::Provider("boom".into())));
        assert_eq!(err.outcome_tag, "error");
        assert!(!err.executed);
    }
}
